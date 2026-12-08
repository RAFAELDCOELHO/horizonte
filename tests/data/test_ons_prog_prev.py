"""ONS 'Previsão versus Programado': patamares -> hora BRT, filtro de usina, cache."""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import respx

from data.contracts import FORTALEZA_TZ
from data.plants import load_plants, ons_pdp_codes
from data.sources.ons import (
    fetch_prog_prev_day,
    load_forecast_cache,
    prog_prev_hourly,
    prog_prev_url,
    refresh_forecast_cache,
)

CODES = ons_pdp_codes(load_plants())
HEADER = (
    "dat_programacao;num_patamar;cod_usinapdp;nom_usinapdp;val_previsao;val_programado"
)


def _csv(
    day: str, *, prev: float = 10.0, drop: set[tuple[str, int]] = frozenset()
) -> str:
    """48 patamares for the two plants + one stranger; patamar p carries prev + p."""
    rows = [HEADER]
    for p in range(1, 49):
        for code in ("IYCBS       ", "MLEMAU      ", "XXXXX       "):
            if (code.strip(), p) in drop:
                continue
            v = prev + p + (1000 if code.startswith("XXXXX") else 0)
            rows.append(f"{day};{p};{code};NOME  ;{v:.2f};{v - 1:.2f}")
    return "\n".join(rows) + "\n"


def test_patamares_to_brt_hours_and_plant_filter() -> None:
    out = prog_prev_hourly(_csv("20261014"), CODES)
    assert set(out) == {"cacimbas", "malhadinha"}  # stranger plant filtered out
    cac = out["cacimbas"]
    assert len(cac) == 24
    first = cac.iloc[0]
    # hour 00:00 = mean of patamar 1 (00:00-00:30) and 2 (00:30-01:00)
    assert first["timestamp"] == pd.Timestamp("2026-10-14 00:00", tz=FORTALEZA_TZ)
    assert first["prev_mw"] == (11 + 12) / 2
    assert first["prog_mw"] == first["prev_mw"] - 1
    assert cac.iloc[23]["prev_mw"] == (10 + 47 + 10 + 48) / 2


def test_hour_with_a_single_patamar_is_dropped() -> None:
    out = prog_prev_hourly(_csv("20261014", drop={("IYCBS", 4)}), CODES)
    assert len(out["cacimbas"]) == 23  # hour 01:30-02:00 lost one half
    assert len(out["malhadinha"]) == 24
    assert pd.Timestamp("2026-10-14 01:00", tz=FORTALEZA_TZ) not in set(
        out["cacimbas"]["timestamp"]
    )


def test_missing_day_is_none() -> None:
    with respx.mock:
        respx.get(prog_prev_url(date(2026, 10, 14))).mock(
            return_value=httpx.Response(404)
        )
        assert fetch_prog_prev_day(date(2026, 10, 14)) is None


def test_cache_is_incremental_idempotent_and_keeps_extra_columns(tmp_path) -> None:
    d1, d2, d3 = date(2026, 10, 12), date(2026, 10, 13), date(2026, 10, 14)
    with respx.mock:
        routes = {
            d: respx.get(prog_prev_url(d)).mock(
                return_value=httpx.Response(200, text=_csv(f"{d:%Y%m%d}"))
            )
            for d in (d1, d2)
        }
        routes[d3] = respx.get(prog_prev_url(d3)).mock(return_value=httpx.Response(404))
        counts = refresh_forecast_cache(
            d3, codes=CODES, first=d1, cache_dir=tmp_path, refetch_days=1
        )
        assert counts == {"cacimbas": 48, "malhadinha": 48}  # d3 not published
        assert [routes[d].call_count for d in (d1, d2, d3)] == [1, 1, 1]

        # attach an extra column (what ons_compare fetch does with cut_mw)
        path = tmp_path / "cacimbas.parquet"
        frame = pd.read_parquet(path)
        frame["cut_mw"] = 5.0
        frame.to_parquet(path, index=False)
        before = path.read_bytes()

        # 2nd run: complete days are not downloaded again; only the last day is retried
        refresh_forecast_cache(
            d3, codes=CODES, first=d1, cache_dir=tmp_path, refetch_days=1
        )
        assert [routes[d].call_count for d in (d1, d2, d3)] == [1, 1, 2]
        assert path.read_bytes() == before

        # a revised file replaces the cached hours but keeps cut_mw
        routes[d2].mock(
            return_value=httpx.Response(200, text=_csv("20261013", prev=50.0))
        )
        refresh_forecast_cache(
            d3, codes=CODES, first=d1, cache_dir=tmp_path, refetch_days=2
        )
    cache = load_forecast_cache("cacimbas", tmp_path)
    day2 = cache[cache.index.date == d2]
    assert len(cache) == 48 and (cache["cut_mw"] == 5.0).all()
    assert day2["prev_mw"].iloc[0] == (50 + 1 + 50 + 2) / 2
