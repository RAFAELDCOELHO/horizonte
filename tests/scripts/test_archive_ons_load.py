"""scripts/archive_ons_load.py: the ONS scheduled load of D and D+1 as of each
collection, write-once per (target day, collection day). No network:
httpx.MockTransport.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import archive_ons_load as al
import httpx
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data.exceptions import SourceError

TODAY = date(2026, 10, 22)
TOMORROW = TODAY + timedelta(days=1)
NOW = pd.Timestamp("2026-10-22T16:20:00Z")  # 13:20 BRT


def _rows(area: str, day: date, slots: int = 48, base: float = 1000.0) -> list[Any]:
    """The API's rows: UTC labels, the first at 00:30 BRT (03:30Z) of ``day``."""
    start = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=3, minutes=30)
    return [
        {
            "cod_areacarga": area,
            "dat_referencia": day.isoformat(),
            "din_referenciautc": (start + pd.Timedelta(minutes=30 * k)).strftime(
                "%Y-%m-%dT%H:%M:%S.000Z"
            ),
            "val_cargaglobalprogramada": base + k + 0.123,
        }
        for k in range(slots)
    ]


class Api:
    """``data[area][day]`` -> rows; a day or area not there answers ``[]``."""

    def __init__(self, data: dict[str, dict[date, list[Any]]]) -> None:
        self.data = data
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        q = request.url.params
        area = q["cod_areacarga"]
        first, last = (
            date.fromisoformat(q["dat_inicio"]),
            date.fromisoformat(q["dat_fim"]),
        )
        rows: list[Any] = []
        for day, day_rows in sorted(self.data.get(area, {}).items()):
            if first <= day <= last:
                rows += day_rows
        return httpx.Response(200, text=json.dumps(rows, indent=5))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _api(
    days: tuple[date, ...] = (TODAY, TOMORROW), areas: tuple[str, ...] = al.AREAS
) -> Api:
    return Api(
        {
            a: {d: _rows(a, d, base=1000.0 * (i + 1)) for d in days}
            for i, a in enumerate(areas)
        }
    )


def _path(out: Path, target: date, collected: date = TODAY) -> Path:
    return out / str(target) / f"{collected}.parquet"


def test_writes_both_days_once_with_the_published_values_and_provenance(
    tmp_path: Path,
) -> None:
    api = _api()
    with api.client() as client:
        result = al.archive(NOW, tmp_path, client)
    assert result == {TODAY: "written", TOMORROW: "written"}
    assert len(api.requests) == 4  # one call per area covers D and D+1
    table = pq.read_table(_path(tmp_path, TOMORROW))
    assert table.schema.remove_metadata().equals(al.SCHEMA)
    frame = table.to_pandas()
    assert len(frame) == 4 * 48 and set(frame["cod_areacarga"]) == set(al.AREAS)
    ne = frame[frame["cod_areacarga"] == "NE"]
    assert ne["val_cargaglobalprogramada"].tolist() == [
        1000.0 + k + 0.123 for k in range(48)
    ]
    assert (frame["dat_referencia"] == TOMORROW).all()
    meta = al.read_meta(_path(tmp_path, TOMORROW))
    assert meta["fetched_at"].endswith("+00:00") and meta["areas_missing"] == []
    assert meta["collection_day"] == str(TODAY) and meta["target_day"] == str(TOMORROW)
    expected = api(api.requests[0]).content  # NE, D..D+1, byte for byte
    assert meta["areas"]["NE"]["sha256"] == hashlib.sha256(expected).hexdigest()
    assert (
        meta["areas"]["NE"]["bytes"] == len(expected)
        and meta["areas"]["NE"]["rows"] == 48
    )


def test_hour_becomes_brt_as_the_end_label_of_the_half_hour() -> None:
    table = al.day_table(json.dumps(_rows("NE", TODAY)).encode(), "NE", TODAY)
    assert table is not None
    brt = table.column("din_instante").to_pylist()
    assert brt[0] == pd.Timestamp("2026-10-22 00:30") and brt[-1] == pd.Timestamp(
        "2026-10-23 00:00"
    )
    utc = table.column("din_referenciautc").to_pylist()
    assert utc[0] == pd.Timestamp("2026-10-22 03:30", tz="UTC")
    assert all(
        u.tz_localize(None) - b == pd.Timedelta(hours=3)
        for u, b in zip(utc, brt, strict=True)
    )


def test_a_label_outside_the_day_in_brt_is_refused() -> None:
    shifted = [  # every instant 3 h early, as if the label were BRT and not UTC
        {
            **r,
            "din_referenciautc": (
                pd.Timestamp(r["din_referenciautc"]) - pd.Timedelta(hours=3)
            ).isoformat(),
        }
        for r in _rows("NE", TODAY)
    ]
    with pytest.raises(SourceError, match="outside the day"):
        al.day_table(json.dumps(shifted).encode(), "NE", TODAY)


def test_second_run_the_same_day_asks_nothing_and_touches_nothing(
    tmp_path: Path,
) -> None:
    with _api().client() as client:
        al.archive(NOW, tmp_path, client)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")}
    api = _api()
    with api.client() as client:
        assert al.archive(NOW + pd.Timedelta(hours=1), tmp_path, client) == {
            TODAY: "exists",
            TOMORROW: "exists",
        }
    assert api.requests == []
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")} == before


def test_a_new_collection_day_is_a_new_version_of_the_same_target(
    tmp_path: Path,
) -> None:
    with _api().client() as client:
        al.archive(NOW, tmp_path, client)
    next_day = TODAY + timedelta(days=1)
    api = _api(days=(next_day, next_day + timedelta(days=1)))
    with api.client() as client:
        al.archive(NOW + pd.Timedelta(days=1), tmp_path, client)
    assert sorted(p.name for p in (tmp_path / str(TOMORROW)).iterdir()) == [
        f"{TODAY}.parquet",
        f"{next_day}.parquet",
    ]


def test_empty_d_plus_1_writes_nothing_for_it_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    api = _api(days=(TODAY,))
    with api.client() as client:
        assert al.archive(NOW, tmp_path, client) == {
            TODAY: "written",
            TOMORROW: "unpublished",
        }
    assert _path(tmp_path, TODAY).exists() and not (tmp_path / str(TOMORROW)).exists()
    assert "::warning::" in capsys.readouterr().out
    monkeypatch.setattr(al, "make_client", api.client)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: NOW))
    assert al.main(["--out", str(tmp_path / "other")]) == 1


def test_main_exit_0_when_everything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(al, "make_client", _api().client)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: NOW))
    assert al.main(["--out", str(tmp_path)]) == 0
    assert _path(tmp_path, TOMORROW).exists()


def test_a_partial_day_is_not_written_and_nothing_is_filled(tmp_path: Path) -> None:
    api = _api()
    api.data["NE"][TOMORROW] = _rows("NE", TOMORROW, slots=47)
    with api.client() as client:
        assert al.archive(NOW, tmp_path, client)[TOMORROW] == "unpublished"
    assert not (tmp_path / str(TOMORROW)).exists()


def test_a_missing_secondary_area_is_left_out_and_named(
    tmp_path: Path, capsys: Any
) -> None:
    api = _api(areas=("NE", "S", "N"))  # SECO answers []
    with api.client() as client:
        assert al.archive(NOW, tmp_path, client)[TOMORROW] == "written"
    meta = al.read_meta(_path(tmp_path, TOMORROW))
    assert meta["areas_missing"] == ["SECO"] and set(meta["areas"]) == {"NE", "S", "N"}
    frame = pq.read_table(_path(tmp_path, TOMORROW)).to_pandas()
    assert set(frame["cod_areacarga"]) == {"NE", "S", "N"} and len(frame) == 3 * 48
    assert "SECO" in capsys.readouterr().out


def test_a_failing_secondary_area_does_not_cost_ne_but_a_failing_ne_raises(
    tmp_path: Path,
) -> None:
    api = _api()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["cod_areacarga"] == "SECO":
            return httpx.Response(400, text="bad")
        return api(request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert al.archive(NOW, tmp_path, client)[TOMORROW] == "written"
    assert al.read_meta(_path(tmp_path, TOMORROW))["areas_missing"] == ["SECO"]

    def ne_down(request: httpx.Request) -> httpx.Response:
        if request.url.params["cod_areacarga"] == "NE":
            return httpx.Response(400, text="bad")
        return api(request)

    with httpx.Client(transport=httpx.MockTransport(ne_down)) as client:
        with pytest.raises(SourceError, match="NE"):
            al.archive(NOW + pd.Timedelta(days=5), tmp_path, client)
    assert not list(tmp_path.glob("*/2026-10-27.parquet"))


def test_an_unexpected_shape_fails_clearly() -> None:
    with pytest.raises(SourceError, match="shape"):
        al.day_table(b'[{"cod_areacarga": "NE", "x": 1}]', "NE", TODAY)
    with pytest.raises(SourceError, match="JSON"):
        al.day_table(b"<html>", "NE", TODAY)


def test_the_brt_clock_decides_the_day_of_the_collection(tmp_path: Path) -> None:
    late = pd.Timestamp("2026-10-23T01:30:00Z")  # 22:30 BRT of the 22nd
    api = _api()
    with api.client() as client:
        result = al.archive(late, tmp_path, client)
    assert set(result) == {TODAY, TOMORROW} and _path(tmp_path, TODAY).exists()
