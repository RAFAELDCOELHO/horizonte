"""scripts/seasonal_outlook.py: ``build`` and ``main`` on a tiny, hand-checkable store.

Fixture: 6 full years (2020-2025) of hourly NE generation whose monthly capacity
factor is ``base[month] + e_year`` with ``e_year = +-0.01`` alternating (zero mean
over the 6 years), a constant fake fleet (SOL 1000 MW, EOL 2000 MW) and a random ONI
that does not drive the CF. By hand, for an outlook issued 2026-10-13:

* climatology of calendar month m = base[m] (the e_year cancel);
* residuals are +-0.01, so sigma_clim = 0.01 * sqrt(n / (n - 12)) with n = 72 rows;
* 10-90 band = normal -/+ 1.28155 * sigma_clim;
* ONI is "latest published by 2026-10-01": centre 2026-07 (published 09-15);
  centre 2026-08 only comes out on 10-15, so it must NOT be used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import seasonal_outlook as so

from data.contracts import FORTALEZA_TZ
from data.operational import LeakageError

CAP = {"SOL": 1000.0, "EOL": 2000.0}
Z90 = 1.2815515655446004
SIGMA = 0.01 * np.sqrt(72 / (72 - 12))


def base_sol(m: int) -> float:
    return 0.20 + 0.01 * m


def base_eol(m: int) -> float:
    return 0.30 + 0.02 * m


def _hourly(last_month: str = "2025-12", cut: tuple[str, float] | None = None):
    parts = []
    for period in pd.period_range("2020-01", last_month, freq="M"):
        e = 0.01 if period.year % 2 == 0 else -0.01
        start = period.to_timestamp()
        hours = pd.date_range(
            start,
            start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23),
            freq="h",
            tz=FORTALEZA_TZ,
        )
        if cut and str(period) == cut[0]:
            hours = hours[: int(len(hours) * cut[1])]
        parts.append(
            pd.DataFrame(
                {
                    "timestamp": hours,
                    "ne_sol": (base_sol(period.month) + e) * CAP["SOL"],
                    "ne_eol": (base_eol(period.month) + e) * CAP["EOL"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _oni() -> pd.Series:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2019-01-31", "2026-08-31", freq="ME")
    return pd.Series(rng.normal(0, 1, len(idx)), index=idx, name="oni_anom")


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def make(**kw) -> None:  # noqa: ANN003
        path = tmp_path / "ons_hourly.parquet"
        _hourly(**kw).to_parquet(path)
        monkeypatch.setattr(so, "HOURLY", path)

    oni = _oni()
    make()
    monkeypatch.setattr(so, "fetch_oni", lambda **_: oni)
    monkeypatch.setattr(so, "ne_capacity_mw", lambda day: CAP)
    monkeypatch.setattr(so, "OUT_DIR", tmp_path / "seasonal")
    monkeypatch.setattr(so, "DOC", tmp_path / "seasonal_outlook.md")
    return make, oni


def test_build_climatology_outlook_matches_the_hand_calculation(store) -> None:  # noqa: ANN001
    _, oni = store
    res, skill, doc = so.build("2026-10-13")
    assert res["issue"] == "2026-10" and res["issue_date"] == "2026-10-13"
    assert res["data_months"] == ["2020-01", "2025-12", 72]
    assert res["capacity_mw"] == {"sol": 1000.0, "eol": 2000.0}
    # point-in-time ONI: July (published 09-15), not August (published 10-15)
    used = res["oni_used"]
    assert used["center_month"] == "2026-07" and used["published"] == "2026-09-15"
    assert used["value"] == round(float(oni.loc["2026-07-31"]), 2)
    # ENSO is not a driver here: the pre-registered rule keeps the climatology
    assert not skill["enso_significant"].any()
    assert "não ajuda" in res["verdict"] and "**" not in res["verdict"]

    for tech, base, cap in (("eol", base_eol, 2000.0), ("sol", base_sol, 1000.0)):
        months = res["outlook"][tech]
        assert list(months) == ["2026-11", "2026-12", "2027-01", "quarter"]
        for key, moy in (("2026-11", 11), ("2026-12", 12), ("2027-01", 1)):
            e = months[key]
            normal = base(moy)
            assert e["method"] == "climatology"
            assert e["cf_normal"] == pytest.approx(normal, abs=1e-4)
            assert e["cf_expected"] == pytest.approx(normal, abs=1e-4)
            assert e["cf_p10"] == pytest.approx(normal - Z90 * SIGMA, abs=1e-4)
            assert e["cf_p90"] == pytest.approx(normal + Z90 * SIGMA, abs=1e-4)
            assert e["anomaly_pct"] == 0.0
            assert e["mw_expected"] == pytest.approx(normal * cap, abs=1.0)
        q = months["quarter"]
        mean_normal = (base(11) + base(12) + base(1)) / 3
        assert q["months"] == ["2026-11", "2026-12", "2027-01"]
        assert q["cf_expected"] == pytest.approx(mean_normal, abs=1e-4)
        assert q["anomaly_pct"] == 0.0 and q["method"] == "climatology"
    # worked numbers for wind: normal 0.52 / 0.54 / 0.32 -> quarter mean 0.46
    eol_q = res["outlook"]["eol"]["quarter"]
    assert eol_q["cf_normal"] == pytest.approx(0.46, abs=1e-4)
    assert eol_q["mw_expected"] == pytest.approx(920.0, abs=1.0)
    # the page repeats the headline numbers
    assert "fator de capacidade esperado 46.0%, +0.0% vs. o normal" in doc
    assert "(2020-01 a 2025-12, 72 meses)" in doc


def test_build_drops_a_month_with_less_than_90_percent_of_its_hours(store) -> None:  # noqa: ANN001
    make, _ = store
    make(last_month="2025-12", cut=("2025-12", 0.5))
    res, _, doc = so.build("2026-10-13")
    assert res["data_months"] == ["2020-01", "2025-11", 71]
    # Dec-2025 is gone, so the December normal rests on 5 Decembers only; its
    # +-0.01 zigzag (2020, 2022, 2024 = +0.01; 2021, 2023 = -0.01) leaves a mean
    # of +0.002 on top of the base
    dec = res["outlook"]["eol"]["2026-12"]["cf_normal"]
    assert dec == pytest.approx(base_eol(12) + (3 * 0.01 - 2 * 0.01) / 5, abs=1e-4)
    assert "71 meses" in doc


def test_main_writes_json_and_report_idempotently(store, capsys) -> None:  # noqa: ANN001
    assert so.main(["--issue", "2026-10-13"]) == 0
    out = so.OUT_DIR / "outlook_2026-10.json"
    first, doc = out.read_bytes(), so.DOC.read_bytes()
    data = json.loads(first)
    assert data["issue"] == "2026-10" and data["skill"]["sol_h1"]["n"] == 72
    assert so.main(["--issue", "2026-10-13"]) == 0
    assert out.read_bytes() == first and so.DOC.read_bytes() == doc  # byte-identical
    assert "outlook_2026-10.json" in capsys.readouterr().out


def test_build_refuses_an_issue_before_any_oni_is_published(store) -> None:  # noqa: ANN001
    with pytest.raises(LeakageError):
        so.build("2019-01-05")
