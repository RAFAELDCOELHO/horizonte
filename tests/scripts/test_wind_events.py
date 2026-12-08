"""scripts/wind_events.py: no-leak evaluation, write-once issue, schema."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import wind_events as script

from data.contracts import FORTALEZA_TZ
from data.plants import Plant
from data.sources.open_meteo import WEEK_VERSIONS, nwp_column

PLANT = Plant(
    id="eol_y", name="Eol Y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=100.0, ons_names=["EOL_Y"],
)  # fmt: skip
LIMITS = {
    PLANT.id: {"vento_forte_ms": 20.0, "desligamento_ms": 25.0, "rampa_pct": 0.25}
}
TZ = FORTALEZA_TZ


def _gen(start: str, end: str, shift_after: str | None = None) -> pd.Series:
    """Diurnal wind farm: daily phase noise makes some days ramp, some not."""
    index = pd.date_range(
        pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="1h"
    )
    rng = np.random.default_rng(7)
    amp = rng.uniform(0.1, 0.5, len(index) // 24 + 2)
    day = np.arange(len(index)) // 24
    hour = index.hour.to_numpy()
    cf = 0.5 + amp[day] * np.sin((hour - 6) / 24 * 2 * np.pi)
    series = pd.Series(100 * np.clip(cf, 0, 1), index=index)
    if shift_after:
        series[series.index >= pd.Timestamp(shift_after, tz=TZ)] *= 0.3
    return series


def _write_preds(tmp: Path, gen: pd.Series, noise: float) -> None:
    rng = np.random.default_rng(1)
    for lead in script.LEADS:
        rows = []
        for issue in pd.date_range("2024-10-01", "2025-02-20", freq="D"):
            start = issue.tz_localize(TZ) + pd.Timedelta(days=lead)
            hours = pd.date_range(start, periods=24, freq="1h")
            y = gen.reindex(hours).to_numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "issue_date": issue,
                        "hour": range(24),
                        "target_time": hours,
                        "y": y,
                        "q0.5": y * 0.7 + 15 + rng.normal(0, noise, 24),
                    }
                )
            )
        pd.concat(rows).to_parquet(tmp / f"p_{PLANT.id}_week_d{lead}.parquet")


@pytest.fixture()
def preds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    monkeypatch.setattr(script, "PREDS", str(tmp_path / "p_{}_week_d{}.parquet"))

    def build(gen: pd.Series) -> None:
        _write_preds(tmp_path, gen, 2.0)

    return build


def test_evaluation_never_looks_at_the_test_period(preds) -> None:  # noqa: ANN001
    gen = _gen("2024-01-01", "2025-03-01")
    preds(gen)
    ratio, grid, rows = script.evaluate_ramps([PLANT], LIMITS, {PLANT.id: gen})
    assert ratio in script.RATIOS
    changed = _gen("2024-01-01", "2025-03-01", shift_after="2025-01-08")
    preds(changed)  # observed AND forecast change from 2025-01-08 on
    ratio2, grid2, rows2 = script.evaluate_ramps([PLANT], LIMITS, {PLANT.id: changed})
    assert (ratio2, grid2) == (ratio, grid)  # calibration is blind to the test
    # the climatology reference only uses days before the test start
    for lead in ("1", "6"):
        a = rows[PLANT.id]["rampa_descida"]["leads"][lead]
        b = rows2[PLANT.id]["rampa_descida"]["leads"][lead]
        assert a["n_dias"] == b["n_dias"] and a["n_dias"] > 30
    assert (
        rows[PLANT.id]["rampa_descida"]["leads"]
        != rows2[PLANT.id]["rampa_descida"]["leads"]
    )


def test_split_validation_targets_end_before_the_test(preds, tmp_path) -> None:  # noqa: ANN001
    gen = _gen("2024-01-01", "2025-03-01")
    preds(gen)
    raw = pd.read_parquet(script.PREDS.format(PLANT.id, 6))
    table = script.lead_days_table(raw, 6)
    valid, test = script._split(table)
    assert valid["target_date"].max() < script.TEST_START
    assert test["issue_date"].min() >= script.TEST_START
    assert valid["issue_date"].max() < test["issue_date"].min()


def test_pick_ratio_prefers_pss_and_ties_go_to_the_larger_ratio() -> None:
    counts = {
        0.2: {"h": 100, "m": 0, "f": 100, "c": 0},  # always alert: PSS 0
        0.5: {"h": 60, "m": 40, "f": 20, "c": 80},
        0.6: {"h": 60, "m": 40, "f": 20, "c": 80},
        1.0: {"h": 0, "m": 100, "f": 0, "c": 100},
    }
    assert script.pick_ratio(counts) == 0.6


# --- issue ---------------------------------------------------------------------

DAY = pd.Timestamp("2026-01-10")
BACKTEST = {
    "criterio": "c",
    "calibracao": {"razao_alerta": 0.5},
    "plants": {
        PLANT.id: {
            "rampa_descida": {
                "leads": {
                    str(k): {"veredito": "informativo", "motivo": "m"}
                    for k in range(1, 7)
                }
            }
        }
    },
}


@pytest.fixture()
def issue_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    week, off, out = tmp_path / "week", tmp_path / "off", tmp_path / "events"
    week.mkdir()
    off.mkdir()
    rows = []
    for lead in range(1, 7):
        q = np.full(24, 70.0)
        q[10:13] = [70, 30, 0]
        rows.append(
            pd.DataFrame(
                {
                    "plant_id": PLANT.id,
                    "lead_days": lead,
                    "target_time": pd.date_range(
                        pd.Timestamp(DAY, tz=TZ) + pd.Timedelta(days=lead),
                        periods=24,
                        freq="1h",
                    ),
                    "q50": q,
                }
            )
        )
    wk = pd.concat(rows, ignore_index=True)
    wk.to_parquet(week / "week_2026-01-10.parquet")
    wk[wk["lead_days"] == 1].drop(columns="lead_days").assign(
        hour=range(24)
    ).to_parquet(off / "D+1_2026-01-10.parquet")
    backtest = tmp_path / "bt.json"
    backtest.write_text(json.dumps(BACKTEST))
    times = pd.date_range(pd.Timestamp(DAY, tz=TZ), periods=24 * 9, freq="1h")
    nwp = pd.DataFrame({"timestamp": times, "location_id": PLANT.id})
    for v in WEEK_VERSIONS:
        nwp[nwp_column("wind_speed_100m", v)] = 36.0
    calls = {"nwp": 0}

    def fake_nwp(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls["nwp"] += 1
        return nwp

    monkeypatch.setattr(script, "live_nwp_for_issue", fake_nwp)
    monkeypatch.setattr(script, "_now", lambda: pd.Timestamp("2026-01-10 14:00", tz=TZ))
    cfg = tmp_path / "w.toml"
    cfg.write_text(
        "[default]\nvento_forte_ms=20.0\ndesligamento_ms=25.0\nrampa_pct=0.6\n"
    )
    return {
        "kw": {
            "week_dir": week,
            "official_dir": off,
            "backtest_path": backtest,
            "config": cfg,
        },
        "out": out,
        "calls": calls,
        "week": week,
    }


def test_issue_writes_schema_once_and_latest(issue_env: dict) -> None:
    out = issue_env["out"]
    got = script.run(DAY, [PLANT], out, **issue_env["kw"])
    path = out / "events_2026-01-10.json"
    assert path.exists() and json.loads(path.read_text()) == got
    assert (out / "latest.json").exists()
    assert got["retroativo"] is False  # issued before the target day started
    plant = got["plants"][PLANT.id]
    assert plant["leads_com_previsao"] == [1, 2, 3, 4, 5, 6]
    assert sorted({e["lead_days"] for e in plant["eventos"]}) == [1, 2, 3, 4, 5, 6]
    stamp = path.stat().st_mtime_ns
    again = script.run(DAY, [PLANT], out, **issue_env["kw"])
    assert again == got and path.stat().st_mtime_ns == stamp
    assert issue_env["calls"]["nwp"] == 1  # the second run never reached the network


def test_issue_falls_back_to_d1_when_the_week_is_missing(issue_env: dict) -> None:
    (issue_env["week"] / "week_2026-01-10.parquet").unlink()
    got = script.run(DAY, [PLANT], issue_env["out"], **issue_env["kw"])
    assert got["plants"][PLANT.id]["leads_com_previsao"] == [1]


def test_issue_refuses_without_any_forecast_or_backtest(
    issue_env: dict, tmp_path
) -> None:  # noqa: ANN001
    (issue_env["week"] / "week_2026-01-10.parquet").unlink()
    (issue_env["kw"]["official_dir"] / "D+1_2026-01-10.parquet").unlink()
    with pytest.raises(SystemExit, match="D\\+1"):
        script.run(DAY, [PLANT], issue_env["out"], **issue_env["kw"])
    assert not issue_env["out"].exists()
    kw = {**issue_env["kw"], "backtest_path": tmp_path / "missing.json"}
    with pytest.raises(SystemExit, match="evaluate"):
        script.run(DAY, [PLANT], issue_env["out"], **kw)


def test_latest_only_moves_forward(issue_env: dict) -> None:
    out = issue_env["out"]
    script.run(DAY, [PLANT], out, **issue_env["kw"])
    old = {"issue_date": "2026-01-09", "plants": {}}
    script.update_latest(out, old)
    assert json.loads((out / "latest.json").read_text())["issue_date"] == "2026-01-10"


def test_issue_ignores_forecast_changes_it_never_saw(issue_env: dict) -> None:
    """The payload depends only on the issued q50 and NWP, not on anything newer."""
    first = script.run(DAY, [PLANT], issue_env["out"], **issue_env["kw"])
    other = issue_env["out"].parent / "events2"
    # the later day's parquet (a different issue) must not change today's emission
    later = issue_env["week"] / "week_2026-01-11.parquet"
    pd.read_parquet(issue_env["week"] / "week_2026-01-10.parquet").assign(
        q50=0.0
    ).to_parquet(later)
    second = script.run(DAY, [PLANT], other, **issue_env["kw"])
    assert first["plants"] == second["plants"]
