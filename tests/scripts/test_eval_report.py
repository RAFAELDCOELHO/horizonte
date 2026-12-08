"""Probabilistic eval report: scoring of a synthetic series, climatology, rendering."""

from __future__ import annotations

import eval_report as er
import numpy as np
import pandas as pd
import pytest

from evaluation.probabilistic import dense_walk_forward, ramp_mask
from evaluation.protocol import load_protocol
from models.d1 import MondrianMedian

TZ = "UTC-03:00"


def _frame(days: int = 40, phase: str = "dev", solar: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for issue in pd.date_range("2025-01-01", periods=days):
        for h in range(24):
            base = 50.0 + 20.0 * np.sin(h / 24 * 2 * np.pi)
            tt = (issue + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            rows.append(
                {
                    "issue_date": issue,
                    "hour": h,
                    "target_time": tt,
                    "q0.1": base - 8,
                    "q0.5": base,
                    "q0.9": base + 8,
                    "y": base + rng.normal(scale=6.0),
                    "persistence": base + rng.normal(scale=15.0),
                    "clim": base + 5.0,
                    "nwp_iso": base + rng.normal(scale=10.0),
                    "clearsky_ghi": 100.0 if 6 <= h <= 17 else 0.0,
                    "phase": phase,
                }
            )
    frame = pd.DataFrame(rows)
    out, aligned, window = dense_walk_forward(
        frame, MondrianMedian(60, miscoverage=0.2)
    )
    frame["conf_lo"], frame["conf_hi"] = out["conf_lo"], out["conf_hi"]
    frame.attrs["dense"] = aligned.to_numpy()
    frame.attrs["window"] = window.to_numpy()
    return frame


def _spec(tech: str = "eol") -> er.Spec:
    return er.Spec("x", tech, 100.0, False)


def test_score_phase_returns_every_metric() -> None:
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), load_protocol())
    assert r is not None
    assert r["n_days"] > 20 and r["n_hours"] == 24 * r["n_days"]
    assert 0 < r["crps_full"] < 1 and r["crps_full"] == pytest.approx(
        r["crps_full_allhours"]
    )
    assert r["pit"].sum() == pytest.approx(1.0) and len(r["pit"]) == 10
    # the primary grid is aligned to the delivered interval
    assert r["coverage_aligned"] == r["coverage_conformal"]
    assert r["coverage_window"] <= r["coverage_conformal"] + 1e-9
    assert len(r["reliability"]) == 9
    assert set(r["by_ramp"].index) == {"rampa (decil superior)", "demais horas"}
    fc = r["by_ramp_forecast"]
    assert set(fc.index) == {"rampa prevista (decil superior)", "sem rampa prevista"}
    sub = frame[er.eligible(frame, "dev", _spec())]
    q50_ramp = ramp_mask(
        sub["q0.5"].to_numpy(float),
        sub["issue_date"].to_numpy(),
        sub["hour"].to_numpy(),
        quantile=float(load_protocol()["metric"]["ramp_quantile"]),
        horizon=int(load_protocol()["metric"]["ramp_horizon_hours"]),
    )
    # the class is chosen by the forecast, never by y: its size is the q50 mask's
    h = sub["hour"].to_numpy()
    assert fc.loc["rampa prevista (decil superior)", "n"] == q50_ramp[h >= 3].sum()
    assert list(r["by_level"].index) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    # the model beats a noisy persistence and the test sees it
    dm = r["dm"]["persistence_d1"]
    assert dm is not None and dm["mean_diff_cap"] < 0 and dm["p"] < 0.05


def test_solar_scores_only_daylight_hours() -> None:
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec("sol"), load_protocol())
    assert r is not None and r["n_hours"] == 12 * r["n_days"]
    assert r["crps_full_allhours"] != r["crps_full"]


def test_prospective_needs_complete_days() -> None:
    frame = _frame(30, phase="prospective")
    last = frame["issue_date"].max()
    frame.loc[(frame["issue_date"] == last) & (frame["hour"] == 3), "y"] = np.nan
    ok = er.eligible(frame, "prospective", _spec())
    assert not ok[frame["issue_date"] == last].any()
    r = er.score_phase(frame, "prospective", _spec(), load_protocol())
    assert r is not None and r["n_days"] == frame[ok]["issue_date"].nunique()


def test_dm_is_skipped_for_very_short_windows_and_holm_ignores_it() -> None:
    frame = _frame(40)
    late = frame["issue_date"] < frame["issue_date"].max() - pd.Timedelta(days=5)
    frame.loc[late, "phase"] = "warmup"
    r = er.score_phase(frame, "dev", _spec(), load_protocol())
    assert r is not None and r["n_days"] <= 6
    assert r["dm"]["persistence_d1"] is None
    results = {"x": r}
    er.add_holm(results, load_protocol())  # empty family: must not raise


def test_descriptive_holm_uses_the_declared_m_not_the_cells_computed() -> None:
    protocol = load_protocol()
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), protocol)
    results = {"a": r, "b": er.score_phase(frame, "dev", _spec(), protocol)}
    er.add_holm(results, protocol)
    m = len(protocol["series"]["ids"]) * len(protocol["report"]["baselines"])
    assert m == 12
    cell = results["a"]["dm"]["persistence_d1"]
    assert cell["family"] == m and cell["p_holm"] >= cell["p"]
    # only 6 cells ran, but the correction is the one of a family of 12
    ps = sorted(v["p"] for res in results.values() for v in res["dm"].values() if v)
    assert min(cell["p_holm"] for cell in results["a"]["dm"].values() if cell) == (
        pytest.approx(min(1.0, m * ps[0]))
    )


def test_every_baseline_gets_skill_with_interval_and_dm() -> None:
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), load_protocol())
    assert set(r["dm"]) == {
        "persistence_d1",
        "climatology_hour_month",
        "nwp_raw_isotonic",
    }
    for cell in r["dm"].values():
        assert cell is not None
        assert cell["skill_lo"] <= cell["skill"] <= cell["skill_hi"]
        assert cell["skill"] > 0  # the synthetic model is better than each reference
        assert cell["rmse_model"] < cell["rmse_base"]


def test_baseline_without_data_is_none_and_costs_no_holm_cell() -> None:
    frame = _frame(40)
    frame["nwp_iso"] = np.nan
    protocol = load_protocol()
    r = er.score_phase(frame, "dev", _spec(), protocol)
    assert r["dm"]["nwp_raw_isotonic"] is None
    results = {"x": r}
    er.add_holm(results, protocol)
    assert results["x"]["dm"]["persistence_d1"]["family"] == 12


def test_interval_score_and_lead_blocks_are_reported() -> None:
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), load_protocol())
    assert r["interval_score"] > 0 and r["interval_score_raw"] > 0
    # constant-width delivered interval: the score is at least the mean width
    assert r["interval_score"] >= r["width_cap"] - 1e-12
    by_lead = r["by_lead"]
    assert list(by_lead.index) == ["11–16 h", "17–22 h", "23–28 h", "29–34 h"]
    assert by_lead["n"].sum() == r["n_hours"]
    weights = by_lead["n"] / by_lead["n"].sum()
    assert float((by_lead["crps"] * weights).sum()) == pytest.approx(r["crps_full"])


def test_climatology_uses_only_history_before_the_cutoff() -> None:
    idx = pd.date_range("2024-01-01", "2025-03-31 23:00", freq="1h", tz=TZ)
    gen = pd.Series(10.0, index=idx)
    cutoff = pd.Timestamp("2025-01-01", tz=TZ)
    target = pd.Series(pd.to_datetime(["2025-02-10 12:00"]).tz_localize(TZ))
    issue = pd.Series(pd.to_datetime(["2025-02-09"]))
    base = er.climatology(gen, target, issue, cutoff=cutoff, scaled=False)
    poisoned = gen.copy()
    poisoned[poisoned.index >= cutoff] = 1e6
    again = er.climatology(poisoned, target, issue, cutoff=cutoff, scaled=False)
    assert base[0] == pytest.approx(again[0])


def test_render_flags_short_windows_and_prints_the_hash() -> None:
    protocol = load_protocol()
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), protocol)
    results = {"ne_eol": r}
    er.add_holm(results, protocol)
    text = er.render(
        results,
        {"ne_eol": None},
        protocol,
        {"x": "y"},
        sha="abc123",
        today="2026-10-17",
    )
    assert "abc123" in text and "JÁ VISTO" in text
    assert "ainda não significativo" in text  # 39 days < 90
    assert "Nenhuma série com dias completos" in text  # empty prospective
    # both Holm families are labelled, each with its own rule
    assert "família de promoção" in text and "família descritiva" in text
    assert "m = 12" in text and "nunca promove" in text
    # new tables
    assert "Interval score" in text and "antecedência" in text
    assert "NWP cru" in text and "11–16 h" in text
    assert "v3" in text


def test_by_hour_reports_coverage_and_interval_score_per_hour() -> None:
    frame = _frame(40)
    r = er.score_phase(frame, "dev", _spec(), load_protocol())
    by_hour = r["by_hour"]
    assert list(by_hour.index) == list(range(24))
    assert by_hour["n"].sum() == r["n_hours"]
    weights = by_hour["n"] / by_hour["n"].sum()
    # weighted by hours, the per-hour numbers add back to the overall ones
    assert float((by_hour["coverage"] * weights).sum()) == pytest.approx(
        r["coverage_conformal"]
    )
    assert float((by_hour["interval_score"] * weights).sum()) == pytest.approx(
        r["interval_score"]
    )


def test_by_hour_solar_has_only_daylight_hours() -> None:
    r = er.score_phase(_frame(40), "dev", _spec("sol"), load_protocol())
    assert list(r["by_hour"].index) == list(range(6, 18))


def test_by_hour_is_computed_by_hand_on_a_tiny_case() -> None:
    hour = np.array([5, 5, 5, 5, 6, 6])
    y = np.array([1.0, 1.0, 1.0, 9.0, 1.0, 1.0])
    lo, hi = np.zeros(6), np.full(6, 2.0)
    out = er._by_hour(hour, y, lo, hi, alpha=0.2, cap=10.0)
    # hour 5: 3 of 4 inside; the miss is 7 above hi -> width 2 + (2/0.2)*7 = 72
    assert out.loc[5, "n"] == 4 and out.loc[5, "coverage"] == 0.75
    assert out.loc[5, "interval_score"] == pytest.approx((2 + 2 + 2 + 72) / 4 / 10)
    assert out.loc[6, "coverage"] == 1.0
    assert out.loc[6, "interval_score"] == pytest.approx(0.2)


def test_render_prints_the_hour_table_and_flags_a_low_coverage_hour() -> None:
    protocol = load_protocol()
    r = er.score_phase(_frame(40), "dev", _spec(), protocol)
    results = {"ne_eol": r}
    er.add_holm(results, protocol)
    text = er.render(
        results, {"ne_eol": None}, protocol, {"x": "y"}, sha="abc", today="2026-10-17"
    )
    assert "Por hora do dia" in text and "| 05 |" in text
    assert "Nenhuma hora com cobertura" in text  # healthy frame: no finding
    # a weak hour (n >= minimum) becomes a one-line finding; nothing is changed
    weak = dict(results["ne_eol"])
    by_hour = weak["by_hour"].copy()
    by_hour.loc[5, "coverage"] = 0.55
    weak["by_hour"] = by_hour
    text = er.render(
        {"ne_eol": weak}, {"ne_eol": None}, protocol, {}, sha="a", today="2026-10-17"
    )
    assert "**Achado:**" in text and "05 h" in text and "0,55" in text
    # too few hours in the cell: not a finding
    by_hour.loc[5, "n"] = 3
    text = er.render(
        {"ne_eol": weak}, {"ne_eol": None}, protocol, {}, sha="a", today="2026-10-17"
    )
    assert "**Achado:**" not in text


def test_prospective_scores_the_served_interval_not_the_replay() -> None:
    """The locked holdout is judged on what was served (file q10/q90), never on an
    interval recomputed today (seed rewritten by a refit, ONS revisions)."""
    frame = _frame(30)
    frame["phase"] = np.where(frame["issue_date"] >= "2025-01-21", "prospective", "dev")
    live = frame["phase"] == "prospective"
    frame["file_q10"] = np.where(live, frame["conf_lo"] - 3.0, np.nan)
    frame["file_q90"] = np.where(live, frame["conf_hi"] + 3.0, np.nan)
    dev_lo = frame.loc[~live, "conf_lo"].copy()
    dense_dev = frame.attrs["dense"][~live.to_numpy()].copy()
    out = er.serve_prospective(frame)
    np.testing.assert_array_equal(out.loc[live, "conf_lo"], frame.loc[live, "file_q10"])
    np.testing.assert_array_equal(out.loc[live, "conf_hi"], frame.loc[live, "file_q90"])
    np.testing.assert_array_equal(out.loc[~live, "conf_lo"], dev_lo)  # dev untouched
    np.testing.assert_array_equal(out.attrs["dense"][~live.to_numpy()], dense_dev)
    lv = np.round(np.arange(1, 100) / 100, 2)
    i10, i50, i90 = (int(np.flatnonzero(np.isclose(lv, t))[0]) for t in (0.1, 0.5, 0.9))
    dense_live = out.attrs["dense"][live.to_numpy()]
    np.testing.assert_allclose(dense_live[:, i10], out.loc[live, "file_q10"].clip(0))
    np.testing.assert_allclose(dense_live[:, i90], out.loc[live, "file_q90"])
    np.testing.assert_allclose(dense_live[:, i50], out.loc[live, "q0.5"])
    # the replayed interval is kept for replay_check
    np.testing.assert_array_equal(
        out.loc[live, "replay_lo"], frame.loc[live, "file_q10"] + 3.0
    )


def test_pit_test_is_scored_and_rendered_for_the_extra_series() -> None:
    protocol = load_protocol()
    r = er.score_phase(_frame(45), "dev", _spec(), protocol)
    assert r is not None and r["n_days"] >= 28
    assert r["pit_test"]["n_days"] == r["n_days"]
    assert r["pit_test"]["n"] == r["n_hours"]
    np.testing.assert_allclose(r["pit_test"]["reliability"], r["reliability"])
    short = er.score_phase(_frame(14), "dev", _spec(), protocol)
    assert short is not None and short["pit_test"] is None  # 4 days < 4 blocks of 7
    er.add_holm({"ne_eol": r}, protocol)
    text = er.render(
        {"ne_eol": r},
        {"ne_eol": None},
        protocol,
        {},
        sha="abc",
        today="2026-11-03",
        extra={"dev": {"ne_points": r}, "prospective": {"ne_points": short}},
    )
    sec = text.split("## Teste formal de uniformidade do PIT")[1].split("\n## ")[0]
    dev_part, pro_part = sec.split("### Prospectivo")
    assert "NE eólica, ne_points (servida)" in dev_part and "NE eólica, P" in dev_part
    assert "p bloco" in dev_part and "faixa ±" in dev_part
    assert "Nenhuma série com dias suficientes" in pro_part
    # the extra series never enters the protocol tables
    assert "ne_points (servida)" not in text.split("## Teste formal")[0]


def test_ne_points_spec_reads_its_own_backtest_and_logs() -> None:
    spec = er.ne_points_spec()
    assert spec.id == "ne_eol" and spec.dev_preds == "points_A"
    assert spec.forecasts == er.FORECASTS / "shadow" / "ne_points"


def _log(issue: str, q50: float, recipe: str | None) -> pd.DataFrame:
    """A locked NE log of one issue day, eol only, 24 rows, q50 marking the recipe."""
    day = pd.Timestamp(issue)
    tt = pd.date_range(day + pd.Timedelta(days=1), periods=24, freq="h", tz=TZ)
    out = pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp(f"{issue} 13:00", tz=TZ),
            "tech": "eol",
            "hour": range(24),
            "target_time": tt,
            "q10": q50 - 5.0,
            "q50": q50,
            "q90": q50 + 5.0,
            "raw_q10": q50 - 4.0,
            "raw_q90": q50 + 4.0,
            "persistence": q50,
            "clearsky_ghi": 0.0,
        }
    )
    if recipe is not None:
        out["recipe"] = recipe
    return out


def test_prospective_ne_wind_is_split_by_recipe(tmp_path) -> None:
    # 11-03: an older log, no recipe column (= P). 11-04: ne_points served, P's rows
    # write-once in shadow/prod_legacy. P = 100 MW, ne_points = 200 MW.
    legacy = tmp_path / "shadow" / "prod_legacy"
    legacy.mkdir(parents=True)
    _log("2026-11-03", 100.0, None).to_parquet(tmp_path / "D+1_2026-11-03.parquet")
    _log("2026-11-04", 200.0, "ne_points").to_parquet(
        tmp_path / "D+1_2026-11-04.parquet"
    )
    _log("2026-11-04", 100.0, None).to_parquet(legacy / "D+1_2026-11-04.parquet")
    gen = pd.Series(
        150.0, index=pd.date_range("2026-11-04", periods=72, freq="h", tz=TZ)
    )
    start = pd.Timestamp("2026-10-13")
    p = er._prospective_rows(
        er.Spec("ne_eol", "eol", 1e3, True, forecasts=tmp_path), gen, start
    )
    served = er._prospective_rows(
        er.Spec("ne_eol", "eol", 1e3, True, forecasts=tmp_path, recipe="ne_points"),
        gen,
        start,
    )
    assert sorted(p["issue_date"].dt.strftime("%m-%d").unique()) == ["11-03", "11-04"]
    assert (p["q0.5"] == 100.0).all() and len(p) == 48  # P on both days, never mixed
    assert served["issue_date"].dt.strftime("%m-%d").unique().tolist() == ["11-04"]
    assert (served["q0.5"] == 200.0).all() and len(served) == 24
    # a served day without P's rows fails loud instead of scoring the served recipe
    (legacy / "D+1_2026-11-04.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        er._prospective_rows(
            er.Spec("ne_eol", "eol", 1e3, True, forecasts=tmp_path), gen, start
        )


def test_served_recipe_row_is_rendered_outside_the_holm_family() -> None:
    protocol = load_protocol()
    r = er.score_phase(_frame(40), "dev", _spec(), protocol)
    s = er.score_phase(_frame(40), "dev", _spec(), protocol)
    pro = {"ne_eol": r}
    er.add_holm(pro, protocol)
    pro["ne_points_served"] = s  # added after Holm: no p_holm
    text = er.render({"ne_eol": None}, pro, protocol, {}, sha="abc", today="2026-11-05")
    prosp = text.split("## Holdout prospectivo")[1].split("\n## ")[0]
    assert "NE eólica, ne_points servida" in prosp
    rows = [
        ln
        for ln in prosp.splitlines()
        if ln.startswith("| NE eólica, ne_points servida") and "fora da família" in ln
    ]
    assert len(rows) == len(er.BASELINES)  # one DM row per reference, none in Holm
    assert er.descriptive_m(protocol) == 12  # the declared family does not grow
