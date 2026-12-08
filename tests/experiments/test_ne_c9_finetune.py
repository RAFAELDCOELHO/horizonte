"""H146 (docs/results/ne_c9_finetune.md): the fine-tune sees nothing after 2024-12-31
23:00, every item is H123's walk window, the placebo only shifts y, and the checkpoint,
stop rule and gate follow the pre-registration's text."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_c9_finetune as h146  # noqa: E402
import ne_tsfm_chronos2 as h123  # noqa: E402

TZ = "-03:00"
COLS = ["f", "g"]


def _world() -> tuple[pd.DataFrame, pd.Series]:
    """y = hours since 2021-12-01 (the placebo needs 364 d more history); a frame of
    issue days 2023-12-25..2025-01-05 with two features that encode the issue day and
    hour (NaN before 2023-12-26 for ``f``)."""
    t = pd.date_range("2021-12-01", "2025-01-08 23:00", freq="h", tz=TZ)
    y = pd.Series(np.arange(len(t), dtype=float), index=t)
    rows = []
    for d in pd.date_range("2023-12-25", "2025-01-05"):
        for h in range(24):
            tt = (d + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            code = 1000.0 * d.dayofyear + h
            rows.append({"issue_date": d, "hour": h, "target_time": tt, "y": y[tt],
                         "f": np.nan if d < pd.Timestamp("2023-12-26") else code,
                         "g": -code})  # fmt: skip
    return pd.DataFrame(rows), y


def test_an_item_is_h123s_walk_window_with_the_horizon_appended():
    """Oracle: H123's own ``day_input`` (its tests pin the issue-day semantics)."""
    frame, y = _world()
    cov = h123.covariate_series(frame, COLS)
    d = pd.Timestamp("2024-06-10")
    it = h146.item(y, cov, d, COLS)
    ref = h123.day_input(y, cov, d, COLS)
    assert len(it["target"]) == h146.WIDTH
    assert np.array_equal(it["target"][: h146.CONTEXT], ref["target"])
    start = d.tz_localize(TZ)
    fut = y[start : start + pd.Timedelta(hours=47)].to_numpy()
    assert np.array_equal(it["target"][h146.CONTEXT :], fut)
    for c in COLS:
        v = it["past_covariates"][c]
        assert np.array_equal(
            v[: h146.CONTEXT], ref["past_covariates"][c], equal_nan=True
        )
        assert np.array_equal(v[h146.CONTEXT :], ref["future_covariates"][c])
    assert it["future_covariates"] == {"f": None, "g": None}


def test_the_dataset_can_only_cut_the_production_window():
    """With 8240 h per item and min_past = 8192, the library's training draw
    ``randint(min_past, len - horizon + 1)`` has a single value: D 00:00."""
    lo, hi = h146.CONTEXT, h146.WIDTH - h146.HORIZON + 1
    assert hi - lo == 1


def test_training_days_end_on_2024_12_30_and_hold_nothing_after_2024():
    frame, y = _world()
    days = h146.train_days(y, frame, COLS)
    assert days[-1] == pd.Timestamp("2024-12-30")
    assert days[0] == pd.Timestamp("2023-12-27")  # f's future values exist from here
    assert h146.last_instant(y, days) == h146.TRAIN_END


def test_noise_after_2024_leaves_the_training_items_identical():
    frame, y = _world()
    days = h146.train_days(y, frame, COLS)
    out = h146.training_leak_check(y, frame, COLS, days)
    assert out == {
        "F": True,
        "Fp": True,
        "last_instant": "2024-12-31 23:00:00",
        "ok": True,
    }


def test_the_leak_check_catches_a_day_that_reaches_into_2025(monkeypatch):
    """Mutant: letting D = 2024-12-31 in (its D+1 is 2025-01-01) fails the check."""
    frame, y = _world()
    monkeypatch.setattr(h146, "LAST_TRAIN_ISSUE", pd.Timestamp("2024-12-31"))
    days = h146.train_days(y, frame, COLS)
    out = h146.training_leak_check(y, frame, COLS, days)
    assert not out["ok"] and not out["F"]


def test_the_placebo_shifts_only_y_by_52_weeks():
    frame, y = _world()
    days = h146.train_days(y, frame, COLS)[-3:]
    real = h146.items_for(y, frame, COLS, days)
    plac = h146.items_for(h146.shifted(y), frame, COLS, days)
    hours = 364 * 24
    for r, p in zip(real, plac, strict=True):
        assert np.array_equal(p["target"], r["target"] - hours)  # y(t - 364 d)
        for c in COLS:
            assert np.array_equal(
                p["past_covariates"][c], r["past_covariates"][c], equal_nan=True
            )


def test_a_day_without_an_item_fails_loud():
    frame, y = _world()
    with pytest.raises(RuntimeError, match="no finite item"):
        h146.items_for(y, frame, COLS, [pd.Timestamp("2023-12-25")])


def test_validation_days_are_the_53_weekly_issue_days_of_2025():
    v = h146.VAL_DAYS
    assert (
        len(v) == 53
        and v[0] == pd.Timestamp("2025-01-01")
        and v[-1] == pd.Timestamp("2025-12-31")
    )
    assert {(b - a).days for a, b in zip(v, v[1:], strict=False)} == {7}


def test_the_recipe_is_the_pre_registered_one():
    assert (h146.STEPS, h146.BATCH, h146.LR, h146.EVAL_EVERY, h146.SEED) == (
        150,
        20,
        1e-5,
        25,
        0,
    )
    assert (h146.CONTEXT, h146.HORIZON, h146.DIVERGE) == (8192, 48, 2.0)
    assert h146.SHIFT == pd.Timedelta(days=364)


def test_the_checkpoint_is_the_best_saved_eval_loss_never_step_0():
    evals = {0: 0.50, 25: 0.48, 50: 0.47, 75: 0.47, 100: 0.49, 150: 0.52}
    assert h146.select_step(evals, {25, 50, 75, 100, 150}) == 50  # tie -> earlier
    # step 0 is never chosen, even if a checkpoint of it were on disk
    assert h146.select_step({0: 0.40, 25: 0.45}, {0, 25}) == 25
    assert h146.select_step(evals, {25, 100}) == 25  # only saved checkpoints
    with pytest.raises(RuntimeError):
        h146.select_step({0: 0.4}, set())
    # a lower loss at an unsaved step is never returned
    assert h146.select_step({0: 0.5, 25: 0.30, 50: 0.45, 75: 0.40}, {50, 75}) == 75


def test_the_stop_rule():
    r = h146.StopRule()
    assert not r.on_eval(0, 0.5) and not r.on_eval(25, 0.99) and not r.on_loss(30, 0.4)
    assert r.reason is None
    assert h146.StopRule().on_loss(5, float("nan"))
    r = h146.StopRule()
    r.on_eval(0, 0.5)
    assert r.on_eval(25, 1.01) and "passo 25" in r.reason
    r = h146.StopRule()
    r.on_eval(0, 0.5)
    assert r.on_eval(50, float("inf"))
    for bad in (float("nan"), float("inf")):  # no step-0 baseline: the run is invalid
        with pytest.raises(RuntimeError, match="step-0"):
            h146.StopRule().on_eval(0, bad)


def test_the_deadline_is_the_next_0130():
    at = h146.deadline_ts("01:30", datetime(2026, 11, 7, 23, 0))
    assert datetime.fromtimestamp(at) == datetime(2026, 11, 8, 1, 30)
    at = h146.deadline_ts("01:30", datetime(2026, 11, 8, 0, 10))
    assert datetime.fromtimestamp(at) == datetime(2026, 11, 8, 1, 30)


def _g(**over):
    g = {
        "F_C9": [0.03, 0.01, 0.05],
        "F_Fp": [0.05, 0.02, 0.08],
        "F_S": [0.02, 0.005, 0.04],
        "below": {"F": [0.48, 0, 0], "C9": [0.45, 0, 0]},
        "coverage": {"F": [0.80, 0, 0]},
        "months": {"2026-01": [0.01, -0.02, 0.04]},
    }
    g.update(over)
    return g


def test_gate_items_and_labels():
    assert h146.gate(_g())["label"] == "o ajuste fino melhora o C9"
    out = h146.gate(_g(F_C9=[-0.04, -0.06, -0.01]))
    assert not out["passes"] and out["label"] == "o ajuste fino piora o C9"
    out = h146.gate(_g(F_S=[0.01, -0.01, 0.03]))
    assert out["label"] == "inconclusivo (falha: 6_widening)"
    assert not h146.gate(_g(below={"F": [0.55, 0, 0], "C9": [0.45, 0, 0]}))["items"][
        "2_median"
    ]
    assert not h146.gate(_g(coverage={"F": [0.83, 0, 0]}))["items"]["3_coverage"]
    assert not h146.gate(_g(months={"2026-02": [-0.05, -0.08, -0.01]}))["items"][
        "4_no_month_worse"
    ]
    assert not h146.gate(_g(F_Fp=[0.01, -0.01, 0.03]))["items"]["5_placebo"]


def test_integrity_fails_before_any_f_number():
    span = [
        *pd.date_range("2025-06-01", periods=14),
        *pd.date_range("2026-01-01", periods=14),
    ]
    days = np.repeat(pd.DatetimeIndex(span).to_numpy(), 24)
    n = len(days)
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, n)
    grid = np.sort(rng.uniform(0, 100, (n, 99)), axis=1)
    row = {
        "y": y,
        "q50": grid[:, 49],
        "lo": grid[:, 9],
        "hi": grid[:, 89],
        "dense": grid,
    }
    rows = {k: row for k in ("A", "C9", "M", "F", "Fp", "MF")}
    with pytest.raises(SystemExit, match="integrity"):
        h146.evaluate(rows, days, np.full(n, 100.0))
    res = h146.evaluate(rows, days, np.full(n, 100.0), published=None)
    assert res["gate"]["F_C9"][0] == 0.0  # F = C9 here: no gain
    ks = res["gate"]["ks_by_month"]
    assert set(ks) == {"2026-01"} and set(ks["2026-01"]) == {"C9", "F", "Fp"}
    assert not res["decision"]["passes"]


def test_the_pre_registration_sha_is_the_committed_one():
    import algo_gate

    assert algo_gate.prereg_sha(h146.DOC.read_text()) == h146.PREREG_SHA


def test_the_walk_stops_at_the_slot_end():
    """--stop-at: no new prediction starts past it (Fp's fine-tune uses the same
    deadline as F's guard); the defaults keep F's 01:30 and the slot's 02:40."""
    import time

    assert (h146.DEADLINE, h146.STOP_AT) == ("01:30", "02:40")
    assert h146.until(lambda x: x + 1, time.time() + 60)(1) == 2
    with pytest.raises(TimeoutError, match="stop-at"):
        h146.until(lambda x: x + 1, time.time() - 1)(1)


def test_main_refuses_to_run_below_nice_15(monkeypatch):
    """The published text states the niceness, so it is measured, never claimed."""
    monkeypatch.setenv("NEML_NWP_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(h146.os, "nice", lambda inc: 0)
    with pytest.raises(SystemExit, match="nice -n 15"):
        h146.main([])


def test_a_resume_never_trains_or_walks_into_the_morning():
    """At 23:00 F keeps 01:30; a resume at 04:30 with --stop-at 06:00 gives F 06:00,
    not the next day's 01:30 (06:15-09:00 is the read-only window)."""
    night = h146.deadlines("01:30", "02:40", datetime(2026, 11, 7, 23, 0))
    assert datetime.fromtimestamp(night["F"]) == datetime(2026, 11, 8, 1, 30)
    assert datetime.fromtimestamp(night["Fp"]) == datetime(2026, 11, 8, 2, 40)
    late = h146.deadlines("01:30", "06:00", datetime(2026, 11, 8, 4, 30))
    assert datetime.fromtimestamp(late["F"]) == datetime(2026, 11, 8, 6, 0)
    assert late["Fp"] == late["F"]
