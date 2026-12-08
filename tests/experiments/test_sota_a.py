"""Leakage / alignment checks of the deep-model windows and the Analog Ensemble
(scripts/experiments/sota_a.py). Synthetic data, no network, no files."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
sota_a = pytest.importorskip("sota_a")

from data.operational import obs_cutoff  # noqa: E402

PID = "eol_y"
TZ = "America/Fortaleza"


def _rows(days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2024-03-07", periods=days, freq="D")
    rows = pd.DataFrame(
        [(d, h) for d in issue for h in range(24)], columns=["issue_date", "hour"]
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.Timedelta(days=1) + pd.to_timedelta(rows["hour"], "h")
    ).dt.tz_localize(TZ)
    rows["y"] = rng.uniform(0, 80, len(rows))
    rows["scale"] = 86.0
    rows["same_hour_d1"] = 1.0
    for col in sota_a.nn_cov_cols(PID):
        rows[col] = rng.normal(size=len(rows))
    for m, col in enumerate(sota_a.WS_COLS(PID)):
        rows[col] = rng.uniform(5, 40, len(rows)) + m
    return rows


def _gen(rows: pd.DataFrame) -> pd.Series:
    idx = pd.date_range(
        rows["target_time"].min() - pd.Timedelta(days=15),
        rows["target_time"].max(),
        freq="1h",
    )
    return pd.Series(np.arange(len(idx), dtype=float), index=idx)


def test_eval_window_past_ends_at_the_cut() -> None:
    rows = _rows()
    tl = sota_a.Timeline(rows, _gen(rows), PID)
    test = rows[rows["issue_date"] == pd.Timestamp("2024-03-20")]
    starts, di = sota_a.eval_starts(tl, test)
    assert len(starts) == 1 and (di == 0).all()
    assert tl.idx[starts[0]] == pd.Timestamp("2024-03-21 00:00", tz=TZ)
    w = tl.windows(starts, 72)
    last = int(w["last_obs_pos"][0])
    assert tl.idx[last] == obs_cutoff(pd.Timestamp("2024-03-20")).tz_convert(TZ)


def test_past_window_ignores_the_future_of_the_cut() -> None:
    rows = _rows()
    gen = _gen(rows)
    start = pd.Timestamp("2024-03-21 00:00", tz=TZ)
    a = sota_a.Timeline(rows, gen, PID)
    gen2 = gen.copy()
    gen2[gen2.index > start - pd.Timedelta(hours=25)] += (
        1e6  # after the last observation
    )
    b = sota_a.Timeline(rows, gen2, PID)
    s = np.array([a.pos[start]])
    assert np.array_equal(a.windows(s, 168)["past"], b.windows(s, 168)["past"])


def test_training_windows_end_before_the_cutoff() -> None:
    rows = _rows()
    tl = sota_a.Timeline(rows, _gen(rows), PID)
    cutoff = pd.Timestamp("2024-04-01", tz=TZ) - pd.Timedelta(hours=1)
    train = rows[rows["target_time"] <= cutoff]
    for stride in (3, 24):
        starts = sota_a.train_starts(tl, train, cutoff, stride)
        assert len(starts) > 0
        assert (tl.idx[starts + sota_a.HOR - 1] <= cutoff).all()
        assert (tl.hod[starts] % stride == 0).all()


def test_analog_with_k1_returns_its_own_observation() -> None:
    rows = _rows()
    cfg = {
        "w": [1, 1, 1],
        "w_win": 1.0,
        "w_dir": 0.0,
        "k": 1,
        "hw": 12,
        "center": "median",
    }
    pool, test = rows.iloc[:500], rows.iloc[:48]
    out = sota_a.ae_predict(pool, test, PID, cfg, capacity=86.1)
    expect = np.clip(test["y"].to_numpy(), 0, 86.1)
    assert np.allclose(out["q0.5"].to_numpy(), expect)
    assert (out[sota_a.Q3].to_numpy() >= 0).all() and (out.to_numpy() <= 86.1).all()


def test_blend_weights() -> None:
    rows = _rows(5)
    a = rows[["issue_date", "hour", "y"]].assign(
        **{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0}
    )
    b = a.assign(**{"q0.1": 3.0, "q0.5": 4.0, "q0.9": 5.0})
    assert np.allclose(sota_a.blend(a, b, 0.0)["q0.5"], 2.0)
    assert np.allclose(sota_a.blend(a, b, 0.25)["q0.5"], 2.5)
    assert np.allclose(sota_a.mean_frames([a, b])["q0.9"], 4.0)
