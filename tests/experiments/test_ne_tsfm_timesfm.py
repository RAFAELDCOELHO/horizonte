"""H130 (docs/results/ne_tsfm_timesfm.md): the TimesFM input keeps H123's point-in-time
cut, the NaN rule of the pre-registration, the right output slice, and the gate needs
all four items."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_tsfm_chronos2 as h123  # noqa: E402
import ne_tsfm_timesfm as h130  # noqa: E402

TZ = "-03:00"


def _world() -> tuple[pd.DataFrame, pd.Series]:
    """H123's test world: y = hours since the start; feature ``f`` of issue day d,
    hour h = 100 * d + h (issue days 2024-09-30..10-03)."""
    t = pd.date_range("2023-08-01", "2024-10-05 23:00", freq="h", tz=TZ)
    y = pd.Series(np.arange(len(t), dtype=float), index=t)
    rows = []
    for d in pd.date_range("2024-09-30", "2024-10-03"):
        for h in range(24):
            tt = (d + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            rows.append({"issue_date": d, "hour": h, "target_time": tt,
                         "y": y[tt], "f": 100.0 * d.day + h})  # fmt: skip
    return pd.DataFrame(rows), y


def _t9_input(frame: pd.DataFrame, y: pd.Series, day: str = "2024-10-02"):
    cov = h123.covariate_series(frame, ["f"])
    return h130.tfm_input(h123.day_input(y, cov, pd.Timestamp(day), ["f"]))


def test_t0_passes_the_context_through():
    frame, y = _world()
    inp = h123.day_input(
        y, h123.covariate_series(frame, []), pd.Timestamp("2024-10-02"), []
    )
    target, cov, n = h130.tfm_input(inp)
    assert cov is None and n == 0
    assert np.array_equal(target, inp["target"]) and len(target) == h123.CONTEXT


def test_t9_cuts_the_leading_nan_and_interpolates_inner_holes(monkeypatch):
    monkeypatch.setattr(h130, "MIN_CONTEXT", 1)
    frame, y = _world()
    # issue 10-01, hours 3..5 (the D hours of D = 10-02) missing, as an archive gap
    hole = (frame["issue_date"] == pd.Timestamp("2024-10-01")) & frame["hour"].between(
        3, 5
    )
    target, cov, n = _t9_input(frame[~hole].reset_index(drop=True), y)
    # the frame's first target hour is 10-01 00:00: 24 context hours remain
    assert len(target) == 24
    assert target[0] == y[pd.Timestamp("2024-10-01 00:00", tz=TZ)]
    assert target[-1] == y[pd.Timestamp("2024-10-01 23:00", tz=TZ)]
    assert cov.shape == (1, 24 + h123.HORIZON) and n == 3
    past, fut = cov[0, :24], cov[0, 24:]
    assert np.array_equal(past, 100 * 30 + np.arange(24))  # issue 09-30
    # D hours from the issue of D-1 (10-01); 3..5 interpolated between 102 and 106
    assert np.allclose(fut[:24], 100 * 1 + np.arange(24))
    assert np.array_equal(fut[24:], 100 * 2 + np.arange(24))  # D+1 from issue D


def test_t9_ignores_everything_after_the_issue(monkeypatch):
    monkeypatch.setattr(h130, "MIN_CONTEXT", 1)
    frame, y = _world()
    base = _t9_input(frame, y)
    f2, y2 = frame.copy(), y.copy()
    f2.loc[f2["issue_date"] > pd.Timestamp("2024-10-02"), "f"] = -1e6
    y2[y2.index >= pd.Timestamp("2024-10-02", tz=TZ)] = -1e6
    alt = _t9_input(f2, y2)
    assert np.array_equal(base[0], alt[0]) and np.array_equal(base[1], alt[1])
    f3 = frame.copy()  # the positive control: issue D itself moves the D+1 covariates
    f3.loc[f3["issue_date"] == pd.Timestamp("2024-10-02"), "f"] = -1e6
    assert not np.array_equal(base[1], _t9_input(f3, y)[1])


def test_t9_holds_after_the_last_finite_value_and_fails_on_a_short_context(monkeypatch):
    inp = {
        "target": np.arange(6.0),
        "past_covariates": {"a": np.array([np.nan, 5, 1, np.nan, 3, 4]),
                            "b": np.array([np.nan, np.nan, 2, 2, 2, 2])},
        "future_covariates": {"a": np.array([6.0, np.nan]), "b": np.array([2.0, 2.0])},
    }  # fmt: skip
    with pytest.raises(RuntimeError, match="context of 4 h"):
        h130.tfm_input(inp)
    monkeypatch.setattr(h130, "MIN_CONTEXT", 4)
    target, cov, n = h130.tfm_input(inp)
    assert np.array_equal(
        target, [2.0, 3, 4, 5]
    )  # starts where a and b are both finite
    assert np.array_equal(cov[0], [1.0, 2, 3, 4, 6, 6])  # inner hole 2, last held at 6
    assert np.array_equal(cov[1], [2.0] * 6) and n == 2
    inp["past_covariates"]["b"] = np.full(6, np.nan)
    with pytest.raises(RuntimeError, match="no context hour"):
        h130.tfm_input(inp)


def test_pick_takes_the_first_48_of_the_last_max_horizon_steps_and_deciles_1_5_9():
    steps, mh = 200, 128
    out = np.arange(steps)[:, None] * 100.0 + np.arange(10)[None, :]
    q = h130.pick(out, mh)
    assert q.shape == (3, h123.HORIZON)
    assert (
        q[0, 0] == 72 * 100 + 1 and q[1, 0] == 72 * 100 + 5 and q[2, 0] == 72 * 100 + 9
    )
    assert q[1, -1] == (72 + h123.HORIZON - 1) * 100 + 5
    assert np.array_equal(h130.pick(out[-mh:], mh), q)  # no backcast: the same slice


class _FakeTimesFM:
    """The output layout of TimesFM 2.5's compiled decode with ``return_backcast``
    (``timesfm_2p5_torch._compiled_decode``): the backcast (context minus the first
    32-step patch, value -1) and then only the first ``horizon`` forecast steps
    (step k of the forecast, value 1000 + k), x 10 columns."""

    def __init__(self, mh: int):
        self.mh = mh

    def _out(self, n_context: int, horizon: int) -> np.ndarray:
        back = np.full((max(n_context - 32, 0), 10), -1.0)
        fc = (1000.0 + np.arange(self.mh))[:, None].repeat(10, axis=1)[:horizon]
        return np.concatenate([back, fc])[None]

    def forecast(self, horizon, inputs):  # noqa: ANN001
        return None, self._out(len(inputs[0]), horizon)

    def forecast_with_covariates(self, inputs, **kw):  # noqa: ANN001, ARG002
        # the library calls forecast(horizon=max_horizon) and returns [-mh:][:48]
        out = self._out(len(inputs[0]), self.mh)[0]
        return None, [out[-self.mh :][: h123.HORIZON]]


@pytest.mark.parametrize("with_cov", [False, True])
def test_both_arms_return_the_forecast_steps_not_the_backcast(monkeypatch, with_cov):
    monkeypatch.setattr(h130, "MIN_CONTEXT", 1)
    frame, y = _world()
    cols = ["f"] if with_cov else []
    inp = h123.day_input(
        y, h123.covariate_series(frame, cols), pd.Timestamp("2024-10-02"), cols
    )
    q = h130.model_predict(_FakeTimesFM(128), 128, inp, [])
    assert np.array_equal(q[1], 1000.0 + np.arange(h123.HORIZON))


def _passing() -> tuple[dict, dict]:
    res = {"gate_slice": {
        "T9_A": {"crps": [0.05, 0.01, 0.09], "rmse": [0.1, 0.05, 0.15]},
        "T9_C9": {"crps": [0.03, 0.002, 0.06], "rmse": [0.02, 0.001, 0.04]},
        "coverage_T9": [0.80, 0.78, 0.82],
    }}  # fmt: skip
    probe = {
        "d1": {"after": 0.0, "control": 500.0},
        "d2": {"after": 0.0, "control": 150.0},
    }
    return res, probe


@pytest.mark.parametrize(
    "item, breaks",
    [
        (
            "vs_A_crps",
            lambda r, p: r["gate_slice"]["T9_A"].update(crps=[0.05, -0.001, 0.1]),
        ),
        (
            "vs_C9_crps_rmse",
            lambda r, p: r["gate_slice"]["T9_C9"].update(crps=[0.03, -0.01, 0.06]),
        ),
        (
            "vs_C9_crps_rmse",
            lambda r, p: r["gate_slice"]["T9_C9"].update(rmse=[0.02, -0.01, 0.04]),
        ),
        (
            "coverage",
            lambda r, p: r["gate_slice"].update(coverage_T9=[0.775, 0.76, 0.79]),
        ),
        (
            "coverage",
            lambda r, p: r["gate_slice"].update(coverage_T9=[0.825, 0.81, 0.84]),
        ),
        ("leak_probe", lambda r, p: p["d2"].update(after=1e-3)),
        ("leak_probe", lambda r, p: p["d1"].update(control=99.0)),
    ],
)
def test_the_gate_needs_every_item(item, breaks):
    res, probe = _passing()
    ok = h130.gate(res, probe)
    assert ok["passes"] and all(ok["items"].values())
    breaks(res, probe)
    g = h130.gate(res, probe)
    assert not g["passes"] and not g["items"][item]
    assert sum(not v for v in g["items"].values()) == 1
