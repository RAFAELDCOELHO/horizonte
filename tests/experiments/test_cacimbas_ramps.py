# ruff: noqa: E501
"""scripts/experiments/cacimbas_ramps.py: the frozen pre-registration, the RampMondrian
calibrator (no peeking, block logic) and the helpers. The real run reads local caches
(scripts/experiments/README.md); here a synthetic series."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import cacimbas_ramps as ex  # noqa: E402

from models.d1 import MondrianMedian, conformalize  # noqa: E402

CAP = 100.0


def _rows(
    n_days: int = 150, seed: int = 0, noise_per_delta: float = 0.0
) -> pd.DataFrame:
    """q50 = 50 + A_d sin(2 pi (h - 6) / 24), A_d = 30 on every third day, else 5; the
    error sigma grows with the centred delta by ``noise_per_delta`` (MW per MW)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days)
    rows = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], unit="h")
    ).dt.tz_localize("America/Fortaleza")
    amp = np.where(rows["issue_date"].dt.dayofyear % 3 == 0, 30.0, 5.0)
    rows["q0.5"] = 50.0 + amp * np.sin(2 * np.pi * (rows["hour"] - 6) / 24)
    rows["q0.1"], rows["q0.9"] = rows["q0.5"] - 10, rows["q0.5"] + 10
    delta = ex.centered_delta(rows, 1.0)
    sigma = 4.0 + noise_per_delta * np.nan_to_num(delta)
    rows["y"] = rows["q0.5"] + rng.normal(0, 1, len(rows)) * sigma
    return rows


def test_preregistration_text_is_frozen():
    text = (ROOT / "docs" / "results" / "cacimbas_ramps.md").read_text()
    assert ex.prereg_sha(text) == ex.PREREG_SHA
    assert ex.PREREG_SHA in text  # the registro cites the same hash


def test_centered_delta_has_no_end_hours():
    rows = _rows(4)
    d = ex.centered_delta(rows, CAP)
    h = rows["hour"].to_numpy()
    assert np.isnan(d[(h == 0) | (h == 23)]).all()
    q = rows.set_index(["issue_date", "hour"])["q0.5"]
    day = rows["issue_date"].iloc[30]  # a middle day
    want = abs(q[(day, 11)] - q[(day, 9)]) / CAP
    got = d[((rows["issue_date"] == day) & (rows["hour"] == 10)).to_numpy()][0]
    assert got == pytest.approx(want)


def test_before_enough_deltas_it_is_the_window_120_control():
    rows = _rows(8)  # 8 days * 22 deltas = 176 < 240: no split
    a = conformalize(
        rows, ex.RampMondrian(120, capacity=CAP, miscoverage=0.2, gamma=0.005)
    )
    b = conformalize(rows, MondrianMedian(120, miscoverage=0.2, gamma=0.005))
    np.testing.assert_allclose(a["conf_lo"], b["conf_lo"], equal_nan=True)
    np.testing.assert_allclose(a["conf_hi"], b["conf_hi"], equal_nan=True)


def test_ramp_block_widens_where_ramp_errors_are_larger():
    rows = _rows(300, noise_per_delta=0.25)
    v1 = conformalize(
        rows, ex.RampMondrian(120, capacity=1.0, miscoverage=0.2, gamma=0.0)
    )
    ctl = conformalize(rows, MondrianMedian(120, miscoverage=0.2, gamma=0.0))
    delta = ex.centered_delta(rows, 1.0)
    late = (rows["issue_date"] >= "2025-07-01").to_numpy()
    ramp = late & (np.nan_to_num(delta, nan=-1.0) >= np.nanquantile(delta, 0.9))
    calm = late & (np.nan_to_num(delta, nan=1e9) <= np.nanquantile(delta, 0.3))

    def width(f, m):
        return (f["conf_hi"] - f["conf_lo"]).to_numpy()[m].mean()

    def hit(f, m):
        return (
            ((f["y"] >= f["conf_lo"]) & (f["y"] <= f["conf_hi"])).to_numpy()[m].mean()
        )

    assert width(v1, ramp) > 1.15 * width(ctl, ramp)
    assert hit(v1, ramp) > hit(ctl, ramp) + 0.03
    assert width(v1, calm) < width(ctl, calm)


def test_intervals_do_not_peek_at_unobserved_targets():
    rows = _rows(120)
    cal = conformalize(
        rows, ex.RampMondrian(120, capacity=CAP, miscoverage=0.2, gamma=0.005)
    )
    moved = rows.copy()
    cut = rows["issue_date"].max() - pd.Timedelta(days=3)
    moved.loc[moved["issue_date"] >= cut, "y"] += 1e3
    cal2 = conformalize(
        moved, ex.RampMondrian(120, capacity=CAP, miscoverage=0.2, gamma=0.005)
    )
    early = (rows["issue_date"] < cut + pd.Timedelta(days=2)).to_numpy()
    np.testing.assert_allclose(
        cal["conf_hi"].to_numpy()[early],
        cal2["conf_hi"].to_numpy()[early],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        cal["conf_lo"].to_numpy()[early],
        cal2["conf_lo"].to_numpy()[early],
        equal_nan=True,
    )


def test_selection_placebo_keeps_each_hours_residuals():
    rng = np.random.default_rng(1)
    hour = np.tile(np.arange(24), 40)
    q50 = rng.uniform(20, 60, len(hour))
    y = q50 + rng.normal(0, 3, len(hour))
    star = ex.selection_placebo(q50, y, hour, CAP)
    r, rs = y - q50, star - q50
    for h in (0, 12, 23):
        np.testing.assert_allclose(np.sort(r[hour == h]), np.sort(rs[hour == h]))
    assert not np.allclose(star, y)


def test_mean_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(60), 24)
    values = rng.normal(2.0, 5.0, len(day))
    m, lo, hi = ex.mean_ci(values, day)
    assert lo < m < hi and hi - lo < 1.5


def _res(cov_ramp, cov_all, width, wink, real_gain):
    base_real = 0.68
    return {
        "cov": {
            "base": {
                "rampa prevista (decil)": (0.82,),
                "todas": (0.80,),
                "rampa realizada (protocolo)": (base_real,),
            },
            "V1": {
                "rampa prevista (decil)": (cov_ramp,),
                "todas": (cov_all,),
                "rampa realizada (protocolo)": (base_real + real_gain,),
            },
        },
        "width": {"base": 44.0, "V1": width},
        "winkler": {"V1": {"pct": wink}},
    }


@pytest.mark.parametrize(
    ("args", "verdict"),
    [
        ((0.80, 0.80, 44.5, -0.5, 0.05), "candidata a sombra `plants_ramp`"),
        ((0.80, 0.80, 46.0, -0.5, 0.05), "inconclusiva"),  # 4.5 % wider than the base
        ((0.80, 0.80, 44.5, +0.4, 0.05), "inconclusiva"),  # Winkler worse
        ((0.80, 0.80, 44.5, -0.5, 0.02), "rejeitada"),  # realized-ramp gain < 0.03
        (
            (0.74, 0.80, 44.5, -0.5, 0.05),
            "rejeitada",
        ),  # predicted-ramp coverage out of band
        ((0.80, 0.84, 44.5, -0.5, 0.05), "rejeitada"),  # overall coverage out of band
    ],
)
def test_verdict_rules(args, verdict):
    assert ex.judge(_res(*args))["verdict"] == verdict


def test_mse_split_share():
    rng = np.random.default_rng(0)
    e_o = rng.normal(-1.0, 3.0, 5000)
    e_m = rng.normal(-3.0, 3.0, 5000)
    s = ex.mse_split(e_m, e_o)
    assert s["gap"] > 0
    assert s["bias_share"] == pytest.approx(
        (s["bias_m"] ** 2 - s["bias_o"] ** 2) / s["gap"]
    )
    assert (
        ex.mse_split(e_o, e_m)["bias_share"] != ex.mse_split(e_o, e_m)["bias_share"]
    )  # NaN when the model wins


def test_replace_generated_keeps_the_text_around():
    a, b = ex.MARK
    text = f"head\n{a}\nold\n{b}\ntail\n"
    got = ex.replace_generated(text, "new")
    assert got == f"head\n{a}\nnew\n{b}\ntail\n"
