"""curtailment_risk_drift.py: competitors, gates and point-in-time checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "experiments"))
import curtailment_risk_drift as crd  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from models import curtailment_risk as cr  # noqa: E402

PID, CAP = "p1", 100.0


def _dataset(days=400, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-02-01", periods=days * 48, freq="30min", tz=FORTALEZA_TZ)
    hh = pd.DataFrame(
        {
            "plant_id": PID, "timestamp": idx,
            "gen_mw": rng.uniform(20, 60, len(idx)),
            "cut_ene_mw": np.where(rng.random(len(idx)) < 0.3, 10.0, 0.0),
            "cut_cnf_mw": 0.0, "cut_rel_mw": 0.0, "cut_other_mw": 0.0,
        }
    )  # fmt: skip
    daily = cr.add_label(cr.daily_table(hh), 0.05).droplevel(0)
    issue = pd.date_range("2024-10-01", daily.index.max() - pd.Timedelta(days=2))
    rows = [
        {
            "issue_date": d,
            "target_time": (d + pd.Timedelta(days=1, hours=h)).tz_localize(
                FORTALEZA_TZ
            ),
            "q0.5": 40.0, f"nwp_wind_speed_100m_{PID}": 4 + (d.dayofyear % 7),
        }
        for d in issue for h in range(24)
    ]  # fmt: skip
    feat, _ = cr.plant_features(
        daily, pd.DataFrame(rows), issue, plant_id=PID, capacity_mw=CAP, lag_days=1
    )
    return feat, daily


def test_ece_is_zero_when_calibrated_and_positive_when_not():
    p = np.repeat(np.linspace(0.05, 0.95, 10), 100)
    y = np.concatenate(
        [
            (np.arange(100) < round(100 * q)).astype(float)
            for q in np.linspace(0.05, 0.95, 10)
        ]
    )
    assert crd.ece(y, p) < 0.01
    assert crd.ece(y, np.clip(p - 0.2, 0, 1)) > 0.15


def test_bss_boot_matches_production_interval_at_95():
    rng = np.random.default_rng(0)
    n = 200
    days = pd.date_range("2025-01-01", periods=n)
    y = (rng.random(n) < 0.6).astype(float)
    p, ref = np.clip(y * 0.2 + 0.4, 0, 1), np.full(n, 0.6)
    ours = crd.bss_interval(y, p, ref, days, 0.05)
    prod = cr.bss_ci(y, p, ref, days)
    assert ours == pytest.approx(prod)
    wide = crd.bss_interval(y, p, ref, days, 0.0167)
    assert wide["lo"] < ours["lo"] and wide["hi"] > ours["hi"]


def test_recency_weights_halve_every_half_life():
    last = pd.Timestamp("2025-06-01")
    t = pd.Series(
        pd.to_datetime(["2025-06-01", "2025-06-01"]) - pd.to_timedelta([0, 120], "D")
    )
    w = crd.recency_weights(t, last)
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(0.5)


def test_platt_identity_when_window_too_short_or_single_class():
    p = np.array([0.2, 0.7])
    known = pd.Timestamp("2025-03-31")
    days = pd.date_range("2025-03-01", periods=10)
    short = pd.DataFrame({"target_date": days, "p": 0.5, "y": [0, 1] * 5})
    np.testing.assert_allclose(crd.platt_apply(short, p, known), p)
    days = pd.date_range("2025-02-01", periods=40)
    one = pd.DataFrame({"target_date": days, "p": 0.5, "y": 1})
    np.testing.assert_allclose(crd.platt_apply(one, p, known), p)


def test_platt_ignores_rows_outside_the_published_90_day_window():
    rng = np.random.default_rng(0)
    known = pd.Timestamp("2025-03-31")
    days = pd.date_range("2025-01-05", periods=80)
    h = pd.DataFrame({"target_date": days, "p": rng.uniform(0.1, 0.9, 80)})
    h["y"] = (rng.random(80) < h["p"]).astype(int)
    p = np.array([0.3, 0.6])
    base = crd.platt_apply(h, p, known)
    late = pd.DataFrame(
        {"target_date": pd.date_range("2025-04-01", periods=40), "p": 0.9, "y": 0}
    )  # published after the cut
    old = pd.DataFrame(
        {"target_date": pd.date_range("2024-06-01", periods=40), "p": 0.9, "y": 0}
    )  # older than 90 days
    got = crd.platt_apply(pd.concat([h, late, old]), p, known)
    np.testing.assert_allclose(got, base)


def test_platt_corrects_systematic_underestimation():
    rng = np.random.default_rng(1)
    known = pd.Timestamp("2025-03-31")
    days = pd.date_range("2025-01-05", periods=85)
    p = rng.uniform(0.1, 0.6, 85)
    h = pd.DataFrame(
        {"target_date": days, "p": p, "y": (rng.random(85) < p + 0.25).astype(int)}
    )
    assert crd.platt_apply(h, np.array([0.3]), known)[0] > 0.3


def test_walk_forward_never_uses_unpublished_labels_for_any_competitor():
    feat, daily = _dataset()
    kw = dict(capacity_mw=CAP, lag_days=1, warm_month="2024-12")
    base = crd.drift_walk_forward(feat, daily, **kw)
    cut = pd.Timestamp("2025-02-28")  # labels after this are published only on Mar 1+
    poisoned = daily.copy()
    late = poisoned.index > cut
    poisoned.loc[late, "y"] = ~poisoned.loc[late, "y"]
    got = crd.drift_walk_forward(feat, poisoned, **kw)
    k = base["issue_date"] < "2025-03-01"
    kg = got["issue_date"] < "2025-03-01"
    for c in crd.COMPETITORS:
        np.testing.assert_allclose(got.loc[kg, f"p_{c}"], base.loc[k, f"p_{c}"])
    # L1 reads trail30 from published days only; poison also checks features
    assert base[[f"p_{c}" for c in crd.COMPETITORS]].notna().all().all()
    assert base["scored"].any() and not base["scored"].all()  # warm-up rows flagged


def test_l_matches_the_production_walk_forward():
    feat, daily = _dataset()
    ref = cr.walk_forward(feat, daily, capacity_mw=CAP, lag_days=1,
                          first_month="2025-01", kinds=("logit",))  # fmt: skip
    got = crd.drift_walk_forward(feat, daily, capacity_mw=CAP, lag_days=1)
    got = got[got["scored"]]
    np.testing.assert_allclose(got["p_L"].to_numpy(), ref["p_logit"].to_numpy())


def _wf(shift, n=400, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-09-01", periods=n // 2).repeat(2)
    p_true = rng.uniform(0.2, 0.9, n)
    y = (rng.random(n) < p_true).astype(float)
    wf = pd.DataFrame({"target_date": days, "y": y, "plant_id": ["a", "b"] * (n // 2),
                       "cut_mwh": 10 * y, "p_trail30": 0.6})  # fmt: skip
    for c, p in (("L", p_true + shift), ("L1", p_true), ("L2", p_true), ("L3", p_true)):
        wf[f"p_{c}"] = np.clip(p, 0.01, 0.99)
        wf[f"mwh_{c}"] = wf["cut_mwh"] + (5.0 if shift and c == "L" else 0.0)
    return wf


def test_gates_and_winner_promote_a_clearly_better_challenger_only():
    g = crd.gates(_wf(shift=0.3))
    assert g["g1"].all() and g["g4"].all()
    assert crd.winner(g) in crd.CHALLENGERS
    same = crd.gates(_wf(shift=0.0))
    assert not same["g1"].any() and crd.winner(same) is None
