"""H133 (docs/results/plant_cond_coverage.md): group keys, ECC, instability, the
replay through the production dense_walk_forward, and gate G133."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import plant_cond_coverage as ex  # noqa: E402  (a broken import must fail, not skip)


def test_level_key_by_hand() -> None:
    cap = 30.0
    hour = np.array([0, 7, 23, 12, 5])
    q50 = np.array([0.0, 15.0, 30.0, 10.0, 9.99])  # 10/30 = 1/3 is class 1
    assert ex.level_key(hour, q50, cap).tolist() == [0, 4, 11, 7, 0]


def test_ecc_by_hand() -> None:
    hit = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 1], float)
    group = np.array([0] * 5 + [1] * 5)
    # coverages 0.8 and 0.8 -> 0; then group 0 = 1.0, group 1 = 0.6 -> 0.2
    assert ex.ecc(hit, group, 2) == pytest.approx(0.0)
    hit2 = np.array([1, 1, 1, 1, 1, 1, 0, 1, 0, 1], float)
    assert ex.ecc(hit2, group, 2) == pytest.approx(0.2)


def test_ecc_draws_of_a_perfect_band_are_all_zero() -> None:
    days = np.repeat(pd.date_range("2025-01-01", periods=30).to_numpy(), 10)
    group = np.tile(np.repeat([0, 1], 5), 30)
    hit = np.tile([1, 1, 1, 1, 0], 60).astype(float)  # 0.8 in every day and group
    draws = ex.ecc_draws(days, hit, group, 2, 50)
    assert draws.shape == (50,) and np.allclose(draws, 0.0)


def test_instability_by_hand_skips_a_calendar_gap() -> None:
    days = pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 2 + ["2025-01-04"] * 2)
    hour = np.array([0, 1] * 3)
    width = np.array([10.0, 20.0, 14.0, 20.0, 100.0, 0.0])
    # consecutive pair 01->02 only: jumps 4 and 0 -> mean 2; mean width 164/6
    assert ex.instability(days.to_numpy(), hour, width) == pytest.approx(2 / (164 / 6))


def _frame(n_days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days)
    f = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    f["target_time"] = (
        f["issue_date"] + pd.Timedelta(days=1) + pd.to_timedelta(f["hour"], "h")
    ).dt.tz_localize("America/Fortaleza")
    q50 = rng.uniform(0, 20, len(f))
    f["q0.5"], f["q0.1"], f["q0.9"] = q50, q50 * 0.6, q50 * 1.3 + 1
    f["y"] = np.clip(q50 + rng.normal(0, 3, len(f)) * (1 + q50 / 10), 0, None)
    return f


def test_the_integrity_arms_are_p_bit_for_bit_and_the_candidates_are_not() -> None:
    """The real dense_walk_forward path: N without normalised hours and L keyed by the
    hour are P; N and L move the band, never the q50."""
    f = _frame()
    p = ex.replay(f)
    assert ex.same(ex.replay(f, normalised=False), p)
    assert ex.same(ex.replay(f, key=f["hour"].to_numpy()), p)
    n = ex.replay(f, normalised=True)
    lv = ex.replay(f, key=ex.level_key(f["hour"], f["q0.5"], 30.0))
    assert not ex.same(n, p) and not ex.same(lv, p)
    i50 = 49  # level 0.50 of the aligned grid is the delivered q50
    ok = np.isfinite(p["dense"]).all(axis=1) & np.isfinite(n["dense"]).all(axis=1)
    assert np.allclose(n["dense"][ok, i50], p["dense"][ok, i50])


def test_evaluate_refuses_without_the_offline_flag(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="offline"):
        ex.evaluate()


def _series(**over) -> dict:  # noqa: ANN003
    arm = {"ecc_hour": 0.02, "cover": 0.80, "ks": 0.05,
           "ecc_level_by_year": {"2025": 0.03, "2026": 0.03}}  # fmt: skip
    ref = {"ecc_hour": 0.02, "cover": 0.80, "ks": 0.06,
           "ecc_level_by_year": {"2025": 0.05, "2026": 0.05}}  # fmt: skip
    vs = {"ecc_ci": [0.01, 0.04], "crps_gain": 0.0, "crps_ci95": [-0.01, 0.01],
          "instability_ratio": 1.0}  # fmt: skip
    r = {
        "arms": {"P": ref, "N": dict(arm), "L": dict(arm)},
        "vs_P": {"N": dict(vs), "L": dict(vs)},
        "vs_placebo": {"N": {"ecc_ci": [0.005, 0.02]}, "L": {"ecc_ci": [0.005, 0.02]}},
        "integrity": {"P_is_the_scoreboard": True, "N0_is_P": True, "L0_is_P": True},
    }
    for path, v in over.items():
        node = r
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = v
    return r


@pytest.mark.parametrize(
    ("over", "label", "failed"),
    [
        ({}, "candidata a sombra", None),
        ({"vs_P__N__ecc_ci": [0.0, 0.04]}, "inconclusiva", "1_ecc_level_ci_gt_0"),
        ({"vs_P__N__ecc_ci": [-0.04, -0.001]}, "rejeitada", "1_ecc_level_ci_gt_0"),
        ({"vs_placebo__N__ecc_ci": [0.0, 0.02]}, "inconclusiva",
         "2_vs_placebo_ci_gt_0"),
        ({"arms__N__ecc_hour": 0.0251}, "inconclusiva", "3_ecc_hour_not_worse"),
        ({"arms__N__cover": 0.779}, "inconclusiva", "4_cover_in_band"),
        ({"arms__N__cover": 0.821}, "inconclusiva", "4_cover_in_band"),
        ({"vs_P__N__crps_gain": -0.0051}, "inconclusiva", "5_crps_not_worse"),
        ({"vs_P__N__crps_ci95": [-0.02, 0.0]}, "inconclusiva", "5_crps_not_worse"),
        ({"arms__N__ks": 0.0601}, "inconclusiva", "6_ks_not_worse"),
        ({"vs_P__N__instability_ratio": 1.0501}, "inconclusiva",
         "7_band_not_less_stable"),
        ({"arms__N__ecc_level_by_year": {"2025": 0.03, "2026": 0.05}}, "inconclusiva",
         "8_both_years"),
        ({"integrity__N0_is_P": False}, "inconclusiva", "10_integrity"),
    ],
)  # fmt: skip
def test_gate_g133_is_applied_mechanically(over: dict, label: str, failed) -> None:  # noqa: ANN001
    res = {"cacimbas": _series(**over), "malhadinha": _series()}
    dec = ex.gate(res)["cacimbas/N"]
    assert dec["label"] == label
    assert [k for k, v in dec["checks"].items() if not v] == (
        [failed] if failed else []
    )


def test_the_control_is_the_other_plant_crps() -> None:
    res = {"cacimbas": _series(), "malhadinha": _series(vs_P__N__crps_gain=-0.006)}
    dec = ex.gate(res)
    assert not dec["cacimbas/N"]["checks"]["9_control_other_plant"]
    assert dec["cacimbas/L"]["label"] == "candidata a sombra"


def test_the_np_placebo_takes_its_spread_from_spread_from() -> None:
    f = _frame()
    n = ex.replay(f, normalised=True)
    own = ex.replay(f, normalised=True, spread_from=f[["q0.1", "q0.9"]])
    assert ex.same(own, n)
    other = f[["q0.1", "q0.9"]].iloc[::-1].reset_index(drop=True)
    assert not ex.same(ex.replay(f, normalised=True, spread_from=other), n)


def test_arms_wire_the_placebos_to_one_permutation(monkeypatch) -> None:  # noqa: ANN001
    """Lp keys on the permuted q50, Np divides by the permuted spread, both from the
    same shuffle; L keys on the row's own q50."""
    f = _frame()
    seen = {}

    def fake(frame, **kw):  # noqa: ANN001, ANN003, ANN202
        seen[len(seen)] = kw
        return {}

    monkeypatch.setattr(ex, "replay", fake)
    ex.arms(f, 30.0)
    names = ["P", "N", "L", "Np", "Lp", "N0", "L0"]
    kw = dict(zip(names, seen.values(), strict=True))
    plc = ex.shuffle_days(f, ["q0.1", "q0.5", "q0.9"])
    hour = f["hour"].to_numpy()
    assert np.array_equal(kw["L"]["key"], ex.level_key(hour, f["q0.5"], 30.0))
    assert np.array_equal(kw["Lp"]["key"], ex.level_key(hour, plc["q0.5_plc"], 30.0))
    assert not np.array_equal(kw["Lp"]["key"], kw["L"]["key"])
    pd.testing.assert_frame_equal(
        kw["Np"]["spread_from"], plc[["q0.1_plc", "q0.9_plc"]]
    )
    assert kw["Np"]["normalised"] and kw["N"]["normalised"]


def test_score_reduction_sign_and_ci_by_hand() -> None:
    """P's band covers everything (coverage 1.0 in every quintile: ECC 0.20); N's
    misses 1 of every 5 rows in the (day, quintile) cells whose size is a multiple of
    5, so its ECC is the hand count ``full``: the reduction is 0.20 - full > 0 with
    its CI above 0; P against P and N against Np (the same band) are exactly 0."""
    f = _frame(30)
    n = len(f)
    q = ex.quintiles(f["q0.5"].to_numpy())
    rank = pd.Series(range(n)).groupby([f["issue_date"], q]).cumcount().to_numpy()
    miss = (rank % 5 == 4) & (pd.Series(q).groupby([f["issue_date"], q]).transform(
        "size").to_numpy() % 5 == 0)  # fmt: skip
    y = f["y"].to_numpy()
    dense = np.sort(y[:, None] + np.linspace(-5, 5, 99)[None, :], axis=1)
    wide = {"lo": np.full(n, -np.inf), "hi": np.full(n, np.inf), "dense": dense}
    lo = np.where(miss, y + 1, y - 1)
    exact = {"lo": lo, "hi": y + 1.0, "dense": dense}
    run = {"P": wide, "N": exact, "L": wide, "Np": exact, "Lp": wide}
    cut = pd.Series(dtype=float)
    res = ex.score(f, np.ones(n, bool), run, cut, 30.0, n_boot=20)
    full = ex.ecc(np.where(miss, 0.0, 1.0), q, 5)
    assert res["arms"]["P"]["ecc_level"] == pytest.approx(0.2)
    assert res["vs_P"]["N"]["ecc_reduction"] == pytest.approx(0.2 - full)
    assert res["vs_P"]["N"]["ecc_reduction"] > 0 and res["vs_P"]["N"]["ecc_ci"][0] > 0
    assert res["vs_P"]["L"]["ecc_reduction"] == 0.0
    assert res["vs_placebo"]["N"]["ecc_reduction"] == 0.0
