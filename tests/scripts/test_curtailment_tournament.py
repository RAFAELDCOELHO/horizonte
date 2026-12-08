"""curtailment_tournament.py: hurdle mixture, gates and point-in-time checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "experiments"))
import curtailment_tournament as ct  # noqa: E402
import potential_target as pt  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402

CAP = 80.0
FAST = {
    "n_estimators": 8,
    "num_leaves": 7,
    "learning_rate": 0.2,
    "min_child_samples": 20,
    "random_state": 0,
    "n_jobs": 1,
    "verbose": -1,
}


# --------------------------------------------------------------------------- #
# mc_hurdle
# --------------------------------------------------------------------------- #


def _knots_inputs(m: int = 4) -> tuple[np.ndarray, np.ndarray]:
    taus = pt.MC_TAUS
    pot_q = np.tile(np.linspace(10, 70, len(taus)), (m, 1))
    ret_q = np.tile(np.linspace(0.3, 0.9, len(taus)), (m, 1))
    return pot_q, ret_q


def test_hurdle_with_certain_cut_is_the_independent_product() -> None:
    pot_q, ret_q = _knots_inputs()
    out = ct.mc_hurdle(pot_q, ret_q, np.ones(len(pot_q)), pt.MC_TAUS, CAP)
    assert np.allclose(out, pt.mc_product(pot_q, ret_q, pt.MC_TAUS, CAP))


def test_hurdle_without_cut_is_the_possible_alone() -> None:
    pot_q, ret_q = _knots_inputs()
    out = ct.mc_hurdle(pot_q, ret_q, np.zeros(len(pot_q)), pt.MC_TAUS, CAP)
    ones = np.ones_like(ret_q)
    assert np.allclose(out, pt.mc_product(pot_q, ones, pt.MC_TAUS, CAP))


def test_hurdle_puts_the_point_mass_at_retention_one() -> None:
    m = 3
    pot_q = np.full((m, len(pt.MC_TAUS)), 60.0)  # possible fixed at 60 MW
    ret_q = np.full_like(pot_q, 0.5)  # retention | cut fixed at 0.5 -> 30 MW
    out = ct.mc_hurdle(pot_q, ret_q, np.full(m, 0.5), pt.MC_TAUS, CAP)
    assert np.allclose(out[:, 0], 30.0) and np.allclose(out[:, 2], 60.0)  # q10, q90
    low = ct.mc_hurdle(pot_q, ret_q, np.full(m, 0.05), pt.MC_TAUS, CAP)
    assert np.allclose(low, 60.0)  # q10 already inside the no-cut mass
    assert (np.diff(out, axis=1) >= 0).all() and (out <= CAP).all()


# --------------------------------------------------------------------------- #
# Statistics and gates
# --------------------------------------------------------------------------- #


def test_gain_ci_matches_the_project_bootstrap_at_95() -> None:
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(40), 24)
    y = rng.uniform(0, 50, len(days))
    old = y + rng.normal(0, 6, len(days))
    new = y + rng.normal(0, 5, len(days))
    got = ct.gain_ci(y, new, old, days)
    ref = pt.paired_gain(y, new, old, days)
    assert np.allclose([got["gain"], got["lo95"], got["hi95"]], ref)
    assert (
        got["loB"] <= got["lo95"] and got["hiB"] >= got["hi95"]
    )  # Bonferroni is wider
    assert ct.LEVEL_BONF == pytest.approx(1 - 0.05 / 3)


def _ci(gain: float, lo: float) -> dict:
    return {
        "gain": gain,
        "lo95": lo,
        "hi95": gain + 0.02,
        "loB": lo,
        "hiB": gain + 0.03,
    }


def _plant(*, lo=0.01, y25=0.02, y26=0.02, cover=0.80, pin=0.9, plc=0.01, gain=0.02):
    var = {"cover": cover, "pin10": pin, "pin50": pin, "pin90": pin}
    base = {"cover": 0.8, "pin10": 1.0, "pin50": 1.0, "pin90": 1.0}
    return {
        "variants": {"a": base, **{c: var for c in ct.CHALLENGERS}},
        "gain": {c: _ci(gain, lo) for c in ct.CHALLENGERS},
        "gain_vs_placebo": {c: _ci(0.01, plc) for c in ct.CHALLENGERS},
        "by_year": {
            2025: {c: _ci(y25, 0) for c in ct.CHALLENGERS},
            2026: {c: _ci(y26, 0) for c in ct.CHALLENGERS},
        },
    }


def test_gates_pass_when_every_criterion_holds_in_both_plants() -> None:
    out = ct.gates({"p1": _plant(), "p2": _plant()})
    assert all(v["promote"] for v in out["challengers"].values())
    assert out["winner"] in ct.CHALLENGERS


@pytest.mark.parametrize(
    "bad",
    [
        {"lo": -0.001},  # g1: Bonferroni CI touches 0
        {"y26": -0.001},  # g2: a year with no gain
        {"y25": 0.0},  # g2: gain must be strictly positive
        {"cover": 0.70},  # g3
        {"cover": 0.86},  # g3
        {"pin": 1.001},  # g4: worse pinball than A
        {"plc": -0.001},  # g5
    ],
)
def test_gates_fail_if_a_single_plant_misses_a_single_gate(bad: dict) -> None:
    out = ct.gates({"p1": _plant(), "p2": _plant(**bad)})
    assert not any(v["promote"] for v in out["challengers"].values())
    assert out["winner"] is None


def test_winner_is_the_largest_mean_gain_among_those_that_pass() -> None:
    plants = {"p1": _plant(), "p2": _plant()}
    for p in plants.values():
        p["gain"]["e"]["gain"] = 0.05
        p["gain"]["f"]["gain"] = 0.09
        p["gain_vs_placebo"]["f"][
            "lo95"
        ] = -0.01  # F has the best gain but no placebo win
    out = ct.gates(plants)
    assert out["challengers"]["f"]["promote"] is False
    assert out["winner"] == "e"


# --------------------------------------------------------------------------- #
# Point-in-time: poison everything after the cutoff of the first issue day of a month
# --------------------------------------------------------------------------- #

FIRST = pd.Timestamp("2024-11-01")  # issue day whose cutoff is 2024-10-31 23:00
CUTOFF = obs_cutoff(FIRST)


def _series(poison_after: pd.Timestamp | None) -> tuple[pd.Series, pd.Series]:
    idx = pd.date_range("2024-02-01", "2025-01-10 23:00", freq="1h", tz=FORTALEZA_TZ)
    rng = np.random.default_rng(0)
    day = (idx.normalize().astype("int64") // 86_400_000_000_000) % 7
    wind = 8 + 6 * np.sin(np.arange(len(idx)) / 37.0) + rng.normal(0, 1.5, len(idx))
    gen = pd.Series(CAP * np.clip(wind / 20, 0, 1), index=idx)
    hot_day = (np.sin(np.arange(len(idx)) / 24.0 * 2.3) > 0.2) | (day == 6)
    cut = pd.Series(np.where(hot_day, rng.uniform(4, 30, len(idx)), 0.0), index=idx)
    if poison_after is not None:
        late = idx > poison_after
        junk = np.random.default_rng(99)
        gen[late] = junk.uniform(0, CAP, late.sum())
        cut[late] = junk.uniform(0, 60, late.sum())
    return gen, cut


def _frame(series: pd.Series, issue_days: pd.DatetimeIndex) -> pd.DataFrame:
    wind = 8 + 6 * np.sin(np.arange(len(series)) / 37.0)  # the "NWP": no poisoned input
    nwp = pd.Series(wind, index=series.index)
    rows = pd.DataFrame({"issue_date": np.repeat(issue_days, 24)})
    rows["hour"] = np.tile(np.arange(24), len(issue_days))
    rows["target_time"] = (
        rows["issue_date"]
        + pd.Timedelta(days=1)
        + pd.to_timedelta(rows["hour"], unit="h")
    ).dt.tz_localize(FORTALEZA_TZ)
    rows["y"] = series.reindex(pd.DatetimeIndex(rows["target_time"])).to_numpy()
    last = series.reindex(
        pd.DatetimeIndex([obs_cutoff(d) for d in rows["issue_date"]])
    ).to_numpy()
    rows["ar_last"] = last
    rows["nwp_w"] = nwp.reindex(pd.DatetimeIndex(rows["target_time"])).to_numpy()
    rows["dow"] = rows["target_time"].dt.dayofweek
    doy = rows["target_time"].dt.dayofyear
    rows["doy_sin"], rows["doy_cos"] = np.sin(doy / 58.0), np.cos(doy / 58.0)
    rows["hol_today"] = 0
    rows["scale"] = CAP
    rows["same_hour_d1"] = 1.0
    return rows


FEATS = ["hour", "dow", "doy_sin", "doy_cos", "hol_today", "ar_last", "nwp_w"]


def _tournament(poison_after: pd.Timestamp | None) -> dict[str, pd.DataFrame]:
    gen, cut = _series(poison_after)
    pot = pt.potential_series(gen, cut, CAP)
    days = pd.DatetimeIndex(
        list(pd.date_range("2024-03-01", "2024-09-30", freq="3D"))
        + list(pd.date_range("2024-10-01", "2024-12-20", freq="D"))
    )
    frame_a, frame_p = _frame(gen, days), _frame(pot, days)
    inp = ct.prepare_inputs(
        frame_a, frame_p, FEATS, FEATS, cut, CAP, "CE", frame_a.index
    )
    return ct.run_walks(inp, lambda _name, fn: fn()) | {"frame": frame_a}


@pytest.fixture(scope="module")
def tournaments():  # noqa: ANN201
    mp = pytest.MonkeyPatch()
    mp.setattr(d1, "_PARAMS", FAST)
    mp.setattr(pt, "_PARAMS", FAST)
    try:
        yield {
            "base": _tournament(None),
            "poisoned": _tournament(CUTOFF),  # everything after D-1 23:00 of 11-01
            "early": _tournament(CUTOFF - pd.Timedelta(days=6)),  # inside the window
        }
    finally:
        mp.undo()


def _upto_first_issue_day(run: dict) -> dict[str, pd.DataFrame]:
    frame = run["frame"]
    keep = frame.index[frame["issue_date"] <= FIRST]
    return {
        k: v.loc[v.index.intersection(keep)] for k, v in run.items() if k != "frame"
    }


# Placebos borrow the columns of other (random, possibly later) days by design: they are
# controls, not deployable models, so only the real variants are point-in-time checked.
VARIANTS = ("a", "d", "e", "f")


@pytest.mark.parametrize("name", VARIANTS)
def test_predictions_ignore_everything_after_the_cutoff(tournaments, name: str) -> None:  # noqa: ANN001
    base = _upto_first_issue_day(tournaments["base"])[name]
    poisoned = _upto_first_issue_day(tournaments["poisoned"])[name]
    assert len(base) > 24 * 20  # October plus the first day of November
    assert base.index.equals(poisoned.index)
    pd.testing.assert_frame_equal(base, poisoned, rtol=0, atol=0)


@pytest.mark.parametrize("name", VARIANTS)
def test_the_poison_check_is_not_vacuous(tournaments, name: str) -> None:  # noqa: ANN001
    base = _upto_first_issue_day(tournaments["base"])[name]
    early = _upto_first_issue_day(tournaments["early"])[name]
    assert not np.allclose(base.to_numpy(), early.to_numpy())


def test_stack_column_exists_only_from_the_warmup_month(tournaments) -> None:  # noqa: ANN001
    run = tournaments["base"]
    first = run["frame"].loc[run["a"].index, "issue_date"].min()
    assert first >= pd.Timestamp("2024-10-01")  # walk-forward starts at WARMUP_START


def test_a_hurdle_that_trains_past_the_cutoff_is_caught(monkeypatch) -> None:  # noqa: ANN001
    """Red control: a leaky cutoff (10 days late) makes the poison comparison fail."""
    monkeypatch.setattr(d1, "_PARAMS", FAST)
    monkeypatch.setattr(pt, "_PARAMS", FAST)
    monkeypatch.setattr(
        ct, "obs_cutoff", lambda day: obs_cutoff(day) + pd.Timedelta(days=10)
    )
    probs = {}
    for label, after in (("base", None), ("poisoned", CUTOFF)):
        gen, cut = _series(after)
        days = pd.date_range("2024-03-01", "2024-11-02", freq="D")
        inp = ct.prepare_inputs(
            _frame(gen, days), _frame(pt.potential_series(gen, cut, CAP), days),
            FEATS, FEATS, cut, CAP, "CE", _frame(gen, days).index,
        )  # fmt: skip
        p = ct.walk_forward_hurdle(inp["frame_d"], inp["ret_feats"], inp["hot"])
        probs[label] = p[inp["frame_d"]["issue_date"].loc[p.index] <= FIRST]
    assert not np.array_equal(probs["base"], probs["poisoned"])  # exact: any leak shows
