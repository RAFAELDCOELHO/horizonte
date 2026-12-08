"""H106a (docs/results/plants_points.md): the leakage tests the pre-registration asks
before any number (section "Vazamento", items 1-6).

1. the indices in the plant frame are point in time (production's ``plant_frame`` with
   H50's index blocks, on the synthetic world of ``tests/scripts/test_plants_d1.py``);
2. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP and the indices of the issue days after D leave the monthly weights and Q's
   quantiles (raw, mixed, interval, dense grid) of every issue day <= D identical;
   poisoning from D-2 changes them;
3. permanent red control: a weight reading its own month's targets is caught by 2;
4. the weight choice reads only its window, < 28 days -> 0.8, the tie rule;
5. the mixture: w = 0.8 every month is ``plants_d1.mix_with_members`` bit for bit, each
   month gets its own w;
6. placebo on the 9 indices only, by whole days of the same month; P = the production
   plant walk-forward bit for bit; no fit sees a target of the scored month.

Synthetic worlds only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import NWP_FEATURE_PREFIX, issue_time, obs_cutoff
from data.sources.open_meteo import nwp_column

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))

import ne_nwp_points as npts  # noqa: E402
import plants_ens_mos as h99  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
import plants_points as ex  # noqa: E402
import test_plants_d1 as world_d1  # noqa: E402
from test_plants_ifs_ens import (  # noqa: E402
    CAP,
    FEATS,
    LIGHT,
    PLANT,
    WS,
    D,
    _frame,
    _member,
    _wind,
)

Q3 = ["q0.1", "q0.5", "q0.9"]


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)




def test_the_nine_indices_are_h50s():
    assert ex.IDX == npts.index_features() and len(ex.IDX) == 9
    assert all(c.startswith(NWP_FEATURE_PREFIX) and "_idx_" in c for c in ex.IDX)


# --------------------------------------------------------------------------- #
# 1. the indices in the plant frame are point in time
# --------------------------------------------------------------------------- #


def _index_cache(seed: int = 3) -> dict[str, pd.DataFrame]:
    """Previous-runs frames of the three regional sites for each NWP of H50."""
    valid = pd.date_range(
        world_d1.HOURS[0],
        world_d1.DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3),
        freq="1h",
    )
    rng = np.random.default_rng(seed)
    out = {}
    for model in npts.MODELS:
        parts = []
        for r in npts.REGIONS:
            f = pd.DataFrame({"timestamp": valid, "location_id": npts.index_site(r)})
            for n in (1, 2):
                f[nwp_column(npts.VAR, n)] = rng.uniform(0, 12, len(valid))
            parts.append(f)
        out[model] = pd.concat(parts, ignore_index=True)
    return out


def _d1_columns(idx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    plant = world_d1.PLANTS[1]  # the wind plant
    return ex.index_columns(
        plant,
        world_d1._gen(plant),
        world_d1._nwp(plant),
        world_d1._oni(),
        {},
        idx,
        issue_dates=pd.DatetimeIndex([world_d1.DAY]),
    )


def test_the_indices_provenance_is_before_the_issue(monkeypatch):
    seen = {}
    real = plants_d1.assert_point_in_time

    def spy(frame, prov, **kw):
        seen["prov"] = prov
        real(frame, prov, **kw)

    monkeypatch.setattr(plants_d1, "assert_point_in_time", spy)
    cols = _d1_columns(_index_cache())
    assert np.isfinite(cols[ex.IDX].to_numpy(float)).all()
    prov = seen["prov"]
    assert set(ex.IDX) <= set(prov.columns)
    for c in ex.IDX:
        assert (prov[c] <= issue_time(world_d1.DAY)).all(), c


def _poison_index(idx, after: pd.Timestamp, value: float) -> dict:
    out = {}
    for m, f in idx.items():
        g = f.copy()
        late = g["timestamp"] > after
        g.loc[late, [nwp_column(npts.VAR, n) for n in (1, 2)]] = value
        out[m] = g
    return out


def test_poisoning_the_index_cache_after_the_target_day_changes_nothing():
    idx = _index_cache()
    base = _d1_columns(idx)
    end = (world_d1.DAY + pd.Timedelta(days=1, hours=23)).tz_localize(FORTALEZA_TZ)
    later = _d1_columns(_poison_index(idx, end, 1e3))
    pd.testing.assert_frame_equal(base, later)
    # the target hours themselves move them (the test is not empty)
    inside = _d1_columns(_poison_index(idx, end - pd.Timedelta(days=1), 1e3))
    assert not np.array_equal(
        base[ex.IDX].to_numpy(float), inside[ex.IDX].to_numpy(float)
    )


def test_attach_keeps_the_production_rows_and_leaves_a_missing_index_nan():
    frame = _frame(_wind())
    cols = _index_columns(frame).iloc[24:]  # the first issue day has no index
    fq = ex.attach(frame, cols)
    assert fq.index.equals(frame.index)
    pd.testing.assert_frame_equal(fq[frame.columns], frame)
    assert fq.loc[frame.index[:24], ex.IDX].isna().all().all()
    assert fq.loc[frame.index[24:], ex.IDX].notna().all().all()


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future and the red control (H86's synthetic plant world)
# --------------------------------------------------------------------------- #


def _index_columns(frame: pd.DataFrame, seed: int = 4) -> pd.DataFrame:
    """9 synthetic regional indices of each (issue day, hour): the true wind at the
    target hour with less noise than the frame's NWP (so the LightGBM uses them), as
    point in time as the NWP (a forecast of D+1 known at D)."""
    rng = np.random.default_rng(seed)
    true = _wind().reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    out = frame[["issue_date", "hour"]].copy()
    for k, c in enumerate(ex.IDX):
        out[c] = true + (0.2 + 0.05 * k) * rng.normal(size=len(frame))
    return out


def _run_q(frame: pd.DataFrame, cols: pd.DataFrame):
    raws = ex.raw_arms(frame, FEATS, PLANT, cols, ("Q",))
    members = _member(frame)
    chosen = ex.choose_w_monthly(raws["Q"], PLANT, members)
    w = {m: c["w"] for m, c in chosen.items()}
    return chosen, ex.deliver(raws["Q"], PLANT, members, w)


def _poisoned(start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _frame(_wind())
    cols = _index_columns(frame)
    frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
    frame.loc[frame["issue_date"] > start.normalize(), WS] = 1e3
    cols.loc[cols["issue_date"] > start.normalize(), ex.IDX] = 1e3
    return frame, cols


def _same_through(a, b, day: pd.Timestamp) -> bool:
    (ca, da), (cb, db) = a, b
    month = day.to_period("M").to_timestamp()
    same = all(
        ca[m]["w"] == cb[m]["w"] and ca[m]["loss"] == cb[m]["loss"]
        for m in ca
        if m <= month
    )
    ra, rb = da.attrs["raw"], db.attrs["raw"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    for c in Q3:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    ka, kb = da["issue_date"] <= day, db["issue_date"] <= day
    for c in [*Q3, "conf_lo", "conf_hi"]:
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    return bool(same)


def _poison_check() -> tuple[bool, bool]:
    frame = _frame(_wind())
    base = _run_q(frame, _index_columns(frame))
    same = _same_through(base, _run_q(*_poisoned(D)), D)
    early = _same_through(base, _run_q(*_poisoned(D - pd.Timedelta(days=2))), D)
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, early = _poison_check()
    assert same
    assert not early


def test_red_control_a_weight_reading_its_own_month_is_caught(monkeypatch):
    def month_end(month):  # red: the window runs to the end of the scored month
        return obs_cutoff(month + pd.offsets.MonthBegin(1))

    monkeypatch.setattr(ex, "obs_cutoff", month_end)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. the weight choice
# --------------------------------------------------------------------------- #


def _q() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frame = _frame(_wind())
    raw = ex.raw_arms(frame, FEATS, PLANT, _index_columns(frame), ("Q",))["Q"]
    return frame, raw, _member(frame)


DEC = pd.Timestamp("2024-12-01")


def test_the_weight_choice_reads_only_its_window():
    frame, raw, members = _q()
    base = ex.choose_w_monthly(raw, PLANT, members)
    assert set(base) == {pd.Timestamp(f"2024-{m}-01") for m in (10, 11, 12)}
    assert set(base[DEC]["loss"]) == set(ex.W_GRID) and base[DEC]["w"] in ex.W_GRID
    late = (raw["target_time"] > obs_cutoff(DEC)).to_numpy()
    bad = raw.copy()
    bad.loc[late, [*Q3, "y"]] = 1e4
    bad_m = {k: v.copy() for k, v in members.items()}
    for v in bad_m.values():
        v.loc[v.index.isin(raw.index[late])] = 1e4
    after = ex.choose_w_monthly(bad, PLANT, bad_m)[DEC]
    assert after["loss"] == base[DEC]["loss"] and after["w"] == base[DEC]["w"]
    inside = (
        (raw["issue_date"] >= "2024-11-01") & (raw["issue_date"] <= "2024-11-25")
    ).to_numpy()
    worse = raw.copy()
    worse.loc[inside, "q0.5"] = worse.loc[inside, "q0.5"] + 7.0
    assert ex.choose_w_monthly(worse, PLANT, members)[DEC]["loss"] != base[DEC]["loss"]


def test_the_window_starts_in_2024_10_and_needs_28_days():
    frame, raw, members = _q()
    # rows issued before 2024-10-01 are in the frame but never in the window
    early = frame[frame["issue_date"].dt.month == 9].assign(
        **{q: 3 * frame[WS].mean(axis=1) for q in Q3}
    )
    with_sep = pd.concat([early[raw.columns.intersection(early.columns)], raw])
    got = ex.choose_w_monthly(with_sep, PLANT, members)
    nov = pd.Timestamp("2024-11-01")
    assert got[nov]["days"] == 30  # 2024-10-01..2024-10-30: targets <= 10-31 23:00
    assert got[pd.Timestamp("2024-10-01")] == {"w": ex.W_PROD, "loss": {}, "days": 0}
    # September has fewer than 28 days in the window (none): production's 0.8
    assert got[pd.Timestamp("2024-09-01")]["w"] == ex.W_PROD


def test_the_tie_goes_to_production_then_the_smaller():
    assert ex.tie_break(dict.fromkeys(ex.W_GRID, 1.0)) == ex.W_PROD
    assert ex.tie_break({0.7: 0.0, 0.9: 0.0, 0.8: 1.0}) == 0.7
    assert ex.tie_break({0.3: 0.5, 0.8: 1.0}) == 0.3


# --------------------------------------------------------------------------- #
# 5. the mixture
# --------------------------------------------------------------------------- #


def test_w08_every_month_is_mix_with_members_bit_for_bit():
    frame, raw, members = _q()
    assert ex.mixture_equality(raw, PLANT, members)["ok"]


def test_each_month_gets_its_own_weight():
    frame, raw, members = _q()
    bias = LIGHT["bias"]
    final = plants_d1.apply_bias(PLANT, raw, bias)
    w = {
        pd.Timestamp("2024-10-01"): 0.8,
        pd.Timestamp("2024-11-01"): 0.3,
        pd.Timestamp("2024-12-01"): 1.0,
    }
    got = ex.mix_monthly(PLANT, final, members, bias, w)
    month = ex.months_of(final)
    for m, v in w.items():
        rows = (month == m).to_numpy()
        ref = h99.mix(PLANT, final, members, bias, v)
        np.testing.assert_array_equal(
            got.loc[rows, Q3].to_numpy(float), ref.loc[rows, Q3].to_numpy(float)
        )
    with pytest.raises(ValueError, match="no weight"):
        ex.mix_monthly(PLANT, final, members, bias, {pd.Timestamp("2024-10-01"): 0.8})


def test_a_mutant_mixture_with_one_weight_fails_the_monthly_check():
    frame, raw, members = _q()
    bias = LIGHT["bias"]
    final = plants_d1.apply_bias(PLANT, raw, bias)
    w = dict.fromkeys(ex.months_of(final).unique(), 0.8)
    w[pd.Timestamp("2024-12-01")] = 0.2
    got = ex.mix_monthly(PLANT, final, members, bias, w)
    assert not np.array_equal(
        got[Q3].to_numpy(float),
        h99.mix(PLANT, final, members, bias, 0.8)[Q3].to_numpy(float),
    )


# --------------------------------------------------------------------------- #
# 6. placebo, production intact, no fit of the scored month
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_only_the_indices_by_whole_days_within_the_month():
    frame = _frame(_wind())
    fq = ex.attach(frame, _index_columns(frame))
    from sol_twostage import placebo_days

    plc = placebo_days(fq, ex.IDX)
    other = [c for c in fq.columns if c not in ex.IDX]
    pd.testing.assert_frame_equal(plc[other], fq[other])
    assert not np.array_equal(plc[ex.IDX].to_numpy(), fq[ex.IDX].to_numpy())
    # each issue day's 24 rows come whole from one donor day of the same month
    key = fq.set_index(["issue_date", "hour"])[ex.IDX]
    for day, rows in plc.groupby("issue_date"):
        donors = {
            d
            for d in fq["issue_date"].unique()
            if np.array_equal(
                key.loc[d].to_numpy(), rows.set_index("hour")[ex.IDX].to_numpy()
            )
        }
        assert len(donors) == 1
        assert pd.Timestamp(donors.pop()).to_period("M") == day.to_period("M")


def test_p_is_the_production_plant_walk_forward_bit_for_bit():
    frame = _frame(_wind())
    mine = ex.raw_arms(frame, FEATS, PLANT, _index_columns(frame), ("P",))["P"]
    prod = pw.walk_forward(frame, FEATS, plant=PLANT)
    pd.testing.assert_frame_equal(mine, prod)


def test_no_fit_sees_a_target_of_the_scored_month(monkeypatch):
    seen = []
    real = pw.D1QuantileModel

    class Spy(real):
        def fit(self, train, **kw):
            seen.append(
                (train["issue_date"].min(), train["target_time"].max(), self.features)
            )
            return super().fit(train, **kw)

    monkeypatch.setattr(pw, "D1QuantileModel", Spy)
    frame = _frame(_wind())
    ex.raw_arms(frame, FEATS, PLANT, _index_columns(frame), ("Q",))
    months = pd.date_range("2024-10-01", "2024-12-01", freq="MS")
    assert len(seen) == len(months)
    for (first, last, feats), month in zip(seen, months, strict=True):
        assert first >= pd.Timestamp("2024-03-01")
        assert last <= obs_cutoff(month)
        assert set(ex.IDX) <= set(feats)


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def _cmp(g: float, lo: float, g26: float = 0.01, rmse: float = 0.01) -> dict:
    return {
        "crps95": [g, lo, g + 0.01],
        "crps95_2026": [g26, g26 - 0.01, g26 + 0.01],
        "rmse": [rmse, rmse - 0.01, rmse + 0.01],
        "rmse_2026": [rmse, rmse - 0.01, rmse + 0.01],
    }


def _results() -> tuple[dict, dict]:
    cell = {
        "cmp": {"Q vs P": _cmp(0.02, 0.005), "Q vs Qp": _cmp(0.01, 0.001)},
        "arms": {"Q": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.IDX, 0.0),
    }
    ctrl = {
        "cmp": {"Q vs P": _cmp(0.001, -0.004)},
        "arms": {"Q": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.IDX, 0.0),
    }
    return {ex.CELL: cell, ex.CONTROL: ctrl}, {p: {"ok": True} for p in ex.PLANTS}


def test_the_gate_holds_only_when_every_item_holds():
    assert ex.gate(*_results())["holds"]
    res, eq = _results()
    res[ex.CELL]["cmp"]["Q vs Qp"] = _cmp(0.01, -0.001)
    assert not ex.gate(res, eq)["holds"]
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["Q vs P"] = _cmp(0.001, -0.006)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["Q vs P"] = _cmp(-0.0001, -0.003)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CELL]["arms"]["Q"]["cover"] = 0.84
    assert ex.gate(res, eq)["items"]["5_cover"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["Q vs P"] = _cmp(0.02, 0.005, g26=-0.001)
    assert ex.gate(res, eq)["items"]["3_2026"] is False
    res, eq = _results()
    res[ex.CONTROL]["nan"][ex.IDX[0]] = 0.031
    assert ex.gate(res, eq)["items"]["7_equality"] is False
    res, eq = _results()
    eq[ex.CELL]["ok"] = False
    assert not ex.gate(res, eq)["holds"]
