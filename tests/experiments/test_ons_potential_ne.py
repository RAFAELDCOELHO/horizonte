"""ons_potential_ne: the potential target, the cut-added ours and the identity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ons_potential_ne as ex  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402


def _bt(days: int = 4) -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.date_range("2026-03-01", periods=24 * days, freq="h", tz=FORTALEZA_TZ)
    rng = np.random.default_rng(0)
    y = pd.Series(1000 + 100 * rng.random(len(idx)), index=idx)
    bt = pd.DataFrame(
        {
            "ours": y + rng.normal(0, 50, len(idx)),
            "prev": y + 300 + rng.normal(0, 50, len(idx)),
            "y": y,
        },
        index=idx,
    )
    cut = pd.Series(np.where(np.arange(len(idx)) % 5 == 0, 200.0, 0.0), index=idx)
    return bt, cut


def test_potential_frame_columns_and_identity() -> None:
    bt, cut = _bt()
    f = ex.potential_frame(bt, cut)
    assert np.allclose(f["T"], f["y"] + f["cut"])
    assert np.allclose(f["ours_pot"], f["ours"] + f["cut"])
    # identity: the error of ours_pot against T is the error of ours against y
    assert np.allclose(f["ours_pot"] - f["T"], f["ours"] - f["y"])


def test_lag2_uses_the_cut_of_48_hours_before() -> None:
    bt, cut = _bt(5)
    f = ex.potential_frame(bt, cut)
    t = f.index[60]
    assert f.loc[t, "ours_pot_lag2"] == f.loc[t, "ours"] + cut[t - pd.Timedelta("48h")]
    # the first two days have no lagged cut: they are NaN, never zero-filled
    assert f["ours_pot_lag2"].iloc[:48].isna().all()


def test_pair_maps_candidate_to_ours_and_target_to_y() -> None:
    bt, cut = _bt()
    f = ex.potential_frame(bt, cut)
    p = ex.pair(f, "ours_pot")
    assert list(p.columns) == ["y", "ours", "prev"]
    assert (p["y"] == f["T"]).all() and (p["ours"] == f["ours_pot"]).all()


def test_identity_check_passes_and_detects_a_break() -> None:
    bt, cut = _bt()
    f = ex.potential_frame(bt, cut)
    assert ex.identity_gap(f) < 1e-9
    f2 = f.assign(ours_pot=f["ours_pot"] + 100.0)
    assert ex.identity_gap(f2) > 1.0


def test_scope_ratio() -> None:
    idx = pd.date_range("2026-03-01", periods=4, freq="h", tz=FORTALEZA_TZ)
    gen = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    y = pd.Series([10.0, 20.0, 30.0, np.nan], index=idx)
    assert ex.scope_ratio(gen, y) == 1.0  # only the common, non-NaN hours
    assert abs(ex.scope_ratio(gen * 1.1, y) - 1.1) < 1e-12


def test_windows_split_on_cut_fraction() -> None:
    bt, cut = _bt()
    f = ex.potential_frame(bt, cut)
    frac = (cut / (f["y"] + cut)).rename("cut_frac")
    w = ex.cut_windows(f, frac)
    assert set(w) == {"sem_corte", "com_corte"}
    assert len(w["sem_corte"]) + len(w["com_corte"]) == len(f)
    assert (frac.loc[w["sem_corte"].index] <= ex.CUT_FRAC).all()


def test_h61_pair_is_on_the_realized_not_the_potential() -> None:
    bt, cut = _bt()
    f = ex.potential_frame(bt, cut)
    p = ex.h61_pair(f)
    assert list(p.columns) == ["y", "ours", "prev"]
    assert (p["y"] == f["y"]).all() and (p["y"] != f["T"]).any()
