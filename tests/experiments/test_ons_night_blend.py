"""scripts/experiments/ons_night_blend.py: H68, P blended with the ONS forecast.

Synthetic rows; the real run reads the local caches (see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import ons_night_blend as nb  # noqa: E402

DOC = ROOT / "docs" / "results" / "ons_night_blend.md"
TZ = "America/Fortaleza"


def test_grid_is_the_15_point_simplex_with_p_only() -> None:
    assert len(nb.GRID) == 15
    assert all(abs(sum(w) - 1.0) < 1e-12 and min(w) >= 0 for w in nb.GRID)
    assert len(set(nb.GRID)) == 15 and (1.0, 0.0, 0.0) in nb.GRID
    assert {x for w in nb.GRID for x in w} <= {0.0, 0.25, 0.5, 0.75, 1.0}


def _rows(n: int = 400, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    truth = rng.uniform(10, 80, n)
    return truth, truth + rng.normal(0, 8, n), truth + rng.normal(0, 8, n)


def test_choose_weights_p_only_when_p_is_exact() -> None:
    y, o, g = _rows()
    assert nb.choose_weights(y, y.copy(), o, g) == (1.0, 0.0, 0.0)


def test_choose_weights_finds_the_exact_mix() -> None:
    y, _, _ = _rows()
    rng = np.random.default_rng(1)
    p, g = y + rng.normal(0, 10, len(y)), y + rng.normal(0, 10, len(y))
    # y is exactly 0.5 p + 0.5 g when o is junk and the errors cancel by construction
    y2 = 0.5 * p + 0.5 * g
    assert nb.choose_weights(y2, p, rng.uniform(0, 100, len(y)), g) == (0.5, 0.0, 0.5)
    assert nb.choose_weights(g, p, rng.uniform(0, 100, len(y)), g) == (0.0, 0.0, 1.0)


def test_choose_weights_keeps_p_unless_one_percent_better() -> None:
    y, p, o = _rows()
    g = p.copy()
    g[0] = y[0]  # one row slightly better, far below the 1 % margin
    assert nb.choose_weights(y, p, o * 0 + p, g) == (1.0, 0.0, 0.0)


def test_choose_weights_tie_goes_to_p_then_to_g() -> None:
    y, p, _ = _rows()
    # O and G identical and better than P: (0,1,0) and (0,0,1) tie, G is preferred
    o = g = y + 1.0
    assert nb.choose_weights(y, p + 30.0, o, g) == (0.0, 0.0, 1.0)


def test_choose_weights_without_rows_is_p_only() -> None:
    e = np.array([])
    assert nb.choose_weights(e, e, e, e) == (1.0, 0.0, 0.0)


def _frame(days: int, start: str = "2025-01-01", hours: int = 24) -> pd.DataFrame:
    issue = pd.date_range(start, periods=days)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), hours),
            "hour": np.tile(np.arange(hours), days),
        }
    )
    f["target_time"] = (
        f["issue_date"] + pd.to_timedelta(24 + f["hour"], "h")
    ).dt.tz_localize(TZ)
    return f


def test_train_uses_only_2025_issue_days_and_masks_solar() -> None:
    f = pd.concat([_frame(365), _frame(60, "2026-01-01")], ignore_index=True)
    rng = np.random.default_rng(3)
    f["y"] = rng.uniform(10, 80, len(f))
    f["q0.5"] = f["y"] + 20.0  # P is bad everywhere in 2025 ...
    f["o"] = f["y"]  # ... O exact
    f["g"] = f["y"] + 20.0
    late = f["issue_date"] >= "2026-01-01"
    f.loc[late, "o"] = f.loc[late, "y"] + 500.0  # 2026 must not move the choice
    f["clearsky_ghi"] = 1.0
    w = nb.train_weights(f, solar=False)
    assert set(w) == {0, 1, 2, 3} and all(v == (0.0, 1.0, 0.0) for v in w.values())
    # solar: hours without sun are no training rows; an all-night block is P only
    f["clearsky_ghi"] = (f["hour"].between(6, 17)).astype(float)
    w = nb.train_weights(f, solar=True)
    assert w[0] == (1.0, 0.0, 0.0) and w[3] == (1.0, 0.0, 0.0)
    assert w[1] == (0.0, 1.0, 0.0)


def test_apply_shifts_the_three_raw_quantiles_clips_and_orders() -> None:
    f = _frame(1)
    f["q0.1"], f["q0.5"], f["q0.9"] = 40.0, 50.0, 60.0
    f["o"], f["g"] = 70.0, 70.0
    out = nb.apply_weights(
        f, {0: (0.5, 0.0, 0.5), 1: (1, 0, 0), 2: (1, 0, 0), 3: (0, 0, 1)}, 100.0
    )
    b0 = out[out["hour"] < 6]
    assert np.allclose(b0["q0.5"], 60.0) and np.allclose(b0["q0.1"], 50.0)
    assert np.allclose(b0["q0.9"], 70.0)
    b1 = out[(out["hour"] >= 6) & (out["hour"] < 12)]
    assert np.allclose(b1[["q0.1", "q0.5", "q0.9"]], [40, 50, 60])
    b3 = out[
        out["hour"] >= 18
    ]  # shift +20 on the 0.9: clipped to the capacity 100? 80 here
    assert np.allclose(b3["q0.5"], 70.0) and np.allclose(b3["q0.9"], 80.0)
    capped = nb.apply_weights(f, {k: (0, 0, 1) for k in range(4)}, 65.0)
    assert (capped[["q0.1", "q0.5", "q0.9"]] <= 65.0).all().all()
    assert (np.diff(capped[["q0.1", "q0.5", "q0.9"]].to_numpy(), axis=1) >= 0).all()


def test_apply_drops_rows_without_o_or_g() -> None:
    f = _frame(1)
    f["q0.1"], f["q0.5"], f["q0.9"] = 40.0, 50.0, 60.0
    f["o"], f["g"] = 70.0, 70.0
    f.loc[3, "g"] = np.nan
    out = nb.apply_weights(f, {k: (0, 0, 1) for k in range(4)}, 100.0)
    assert len(out) == 23 and 3 not in out.index


def test_hourly_from_wide_aligns_patamar_1_to_00h_and_drops_half_hours() -> None:
    cols = {f"prev_{k:02d}": float(k) for k in range(1, 49)}
    cols |= {f"prog_{k:02d}": 2.0 * k for k in range(1, 49)}
    wide = pd.DataFrame([{"cod_usinapdp": "A", **cols}, {"cod_usinapdp": "B", **cols}])
    out = nb.hourly_from_wide(wide, {"A", "B"}, pd.Timestamp("2026-10-19").date())
    assert len(out) == 24
    assert out.index[0] == pd.Timestamp("2026-10-19 00:00", tz=TZ)
    assert out["o"].iloc[0] == pytest.approx(2 * 1.5) and out["g"].iloc[
        0
    ] == pytest.approx(2 * 3.0)
    assert out["o"].iloc[23] == pytest.approx(2 * 47.5)
    wide.loc[0, "prev_02"] = (
        np.nan
    )  # one point misses a patamar of hour 0: the hour goes
    out = nb.hourly_from_wide(wide, {"A", "B"}, pd.Timestamp("2026-10-19").date())
    assert len(out) == 23 and out.index[0] == pd.Timestamp("2026-10-19 01:00", tz=TZ)
    only_b = nb.hourly_from_wide(wide, {"B"}, pd.Timestamp("2026-10-19").date())
    assert len(only_b) == 24


def test_gate_needs_the_lower_bound_above_zero_in_all_six() -> None:
    cis = {
        (r, m): (0.05, 0.01, 0.09) for r in ("P", "O", "G") for m in ("RMSE", "CRPS")
    }
    assert nb.gate_passes(cis)
    for key in list(cis):
        bad = dict(cis)
        bad[key] = (0.05, -0.001, 0.09)
        assert not nb.gate_passes(bad)


def test_weights_file_roundtrip_and_write_once(tmp_path: Path) -> None:
    w = {s: {b: (1.0, 0.0, 0.0) for b in range(4)} for s in nb.SERIES}
    w["cacimbas"][1] = (0.5, 0.0, 0.5)
    path = tmp_path / "night_blend.toml"
    nb.write_weights(path, w, meta={"mapping_sha256": "x"})
    assert nb.load_weights(path) == w
    with pytest.raises(FileExistsError):
        nb.write_weights(path, w, meta={})




def test_leak_summary_counts_the_overlap_not_the_live_copies() -> None:
    """2026-11-12 digest: 27 live copies, 1 with the consolidated file, yet the
    leak block said 'Sobreposição de 27 dia(s)' next to the digest's '1 de 30
    dias'. The overlap is the days with both versions; the live count apart."""
    text = nb.leak_summary(n_live=27, n_overlap=1)
    assert "Sobreposição de 1 dia(s)" in text and "27 cópias ao vivo" in text
    assert "< 30: **insuficiente**" in text
    assert "Sobreposição de 27" not in text


def test_leak_summary_never_says_below_30_at_30_days() -> None:
    text = nb.leak_summary(n_live=31, n_overlap=30)
    assert "Sobreposição de 30 dia(s)" in text
    assert "< 30" not in text and "insuficiente" not in text
