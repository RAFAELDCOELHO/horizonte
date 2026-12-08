"""The Analog Ensemble's windowed neighbour search equals the brute force (the whole
n x P distance matrix) bit for bit, ties at the k-th place included."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models import d1_ensemble as de

PID = "cacimbas"
CFG = {**de.CONFIGS["ae"], "k": 20}


def _brute_force(arrays, rows, pid, cfg, capacity):
    """The implementation before the hour-window search, with the pairwise d2 the
    search uses since 2026-11-04 (the BLAS form rounded by blocking on Linux)."""
    b = de._ae_matrix(rows, pid)
    a_ws, a_hour, ytr = arrays["ws"], arrays["hour"].astype(np.int64), arrays["y"]
    sd = a_ws[:, :, 1].std(axis=0)
    w = np.asarray(cfg["w"], float)[:, None]
    win = np.sqrt(cfg["w_win"] / 2.0)
    coef = np.sqrt(w[:, 0]) / sd

    def phi(ws_cube):
        ws = ws_cube * coef[None, :, None]
        ws = np.stack([ws[:, :, 0] * win, ws[:, :, 1], ws[:, :, 2] * win], axis=2)
        return ws.reshape(len(ws), -1)

    pa, pb = phi(a_ws), phi(b["ws"])
    d2 = ((pb[:, None, :] - pa[None, :, :]) ** 2).sum(axis=2)  # the whole n x P
    hdiff = np.abs(b["hour"][:, None] - a_hour[None, :])
    hdiff = np.minimum(hdiff, 24 - hdiff)
    d2 = np.where(hdiff <= cfg["hw"], d2, np.inf)
    k = min(cfg["k"], len(ytr))
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    q = np.quantile(ytr[idx], de.TAUS, axis=1).T
    return de.finish(q, rows["scale"].to_numpy(float), capacity)


def _case(levels: int, pool: int = 3000, days: int = 6, seed: int = 0):
    """Wind on a coarse grid of ``levels`` values: many analogs at exactly the same
    distance, the k-th place included."""
    rng = np.random.default_rng(seed)
    ws = rng.integers(0, levels, (pool, 3, 3)).astype(float)
    arrays = {
        "ws": ws,
        "hour": rng.integers(0, 24, pool).astype(np.int8),
        "y": rng.random(pool),
    }
    n = days * 24
    df = pd.DataFrame(
        rng.integers(0, levels, (n, 3)).astype(float), columns=de.ws_cols(PID)
    )
    df["issue_date"] = pd.Timestamp("2026-10-01") + pd.to_timedelta(
        np.repeat(np.arange(days), 24), "D"
    )
    df["hour"] = np.tile(np.arange(24), days)
    df["scale"] = 1.0 + rng.random(n)
    return arrays, df


@pytest.mark.parametrize("days", [1, 6])  # 1: one row per hour, the daily emission
@pytest.mark.parametrize("levels", [2, 3, 5, 1000])  # 1000: practically no ties
def test_windowed_search_equals_the_brute_force(levels, days):
    arrays, rows = _case(levels, days=days)
    got = de._predict_ae(arrays, rows, PID, CFG, 100.0)
    want = _brute_force(arrays, rows, PID, CFG, 100.0)
    pd.testing.assert_frame_equal(
        pd.DataFrame(got), pd.DataFrame(want), check_exact=True
    )


def test_pool_smaller_than_k_in_the_window_equals_the_brute_force():
    arrays, rows = _case(5, pool=200)
    cfg = {**CFG, "k": 150}
    got = de._predict_ae(arrays, rows, PID, cfg, 100.0)
    want = _brute_force(arrays, rows, PID, cfg, 100.0)
    pd.testing.assert_frame_equal(
        pd.DataFrame(got), pd.DataFrame(want), check_exact=True
    )


def test_a_single_row_equals_the_brute_force():
    arrays, rows = _case(5)
    one = rows.iloc[[30]]
    got = de._predict_ae(arrays, one, PID, CFG, 100.0)
    want = _brute_force(arrays, one, PID, CFG, 100.0)
    pd.testing.assert_frame_equal(
        pd.DataFrame(got), pd.DataFrame(want), check_exact=True
    )
