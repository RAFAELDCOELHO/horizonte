"""``D1QuantileModel.fit`` trains the quantile boosters in threads: same boosters.

The reference is the original sequential loop (one ``LGBMRegressor`` per quantile).
Booster text (minus LightGBM's ``[num_threads: N]`` footer) and predictions must be
identical for every ``n_jobs`` -- including more threads than cores -- so the
artifact sha and the golden replay cannot move.
"""

from __future__ import annotations

import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models import d1
from models.d1 import D1QuantileModel

FEATURES = ["hour", "clearsky_ghi", "same_hour_d1", "last_obs", "kt_d1"]


def _frame(n_days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        [
            (d, h)
            for d in pd.date_range("2025-01-01", periods=n_days)
            for h in range(24)
        ],
        columns=["issue_date", "hour"],
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(rows["hour"] + 24, "h")
    ).dt.tz_localize("America/Fortaleza")
    shape = np.clip(np.sin((rows["hour"] - 6) / 12 * np.pi), 0, None)
    rows["scale"] = 1000.0
    rows["clearsky_ghi"] = 900.0 * shape
    rows["same_hour_d1"] = 800 * shape + rng.normal(0, 20, len(rows)).clip(0)
    rows["last_obs"] = rows["same_hour_d1"]
    rows["kt_d1"] = 0.8
    rows["y"] = 800 * shape + rng.normal(0, 30, len(rows))
    return rows


def _strip(text: str) -> str:
    return re.sub(r"\[num_threads: -?\d+\]\n", "", text)


def _sequential(
    frame: pd.DataFrame, params: dict, early_stopping: dict | None
) -> tuple[dict, np.ndarray]:
    ref = D1QuantileModel(FEATURES, params=params)
    usable = frame[frame["y"].notna() & (frame["scale"] > 0)]
    design = d1._design(usable, FEATURES)
    target = usable["y"] / usable["scale"]
    trees = ref._best_iterations(usable, early_stopping) if early_stopping else {}
    boosters = {}
    for q in ref.quantiles:
        p = {**ref._params, **({"n_estimators": trees[q]} if trees else {})}
        boosters[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, **p).fit(
            design, target
        )
    return boosters, design


@pytest.mark.parametrize("n_jobs", [1, 2, 4, 16])
@pytest.mark.parametrize(
    "early_stopping", [None, {"days": 10, "rounds": 10, "max": 80}]
)
def test_threaded_fit_gives_the_sequential_boosters_for_any_thread_count(
    n_jobs: int, early_stopping: dict | None
) -> None:
    frame = _frame()
    params = {"n_estimators": 40, "n_jobs": n_jobs, "num_leaves": 8}
    got = D1QuantileModel(FEATURES, params=params).fit(
        frame, early_stopping=early_stopping
    )
    want, design = _sequential(frame, params, early_stopping)
    assert list(got._models) == list(want)  # quantile order kept
    for q in want:
        assert _strip(got._models[q].booster_.model_to_string()) == _strip(
            want[q].booster_.model_to_string()
        )
        np.testing.assert_array_equal(
            got._models[q].predict(design), want[q].predict(design)
        )
