"""Synthetic walk-forward frame shared by the promotion-gate tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models.d1 import D1QuantileModel

FEATURES = ["hour", "clearsky_ghi", "same_hour_d1", "last_obs", "kt_d1"]
MONTH = pd.Timestamp("2025-07-01")  # the refit under test: cutoff = 2025-06-30 23:00
ACTIVE_CUT = obs_cutoff(pd.Timestamp("2025-06-01"))  # the active: trained to May 31


def make_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", "2025-07-31", freq="D")
    rows = pd.DataFrame(
        {"issue_date": np.repeat(days, 24), "hour": np.tile(np.arange(24), len(days))}
    )
    rows["target_time"] = [
        (d + pd.Timedelta(days=1, hours=int(h))).tz_localize(FORTALEZA_TZ)
        for d, h in zip(rows["issue_date"], rows["hour"], strict=True)
    ]
    shape = np.clip(np.sin((rows["hour"] - 6) / 12 * np.pi), 0, None)
    cloud = rng.uniform(0.5, 1.0, len(days)).repeat(24)
    rows["scale"] = 1000.0
    rows["clearsky_ghi"] = 900.0 * shape
    rows["same_hour_d1"] = 800 * shape * np.roll(cloud, 24)
    rows["last_obs"] = rows["same_hour_d1"]
    rows["kt_d1"] = 0.8
    rows["y"] = np.clip(800 * shape * cloud + rng.normal(0, 20, len(rows)), 0, None)
    return rows


def fit(frame: pd.DataFrame, day: pd.Timestamp, *, trees: int = 40, noise: float = 0):
    train = frame[frame["target_time"] <= obs_cutoff(day)].copy()
    if noise:  # a corrupted month of labels: what the gate must catch
        train["y"] += np.random.default_rng(1).normal(0, noise, len(train))
    return D1QuantileModel(FEATURES, params={"n_estimators": trees}).fit(train)


def save_active(path, frame: pd.DataFrame, trees: int = 40):
    """The artifact in service: trained through May 31 (``ACTIVE_CUT``)."""
    model = fit(frame, pd.Timestamp("2025-06-01"), trees=trees)
    model.save(path, meta={"trained_through": str(ACTIVE_CUT)})
    return path
