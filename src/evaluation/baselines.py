"""Raw-NWP baseline: what the numerical forecast alone says about power.

A forecast that cannot beat the weather model's own wind speed / irradiance mapped
to MW has added nothing. :func:`expanding_isotonic` is that mapping, trained so
that it can be run live: an isotonic regression (monotone non-decreasing, no
tuning) of ``y / scale`` on the NWP, refit every month on the targets already
realized when that month starts. A month therefore never sees its own truth, nor
the truth of the issue whose D+1 targets spill into it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

TZ = "UTC-03:00"
# model prefix of the NWP columns in the operational frames (GFS has none)
NWP_PREFIXES = ("nwp_", "nwp_ifs_", "nwp_icon_")
MIN_TRAIN_ROWS = 24


def nwp_feature(frame: pd.DataFrame, variable: str) -> pd.Series:
    """Mean over models (GFS, IFS, ICON) of each model's mean over its sites.

    Takes the columns ``<prefix><variable>_<site>`` of the target hour; the
    ``_next_`` (following hour) and second-point (``_plc``) columns do not match.
    Raises ``KeyError`` if no model has the variable.
    """
    per_model = []
    for prefix in NWP_PREFIXES:
        pat = re.compile(rf"^{re.escape(prefix)}{re.escape(variable)}_(?!next_)[a-z]+$")
        cols = [c for c in frame.columns if pat.match(c)]
        if cols:
            per_model.append(frame[cols].mean(axis=1))
    if not per_model:
        raise KeyError(f"no NWP column for {variable!r}")
    return pd.concat(per_model, axis=1).mean(axis=1)


def expanding_isotonic(
    frame: pd.DataFrame,
    x: str,
    *,
    start: pd.Timestamp,
    min_train: int = MIN_TRAIN_ROWS,
) -> np.ndarray:
    """Isotonic NWP -> power (MW) for every row with ``issue_date >= start``.

    ``frame`` has ``issue_date``, ``target_time`` (tz-aware), ``y`` (MW),
    ``scale`` (MW, the normaliser of ``y``) and the NWP column ``x``. For the
    month of each issue, the curve is fit on rows whose ``target_time`` is before
    that month starts, then applied to the month's rows (a missing ``x`` takes the
    training median). Rows before ``start`` and months with fewer than
    ``min_train`` usable training rows are NaN.
    """
    issue = pd.to_datetime(frame["issue_date"])
    out = np.full(len(frame), np.nan)
    month = issue.dt.to_period("M")
    usable = (frame["y"].notna() & frame[x].notna() & (frame["scale"] > 0)).to_numpy()
    target = pd.DatetimeIndex(frame["target_time"])
    for mth in sorted(month[issue >= start].unique()):
        cutoff = mth.start_time.tz_localize(TZ)
        train = usable & (target < cutoff)
        if train.sum() < min_train:
            continue
        xs = frame.loc[train, x].to_numpy(float)
        ratio = frame.loc[train, "y"].to_numpy(float) / frame.loc[train, "scale"]
        curve = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(xs, ratio)
        rows = ((month == mth) & (issue >= start)).to_numpy()
        feats = frame.loc[rows, x].fillna(np.median(xs)).to_numpy(float)
        out[rows] = curve.predict(feats) * frame.loc[rows, "scale"].to_numpy(float)
    return out


__all__ = ["MIN_TRAIN_ROWS", "NWP_PREFIXES", "expanding_isotonic", "nwp_feature"]
