"""D+1 models over :func:`data.operational.build_d1_frame` rows.

- :class:`D1QuantileModel` — one LightGBM pinball regressor per quantile. The
  target and the generation-valued features are divided by ``scale`` (trailing
  365-day max, known at issue) so trees never have to extrapolate past the
  capacity seen in training; predictions are multiplied back to MW, sorted
  across quantiles (no crossing) and clipped at 0 (domain rule).
- Baselines: operational persistence is the ``same_hour_d1`` column itself;
  :class:`ClimatologyD1` is the (hour, month) mean of ``y / scale`` × ``scale``;
  :func:`smart_persistence` scales clear-sky GHI by D-1's daily clear-sky index.
- :class:`HourlyConformal` — one EnbPI residual window per target hour, since
  solar error is zero at night and largest at noon.
- :func:`block_bootstrap_skill` — RMSE skill with a moving-block (7-day) bootstrap CI.
- :data:`WIND_PARAMS` / :data:`WIND_EARLY_STOPPING` and :func:`recent_bias_correct`
  — the per-plant wind recipe selected on 2024 and tested once on 2025-26
  (``docs/results/advanced_d1.md``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import platform
import re
import subprocess
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from data.io import write_bytes_atomic
from evaluation.conformal import EnbPIConformal
from evaluation.metrics import rmse, skill_score

logger = logging.getLogger(__name__)

# Version of the saved-artifact layout (``save``/``load``); bump on a breaking change.
ARTIFACT_SCHEMA = 1
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
SCALED_FEATURES: frozenset[str] = frozenset(
    {"last_obs", "mean_24h", "same_hour_d1", "same_hour_d7", "kt_d1"}
)
_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "random_state": 0,
    # One thread per booster: the fits are small (~6-25k rows) and the 3 quantile
    # boosters already train side by side, so more threads only spin (sys > user).
    "n_jobs": 1,
    "deterministic": True,  # same trees whatever the thread count
    "force_row_wise": True,  # required by `deterministic` (and avoids the auto-probe)
    "verbose": -1,
}


# Per-plant wind recipe (docs/results/advanced_d1.md): small, regularised trees whose
# number is picked by temporal early stopping at every fit, instead of the 31-leaf /
# 300-tree default above. Chosen on the 2024 validation only.
WIND_PARAMS: dict[str, Any] = {
    "num_leaves": 4,
    "learning_rate": 0.05,
    "min_child_samples": 150,
    "reg_lambda": 0.0,
    "colsample_bytree": 1.0,
    "subsample": 0.7,
    "subsample_freq": 1,
}
WIND_EARLY_STOPPING: dict[str, int] = {"days": 28, "rounds": 50, "max": 1000}
WIND_BIAS: dict[str, Any] = {"mode": "hour", "k": 14, "beta": 0.5}


def git_sha() -> str:
    """``git rev-parse HEAD`` of the code that trains (``"unknown"`` outside a repo)."""
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out if re.fullmatch(r"[0-9a-f]{40}", out) else "unknown"


# The train/serve skew guard's verdict for the product being refit, set per step by
# refit-monthly.yml from its `skew` job: "passed" (the guard ran green),
# "network_error" (it ran and failed but not on a real divergence: 503, timeout, 429,
# quota, no report, but also a setup error such as an import or a KeyError, since the
# workflow does not record skew_verdict --network; a real divergence blocks the refit
# and never gets here) or
# "not_run" (the guard step was skipped, e.g. its setup failed).
SKEW_GUARD_ENV = "SKEW_GUARD"
SKEW_GUARD_STATUSES = ("passed", "network_error")


def skew_guard() -> dict[str, str | None]:
    """The skew guard this training ran under, for the artifact's meta: ``status``
    from ``SKEW_GUARD`` and the Actions ``run_id``. No verdict in the environment (a
    local or manual training, or a workflow step that did not pass it) is
    ``not_run``: an artifact never reads as checked when it was not."""
    status = os.environ.get(SKEW_GUARD_ENV, "")
    return {
        "status": status if status in SKEW_GUARD_STATUSES else "not_run",
        "run_id": os.environ.get("GITHUB_RUN_ID") or None,
    }


# The pinned lock every install uses (``pip install -c constraints.txt``).
LOCK_FILE = Path(__file__).resolve().parents[2] / "constraints.txt"
# The libraries that shape a published number; the ones not installed are left out.
RUNTIME_LIBS = (
    "lightgbm",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scipy",
    "torch",
)


def runtime_libs() -> dict[str, str]:
    """Python and the installed versions of :data:`RUNTIME_LIBS` (absent ones omitted,
    never guessed)."""
    libs = {"python": platform.python_version()}
    for name in RUNTIME_LIBS:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return libs


def lock_sha256() -> str | None:
    """sha256 of :data:`LOCK_FILE`; ``None`` when it is not there (no invented hash)."""
    try:
        return hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest()
    except OSError:
        return None


def _column_bytes(values: pd.Series) -> bytes:
    """Canonical bytes of one column: timestamps as UTC nanoseconds, numbers as float64
    (one NaN, no negative zero), anything else as text."""
    if isinstance(values.dtype, pd.DatetimeTZDtype) or values.dtype.kind == "M":
        stamps = pd.DatetimeIndex(values)
        if stamps.tz is not None:
            stamps = stamps.tz_convert("UTC")
        out: bytes = stamps.asi8.tobytes()
        return out
    if values.dtype.kind in "biuf":
        raw = values.to_numpy(dtype="float64")
        out = (np.where(np.isnan(raw), np.nan, raw) + 0.0).tobytes()
        return out
    return "\x1f".join(values.astype(str)).encode()


def train_data_sha256(
    frame: pd.DataFrame, columns: Sequence[str], *series: pd.Series
) -> str:
    """sha256 of the training rows of an artifact: the ``columns`` it reads, the rows
    ordered by (target_time, issue_date, hour) so the order they arrive in does not
    matter, plus any extra hourly ``series`` it reads (sorted by index). Two trainings
    on the same data give the same hash; any changed value, row or column gives
    another. The card and the meta carry it so a model can be tied to its data."""
    cols = list(dict.fromkeys(columns))
    keys = [k for k in ("target_time", "issue_date", "hour") if k in frame.columns]
    ordered = frame.sort_values(keys, kind="stable") if keys else frame
    digest = hashlib.sha256(json.dumps([cols, len(ordered)]).encode())
    for column in cols:
        digest.update(_column_bytes(ordered[column]))
    for extra in series:
        extra = extra.sort_index()
        digest.update(_column_bytes(pd.Series(extra.index)))
        digest.update(_column_bytes(extra.reset_index(drop=True)))
    return digest.hexdigest()


def _design(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    design = frame[list(features)].astype(float)
    for column in SCALED_FEATURES.intersection(features):
        design[column] = design[column] / frame["scale"]
    return design


class D1QuantileModel:
    """Quantile LightGBM on scale-normalized D+1 rows."""

    def __init__(
        self,
        features: Sequence[str],
        *,
        quantiles: Sequence[float] = QUANTILES,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.features = list(features)
        self.quantiles = [float(q) for q in quantiles]
        self._params = {**_PARAMS, **(params or {})}
        self._models: dict[float, Any] = {}
        self.meta: dict[str, Any] = {}
        self._n_rows: int | None = None
        self._span: tuple[str, str] | None = None
        self._train_sha: str | None = None
        self._early_stopping: dict[str, int] | None = None

    def fit(
        self, frame: pd.DataFrame, *, early_stopping: dict[str, int] | None = None
    ) -> D1QuantileModel:
        """Fit one booster per quantile.

        ``early_stopping`` (``{"days", "rounds", "max"}``): the last ``days`` of the
        training window (a quarter of it when the window is short) choose the number
        of trees of each quantile by pinball loss; the booster is then refit on the
        whole window with 1.1x that many trees.
        """
        import lightgbm as lgb

        usable = frame[frame["y"].notna() & (frame["scale"] > 0)]
        self._n_rows = len(usable)
        self._span = (
            str(usable["target_time"].min()),
            str(usable["target_time"].max()),
        )
        self._train_sha = train_data_sha256(
            usable, [*self.features, "y", "scale", "target_time"]
        )
        self._early_stopping = dict(early_stopping) if early_stopping else None
        design = _design(usable, self.features)
        target = usable["y"] / usable["scale"]
        trees: dict[float, int] = {}
        if early_stopping:
            trees = self._best_iterations(usable, early_stopping)

        def fit_one(q: float) -> Any:
            params = {**self._params, **({"n_estimators": trees[q]} if trees else {})}
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **params)
            return model.fit(design, target)

        # The quantile boosters are independent and LightGBM releases the GIL while
        # training; with ``deterministic`` each tree is the same whatever the threads.
        with ThreadPoolExecutor(max_workers=len(self.quantiles)) as pool:
            for q, model in zip(
                self.quantiles, pool.map(fit_one, self.quantiles), strict=True
            ):
                self._models[q] = model
        return self

    def _best_iterations(
        self, usable: pd.DataFrame, es: dict[str, int]
    ) -> dict[float, int]:
        import lightgbm as lgb

        span = (usable["target_time"].max() - usable["target_time"].min()).days
        hold = max(5, min(es["days"], span // 4))
        cut = usable["target_time"].max() - pd.Timedelta(days=hold)
        fit, val = (
            usable[usable["target_time"] <= cut],
            usable[usable["target_time"] > cut],
        )
        x_fit, x_val = _design(fit, self.features), _design(val, self.features)
        y_fit, y_val = fit["y"] / fit["scale"], val["y"] / val["scale"]
        out = {}
        for q in self.quantiles:
            probe = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                **{**self._params, "n_estimators": es["max"]},
            )
            probe.fit(
                x_fit,
                y_fit,
                eval_set=[(x_val, y_val)],
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(es["rounds"], verbose=False)],
            )
            out[q] = max(int((probe.best_iteration_ or es["max"]) * 1.1), 20)
        return out

    def save(self, path: Path | str, *, meta: dict[str, Any] | None = None) -> str:
        """Write a gzip-JSON artifact (boosters as text); return its sha256.

        ``meta`` gains ``schema`` (layout version), ``lightgbm_version``, ``n_rows``
        (training rows) and the model-card facts: first/last training target
        (``train_target_start/end``), ``train_data_sha256`` (:func:`train_data_sha256`
        of the rows and columns it trained on), ``features_sha256``,
        ``hyperparameters`` (incl. early stopping and the trees each quantile ended
        with), ``git_sha``, ``skew_guard`` (:func:`skew_guard`), ``libs``
        (:func:`runtime_libs`) and ``lock_sha256``. The booster text drops LightGBM's
        ``[num_threads: N]`` footer so the sha depends on the trees only, not on the
        ``n_jobs`` used to train them.
        """
        import lightgbm as lgb

        payload: dict[str, Any] = {
            "features": self.features,
            "quantiles": self.quantiles,
            "boosters": {
                str(q): re.sub(
                    r"\[num_threads: -?\d+\]\n", "", m.booster_.model_to_string()
                )
                for q, m in self._models.items()
            },
            "meta": {
                **(meta or {}),
                "schema": ARTIFACT_SCHEMA,
                "lightgbm_version": lgb.__version__,
                "n_rows": self._n_rows,
                "train_data_sha256": self._train_sha,
                "train_target_start": self._span[0] if self._span else None,
                "train_target_end": self._span[1] if self._span else None,
                "features_sha256": hashlib.sha256(
                    json.dumps(self.features).encode()
                ).hexdigest(),
                "hyperparameters": {
                    # not n_jobs: the sha depends on the trees, not on the threads
                    **{k: v for k, v in self._params.items() if k != "n_jobs"},
                    "quantiles": self.quantiles,
                    "early_stopping": self._early_stopping,
                    "trees": {
                        str(q): m.booster_.current_iteration()
                        for q, m in self._models.items()
                    },
                },
                "git_sha": git_sha(),
                "skew_guard": skew_guard(),
                "libs": runtime_libs(),
                "lock_sha256": lock_sha256(),
            },
        }
        raw = json.dumps(payload, sort_keys=True).encode()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, gzip.compress(raw, mtime=0))
        digest = hashlib.sha256(raw).hexdigest()
        self.meta = {**payload["meta"], "sha256": digest}  # as ``load`` would give
        return digest

    @classmethod
    def load(cls, path: Path | str) -> D1QuantileModel:
        """Inverse of :meth:`save`; ``meta`` gains the artifact's ``sha256``.

        Artifacts saved before ``schema`` existed load with a warning; an artifact
        from a newer layout than this code understands raises ``ValueError``.
        """
        import lightgbm as lgb

        raw = gzip.decompress(Path(path).read_bytes())
        payload = json.loads(raw)
        schema = payload["meta"].get("schema")
        if schema is None:
            logger.warning(
                "artifact %s has no schema (saved before versioning); "
                "loading as schema 1",
                path,
            )
        elif not isinstance(schema, int) or schema > ARTIFACT_SCHEMA:
            raise ValueError(
                f"artifact {path} has schema {schema}, newer than the supported "
                f"{ARTIFACT_SCHEMA}: upgrade the code to read it, or retrain and "
                "save the model with this version"
            )
        model = cls(payload["features"], quantiles=payload["quantiles"])
        model._models = {
            float(q): lgb.Booster(model_str=text)
            for q, text in payload["boosters"].items()
        }
        model.meta = {**payload["meta"], "sha256": hashlib.sha256(raw).hexdigest()}
        return model

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        design = _design(frame, self.features)
        raw = np.column_stack([self._models[q].predict(design) for q in self.quantiles])
        mw = np.sort(raw, axis=1) * frame["scale"].to_numpy()[:, None]
        return pd.DataFrame(
            np.clip(mw, 0.0, None),
            index=frame.index,
            columns=[f"q{q}" for q in self.quantiles],
        )


class ClimatologyD1:
    """``mean(y / scale | hour, month)`` from training, times the issue-time scale."""

    def __init__(self) -> None:
        self._table: pd.Series | None = None
        self._fallback = float("nan")

    @staticmethod
    def _keys(frame: pd.DataFrame) -> pd.MultiIndex:
        month = pd.DatetimeIndex(frame["target_time"]).month
        return pd.MultiIndex.from_arrays([frame["hour"].to_numpy(), month])

    def fit(self, frame: pd.DataFrame) -> ClimatologyD1:
        usable = frame[frame["y"].notna() & (frame["scale"] > 0)]
        ratio = (usable["y"] / usable["scale"]).to_numpy()
        by_key = pd.Series(ratio, index=self._keys(usable))
        self._table = by_key.groupby(level=[0, 1]).mean()
        self._fallback = float(np.mean(ratio))
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        if self._table is None:
            raise RuntimeError("ClimatologyD1.predict called before fit")
        ratio = self._table.reindex(self._keys(frame)).fillna(self._fallback)
        return pd.Series(
            ratio.to_numpy() * frame["scale"].to_numpy(), index=frame.index
        )


def smart_persistence(frame: pd.DataFrame) -> pd.Series:
    """Clear-sky-index persistence: D-1 daily ``kt`` × clear-sky GHI at target."""
    return frame["kt_d1"] * frame["clearsky_ghi"]


class HourlyConformal:
    """Per-target-hour online EnbPI windows of signed median residuals."""

    def __init__(self, window: int) -> None:
        self._window = window
        self._by_hour: dict[int, EnbPIConformal] = {}

    def update(self, hours: ArrayLike, residuals: ArrayLike) -> None:
        hours_arr = np.asarray(hours, dtype=int)
        res_arr = np.asarray(residuals, dtype=float)
        for hour in np.unique(hours_arr):
            values = res_arr[(hours_arr == hour) & ~np.isnan(res_arr)]
            if values.size == 0:
                continue
            conformal = self._by_hour.get(int(hour))
            if conformal is None:
                self._by_hour[int(hour)] = EnbPIConformal(self._window).fit(values)
            else:
                for value in values:
                    conformal.update(float(value))

    def interval(
        self, median: ArrayLike, hours: ArrayLike, alpha: float = 0.10
    ) -> tuple[np.ndarray, np.ndarray]:
        med = np.asarray(median, dtype=float)
        hours_arr = np.asarray(hours, dtype=int)
        lo, hi = np.full(med.shape, np.nan), np.full(med.shape, np.nan)
        for hour, conformal in self._by_hour.items():
            mask = hours_arr == hour
            low_off, high_off = conformal.quantile_offsets(alpha)
            lo[mask], hi[mask] = med[mask] + low_off, med[mask] + high_off
        lo = np.clip(lo, 0.0, None)
        return lo, np.fmax(hi, lo)


def recent_bias_correct(
    preds: pd.DataFrame,
    capacity: float,
    *,
    k: int = 14,
    beta: float = 0.5,
    mode: str = "hour",
    offset: int = 0,
) -> pd.DataFrame:
    """Shift q10/q50/q90 by ``beta`` x the recent error of the model's median.

    ``preds``: one row per (issue day, hour) with ``issue_date, hour, y, q0.1, q0.5,
    q0.9`` (model output, before conformal calibration; ``y`` NaN where not yet
    observed). Issue day D (target D+1) has observed the targets of days <= D-1,
    i.e. the forecasts issued on days <= D-2: the shift of D is ``beta`` x the mean
    of ``y - q0.5`` over issue days D-2 .. D-k-1 at the same hour (``mode='hour'``)
    or over all 24 hours (``mode='day'``); days without an observation are skipped
    and a hour with none gets no shift. The same function serves the backtest (whole
    series) and the daily issue (history + today's rows), so they cannot differ.
    ``offset`` > 0 reads errors that much older (placebo for the experiments).
    Quantiles are clipped to [0, capacity] and kept ordered. The result is sorted by
    (issue day, hour) and keeps ``preds``' index.
    """
    out = preds.sort_values(["issue_date", "hour"])  # keeps the caller's index
    err = (out["y"] - out["q0.5"]).to_numpy()
    table = pd.DataFrame(
        {"issue_date": out["issue_date"], "hour": out["hour"], "e": err}
    ).pivot(index="issue_date", columns="hour", values="e")
    if mode == "day":
        table = pd.DataFrame(
            np.repeat(table.mean(axis=1).to_numpy()[:, None], len(table.columns), 1),
            index=table.index,
            columns=table.columns,
        )
    days = table.index
    parts = []
    for j in range(2 + offset, k + 2 + offset):
        shifted = table.copy()
        shifted.index = days + pd.Timedelta(days=j)  # the error of D-j is used at D
        parts.append(shifted.reindex(days).to_numpy())
    stack = np.stack(parts)
    count = np.isfinite(stack).sum(axis=0)
    mean = np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1), 0.0)
    shift = (
        pd.DataFrame(mean, index=days, columns=table.columns)
        .stack()
        .rename("shift")
        .reset_index()
        .merge(out[["issue_date", "hour"]], on=["issue_date", "hour"], how="right")[
            "shift"
        ]
        .fillna(0.0)
        .to_numpy()
    ) * beta
    cols = ["q0.1", "q0.5", "q0.9"]
    moved = np.clip(out[cols].to_numpy() + shift[:, None], 0.0, capacity)
    out[cols] = np.sort(moved, axis=1)
    return out


def block_bootstrap_skill(
    y: ArrayLike,
    pred: ArrayLike,
    ref: ArrayLike,
    blocks: ArrayLike,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    block_days: int = 7,
) -> tuple[float, float, float]:
    """RMSE skill of ``pred`` vs ``ref`` with a 95% CI from a moving-block bootstrap.

    ``blocks`` labels each row with its day. Weather errors are autocorrelated from
    one day to the next, so resampling single days makes the CI too narrow; instead
    each draw stitches together windows of ``block_days`` consecutive days (in
    sorted-label order, so labels must sort chronologically; default 7), clamped to
    half the days available so a short window still has more than one possible
    draw. ``block_days=1`` is the plain day bootstrap.

    Not the ``evaluation.significance.block_bootstrap_skill``: that one takes per-row
    losses and returns ``1 - mean(model)/mean(base)`` (ratio of means); this one is
    ``1 - RMSE(pred)/RMSE(ref)`` (root of the sum of squares). Same name, other skill.
    """
    y_arr, pred_arr, ref_arr = (np.asarray(a, dtype=float) for a in (y, pred, ref))
    point = skill_score(rmse(y_arr, pred_arr), rmse(y_arr, ref_arr))
    unique, inverse = np.unique(np.asarray(blocks), return_inverse=True)
    err_m = np.bincount(inverse, (y_arr - pred_arr) ** 2)
    err_r = np.bincount(inverse, (y_arr - ref_arr) ** 2)
    n_days = len(unique)
    width = max(1, min(int(block_days), n_days // 2))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)  # ceil: enough windows to cover every day
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, n_blocks))
    draws = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]
    skills = 1.0 - np.sqrt(err_m[draws].sum(axis=1) / err_r[draws].sum(axis=1))
    low, high = np.percentile(skills, [2.5, 97.5])
    return point, float(low), float(high)


# --------------------------------------------------------------------------- #
# Calibrators over the model's own q10/q90 (CQR) + the online, leakage-safe loop
# --------------------------------------------------------------------------- #


def cqr_score(y: ArrayLike, low: ArrayLike, high: ArrayLike) -> np.ndarray:
    """CQR non-conformity: signed distance outside ``[low, high]`` (Romano 2019)."""
    y_arr = np.asarray(y, dtype=float)
    return np.maximum(np.asarray(low, float) - y_arr, y_arr - np.asarray(high, float))


class MondrianCQR:
    """Conformalized quantile regression, one score window per group (Mondrian).

    Interval ``[q0.1 - Q, q0.9 + Q]`` with ``Q`` the finite-sample conformal
    quantile ``k = ceil((n+1)(1-a))``-th smallest score of the row's group. Too few
    scores (``k > n``) gives an unbounded interval, as the guarantee demands.
    Unlike the median-residual windows this keeps the model's own, row-adaptive
    band width (cloudy vs clear day) and only shifts it per group.
    """

    def __init__(
        self,
        window: int,
        *,
        miscoverage: float = 0.2,
        group_cols: Sequence[str] = ("hour",),
    ) -> None:
        self._window = window
        self.miscoverage = miscoverage
        self._group_cols = list(group_cols)
        self._scores: dict[Any, deque[float]] = {}

    def _groups(self, rows: pd.DataFrame) -> list[Any]:
        return list(rows[self._group_cols].itertuples(index=False, name=None))

    def update(self, rows: pd.DataFrame) -> None:
        scores = cqr_score(rows["y"], rows["q0.1"], rows["q0.9"])
        for group, score in zip(self._groups(rows), scores, strict=True):
            if np.isnan(score):
                continue
            window = self._scores.setdefault(group, deque(maxlen=self._window))
            window.append(float(score))

    def _offset(self, group: Any, miscoverage: float) -> float:
        window = self._scores.get(group)
        if not window:
            return float("nan")
        n = len(window)
        k = int(np.ceil((n + 1) * (1.0 - miscoverage)))
        if k > n:
            return float("inf")
        return float(np.sort(np.fromiter(window, float))[max(k, 1) - 1])

    def _miscoverage(self, group: Any) -> float:
        return self.miscoverage

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.array(
            [self._offset(g, self._miscoverage(g)) for g in self._groups(rows)]
        )
        lo = rows["q0.1"].to_numpy(float) - offsets
        hi = rows["q0.9"].to_numpy(float) + offsets
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


class AdaptiveCQR(MondrianCQR):
    """ACI (Gibbs & Candès 2021) on top of :class:`MondrianCQR`, per group.

    Each group keeps its own working miscoverage ``a_t``, nudged after every
    realized target: ``a <- a + gamma * (target - miss)``. A miss widens the next
    intervals, a hit narrows them, so long-run coverage tracks the target even
    under drift. ``update`` needs the issued ``conf_lo``/``conf_hi`` of each row.
    """

    def __init__(
        self,
        window: int,
        *,
        miscoverage: float = 0.2,
        gamma: float = 0.005,
        group_cols: Sequence[str] = ("hour",),
    ) -> None:
        super().__init__(window, miscoverage=miscoverage, group_cols=group_cols)
        self.gamma = gamma
        self._alpha: dict[Any, float] = {}

    def alpha(self, group: Any) -> float:
        key = group if isinstance(group, tuple) else (group,)
        return self._alpha.get(key, self.miscoverage)

    def _miscoverage(self, group: Any) -> float:
        # ponytail: a_t clipped to [0, 1]; a_t <= 0 means "widest" (k = n,
        # the max score in the window) instead of ACI's infinite set.
        return float(np.clip(self.alpha(group), 1.0 / 1e9, 1.0))

    def _offset(self, group: Any, miscoverage: float) -> float:
        offset = super()._offset(group, miscoverage)
        if np.isinf(offset) and self._scores.get(group):
            return float(max(self._scores[group]))
        return offset

    def update(self, rows: pd.DataFrame) -> None:
        if {"conf_lo", "conf_hi"} <= set(rows.columns):
            issued = rows["conf_lo"].notna().to_numpy()
            y = rows["y"].to_numpy(float)
            miss = (y < rows["conf_lo"].to_numpy(float)) | (
                y > rows["conf_hi"].to_numpy(float)
            )
            for group, ok, missed, value in zip(
                self._groups(rows), issued, miss, y, strict=True
            ):
                if ok and not np.isnan(value):
                    current = self.alpha(group)
                    self._alpha[group] = current + self.gamma * (
                        self.miscoverage - float(missed)
                    )
        super().update(rows)


class MondrianMedian:
    """Mondrian split conformal on signed median residuals, optional ACI.

    One residual window per target hour. The interval is
    ``[q0.5 + r_(kl), q0.5 + r_(kh)]`` with the two-sided finite-sample ranks
    ``kl = floor((n+1) a/2)`` and ``kh = ceil((n+1)(1 - a/2))`` (rank 0 → -inf,
    rank > n → +inf). With ``gamma > 0`` each hour runs ACI (Gibbs & Candès
    2021): its working ``a_t`` moves by ``gamma * (a - miss)`` after every
    realized target, tracking drift the 60-day window alone lags behind.

    ``normalised_hours``: at those hours the residual is divided by the model's
    own q10–q90 spread (floored at 1 MW) and the offset multiplied back at
    issue. Around sunrise the output ramps up over a few weeks, so a window of
    raw MW residuals lags the ramp (Aug–Oct 05h coverage 0.48–0.64) while the
    relative error stays stationary.
    """

    def __init__(
        self,
        window: int,
        *,
        miscoverage: float = 0.2,
        gamma: float = 0.0,
        normalised_hours: Sequence[int] = (),
    ) -> None:
        self._window = window
        self.miscoverage = miscoverage
        self.gamma = gamma
        self._normalised = frozenset(int(h) for h in normalised_hours)
        self._residuals: dict[int, deque[float]] = {}
        self._alpha: dict[int, float] = {}

    def alpha(self, hour: int) -> float:
        return self._alpha.get(int(hour), self.miscoverage)

    def _spread(self, rows: pd.DataFrame) -> np.ndarray:
        """Score divisor per row: model q10–q90 spread at normalised hours, else 1."""
        spread = np.ones(len(rows))
        if self._normalised:
            at = rows["hour"].isin(self._normalised).to_numpy()
            width = rows["q0.9"].to_numpy(float) - rows["q0.1"].to_numpy(float)
            spread = np.where(at, np.maximum(width, 1.0), 1.0)
        return spread

    def update(self, rows: pd.DataFrame) -> None:
        hours = rows["hour"].to_numpy(int)
        y = rows["y"].to_numpy(float)
        if self.gamma and {"conf_lo", "conf_hi"} <= set(rows.columns):
            lo = rows["conf_lo"].to_numpy(float)
            hi = rows["conf_hi"].to_numpy(float)
            for hour, value, low, high in zip(hours, y, lo, hi, strict=True):
                if np.isnan(value) or np.isnan(low):
                    continue
                miss = float(value < low or value > high)
                self._alpha[int(hour)] = self.alpha(hour) + self.gamma * (
                    self.miscoverage - miss
                )
        residuals = (y - rows["q0.5"].to_numpy(float)) / self._spread(rows)
        for hour, residual in zip(hours, residuals, strict=True):
            if not np.isnan(residual):
                window = self._residuals.setdefault(
                    int(hour), deque(maxlen=self._window)
                )
                window.append(float(residual))

    def _offsets(self, hour: int) -> tuple[float, float]:
        window = self._residuals.get(int(hour))
        if not window:
            return float("nan"), float("nan")
        ranked = np.sort(np.fromiter(window, float))
        n = len(ranked)
        # ponytail: a_t clipped to (0, 1]; a_t <= 0 gives the unbounded interval.
        a = float(np.clip(self.alpha(hour), 1e-9, 1.0))
        k_lo = int(np.floor((n + 1) * a / 2))
        k_hi = int(np.ceil((n + 1) * (1 - a / 2)))
        low = ranked[k_lo - 1] if k_lo >= 1 else -np.inf
        high = ranked[k_hi - 1] if k_hi <= n else np.inf
        return float(low), float(high)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.array([self._offsets(h) for h in rows["hour"].to_numpy(int)])
        offsets = offsets * self._spread(rows)[:, None]
        median = rows["q0.5"].to_numpy(float)
        # Published quantiles must be monotone: when recent residuals are all
        # one-signed the band can miss its own median (2 % of wind hours in the
        # backtest); stretch it to include q0.5 (coverage +0.001, width +0.1 %).
        lo = np.minimum(median + offsets[:, 0], median)  # NaN (unseen) propagates
        hi = np.maximum(median + offsets[:, 1], median)
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


def level_scale(
    capacity_col: str, floor: float = 0.15
) -> Callable[[pd.DataFrame], np.ndarray]:
    """Score divisor by generation level: ``sqrt(l (1 - l)) + floor``, ``l = q50 / C``.

    ``C`` is the row's ``capacity_col`` (a capacity known at issue); ``l`` is clipped
    to [0, 1]. The shape (a binomial-like spread, zero at 0 and at full output, plus
    a floor so the divisor never vanishes) is fixed a priori, not fitted.
    """

    def scale(rows: pd.DataFrame) -> np.ndarray:
        level = np.clip(
            rows["q0.5"].to_numpy(float) / rows[capacity_col].to_numpy(float), 0.0, 1.0
        )
        return np.sqrt(level * (1.0 - level)) + floor

    return scale


def column_scale(column: str) -> Callable[[pd.DataFrame], np.ndarray]:
    """Score divisor read from a per-row ``column`` known at issue.

    The opt-in hook for a divisor that needs more than the row itself (e.g. the
    power-curve sensitivity of :func:`power_curve_slope`). A column of ones makes
    :class:`HeteroscedasticMedian` the base, bit for bit.
    """

    def scale(rows: pd.DataFrame) -> np.ndarray:
        return rows[column].to_numpy(float)

    return scale


POWER_CURVE_GRID = np.arange(0.0, 25.0 + 0.5, 0.5)  # wind (m/s), fixed a priori
POWER_CURVE_HALF = 2  # finite-difference half-width in grid steps (= 1 m/s)


def power_curve_slope(
    frame: pd.DataFrame, wind: str = "wind_ms", *, min_train: int = 24
) -> np.ndarray:
    """Slope ``dP/dv`` (capacity fraction per m/s) of the empirical power curve.

    ``frame`` has ``issue_date``, ``target_time`` (tz-aware), ``y`` (MW), ``cap`` (MW,
    known at issue) and the forecast wind ``wind`` (m/s). Same leak-free recipe as
    ``evaluation.baselines.expanding_isotonic``: for the month of each issue, an
    isotonic curve of ``y / cap`` on the wind is fit on the rows whose ``target_time``
    precedes that month, so a month never sees its own truth. The curve is evaluated on
    :data:`POWER_CURVE_GRID`, differentiated by centred finite differences over
    ``POWER_CURVE_HALF`` steps (one-sided at the edges) and linearly interpolated at the
    row's wind (a missing wind takes the training median). NaN where the month has
    fewer than ``min_train`` usable training rows.
    """
    from sklearn.isotonic import IsotonicRegression

    issue = pd.to_datetime(frame["issue_date"])
    month = issue.dt.to_period("M")
    target = pd.DatetimeIndex(frame["target_time"])
    x = frame[wind].to_numpy(float)
    ratio = frame["y"].to_numpy(float) / frame["cap"].to_numpy(float)
    usable = np.isfinite(x) & np.isfinite(ratio) & (frame["cap"].to_numpy(float) > 0)
    grid = POWER_CURVE_GRID
    last = len(grid) - 1
    hi = np.minimum(np.arange(len(grid)) + POWER_CURVE_HALF, last)
    lo = np.maximum(np.arange(len(grid)) - POWER_CURVE_HALF, 0)
    out = np.full(len(frame), np.nan)
    for mth in sorted(month.unique()):
        cutoff = mth.start_time
        if target.tz is not None:
            cutoff = cutoff.tz_localize(target.tz)
        train = usable & (target < cutoff)
        if train.sum() < min_train:
            continue
        curve = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(
            x[train], ratio[train]
        )
        fitted = curve.predict(grid)
        slope = (fitted[hi] - fitted[lo]) / (grid[hi] - grid[lo])
        rows = (month == mth).to_numpy()
        feats = np.where(np.isfinite(x[rows]), x[rows], np.median(x[train]))
        out[rows] = np.interp(feats, grid, slope)
    return out


class HeteroscedasticMedian(MondrianMedian):
    """Opt-in variants of :class:`MondrianMedian`; with no option it IS the base.

    ``score_scale``: a callable ``rows -> divisor`` (e.g. :func:`level_scale`). The
    residual is divided by it and the offset multiplied back with the divisor of the
    issued row, so the band widens with the level the row is issued at. Hours in
    ``normalised_hours`` keep their own q10-q90 divisor (the two are not stacked).

    ``ramp_group``: a Mondrian split of each hour's window into ramp / non-ramp
    residuals. A row's ``delta`` is ``|q50(h) - q50(h - 3)|`` of the SAME issue (the
    forecast itself, known at issue; hours 0-2 have none and are never ramp). It is
    a ramp row when ``delta > 0`` and ``delta`` is at or above the ``ramp_quantile``
    (top tercile) of the deltas stored in its hour's window, so the split uses only
    already observed targets. The offset comes from the window residuals in the
    row's group, or from the whole window if that group has fewer than
    ``min_group`` residuals (10 = smallest n with finite ranks at a = 0.2).
    ACI stays per hour.
    """

    def __init__(
        self,
        window: int,
        *,
        score_scale: Callable[[pd.DataFrame], np.ndarray] | None = None,
        ramp_group: bool = False,
        ramp_quantile: float = 2 / 3,
        min_group: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(window, **kwargs)
        self._score_scale = score_scale
        self._ramp = ramp_group
        self._ramp_quantile = ramp_quantile
        self._min_group = min_group
        self._deltas: dict[int, deque[float]] = {}

    def _spread(self, rows: pd.DataFrame) -> np.ndarray:
        spread = super()._spread(rows)
        if self._score_scale is None:
            return spread
        at = rows["hour"].isin(self._normalised).to_numpy()
        return np.where(at, spread, np.asarray(self._score_scale(rows), float))

    @staticmethod
    def _delta(rows: pd.DataFrame) -> np.ndarray:
        """``abs(q50(h) - q50(h - 3))`` per issue day (NaN if h - 3 is absent)."""
        hours = rows["hour"].to_numpy(int)
        issue = rows["issue_date"].to_numpy()
        q50 = pd.Series(
            rows["q0.5"].to_numpy(float),
            index=pd.MultiIndex.from_arrays([issue, hours]),
        )
        # ponytail: assumes (issue_date, hour) is unique, as in every D+1 frame.
        prev = q50.reindex(pd.MultiIndex.from_arrays([issue, hours - 3])).to_numpy()
        return np.abs(q50.to_numpy() - prev)

    def update(self, rows: pd.DataFrame) -> None:
        super().update(rows)
        if not self._ramp:
            return
        residuals = (
            rows["y"].to_numpy(float) - rows["q0.5"].to_numpy(float)
        ) / self._spread(rows)
        for hour, residual, delta in zip(
            rows["hour"].to_numpy(int), residuals, self._delta(rows), strict=True
        ):
            if not np.isnan(residual):  # same filter as the base: deques stay aligned
                self._deltas.setdefault(int(hour), deque(maxlen=self._window)).append(
                    float(delta)
                )

    def _group_window(self, hour: int, delta: float) -> np.ndarray:
        """Sorted scored residuals of the row's hour that offset its band.

        The row's ramp group within the hour's window, or the whole window if the
        split is off, ``delta`` is unknown or the group is smaller than
        ``min_group``. Empty if the hour has no residual yet.
        """
        window = self._residuals.get(int(hour))
        if not window:
            return np.empty(0)
        ranked = np.fromiter(window, float)
        if self._ramp and not np.isnan(delta):
            deltas = np.fromiter(self._deltas[int(hour)], float)
            known = deltas[~np.isnan(deltas)]
            if known.size:
                cut = float(np.quantile(known, self._ramp_quantile))
                in_window = (deltas > 0) & (deltas >= cut)
                same = in_window if (delta > 0 and delta >= cut) else ~in_window
                if same.sum() >= self._min_group:
                    ranked = ranked[same]
        return np.sort(ranked)

    def _group_offsets(self, hour: int, delta: float) -> tuple[float, float]:
        ranked = self._group_window(hour, delta)
        n = len(ranked)
        if n == 0:
            return float("nan"), float("nan")
        a = float(np.clip(self.alpha(hour), 1e-9, 1.0))
        k_lo = int(np.floor((n + 1) * a / 2))
        k_hi = int(np.ceil((n + 1) * (1 - a / 2)))
        low = ranked[k_lo - 1] if k_lo >= 1 else -np.inf
        high = ranked[k_hi - 1] if k_hi <= n else np.inf
        return float(low), float(high)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self._ramp:
            return super().interval(rows)
        offsets = np.array(
            [
                self._group_offsets(h, d)
                for h, d in zip(
                    rows["hour"].to_numpy(int), self._delta(rows), strict=True
                )
            ]
        )
        offsets = offsets * self._spread(rows)[:, None]
        median = rows["q0.5"].to_numpy(float)
        lo = np.minimum(median + offsets[:, 0], median)
        hi = np.maximum(median + offsets[:, 1], median)
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


class MedianResidualConformal:
    """Baseline (the original D+1 calibrator): EnbPI on median residuals.

    ``[q0.5 + Q_a(r), q0.5 + Q_(1-a)(r)]`` with plain empirical quantiles, one
    window per hour (``by_hour``) or pooled over all hours (global).
    """

    def __init__(self, window: int, *, alpha: float = 0.10, by_hour: bool = True):
        self._inner = HourlyConformal(window)
        self._alpha = alpha
        self._by_hour = by_hour

    def _keys(self, rows: pd.DataFrame) -> np.ndarray:
        hours = rows["hour"].to_numpy(int)
        return hours if self._by_hour else np.zeros_like(hours)

    def update(self, rows: pd.DataFrame) -> None:
        self._inner.update(self._keys(rows), rows["y"] - rows["q0.5"])

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self._inner.interval(rows["q0.5"], self._keys(rows), alpha=self._alpha)


def conformalize(preds: pd.DataFrame, calibrator: Any) -> pd.DataFrame:
    """Issue intervals day by day, calibrating only on already-observed targets.

    For issue day D a row's score enters the calibrator only once its
    ``target_time <= obs_cutoff(D)`` (D-1 23:00), i.e. no score from a target
    not yet observed at issue. Returns ``preds`` with ``conf_lo``/``conf_hi``.
    """
    from data.operational import obs_cutoff

    # Same loop as "per day: update with the pending rows whose target is observed,
    # then issue", without a concat / boolean mask per day: the day each row enters
    # the calibrator is computed once (the first LATER issue day whose cutoff covers
    # its target), and every batch keeps the order pending rows had (issue order).
    codes, days = pd.factorize(preds["issue_date"], sort=True)
    order = np.argsort(codes, kind="stable")  # groupby(sort=True) row order
    rows = preds.iloc[order]
    n_days = len(days)
    ends = np.cumsum(np.bincount(codes, minlength=n_days))
    starts = ends - np.bincount(codes, minlength=n_days)
    cutoffs = pd.DatetimeIndex([obs_cutoff(day) for day in days])
    day_of = np.repeat(np.arange(n_days), ends - starts)
    known_day = np.maximum(
        cutoffs.searchsorted(pd.DatetimeIndex(rows["target_time"]), side="left"),
        day_of + 1,
    )
    entering = np.argsort(known_day, kind="stable")
    bounds = np.searchsorted(known_day[entering], np.arange(n_days + 1))
    lo_all = np.full(len(rows), np.nan)
    hi_all = np.full(len(rows), np.nan)
    for j in range(n_days):
        first, last = starts[j], ends[j]
        batch = entering[bounds[j] : bounds[j + 1]]
        if batch.size:
            calibrator.update(
                rows.iloc[batch].assign(conf_lo=lo_all[batch], conf_hi=hi_all[batch])
            )
        lo_all[first:last], hi_all[first:last] = calibrator.interval(
            rows.iloc[first:last]
        )
    return rows.assign(conf_lo=lo_all, conf_hi=hi_all)


__all__ = [
    "QUANTILES",
    "SCALED_FEATURES",
    "WIND_PARAMS",
    "WIND_EARLY_STOPPING",
    "WIND_BIAS",
    "recent_bias_correct",
    "D1QuantileModel",
    "ClimatologyD1",
    "smart_persistence",
    "HourlyConformal",
    "block_bootstrap_skill",
    "cqr_score",
    "MondrianCQR",
    "AdaptiveCQR",
    "MedianResidualConformal",
    "MondrianMedian",
    "HeteroscedasticMedian",
    "level_scale",
    "column_scale",
    "power_curve_slope",
    "conformalize",
]
