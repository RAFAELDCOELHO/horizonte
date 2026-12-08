"""``ne_chronos_c9`` (docs/results/ne_chronos_shadow.md, H126): Chronos-2 zero-shot on
the NE wind with H50's 9 regional NWP indices as known-future covariates (H123's arm
C9), production's calibrator on its own history (the C9 walk-forward seed + its logs).

Imported on demand by ``shadow.issue_ne_chronos``: the emission never imports torch or
chronos here; the model runs in a child process (``scripts/chronos_infer.py``) on
weights already in the Hugging Face cache, checked by sha256 first. Nothing is
downloaded from Python: the workflow fetches the pinned revision before the issue.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

NAME = "ne_chronos_c9"
MODEL = "amazon/chronos-2"
# Pinned in the pre-registration (docs/results/ne_chronos_shadow.md): another revision
# or file is another variant, never a silent swap.
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
FILES = {  # noqa: E501 -- full sha256, one per line
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",  # noqa: E501
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",  # noqa: E501
}
CONTEXT = 8192  # hours up to D-1 23:00 (H123)
HORIZON = 48  # D 00:00 .. D+1 23:00; D+1 is the last 24 steps
# 900 s in the pre-registration; 300 s by the author's decision before day 1
# (2026-11-04, ne_chronos_shadow.md, "Emenda"): inference measured at 4-6 s
TIMEOUT_S = 300
INFER = Path(__file__).resolve().parent / "chronos_infer.py"
COV_TABLE = "eol_chronos_c9_cov.parquet"  # <models>/shadow/: the covariate history
KEYS = ["issue_date", "hour"]


def cov_names() -> list[str]:
    """The 9 index features, in H123's order (GFS, IFS, ICON x north, centre, south)."""
    import shadow

    return list(shadow._points_module().index_features())


# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #


def weights_dir() -> Path:
    """The pinned revision's folder in the Hugging Face cache (``HF_HUB_CACHE``, else
    ``HF_HOME/hub``, else ``~/.cache/huggingface/hub``)."""
    hub = (
        os.environ.get("HF_HUB_CACHE")
        or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
        / "hub"
    )
    return Path(hub) / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION


def verified_weights(directory: Path | None = None) -> Path:
    """The weights folder, after every pinned file's sha256 matched; raises (the
    variant is then not issued) when one is absent or differs."""
    folder = Path(directory or weights_dir())
    for name, want in FILES.items():
        path = folder / name
        if not path.exists():
            raise RuntimeError(f"{NAME}: {path} absent (weights not downloaded)")
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != want:
            got = digest.hexdigest()[:12]
            raise RuntimeError(f"{NAME}: {name} sha256 {got} differs from the pinned")
    return folder


# --------------------------------------------------------------------------- #
# Inputs (the point-in-time part; mirrors ne_tsfm_chronos2.day_input)
# --------------------------------------------------------------------------- #


def cov_series(rows: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """c(t) = the row whose ``target_time`` is t, i.e. the feature of the issue day
    before t. Indexed by ``target_time``."""
    cov = rows.set_index(pd.DatetimeIndex(rows["target_time"]))[names]
    if not cov.index.is_unique:
        raise RuntimeError(f"{NAME}: two covariate rows for one target hour")
    return cov.sort_index()


def context_input(
    gen: pd.Series, cov: pd.DataFrame, day: pd.Timestamp, names: list[str]
) -> dict[str, np.ndarray]:
    """The model input of issue day D: y over the last ``CONTEXT`` hours up to D-1
    23:00 (holes are NaN, masked by the model), the covariates over that context and
    over D 00:00 .. D+1 23:00 (NaN where no issue recorded them)."""
    start_d = pd.Timestamp(day).tz_localize(gen.index.tz)
    end = start_d - pd.Timedelta(hours=1)
    hist = pd.date_range(end=end, periods=CONTEXT, freq="h")
    fut = pd.date_range(start_d, periods=HORIZON, freq="h")
    target = gen.reindex(hist).to_numpy(float)
    if not np.isfinite(target[-1]):
        raise RuntimeError(f"{NAME}: no generation at {end} -- not issuing")
    return {
        "target": target,
        "past": np.stack([cov[c].reindex(hist).to_numpy(float) for c in names])
        if names
        else np.empty((0, CONTEXT)),
        "future": np.stack([cov[c].reindex(fut).to_numpy(float) for c in names])
        if names
        else np.empty((0, HORIZON)),
        "names": np.array(names, dtype=str),
    }


def issue_cov_rows(
    tech: str, day: pd.Timestamp, gen: pd.Series, inputs: object
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 9 indices of issue ``day`` (rows ``(day, hour)``, targets D+1) from the
    snapshot, by ``ne_points``' own path; raises on an absent run or a hole."""
    import forecast_daily as fd
    import shadow

    pts = shadow._points_module()
    extra = {m: inputs.extra.get(m) for m in shadow.SHADOW_NWP[NAME]}
    absent = [m for m, f in extra.items() if f is None]
    if absent:
        raise RuntimeError(f"{NAME}: {absent} absent from the snapshot (fetch failed)")
    idx = shadow.point_indices(inputs.extra)
    frame = fd.issue_frame(
        tech, day, gen, inputs.nwp, inputs.oni, extra, specs=pts.index_specs(idx)
    )
    names = cov_names()
    rows = frame[["issue_date", "hour", "target_time", *names]].reset_index(drop=True)
    if len(rows) != 24 or rows[names].isna().any().any():
        raise RuntimeError(f"{NAME}: the indices of {day:%Y-%m-%d} have a hole")
    return rows, frame


def cov_history(
    day: pd.Timestamp, models_dir: Path, own: pd.DataFrame, names: list[str]
) -> pd.DataFrame:
    """The covariates of the issues before ``day``: the committed table (archive, then
    the replayed snapshots) and the variant's own logs, the log winning on a day both
    have. A day neither has stays absent (NaN in the input), never filled."""
    import shadow

    table = pd.read_parquet(Path(models_dir) / shadow.SHADOW_MODEL_DIR / COV_TABLE)
    parts = [table[["issue_date", "hour", "target_time", *names]]]
    if len(own) and set(names) <= set(own.columns):
        mine = own[own["tech"] == "eol"][["issue_date", "hour", "target_time", *names]]
        parts = [parts[0][~parts[0]["issue_date"].isin(mine["issue_date"])], mine]
    hist = pd.concat(parts, ignore_index=True)
    return hist[hist["issue_date"] < day].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# The model (child process)
# --------------------------------------------------------------------------- #


def run_model(
    inp: Mapping[str, np.ndarray],
    weights: Path,
    *,
    infer: Path | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """(3, HORIZON) sorted quantiles from one child-process call; raises on a crash, a
    time-out or an output of the wrong shape."""
    infer = INFER if infer is None else infer  # read at call time: tests swap it
    timeout = TIMEOUT_S if timeout is None else timeout
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npy"
        np.savez(src, horizon=np.array(HORIZON), **inp)
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        try:
            done = subprocess.run(
                [sys.executable, str(infer), str(src), str(dst), str(weights)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{NAME}: inference over {timeout:.0f} s") from exc
        if done.returncode != 0:
            raise RuntimeError(
                f"{NAME}: inference exited {done.returncode}: {done.stderr[-400:]}"
            )
        q = np.load(dst, allow_pickle=False)
    if q.shape != (3, HORIZON) or not np.isfinite(q).all():
        raise RuntimeError(f"{NAME}: inference returned {q.shape} / non-finite")
    return np.sort(q.astype(float), axis=0)  # float64 like every other shadow log


# --------------------------------------------------------------------------- #
# Issue
# --------------------------------------------------------------------------- #


def issue(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    own: pd.DataFrame,
    *,
    name: str,
    issued_at: pd.Timestamp | None,
    inputs: object,
    models_dir: Path,
    model_sha256: str | None,
    weights: Path | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant; raises (nothing is written) on any
    missing input, weight or model failure."""
    import forecast_daily as fd
    import shadow

    from models.d1 import conformalize

    if tech != shadow.OWN_TECH[name]:
        raise ValueError(f"{name}: {shadow.OWN_TECH[name]} only, not {tech!r}")
    sha = FILES["model.safetensors"]
    if model_sha256 is not None and model_sha256 != sha:
        raise RuntimeError(f"{name}: the log ran weights {model_sha256[:12]}, not ours")
    folder = verified_weights(weights)
    names = cov_names()
    today_cov, frame = issue_cov_rows(tech, day, gen, inputs)
    hist = cov_history(day, models_dir, own, names)
    cov = cov_series(pd.concat([hist, today_cov], ignore_index=True), names)
    inp = context_input(gen, cov, day, names)
    q = run_model(inp, folder)[:, HORIZON - 24 :]
    prod_rows = prod_rows.sort_values("hour").reset_index(drop=True)
    if not (prod_rows["hour"].to_numpy() == today_cov["hour"].to_numpy()).all():
        raise RuntimeError(f"{name}: hours differ from production's")
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": today_cov["hour"].to_numpy(),
            "target_time": today_cov["target_time"].to_numpy(),
            "y": np.nan,
            "q0.1": q[0],
            "q0.5": q[1],
            "q0.9": q[2],
        }
    )
    seed = shadow.shadow_seed(name, models_dir)
    past = shadow.own_history(tech, day, seed, gen, capacity, own, seed)
    calibrated = conformalize(
        pd.concat([past, today], ignore_index=True),
        shadow.make_calibrator(shadow.CALIBRATOR[tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]
    clip = {"lower": 0.0, "upper": capacity}
    out = prod_rows.copy()
    out["q10"] = interval["conf_lo"].clip(**clip).to_numpy()
    out["q50"] = np.clip(q[1], 0.0, capacity)
    out["q90"] = interval["conf_hi"].clip(**clip).to_numpy()
    out["raw_q10"] = q[0]
    out["raw_q90"] = q[2]
    out["nwp_version"] = fd.nwp_version_of(frame)
    out["model_sha256"] = sha
    out["model_trained_through"] = "zero-shot"
    out["served_by"] = "shadow"
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    for c in names:
        out[c] = today_cov[c].to_numpy(float)
    out["context_nan_hours"] = int(np.isnan(inp["target"]).sum())
    shadow.assert_publishable(f"{name}/{tech}", out)
    return out
