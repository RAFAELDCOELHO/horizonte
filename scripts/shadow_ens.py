#!/usr/bin/env python
"""Input and history of the shadows ``ne_ens`` (docs/results/ne_ifs_ens.md, H76b) and
``ne_ens_mos`` (docs/results/ne_ens_members.md, H90).

``ne_ens`` is the production NE wind recipe plus the 12 columns of the ECMWF IFS ENS
100 m wind (``ens_{mean,p10,p90,sd}_{fortaleza,mossoro,caetite}``), the recipe of arm E
of H76a. The computation is the study's own (``scripts/experiments/ne_ifs_ens.py``:
``member_speeds`` -> ``ens_features``), not a copy; this module adds only what a live
emission and a refit without ``data/raw`` need:

* :func:`fetch_live`: the 00 UTC run of D (and no other) read from the dynamical.org
  Icechunk store at the moment of the emission; ``None`` unless it is complete (51
  members, every lead 27..51 h, the three sites, no NaN). Nothing is filled in, no other
  run is ever used. Needs ``requirements-ens-shadow.txt`` (installed only by the
  shadow's own workflow step; production never imports this module).
* :func:`ens_input` / :class:`WithEns`: the 12 columns of the 24 target hours of D+1 and
  the run they came from, carried next to the production snapshot (which is written
  before this run exists) and recorded in the shadow's log.
* :func:`history`: the features of every issue day for a refit that has no
  ``data/raw/ifs_ens``: the committed history file (``features.parquet``, issue days
  2024-04-01 up to the declaration day, built once from the H76a download by
  ``build-history``) plus the 12 columns of every day of the shadow's own log.

``ne_ens_mos`` is ``ne_ens`` plus the 5 ``mos_*`` columns of H90 (arm EG): the study's
power curve (``scripts/experiments/ne_ens_members.py``: its ``member_winds``,
``fit_curve``, ``curve_members`` and ``mos_stats`` are reused, not copied) applied to
the 51 members of the same run, the three sites of a member together. It reads the same
live run as ``ne_ens`` (one read per emission: :func:`ens_input` keeps the member winds
next to the 12 columns) and its refit needs the member winds of every issue day:
:func:`wind_history` (the committed ``members.parquet``, the rows of the H76a download
at the leads 27..51 h in the stored-run schema, written once by ``build-members``, plus
the ``w_<site>_<member>`` columns of the shadow's own log). The month's curve travels
inside the artifact (``meta["mos_curve"]``, :func:`curve_of`).

    PYTHONPATH=src:scripts python scripts/shadow_ens.py build-history
    PYTHONPATH=src:scripts python scripts/shadow_ens.py build-members
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))

from data.contracts import FORTALEZA_TZ  # noqa: E402

VARIANT = "ne_ens"
MOS_VARIANT = "ne_ens_mos"
FORECAST_DIR = Path("data/forecasts")
HISTORY_PATH = Path("data/operational/ifs_ens/features.parquet")
MEMBERS_PATH = Path("data/operational/ifs_ens/members.parquet")
MEMBERS = 51
LOG_COLS = ["ens_source", "ens_run", "ens_snapshot", "ens_points"]


def _ex():  # noqa: ANN202 -- the study module pulls the experiment harness: import on use
    import ne_ifs_ens

    return ne_ifs_ens


def _mos():  # noqa: ANN202 -- H90's study module (the power curve): import on use
    import ne_ens_members

    return ne_ens_members


def ens_cols() -> list[str]:
    return list(_ex().ENS_COLS)


def mos_cols() -> list[str]:
    return list(_mos().MOS_COLS)


def wind_cols() -> list[str]:
    """``w_<site>_<member>``: the member winds of a target hour, sites in H76's order
    (the ``[site, member]`` layout of ``member_winds``, flattened row-major)."""
    return [f"w_{s}_{m:02d}" for s in _ex().SITES for m in range(MEMBERS)]


@dataclass(frozen=True)
class LiveRun:
    """A complete run as read: ``raw`` has the stored-run schema of H76a (``init_time``
    naive UTC, ``site``, ``lead_h``, ``member``, ``u``, ``v``)."""

    raw: pd.DataFrame
    init: pd.Timestamp
    snapshot: str
    points: dict[str, Any]


@dataclass(frozen=True)
class EnsInput:
    """What the shadow's issue reads: the 12 columns per target hour (``hour`` + 12) and
    where they came from (the log columns :data:`LOG_COLS`)."""

    columns: pd.DataFrame
    source: str
    run: str
    snapshot: str
    points: str
    #: ``[row of columns, site, member]``: the member winds of each target hour (what
    #: ``ne_ens_mos`` passes through the curve); ``None`` from a log without them
    winds: np.ndarray | None = None

    def log_values(self) -> dict[str, str]:
        return dict(
            zip(
                LOG_COLS,
                (self.source, self.run, self.snapshot, self.points),
                strict=True,
            )
        )


class WithEns:
    """The production snapshot (``replay_inputs.Inputs``) plus the shadow's input."""

    def __init__(self, inputs: Any, ens: EnsInput) -> None:  # noqa: ANN401
        self._inputs = inputs
        self.ens = ens

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._inputs, name)


def is_complete(raw: pd.DataFrame) -> bool:
    """51 members x every lead 27..51 h x the three sites, ``u`` and ``v`` finite."""
    ex = _ex()
    r = raw[raw["lead_h"].isin(ex.LEADS)]
    if r.empty or r["member"].nunique() != MEMBERS:
        return False
    full = r.groupby("site").size().reindex(list(ex.SITES))
    if not (full == len(ex.LEADS) * MEMBERS).all():
        return False
    return bool(np.isfinite(r[["u", "v"]].to_numpy(float)).all())


def open_store() -> tuple[Any, str]:
    """``(dataset, snapshot id)`` of the dynamical.org store at this moment."""
    import dynamical_catalog as dc
    import xarray as xr

    repo = dc.get_repository(_ex().DATASET)
    session = repo.readonly_session(branch="main")
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    return ds, str(session.snapshot_id)


def fetch_live(
    day: pd.Timestamp,
    open_dataset: Callable[[], tuple[Any, str]] = open_store,
) -> LiveRun | None:
    """The 00 UTC run of ``day`` as the store has it now; ``None`` if the store does
    not list it or it is not complete. Only that run is read: a later run, whatever the
    store holds, is never touched."""
    ex = _ex()
    ds, snapshot = open_dataset()
    init = pd.Timestamp(day).normalize()
    hit = np.flatnonzero(pd.DatetimeIndex(ds.init_time.values) == init)
    if len(hit) != 1:
        return None
    pts = ex.nearest_points(ds.latitude.values, ds.longitude.values)
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero(
        (lead_h >= ex.FETCH_LEADS_H[0]) & (lead_h <= ex.FETCH_LEADS_H[1])
    )
    raw = ex._read_run(ds, int(hit[0]), pts, leads)
    raw.insert(0, "init_time", init)
    if not is_complete(raw):
        return None
    points = {
        s: {k: v for k, v in p.items() if k not in ("i", "j")} for s, p in pts.items()
    }
    return LiveRun(raw, init, snapshot, points)


def archived_run(path: Path, day: pd.Timestamp) -> LiveRun | None:
    """The 00 UTC run of ``day`` from a stored run file of the H76a download
    (``data/raw/ifs_ens/runs/<D>.parquet``), for a rehearsal of a past emission (never
    for a real one); ``None`` if the file is not that run or not complete."""
    raw = pd.read_parquet(path)
    attrs, raw.attrs = dict(raw.attrs), {}
    init = pd.Timestamp(day).normalize()
    raw = raw[raw["init_time"] == init].reset_index(drop=True)
    if not is_complete(raw):
        return None
    points = attrs.get("points") or {}
    if isinstance(points, str):
        points = json.loads(points)
    return LiveRun(raw, init, str(attrs.get("snapshot_id", "")), points)


def ens_input(live: LiveRun, keys: pd.DataFrame) -> EnsInput:
    """The 12 columns of the ``keys`` rows (``issue_date``, ``hour``, ``target_time``)
    from ``live``: the study's own ``ens_features``, which refuses a run later than
    00 UTC of D and a lead outside 27..51 h; and the member winds of the same rows
    (H90's ``member_winds``, the same checks). NaN anywhere is an error (not issued)."""
    ex = _ex()
    if live.init != pd.Timestamp(keys["issue_date"].iloc[0]).normalize():
        raise ValueError(f"run {live.init} is not the 00 UTC run of the issue day")
    speeds = ex.member_speeds(live.raw)
    cols = ex.ens_features(speeds, keys)
    if cols[ens_cols()].isna().any().any():
        raise ValueError("the run gives NaN columns: not issued")
    winds = _mos().member_winds(speeds, keys)
    if not np.isfinite(winds).all():
        raise ValueError("the run gives NaN member winds: not issued")
    return EnsInput(
        cols[["hour", *ens_cols()]].reset_index(drop=True),
        f"dynamical.org:{ex.DATASET}",
        f"{live.init:%Y-%m-%dT%H:%M}Z",
        live.snapshot,
        json.dumps(live.points, sort_keys=True),
        winds,
    )


def ens_from_log(logged: pd.DataFrame) -> EnsInput:
    """The shadow's input as its log recorded it (a replay never fetches); the member
    winds only from a log that carries them (``ne_ens_mos``'s)."""
    first = logged.iloc[0]
    wc = wind_cols()
    winds = (
        logged[wc].to_numpy(float).reshape(len(logged), len(_ex().SITES), MEMBERS)
        if set(wc) <= set(logged.columns)
        else None
    )
    return EnsInput(
        logged[["hour", *ens_cols()]].reset_index(drop=True),
        *(str(first[c]) for c in LOG_COLS),
        winds=winds,
    )


def curve_of(model: Any) -> Any:  # noqa: ANN401 -- D1QuantileModel in, lgb.Booster out
    """The month's power curve that ``ne_ens_mos``'s artifact carries
    (``meta["mos_curve"]``, the LightGBM model text)."""
    import lightgbm as lgb

    return lgb.Booster(model_str=model.meta["mos_curve"])


def mos_frame(curve: Any, winds: np.ndarray, hour: np.ndarray) -> pd.DataFrame:  # noqa: ANN401
    """The 5 ``mos_*`` columns of the rows ``winds[row, site, member]`` at the target
    ``hour``: the study's ``curve_members`` then ``mos_stats``."""
    mos = _mos()
    stats = mos.mos_stats(mos.curve_members(curve, winds, np.asarray(hour)))
    return pd.DataFrame(stats, columns=mos_cols())


def fit_month_curve(frame: pd.DataFrame, wind: np.ndarray, month: pd.Timestamp) -> Any:  # noqa: ANN401
    """The curve ``ne_ens_members.month_columns`` gives month M's own rows: fitted on
    every fit row of M (production's training rows of M, issue day >=
    ``NWP_TRAIN_START`` and target <= ``obs_cutoff(M)``, with ``y`` finite, ``scale`` >
    0 and the 3 x 51 winds finite). The selection is the study's; a test pins that the
    columns this curve gives M's rows equal ``month_columns``' with difference 0."""
    from operational_d1 import NWP_TRAIN_START

    from data.operational import obs_cutoff

    issue = frame["issue_date"]
    train = (
        (issue >= NWP_TRAIN_START) & (frame["target_time"] <= obs_cutoff(month))
    ).to_numpy()
    y = frame["y"].to_numpy(float)
    scale = frame["scale"].to_numpy(float)
    fit = train & np.isfinite(wind).all(axis=(1, 2)) & np.isfinite(y) & (scale > 0)
    if not fit.any():
        raise ValueError(f"no fit rows for the curve of {month:%Y-%m}")
    hour = frame["hour"].to_numpy(int)
    return _mos().fit_curve(wind[fit], hour[fit], y[fit] / scale[fit])


def history(
    root: Path = FORECAST_DIR,
    path: Path = HISTORY_PATH,
    variants: tuple[str, ...] = (VARIANT,),
) -> pd.DataFrame:
    """``issue_date``, ``hour`` and the 12 columns of every issue day known without
    ``data/raw``: the committed history file, then the logs of ``variants`` (which win;
    ``ne_ens_mos`` logs the same 12 columns of the same run)."""
    cols = ens_cols()
    parts = [pd.read_parquet(path)[["issue_date", "hour", *cols]]]
    for name in variants:
        for f in sorted((Path(root) / "shadow" / name).glob("D+1_*.parquet")):
            parts.append(pd.read_parquet(f)[["issue_date", "hour", *cols]])
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates(["issue_date", "hour"], keep="last").reset_index(
        drop=True
    )


def wind_history(
    frame: pd.DataFrame,
    root: Path = FORECAST_DIR,
    path: Path = MEMBERS_PATH,
) -> np.ndarray:
    """``[row of frame, site, member]``: the member winds known without ``data/raw``,
    the committed ``members.parquet`` through the study's ``member_speeds`` and
    ``member_winds`` exactly as H90 read them (a row whose run is absent or has a hole
    at its leads stays NaN), then the ``w_*`` columns of ``ne_ens_mos``'s own logs,
    which win."""
    ex, mos = _ex(), _mos()
    wind = mos.member_winds(ex.member_speeds(pd.read_parquet(path)), frame)
    keys = pd.MultiIndex.from_frame(frame[["issue_date", "hour"]])
    wc = wind_cols()
    for f in sorted((Path(root) / "shadow" / MOS_VARIANT).glob("D+1_*.parquet")):
        logged = pd.read_parquet(f)
        logged["issue_date"] = logged["issue_date"].astype(frame["issue_date"].dtype)
        pos = keys.get_indexer(pd.MultiIndex.from_frame(logged[["issue_date", "hour"]]))
        ok = pos >= 0
        vals = logged[wc].to_numpy(float).reshape(len(logged), len(ex.SITES), MEMBERS)
        wind[pos[ok]] = vals[ok]
    return wind


def build_history(
    last_day: pd.Timestamp | None = None, out: Path = HISTORY_PATH
) -> pd.DataFrame:
    """The history file from the H76a download (``data/raw/ifs_ens/runs``), every issue
    day with a complete run, written once (never rewritten: the history that trained an
    artifact stays)."""
    ex = _ex()
    raw, _ = ex.load_raw()
    speeds = ex.member_speeds(raw)
    days = sorted(
        d for d, arr in speeds.items() if np.isfinite(arr).all()
    )  # a run with a hole is a missing run (NaN columns), as in H76a
    if last_day is not None:
        days = [d for d in days if d <= last_day]
    keys = pd.DataFrame(
        [
            (d, h, (d + pd.Timedelta(days=1, hours=h)).tz_localize(FORTALEZA_TZ))
            for d in days
            for h in range(24)
        ],
        columns=["issue_date", "hour", "target_time"],
    )
    res = ex.ens_features(speeds, keys)
    res["issue_date"] = res["issue_date"].astype("datetime64[us]")
    if Path(out).exists():
        raise SystemExit(f"{out} exists: the history is written once")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    return res


def build_members(
    last_day: pd.Timestamp | None = None, out: Path = MEMBERS_PATH
) -> pd.DataFrame:
    """The member-wind history from the H76a download (``data/raw/ifs_ens/runs``): the
    stored rows of the leads the features read (27..51 h) and of the three sites, ``u``
    and ``v`` as stored, so that ``member_speeds`` gives back exactly what H90 read.
    Written once."""
    ex = _ex()
    raw, _ = ex.load_raw()
    res = raw[raw["lead_h"].isin(ex.LEADS) & raw["site"].isin(list(ex.SITES))]
    if last_day is not None:
        res = res[res["init_time"] <= last_day]
    res = res.sort_values(["init_time", "site", "lead_h", "member"]).reset_index(
        drop=True
    )
    if Path(out).exists():
        raise SystemExit(f"{out} exists: the history is written once")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("build-history", help="write data/operational/ifs_ens/")
    build.add_argument("--last-day", type=pd.Timestamp, default=None)
    members = sub.add_parser("build-members", help="write the member-wind history")
    members.add_argument("--last-day", type=pd.Timestamp, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "build-history":
        res = build_history(args.last_day)
        print(
            f"{HISTORY_PATH}: {len(res)} rows, issue days "
            f"{res['issue_date'].min():%Y-%m-%d}..{res['issue_date'].max():%Y-%m-%d}"
        )
    if args.cmd == "build-members":
        res = build_members(args.last_day)
        print(
            f"{MEMBERS_PATH}: {len(res)} rows, runs "
            f"{res['init_time'].min():%Y-%m-%d}..{res['init_time'].max():%Y-%m-%d}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
