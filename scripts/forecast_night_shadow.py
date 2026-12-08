#!/usr/bin/env python
"""The night shadow NA (H128, docs/results/ne_points_night.md): the NE wind night update with
the weights refit on the served 13:00 input (ne_points) instead of P, next to the served night.

    PYTHONPATH=src:scripts python scripts/forecast_night_shadow.py [--date D] [--replay]

The pieces and rules of ``scripts/forecast_night.py`` (the served night, which this never
touches and which is issued first, by its own step): reads (a) the locked ne_points log of D
(``data/forecasts/shadow/ne_points/D+1_<D>.parquet``, the eol rows: the rows the 13:00 serves
from 2026-11-04 on, kept there on every day the shadow issued), (b) the live ONS file of D+1
and (c) ``config/night_shadow.toml`` (FROZEN["NA"], the start). Writes
``data/forecasts/night/shadow/h128_na/D+1_<D>.parquet`` write-once, the served night's columns
plus ``variant`` and ``input`` (``p_*`` and ``p_log_sha256`` are the input's, A). Calibrated by
the production calibrator on its own seed (``seed_ne_eol_h128_na.parquet``) plus its own
earlier logs; the observation and seed snapshots go to the served night's content-addressed
``data/forecasts/inputs/night`` and ``--replay`` reads them by sha, as the served night does.

Nothing is invented: no ne_points log, no ONS file or one rewritten after the publication, a
day before ``[emission] start`` or after 23:00 BRT, an hour the ONS lacks, an input issued
after the night's clock: no file. The exit
code is 0 when the log was written, already exists, or the day is before the start or on
or after ``[emission] stop`` (stopped with the served night, 2026-11-23); 1 otherwise. Never an input of the served
night, the site or the scoreboards.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import sys
import tomllib
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path

import forecast_night as fn
import night_blend as nb
import numpy as np
import pandas as pd
import replay_inputs as ri
from archive_ons_forecast import read_day

from data.contracts import FORTALEZA_TZ
from data.io import write_parquet_once

ROOT = fn.ROOT
NAME = "h128_na"
OUT_SUBDIR = f"{fn.OUT_SUBDIR}/shadow/{NAME}"
CONFIG = "config/night_shadow.toml"


def load_config(root: Path) -> dict:
    raw = tomllib.loads((root / CONFIG).read_text(encoding="utf-8"))
    start, stop = (raw.get("emission", {}).get(k) for k in ("start", "stop"))
    return {
        "weights": {
            int(k[1:]): tuple(float(x) for x in v) for k, v in raw["weights"].items()
        },
        "start": date.fromisoformat(start) if start else None,
        "stop": date.fromisoformat(stop) if stop else None,  # first day NOT issued
        **{k: raw["meta"][k] for k in ("series", "input", "seed")},
    }


def ons_day(
    root: Path, day: pd.Timestamp, issued_at: pd.Timestamp
) -> tuple[dict, pd.DataFrame] | str:
    """The ONS file of D+1 under the served night's rules, or the reason it is unusable."""
    target = (day + pd.Timedelta(days=1)).date()
    path = root / "data/ons_forecast" / f"{target.isoformat()}.csv.xz"
    if not path.exists():
        return "ons_missing"
    meta, wide = read_day(path)
    try:
        modified = pd.Timestamp(parsedate_to_datetime(meta["last_modified"]))
    except (KeyError, TypeError, ValueError):
        return "ons_invalid"
    if modified > issued_at or modified >= pd.Timestamp(target, tz=FORTALEZA_TZ):
        return "ons_invalid"
    return meta, wide


def input_path(root: Path, day: pd.Timestamp, name: str) -> Path:
    return root / "data/forecasts/shadow" / name / f"D+1_{day:%Y-%m-%d}.parquet"


def build_rows(  # noqa: PLR0913
    day: pd.Timestamp,
    root: Path,
    out_dir: Path,
    issued_at: pd.Timestamp,
    seed: pd.DataFrame,
    gen: pd.Series,
    *,
    spec: fn.SeriesSpec | None = None,
    obs_sink: list[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """NA's night log of ``day`` or ``(None, reason)``. Pure of the clock (``issued_at``)."""
    cfg = load_config(root)
    ons = ons_day(root, day, issued_at)
    if isinstance(ons, str):
        return None, ons
    meta, wide = ons
    spec = spec or next(s for s in fn.series_specs(root) if s.id == cfg["series"])
    a_path = input_path(root, day, cfg["input"])
    a = fn.p_log(spec, pd.read_parquet(a_path), None) if a_path.exists() else None
    if a is None:
        return None, "input_missing"
    stamps = pd.to_datetime(a["issued_at"])  # max() skips NaT: a row with none is late
    if stamps.isna().any() or stamps.max() > issued_at:  # A issued after this clock
        return None, "input_late"
    target = (day + pd.Timedelta(days=1)).date()
    rows = fn.build_series(
        spec, day, a, nb.hourly_from_wide(wide, set(spec.codes), target),
        cfg["weights"], seed, fn.own_history(out_dir, spec, day), gen, issued_at,
        obs_sink,
    )  # fmt: skip
    if rows is None:
        return None, "ons_hour_missing"
    return rows.assign(
        p_log_sha256=fn._sha(a_path),  # noqa: SLF001
        seed_sha256=ri.table_sha256(seed),
        ons_sha256=meta.get("sha256", ""),
        ons_last_modified=meta.get("last_modified", ""),
        weights_sha256=fn._sha(root / CONFIG),  # noqa: SLF001
        mapping_sha256=fn._sha(root / "config/ons_ne_mapping.csv"),  # noqa: SLF001
        variant=NAME,
        input=cfg["input"],
    ), "ok"


def inputs_dir(out_dir: Path) -> Path:
    """Where the snapshots go: the served night's ``inputs/night`` for the default
    ``night/shadow/<name>`` (content-addressed: sharing it is safe)."""
    return fn.inputs_dir_of(out_dir.parents[1])


def emit(
    day: pd.Timestamp,
    root: Path = ROOT,
    *,
    out_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    start: date | None = None,
    spec: fn.SeriesSpec | None = None,
    gen: pd.Series | None = None,
) -> str:
    """Issue NA's night log of ``day``; returns the status (see the module docstring)."""
    out_dir = root / OUT_SUBDIR if out_dir is None else out_dir
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    cfg = load_config(root)
    start = cfg["start"] if start is None else start
    if start is not None and day.date() < start:
        fn.warn(f"night shadow {NAME} {day:%Y-%m-%d}: before the start {start}")
        return "before_start"
    if cfg["stop"] is not None and day.date() >= cfg["stop"]:
        fn.warn(f"night shadow {NAME} {day:%Y-%m-%d}: stopped on {cfg['stop']}")
        return "stopped"
    path = out_dir / f"D+1_{day:%Y-%m-%d}.parquet"
    if path.exists():
        return "exists"
    deadline = pd.Timestamp(day.date(), tz=FORTALEZA_TZ) + pd.Timedelta(
        hours=fn.DEADLINE_HOUR
    )
    if now >= deadline:
        fn.warn(f"night shadow {NAME} {day:%Y-%m-%d}: after the deadline")
        return "late"
    spec = spec or next(s for s in fn.series_specs(root) if s.id == cfg["series"])
    gen = fn.realized([spec], root)[spec.id] if gen is None else gen
    seed = pd.read_parquet(root / cfg["seed"])
    sink: list[pd.DataFrame] = []
    rows, reason = build_rows(
        day, root, out_dir, now, seed, gen, spec=spec, obs_sink=sink
    )
    if rows is None:
        fn.warn(f"night shadow {NAME} {day:%Y-%m-%d}: not issued ({reason})")
        return reason
    fn.publish_seed(inputs_dir(out_dir), seed)  # the copies first, then the log
    rows["obs_sha256"] = fn.publish_obs(inputs_dir(out_dir), sink)
    rows["code_sha"] = fn.code_sha()
    out_dir.mkdir(parents=True, exist_ok=True)
    return "written" if write_parquet_once(rows, path) else "exists"


def replay(
    day: pd.Timestamp,
    root: Path = ROOT,
    *,
    out_dir: Path | None = None,
    spec: fn.SeriesSpec | None = None,
) -> float:
    """Rebuild the log of ``day`` from the snapshots it names and its own clock; returns
    the largest absolute difference of the numeric columns (0.0 = exact)."""
    out_dir = root / OUT_SUBDIR if out_dir is None else out_dir
    logged = pd.read_parquet(out_dir / f"D+1_{day:%Y-%m-%d}.parquet")
    (obs_sha,) = set(logged["obs_sha256"])
    (seed_sha,) = set(logged["seed_sha256"])
    (series,) = set(logged["series"])
    rows, reason = build_rows(
        day, root, out_dir, pd.Timestamp(logged["issued_at"].iloc[0]),
        fn.load_seed(inputs_dir(out_dir), seed_sha),
        fn.load_obs(inputs_dir(out_dir), obs_sha)[series], spec=spec,
    )  # fmt: skip
    if rows is None:
        raise RuntimeError(f"replay {day:%Y-%m-%d}: inputs unusable ({reason})")
    if list(rows["hour"]) != list(logged["hour"]):
        raise RuntimeError("replay: the hours differ from the log")
    cols = [c for c in rows.columns if pd.api.types.is_float_dtype(rows[c])]
    return float(
        np.abs(rows[cols].to_numpy(float) - logged[cols].to_numpy(float)).max()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="issue day D (default: today, BRT)"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, help=f"default: <root>/{OUT_SUBDIR}")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--ignore-start", action="store_true", help="tests only")
    parser.add_argument("--now", type=pd.Timestamp, help="tz-aware; tests only")
    args = parser.parse_args(argv)
    day = (
        pd.Timestamp(args.date)
        if args.date
        else fn.target_day(pd.Timestamp.now(tz="UTC"))
    )
    if args.replay:
        try:
            gap = replay(day, args.root, out_dir=args.out_dir)
        except ri.SnapshotError as exc:
            print(f"::error::replay {NAME} {day:%Y-%m-%d}: {exc}")
            return 1
        print(f"replay {NAME} {day:%Y-%m-%d}: largest difference {gap:.3g}")
        return 0 if gap == 0.0 else 1
    status = emit(
        day, args.root, out_dir=args.out_dir, now=args.now,
        start=date(2000, 1, 1) if args.ignore_start else None,
    )  # fmt: skip
    print(f"night shadow {NAME} {day:%Y-%m-%d}: {status}")
    return 0 if status in ("written", "exists", "before_start", "stopped") else 1


if __name__ == "__main__":
    sys.exit(main())
