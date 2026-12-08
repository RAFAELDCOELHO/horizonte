#!/usr/bin/env python
"""The night update (H68, docs/results/ons_night_blend.md): our 13:00 D+1 blended with the ONS.

    PYTHONPATH=src:scripts python scripts/forecast_night.py [--date D] [--replay]

Reads only (a) the LOCKED 13:00 logs of D (``data/forecasts/D+1_<D>.parquet`` for the NE,
``data/forecasts/plants/D+1_<D>.parquet`` for the plants), (b) the live copy of the ONS file
of the programming day D+1 (``data/ons_forecast/<D+1>.csv.xz``, ``scripts/archive_ons_forecast.py``)
and (c) the frozen weights (``config/night_blend.toml``) with the NE mapping
(``config/ons_ne_mapping.csv``). Writes ``data/forecasts/night/D+1_<D>.parquet``, write-once:
one row per (series, target hour) with C's q10/q50/q90 (the production calibrator on C's
residuals: the seed ``data/operational/night/seed_<series>.parquet`` plus the earlier night
logs), the weights and the provenance of the ONS file. Nothing in the 13:00 logs is touched.

The calibration history uses the realized ONS hourly generation, which the ONS revises. So
the emission keeps the observations it read (``data/forecasts/inputs/night/<sha>.parquet``,
sibling ``inputs/night`` of the log directory, named by ``replay_inputs.table_sha256`` of its
content, like the seeds of the 13:00 inputs) and the log carries that sha as ``obs_sha256``;
``--replay`` runs from the snapshot, never from the live store, and fails if the file is
missing or its content does not hash to the logged sha.

The same for the calibration seed (``data/operational/night/seed_<series>.parquet``, rewritten
by a refit): a copy named ``inputs/night/seed_<sha>.parquet`` is kept once and the log carries
the per-series ``seed_sha256``; the replay reads the copy, not the seed on disk.

Nothing is invented: no ONS file, a file rewritten after the publication, no 13:00 log, a
day before ``[emission] start`` or after 23:00 BRT, an hour the ONS lacks: no row (and, with
no series left, no file). The exit code is 0 when the log was written, already exists, or
the day is before the start or on or after ``[emission] stop`` (the re-issue stopped by an
abandon rule, 2026-11-23); 1 otherwise (the workflow alerts).
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import night_blend as nb
import numpy as np
import pandas as pd
import replay_inputs as ri
from archive_ons_forecast import read_day
from operational_d1 import CALIBRATOR, assert_publishable, make_calibrator

from data import serving
from data.contracts import FORTALEZA_TZ
from data.io import write_parquet_once
from models.d1 import conformalize

ROOT = Path(__file__).resolve().parents[1]
OUT_SUBDIR = "data/forecasts/night"
SEED_COLUMNS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
OBS_COLUMNS = ["series", "target_time", "y"]
DEADLINE_HOUR = 23  # BRT of D: after it the day has no night update


@dataclass(frozen=True)
class SeriesSpec:
    """One series of the night update: ``plant_id`` is ``None`` for an NE aggregate."""

    id: str
    tech: str
    cap: float
    codes: frozenset[str]
    plant_id: str | None = None


def series_specs(root: Path) -> list[SeriesSpec]:
    """The four series, in priority order, from the repo config (plants with a PDP code, the
    NE mapping, the fixed NE reference capacity)."""
    from data.plants import load_plants
    from evaluation.prospective import reference_capacity

    mapping = pd.read_csv(root / "config/ons_ne_mapping.csv")
    cap = reference_capacity()
    plants = {p.id: p for p in load_plants(root / "config/plants.toml")}
    out = []
    for sid in nb.SERIES:
        if sid in plants:
            p = plants[sid]
            if not p.ons_pdp_code:
                continue
            out.append(
                SeriesSpec(
                    sid, p.tech, float(p.capacity_mw), frozenset({p.ons_pdp_code}), p.id
                )
            )
        else:
            tech = nb.TECH[sid]
            out.append(
                SeriesSpec(
                    sid, tech, float(cap[tech]), frozenset(nb.ne_codes(mapping, tech))
                )
            )
    return out


def realized(specs: list[SeriesSpec], root: Path) -> dict[str, pd.Series]:
    """The realized generation of each series (MW), for the calibration history."""
    from data.plants import load_plant_series, load_plants

    store = pd.read_parquet(root / "data/operational/ons_hourly.parquet").set_index(
        "timestamp"
    )
    plants = {p.id: p for p in load_plants(root / "config/plants.toml")}
    gens = {}
    for s in specs:
        if s.plant_id:
            gens[s.id] = (
                load_plant_series(plants[s.plant_id], root / "data/operational/plants")
                .astype(float)
                .dropna()
            )
        else:
            gens[s.id] = store[f"ne_{s.tech}"].dropna().astype(float)
    return gens


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["issue_date"] = pd.to_datetime(frame["issue_date"]).astype("datetime64[ns]")
    return frame


def p_log(
    spec: SeriesSpec, ne_log: pd.DataFrame | None, plants_log: pd.DataFrame | None
) -> pd.DataFrame | None:
    """The 13:00 rows of ``spec`` (``None`` when its log or its rows are absent)."""
    if spec.plant_id:
        log = (
            None
            if plants_log is None
            else plants_log[plants_log["plant_id"] == spec.plant_id]
        )
    else:
        log = None if ne_log is None else ne_log[ne_log["tech"] == spec.tech]
    if log is None or log.empty:
        return None
    return log.sort_values("hour").reset_index(drop=True)


def own_history(out_dir: Path, spec: SeriesSpec, day: pd.Timestamp) -> pd.DataFrame:
    """The series' rows of the earlier night logs as calibration history (pre-conformal
    quantiles); a stopped-machine hour (``outage_mw`` > 0) stays out, as in production."""
    parts = []
    for path in sorted(out_dir.glob("D+1_*.parquet")):
        if path.name >= f"D+1_{day:%Y-%m-%d}.parquet":
            continue
        log = pd.read_parquet(path)
        log = log[log["series"] == spec.id]
        if "outage_mw" in log:
            log = log[log["outage_mw"].fillna(0) == 0]
        log = log.rename(columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"})
        parts.append(log[SEED_COLUMNS])
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=SEED_COLUMNS)
    )


def build_series(  # noqa: PLR0913
    spec: SeriesSpec,
    day: pd.Timestamp,
    p: pd.DataFrame,
    ons: pd.DataFrame,
    weights: Mapping[int, tuple[float, float, float]],
    seed: pd.DataFrame,
    own: pd.DataFrame,
    gen: pd.Series,
    issued_at: pd.Timestamp,
    obs_sink: list[pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    """C's rows of one series for ``day`` (``None`` unless all 24 hours have O and G).
    ``obs_sink`` collects the observations (series, target_time, y) the calibrator read."""
    rows = pd.DataFrame(
        {
            "issue_date": day,
            "hour": p["hour"].to_numpy(),
            "target_time": p["target_time"].to_numpy(),
            "y": np.nan,
            "q0.1": p["raw_q10"].to_numpy(float),
            "q0.5": p["q50"].to_numpy(float),
            "q0.9": p["raw_q90"].to_numpy(float),
        }
    )
    rows = nb.attach_ons(rows, ons)
    raw = nb.apply_weights(rows, weights, spec.cap)
    if len(raw) != len(p):
        return None
    today = _norm(
        raw[["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]]
    )
    past = _norm(
        pd.concat(
            [_norm(seed)[SEED_COLUMNS], _norm(own)[SEED_COLUMNS]], ignore_index=True
        )
    )
    past = past.drop_duplicates(["issue_date", "hour"], keep="last")
    past = past[past["issue_date"] < day].copy()
    past["y"] = gen.reindex(pd.DatetimeIndex(past["target_time"])).to_numpy()
    past = past.sort_values(["issue_date", "hour"]).reset_index(drop=True)
    if obs_sink is not None:
        obs_sink.append(past.assign(series=spec.id)[OBS_COLUMNS].dropna(subset=["y"]))
    calibrated = conformalize(
        pd.concat([past, today], ignore_index=True),
        make_calibrator(CALIBRATOR[spec.tech]),
    )
    interval = (
        calibrated[calibrated["issue_date"] == day].set_index("hour").loc[raw["hour"]]
    )
    clip = {"lower": 0.0, "upper": spec.cap}
    out = pd.DataFrame(
        {
            "series": spec.id,
            "issue_date": day,
            "issued_at": issued_at,
            "tech": spec.tech,
            "plant_id": spec.plant_id,
            "capacity_mw": spec.cap,
            "hour": raw["hour"].to_numpy(),
            "target_time": raw["target_time"].to_numpy(),
            "p_q10": p["q10"].to_numpy(float),
            "p_q50": p["q50"].to_numpy(float),
            "p_q90": p["q90"].to_numpy(float),
            "o_mw": raw["o"].to_numpy(float),
            "g_mw": raw["g"].to_numpy(float),
            "w_p": raw["w_p"].to_numpy(),
            "w_o": raw["w_o"].to_numpy(),
            "w_g": raw["w_g"].to_numpy(),
            "q10": interval["conf_lo"].clip(**clip).to_numpy(),
            "q50": raw["q0.5"].clip(**clip).to_numpy(),
            "q90": interval["conf_hi"].clip(**clip).to_numpy(),
            "raw_q10": raw["q0.1"].to_numpy(),
            "raw_q90": raw["q0.9"].to_numpy(),
        }
    )
    if "outage_mw" in p:
        out["outage_mw"] = p["outage_mw"].to_numpy()
    if "clearsky_ghi" in p:
        out["clearsky_ghi"] = p["clearsky_ghi"].to_numpy()
    assert_publishable(f"night/{spec.id}", out)
    return out.reset_index(drop=True)


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def warn(msg: str) -> None:
    print(f"::warning::{msg}")


def build_rows(  # noqa: PLR0913
    day: pd.Timestamp,
    root: Path,
    out_dir: Path,
    issued_at: pd.Timestamp,
    *,
    specs: list[SeriesSpec] | None = None,
    gens: Mapping[str, pd.Series] | None = None,
    obs_sink: list[pd.DataFrame] | None = None,
    seeds: Mapping[str, pd.DataFrame] | None = None,
    seed_sink: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """The night log of ``day`` or ``(None, reason)``. Pure of the clock (``issued_at``).
    ``obs_sink`` collects the calibration observations of each series (see build_series).
    ``seeds`` replaces the seeds on disk (a replay); with it, a series it lacks is skipped.
    ``seed_sink`` collects the seed each published series was calibrated on."""
    target = (day + pd.Timedelta(days=1)).date()
    ons_path = root / "data/ons_forecast" / f"{target.isoformat()}.csv.xz"
    if not ons_path.exists():
        return None, "ons_missing"
    meta, wide = read_day(ons_path)
    try:
        modified = pd.Timestamp(parsedate_to_datetime(meta["last_modified"]))
    except (KeyError, TypeError, ValueError):
        return None, "ons_invalid"
    if modified > issued_at or modified >= pd.Timestamp(target, tz=FORTALEZA_TZ):
        return None, "ons_invalid"
    forecasts = root / "data/forecasts"
    ne_path = forecasts / f"D+1_{day:%Y-%m-%d}.parquet"
    pl_path = forecasts / "plants" / f"D+1_{day:%Y-%m-%d}.parquet"
    ne_log, plants_log = _read(ne_path), _read(pl_path)
    served_ne = ne_log
    if (
        ne_log is not None
    ):  # H68 blends P: P's rows, also on a day another recipe served
        ne_log = serving.p_rows(ne_log, ne_path)
    config = nb.load_config(root / "config/night_blend.toml")
    specs = series_specs(root) if specs is None else specs
    gens = realized(specs, root) if gens is None else gens
    parts = []
    for spec in specs:
        p = p_log(spec, ne_log, plants_log)
        if p is None:
            warn(f"night {day:%Y-%m-%d} {spec.id}: no 13:00 log row, series skipped")
            continue
        ons = nb.hourly_from_wide(wide, set(spec.codes), target)
        if seeds is None:
            seed = pd.read_parquet(
                root / f"data/operational/night/seed_{spec.id}.parquet"
            )
        elif spec.id in seeds:
            seed = seeds[spec.id]
        else:
            continue
        rows = build_series(
            spec, day, p, ons, config["weights"][spec.id], seed,
            own_history(out_dir, spec, day), gens[spec.id], issued_at, obs_sink,
        )  # fmt: skip
        if rows is None:
            warn(
                f"night {day:%Y-%m-%d} {spec.id}: the ONS lacks an hour, series skipped"
            )
            continue
        provenance = {
            "p_log_sha256": _sha(
                pl_path
                if spec.plant_id
                else serving.p_source(served_ne, ne_path, spec.tech)
            ),
            "seed_sha256": ri.table_sha256(seed),
        }
        if seed_sink is not None:
            seed_sink[spec.id] = seed
        rows = rows.assign(**provenance)
        parts.append(rows)
    if not parts:
        return None, "no_series"
    out = pd.concat(parts, ignore_index=True)
    out["ons_sha256"] = meta.get("sha256", "")
    out["ons_last_modified"] = meta.get("last_modified", "")
    out["weights_sha256"] = _sha(root / "config/night_blend.toml")
    out["mapping_sha256"] = _sha(root / "config/ons_ne_mapping.csv")
    return out, "ok"


def code_sha() -> str:
    return str(ri.code_sha())


def inputs_dir_of(out_dir: Path) -> Path:
    """Where the observation snapshots go: ``inputs/night`` next to the log directory."""
    return out_dir.parent / "inputs" / "night"


def publish_obs(inputs_dir: Path, sink: list[pd.DataFrame]) -> str:
    """Keep the observations the calibrator read, once, named by their content hash;
    returns the hash (the log's ``obs_sha256``)."""
    obs = pd.concat(sink, ignore_index=True)
    obs["target_time"] = pd.DatetimeIndex(obs["target_time"]).tz_convert(FORTALEZA_TZ)
    obs = obs.drop_duplicates(OBS_COLUMNS[:2])
    obs = obs.sort_values(OBS_COLUMNS[:2]).reset_index(drop=True)
    obs["y"] = obs["y"].astype(float)
    sha = ri.table_sha256(obs)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    write_parquet_once(obs, inputs_dir / f"{sha}.parquet")
    load_obs(inputs_dir, sha)  # what is on disk is what the log will name
    return sha


def publish_seed(inputs_dir: Path, seed: pd.DataFrame) -> None:
    """Keep the seed one series was calibrated on, once, as ``seed_<sha>.parquet``."""
    sha = ri.table_sha256(seed)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    write_parquet_once(seed, inputs_dir / f"seed_{sha}.parquet")
    load_seed(inputs_dir, sha)  # the copy hashes back to what the log will name


def _read_checked(path: Path, sha: str, column: str) -> pd.DataFrame:
    if not path.exists():
        raise ri.SnapshotError(f"night snapshot missing: {path}")
    frame = pd.read_parquet(path)
    if ri.table_sha256(frame) != sha:
        raise ri.SnapshotError(f"{path} does not match the logged {column} {sha[:12]}")
    return frame


def load_seed(inputs_dir: Path, sha: str) -> pd.DataFrame:
    """The seed copy named ``sha``; fails if missing or if its content does not hash to it."""
    return _read_checked(inputs_dir / f"seed_{sha}.parquet", sha, "seed_sha256")


def load_obs(inputs_dir: Path, sha: str) -> dict[str, pd.Series]:
    """The observation snapshot named ``sha``, as one series per log series; fails if the
    file is missing or its content does not hash to ``sha``."""
    obs = _read_checked(inputs_dir / f"{sha}.parquet", sha, "obs_sha256")
    return {
        sid: pd.Series(g["y"].to_numpy(float), index=pd.DatetimeIndex(g["target_time"]))
        for sid, g in obs.groupby("series")
    }


def emit(
    day: pd.Timestamp,
    root: Path = ROOT,
    *,
    out_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    start: date | None = None,
    specs: list[SeriesSpec] | None = None,
    gens: Mapping[str, pd.Series] | None = None,
) -> str:
    """Issue the night update of ``day``; returns the status (see the module docstring)."""
    out_dir = root / OUT_SUBDIR if out_dir is None else out_dir
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    config = nb.load_config(root / "config/night_blend.toml")
    start = config["start"] if start is None else start
    if start is not None and day.date() < start:
        warn(f"night {day:%Y-%m-%d}: before the start {start}, nothing written")
        return "before_start"
    if config["stop"] is not None and day.date() >= config["stop"]:
        warn(
            f"night {day:%Y-%m-%d}: stopped on {config['stop']} (abandoned), nothing written"
        )
        return "stopped"
    path = out_dir / f"D+1_{day:%Y-%m-%d}.parquet"
    if path.exists():
        return "exists"
    deadline = pd.Timestamp(day.date(), tz=FORTALEZA_TZ) + pd.Timedelta(
        hours=DEADLINE_HOUR
    )
    if now >= deadline:
        print(
            f"::error::night {day:%Y-%m-%d}: after {DEADLINE_HOUR}:00 BRT, no update for this day"
        )
        return "late"
    sink: list[pd.DataFrame] = []
    seed_sink: dict[str, pd.DataFrame] = {}
    rows, reason = build_rows(
        day, root, out_dir, now, specs=specs, gens=gens, obs_sink=sink,
        seed_sink=seed_sink,
    )  # fmt: skip
    if rows is None:
        print(f"::warning::night {day:%Y-%m-%d}: not issued ({reason})")
        return reason
    for seed in seed_sink.values():  # the copies first, then the log that names them
        publish_seed(inputs_dir_of(out_dir), seed)
    rows["obs_sha256"] = publish_obs(inputs_dir_of(out_dir), sink)
    rows["code_sha"] = code_sha()
    out_dir.mkdir(parents=True, exist_ok=True)
    return "written" if write_parquet_once(rows, path) else "exists"


def replay(
    day: pd.Timestamp,
    root: Path = ROOT,
    *,
    out_dir: Path | None = None,
    specs: list[SeriesSpec] | None = None,
) -> float:
    """Rebuild the log of ``day`` from its inputs and the log's own clock; returns the largest
    absolute difference of the numeric columns (0.0 = exact). Raises if the series differ.
    The observations and the seeds come from the snapshots the log names, never from the
    live store or the seeds on disk."""
    out_dir = root / OUT_SUBDIR if out_dir is None else out_dir
    logged = pd.read_parquet(out_dir / f"D+1_{day:%Y-%m-%d}.parquet")
    issued_at = pd.Timestamp(logged["issued_at"].iloc[0])
    (sha,) = set(logged["obs_sha256"])
    gens = load_obs(inputs_dir_of(out_dir), sha)
    seeds = {
        sid: load_seed(inputs_dir_of(out_dir), seed_sha)
        for sid, seed_sha in logged.groupby("series")["seed_sha256"].first().items()
    }
    rows, reason = build_rows(
        day, root, out_dir, issued_at, specs=specs, gens=gens, seeds=seeds
    )
    if rows is None:
        raise RuntimeError(f"replay {day:%Y-%m-%d}: inputs unusable ({reason})")
    mine = rows[rows["series"].isin(logged["series"])].reset_index(drop=True)
    if list(mine["series"]) != list(logged["series"]) or list(mine["hour"]) != list(
        logged["hour"]
    ):
        raise RuntimeError("replay: the series or hours differ from the log")
    cols = [c for c in mine.columns if pd.api.types.is_float_dtype(mine[c])]
    return float(
        np.abs(mine[cols].to_numpy(float) - logged[cols].to_numpy(float)).max()
    )


def target_day(now: pd.Timestamp) -> pd.Timestamp:
    """The issue day D: today by the Fortaleza clock from noon on, yesterday before."""
    local = now.tz_convert(FORTALEZA_TZ)
    d = local.date() if local.hour >= 12 else local.date() - timedelta(days=1)
    return pd.Timestamp(d)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="issue day D (default: today, BRT)"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="where the log goes (default: <root>/data/forecasts/night)",
    )
    parser.add_argument(
        "--replay", action="store_true", help="rebuild the existing log and compare"
    )
    parser.add_argument(
        "--ignore-start",
        action="store_true",
        help="emit before [emission] start (tests only)",
    )
    parser.add_argument(
        "--now",
        type=pd.Timestamp,
        help="override the clock (ISO, tz-aware; tests only)",
    )
    args = parser.parse_args(argv)
    day = (
        pd.Timestamp(args.date) if args.date else target_day(pd.Timestamp.now(tz="UTC"))
    )
    if args.replay:
        try:
            gap = replay(day, args.root, out_dir=args.out_dir)
        except ri.SnapshotError as exc:
            print(f"::error::replay {day:%Y-%m-%d}: {exc}")
            return 1
        print(f"replay {day:%Y-%m-%d}: largest difference {gap:.3g}")
        return 0 if gap == 0.0 else 1
    status = emit(
        day, args.root, out_dir=args.out_dir, now=args.now,
        start=date(2000, 1, 1) if args.ignore_start else None,
    )  # fmt: skip
    print(f"night {day:%Y-%m-%d}: {status}")
    return 0 if status in ("written", "exists", "before_start", "stopped") else 1


if __name__ == "__main__":
    sys.exit(main())
