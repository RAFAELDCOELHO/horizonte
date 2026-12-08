#!/usr/bin/env python
"""H126 (docs/results/ne_chronos_shadow.md): write the two tables the ``ne_chronos_c9``
shadow reads, once, before its ``start``.

* ``<models>/shadow/eol_chronos_c9_seed.parquet``: the calibration seed, H123's raw C9
  walk-forward quantiles (the cache, checked by sha256), issue days before ``start``.
* ``<models>/shadow/eol_chronos_c9_cov.parquet``: the covariate history, the 9 index
  features per (issue day, hour): H50's frame from the committed NWP archive for issues
  up to 2026-10-17, then each locked snapshot of 2026-10-18 on re-run through the
  shadow's own issue path. A day with no snapshot or no points is absent (NaN).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_chronos_shadow_seed.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import replay_inputs as ri
import shadow
import shadow_chronos as sc

logger = logging.getLogger("ne_chronos_shadow_seed")

ROOT = Path(__file__).resolve().parents[2]
C9_CACHE = ROOT / "data/processed/ne_tsfm_chronos2/C9_8920ba36bed4.parquet"
C9_SHA = "cf0742105ea222ebb16473239a1a65a4e22032addc6a509920e2ba072f7ff10a"
INPUTS = ROOT / "data/forecasts/inputs"
ARCHIVE_LAST = pd.Timestamp("2026-10-17")  # issues up to here from the archive
TZ = "-03:00"


def start_of() -> pd.Timestamp:
    (v,) = [v for v in shadow.load_registry() if v.name == sc.NAME]
    return v.start


def calib_seed(start: pd.Timestamp) -> pd.DataFrame:
    if hashlib.sha256(C9_CACHE.read_bytes()).hexdigest() != C9_SHA:
        raise SystemExit(f"{C9_CACHE} is not H123's C9 cache (sha256)")
    raw = pd.read_parquet(C9_CACHE)
    raw = raw[raw["issue_date"] < start].copy()
    raw["target_time"] = (
        raw["issue_date"]
        + pd.Timedelta(days=1)
        + pd.to_timedelta(raw["hour"], unit="h")
    ).dt.tz_localize(TZ)
    return raw[shadow.HISTORY_COLS].reset_index(drop=True)


def archive_rows(names: list[str], gen: pd.Series) -> tuple[pd.DataFrame, dict]:
    """H50's frame (``ne_wind_union.points_frame``, step by step) from the committed
    archive, with ``gen`` = the latest snapshot's series so that the issues after the
    local ONS raw (2026-10-12..17) get their rows too; checked equal to the frame H123
    ran on where both exist."""
    import ne_wind_union as union
    from multi_nwp_extend import read_cache
    from ne_nwp_points import EXTRA_MODELS, build_points_frame, read_index
    from operational_d1 import NWP_TRAIN_START, drop_nwp_gaps

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import NWP_MODEL

    settings = Settings()
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    frame, _, feats_a = build_points_frame(settings, gen, nwp, extra, read_index())
    frame, _ = drop_nwp_gaps(frame, feats_a, label="ne_chronos_c9_cov")
    keep = (frame["issue_date"] >= NWP_TRAIN_START) & (
        frame["issue_date"] <= ARCHIVE_LAST
    )
    rows = frame.loc[keep, ["issue_date", "hour", "target_time", *names]]
    ref, _, _, _ = union.points_frame()
    both = rows.merge(ref[["issue_date", "hour", *names]], on=["issue_date", "hour"])
    worst = max(
        float(np.nanmax(np.abs(both[c + "_x"] - both[c + "_y"]))) for c in names
    )
    same_nan = all(
        (both[c + "_x"].isna() == both[c + "_y"].isna()).all() for c in names
    )
    if len(both) != len(ref) or worst != 0.0 or not same_nan:
        raise SystemExit(
            f"the archive rows differ from H123's frame ({len(both)}, {worst})"
        )
    return rows.reset_index(drop=True), {"overlap": len(both), "max_abs": worst}


def snapshot_rows(start: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
    parts, status = [], {}
    for day in pd.date_range(
        ARCHIVE_LAST + pd.Timedelta(days=1), start - pd.Timedelta(days=1)
    ):
        path = INPUTS / f"{day:%Y-%m-%d}_ne.parquet"
        if not path.exists():
            status[f"{day:%Y-%m-%d}"] = "no snapshot"
            continue
        inputs = ri.load(path)
        gen = inputs.series["ne_eol"].dropna()
        try:
            rows, _ = sc.issue_cov_rows("eol", day, gen, inputs)
        except RuntimeError as exc:
            status[f"{day:%Y-%m-%d}"] = f"absent: {exc}"
            continue
        parts.append(rows)
        status[f"{day:%Y-%m-%d}"] = "ok"
    return pd.concat(parts, ignore_index=True), status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--force", action="store_true", help="overwrite the two tables")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    out = ROOT / shadow.MODELS_DIR / shadow.SHADOW_MODEL_DIR
    seed_path = out / f"{shadow.SHADOW_ARTIFACT[sc.NAME]}_seed.parquet"
    cov_path = out / sc.COV_TABLE
    if not args.force and (seed_path.exists() or cov_path.exists()):
        raise SystemExit(f"{seed_path.name} / {cov_path.name} exist (use --force)")
    start = start_of()
    names = sc.cov_names()
    seed = calib_seed(start)
    latest = max(INPUTS.glob("*_ne.parquet"))
    if pd.Timestamp(latest.name[:10]) >= start:
        raise SystemExit(f"{latest.name} is on/after the start: build before it")
    arch, check = archive_rows(names, ri.load(latest).series["ne_eol"].dropna())
    snap, status = snapshot_rows(start)
    cov = pd.concat([arch, snap], ignore_index=True)
    if (
        cov.duplicated(["issue_date", "hour"]).any()
        or not sc.cov_series(cov, names).index.is_unique
    ):
        raise SystemExit("two covariate rows for one (issue, hour) or one target hour")
    if not np.isfinite(cov[names].to_numpy(float)).all():
        raise SystemExit("a NaN in the covariate table (rows with holes are left out)")
    seed.to_parquet(seed_path, index=False)
    cov.to_parquet(cov_path, index=False)
    for p in (seed_path, cov_path):
        logger.info("%s sha256 %s", p.name, hashlib.sha256(p.read_bytes()).hexdigest())
    logger.info(
        "seed %d rows, issues %s..%s",
        len(seed),
        seed["issue_date"].min().date(),
        seed["issue_date"].max().date(),
    )
    logger.info(
        "cov archive %d rows (issues %s..%s, gen of %s, = H123's frame on %d rows, "
        "max |d| %s); snapshots %s",
        len(arch), arch["issue_date"].min().date(), arch["issue_date"].max().date(),
        latest.name, check["overlap"], check["max_abs"], status,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
