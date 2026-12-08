#!/usr/bin/env python
"""``data/forecasts/MANIFEST.sha256``: the sha256 of every locked forecast-log file.

The logs are write-once. The manifest makes that checkable after the fact: a test
(``tests/scripts/test_forecast_manifest.py``, run by CI) fails if a listed file's
bytes change, if a listed file vanishes, or if a log file is not listed.

Listed: ``D+1_*.parquet``, ``plants/D+1_*.parquet``, ``shadow/<variant>/D+1_*.parquet``
(the shadow variants, scripts/shadow.py), ``night/D+1_*.parquet`` (the night
update, scripts/forecast_night.py, archive-ensembles.yml),
``night/shadow/<name>/D+1_*.parquet`` (the night shadows, forecast_night_shadow.py),
``plants/morning/morning_*.parquet`` (the 6:30 update, forecast-morning.yml),
``plants/week/week_*.parquet`` (the D+2..D+6 outlook, issued by forecast-daily.yml),
``shadow/<name>/week_*.parquet`` and ``shadow/<name>/inputs/*.parquet`` (the week shadow
sol_week and its IFS record, scripts/shadow_week.py),
``plants/inputs/week_nwp_*.parquet``
(the full week NWP that shadow reads)
and ``inputs/*.parquet`` (the input snapshots and their ONS base files). The morning
and week logs are write-once (``write_parquet_once``; in git history they were only
ever added), so unlike the per-plant D+1 log they never accept an append. Format of
``sha256sum``; paths are relative to ``data/forecasts``, so
``cd data/forecasts && shasum -a 256 -c MANIFEST.sha256``.

    python scripts/ops/update_manifest.py            # list the new files (workflows)
    python scripts/ops/update_manifest.py --check    # verify only, change nothing

Updating only ever *adds* lines. The one change of a listed file it accepts is a
per-plant log to which a plant was appended after the day's issue
(``forecast_plants.run`` keeps every old row unchanged): the file in ``git HEAD`` must
be the one the manifest hashes and all its rows must be unchanged in the new file.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

ROOT = Path("data/forecasts")
MANIFEST_NAME = "MANIFEST.sha256"
LOG_GLOBS = (
    "D+1_*.parquet",
    "plants/D+1_*.parquet",
    "plants/morning/morning_*.parquet",
    "plants/week/week_*.parquet",
    "shadow/*/D+1_*.parquet",
    "shadow/*/week_*.parquet",  # the week shadow sol_week (H142)
    "shadow/*/inputs/*.parquet",  # its record-only IFS D+5..D+6
    "plants/inputs/week_nwp_*.parquet",  # the full week NWP it reads (plants_week)
    "night/D+1_*.parquet",
    "night/shadow/*/D+1_*.parquet",
    "inputs/*.parquet",
)
APPENDABLE = ("plants/D+1_",)
APPEND_KEY = ["plant_id", "hour"]


class ManifestError(RuntimeError):
    """A locked log file changed, vanished, or cannot be listed."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of every log file under ``root``."""
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for pattern in LOG_GLOBS
        for p in sorted(root.glob(pattern))
    }


def read_manifest(path: Path) -> dict[str, str]:
    listed: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            digest, _, rel = line.partition("  ")
            if len(digest) != 64 or not rel:
                raise ManifestError(f"{path}: malformed line {line!r}")
            listed[rel] = digest
    return listed


def write_manifest(path: Path, listed: dict[str, str]) -> None:
    text = "".join(f"{listed[rel]}  {rel}\n" for rel in sorted(listed))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def verify(root: Path) -> list[str]:
    """Everything wrong between the manifest and the files (``[]`` = consistent)."""
    listed = read_manifest(root / MANIFEST_NAME)
    now = scan(root)
    problems = [
        f"{rel}: listed but missing" for rel in sorted(listed.keys() - now.keys())
    ]
    problems += [
        f"{rel}: bytes changed since they were listed"
        for rel in sorted(listed.keys() & now.keys())
        if listed[rel] != now[rel]
    ]
    problems += [
        f"{rel}: log file not listed" for rel in sorted(now.keys() - listed.keys())
    ]
    return problems


def git_head_bytes(root: Path, rel: str) -> bytes | None:
    """``rel`` as committed in HEAD, or ``None``."""
    try:
        out = subprocess.run(  # noqa: S603 -- fixed argv
            ["git", "-C", str(root), "show", f"HEAD:./{rel}"],  # noqa: S607
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def _only_appended(old: bytes, new: Path) -> None:
    """Every row of ``old`` is in ``new`` with identical values (else ManifestError)."""
    before = pd.read_parquet(io.BytesIO(old)).set_index(APPEND_KEY)
    after = pd.read_parquet(new).set_index(APPEND_KEY)
    try:
        mine = after.loc[before.index, before.columns]
        pd.testing.assert_frame_equal(mine, before, check_dtype=False, check_exact=True)
    except (KeyError, AssertionError) as exc:
        raise ManifestError(
            f"{new.name}: a locked row changed or went missing "
            f"({str(exc).splitlines()[0]})"
        ) from exc


def update(
    root: Path,
    read_old: Callable[[Path, str], bytes | None] = git_head_bytes,
) -> list[str]:
    """Add the new log files to the manifest; returns the lines added or re-hashed.
    Raises :class:`ManifestError` (and writes nothing) on any other difference."""
    manifest = root / MANIFEST_NAME
    listed = read_manifest(manifest)
    now = scan(root)
    changed = []
    for rel in sorted(listed.keys() - now.keys()):
        raise ManifestError(
            f"{rel}: listed but missing -- a locked log file was removed"
        )
    for rel, digest in now.items():
        if rel not in listed:
            listed[rel] = digest
            changed.append(rel)
        elif listed[rel] != digest:
            old = read_old(root, rel) if rel.startswith(APPENDABLE) else None
            if (
                old is None
                or hashlib.sha256(old).hexdigest() != read_manifest(manifest)[rel]
            ):
                raise ManifestError(
                    f"{rel}: bytes changed since they were listed and this is not "
                    "an append to the day's per-plant log"
                )
            _only_appended(old, root / rel)
            listed[rel] = digest
            changed.append(rel)
    if changed:
        write_manifest(manifest, listed)
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true", help="verify, change nothing")
    args = parser.parse_args(argv)
    try:
        if args.check:
            problems = verify(args.root)
            for line in problems:
                print(f"::error::{line}")
            return 1 if problems else 0
        added = update(args.root)
    except ManifestError as exc:
        print(f"::error::MANIFEST.sha256: {exc}")
        return 1
    print(f"MANIFEST.sha256: {len(added)} line(s) added or re-hashed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
