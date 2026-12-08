"""Parquet IO for canonical records and deterministic snapshot ids.

Parquet (via pyarrow) preserves tz-aware timestamps, so the UTC-3 domain rule
survives a write/read round-trip. ``snapshot_id`` mirrors the MLE artifact-naming
pattern: a stable hash of the inputs that produced a dataset, for reproducibility.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from data.contracts import CanonicalRecord


def canonical_columns() -> list[str]:
    """Ordered canonical column names, derived from the contract."""
    return list(CanonicalRecord.model_fields)


def records_to_frame(records: Iterable[CanonicalRecord]) -> pd.DataFrame:
    """Convert canonical records to a DataFrame with stable column order."""
    rows = [record.model_dump() for record in records]
    return pd.DataFrame(rows, columns=canonical_columns())


def write_parquet(frame: pd.DataFrame, path: Path | str) -> Path:
    """Write a DataFrame to parquet, creating parent directories as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, engine="pyarrow", index=False)
    return target


def _unique_tmp(target: Path) -> Path:
    """Create an empty unique temp file next to ``target`` (same filesystem)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(name)
    mask = os.umask(0)
    os.umask(mask)
    # mkstemp makes 0600 and link/replace keep it: give the file the usual mode
    os.chmod(tmp, 0o666 & ~mask)
    return tmp


def _write_unique_tmp(
    frame: pd.DataFrame, target: Path, index: bool | None = False
) -> Path:
    """Write ``frame`` to a unique temp file next to ``target`` (same filesystem)."""
    tmp = _unique_tmp(target)
    try:
        frame.to_parquet(tmp, engine="pyarrow", index=index)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_parquet_atomic(
    frame: pd.DataFrame, path: Path | str, index: bool | None = False
) -> Path:
    """Write ``frame`` to ``path``, replacing it atomically.

    The temp file is unique per call, so concurrent writers never share it and a
    reader never sees a half-written file. The last writer wins. ``index`` is
    passed to ``to_parquet`` (``None`` keeps the pandas default for writers that
    used to call ``frame.to_parquet(path)``).
    """
    target = Path(path)
    tmp = _write_unique_tmp(frame, target, index)
    os.replace(tmp, target)
    return target


def write_bytes_atomic(path: Path | str, data: bytes) -> Path:
    """Write ``data`` to ``path``, replacing it atomically (same pattern as parquet)."""
    target = Path(path)
    tmp = _unique_tmp(target)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def write_text_atomic(path: Path | str, text: str, encoding: str | None = None) -> Path:
    """Write ``text`` to ``path``, replacing it atomically.

    Same bytes as ``Path.write_text(text, encoding=encoding)``; a crash mid-write
    leaves the old file, never half of the new one.
    """
    target = Path(path)
    tmp = _unique_tmp(target)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def write_parquet_once(frame: pd.DataFrame, path: Path | str) -> bool:
    """Write ``frame`` only if ``path`` does not exist; never overwrites.

    Locked forecasts rely on this: a re-run for the same issue date is a no-op.
    The file appears complete and atomically (unique temp + hard link, which fails
    if the target exists), so two concurrent runs cannot clobber each other.
    Returns True when written, False when the file already existed.
    """
    target = Path(path)
    if target.exists():
        return False
    tmp = _write_unique_tmp(frame, target)
    try:
        os.link(tmp, target)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def read_parquet(path: Path | str) -> pd.DataFrame:
    """Read a parquet file written by :func:`write_parquet`."""
    return pd.read_parquet(Path(path), engine="pyarrow")


def snapshot_id(parts: Mapping[str, str]) -> str:
    """Deterministic 12-char id from a mapping of inputs (key order independent)."""
    key = "|".join(f"{name}={parts[name]}" for name in sorted(parts))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


__all__ = [
    "canonical_columns",
    "records_to_frame",
    "write_parquet",
    "read_parquet",
    "snapshot_id",
]
