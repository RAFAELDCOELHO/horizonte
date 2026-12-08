"""Snapshot of the inputs one forecast emission consumed (replayable bit by bit).

The forecast logs (``data/forecasts``) keep what was issued, never what it was issued
*from*: the ONS store is revised and rewritten, the live NWP is gone once the run ends
and the ONI cache is refreshed. This module writes those inputs next to the log:

    data/forecasts/inputs/<D>_<scope>.parquet   one file per emission (write-once)
    data/forecasts/inputs/ons_base_<h12>.parquet   the older part of the ONS series,
                                                  shared by every emission that has it

``<scope>`` is ``ne`` (``forecast_daily.py``) or ``plants[+<ids>]``
(``forecast_plants.py``).
The log rows of an emission carry ``inputs_sha256`` (sha256 of the snapshot file) and
``code_sha`` (``git rev-parse HEAD``). An emission runs *from the decoded snapshot*,
never from the live objects, so what is recorded is by construction what was consumed.

What is stored: the NWP frames (GFS and the extra models, with their run versions),
the ONS series as the issue read it, the ONI, and the scalars the issue used
(capacities...). The calibration history (backtest seed + earlier logs) is pinned by
hash (``meta``); the earlier logs are locked, but the seed is rewritten by a refit, so
the emission also keeps the seed it read, content-addressed
(``inputs/calib_seed_<tech>_<h12>.parquet``, :func:`publish_seed`), and a replay picks
the stored seed whose history hashes to the recorded one. A snapshot from before the
seeds were kept has none: its replay recomputes the hash and warns if it moved.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ

SCHEMA = 1
LOG_ROOT = Path("data/forecasts")  # the locked logs of every product, and their inputs
INPUTS_DIR = LOG_ROOT / "inputs"
BASE_PREFIX = "ons_base_"
SEED_PREFIX = "calib_seed_"
# The one column a replay may legitimately differ in: the commit that ran it.
# (``issued_at`` is taken from the log by a replay.)
NOT_COMPARED = ("code_sha",)


def inside_log_tree(out: Path | str, root: Path | str = LOG_ROOT) -> bool:
    """``out`` is ``root`` or under it: no replay may write there. Refusing only the
    product's own log directory is not enough, because the products share file names
    (the NE, the plants and the night all write ``D+1_<D>.parquet``; the shadows go to
    ``<out>/shadow/<variant>/``): the plants replay with ``--out data/forecasts`` would
    overwrite the NE's locked log."""
    out, root = Path(out).resolve(), Path(root).resolve()
    return out == root or root in out.parents


class SnapshotError(RuntimeError):
    """A snapshot is missing, altered, or conflicts with the one on disk."""


@dataclass(frozen=True)
class Inputs:
    """Everything one emission consumed."""

    nwp: pd.DataFrame
    extra: dict[str, pd.DataFrame | None]  # None = the live fetch failed
    series: dict[str, pd.Series]  # name -> generation (MW), UTC-3 index
    oni: pd.Series
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Encoded:
    blob: bytes  # the snapshot file
    sha256: str  # of ``blob``: what the log records
    bases: dict[str, bytes]  # file name -> bytes of the shared ONS base files


# --------------------------------------------------------------------------- #
# Hashes
# --------------------------------------------------------------------------- #


def table_sha256(frame: pd.DataFrame) -> str:
    """sha256 of a table's values, independent of how parquet encodes it.

    Columns in order; each contributes its name, its kind and its exact values
    (float64 bytes, UTC nanoseconds for datetimes, utf-8 for text)."""
    digest = hashlib.sha256()
    for name in frame.columns:
        col = frame[name]
        digest.update(f"{name}|{col.dtype.kind}|{len(col)}|".encode())
        if isinstance(col.dtype, pd.DatetimeTZDtype):
            col = col.dt.tz_convert("UTC").dt.tz_localize(None)
        if pd.api.types.is_datetime64_any_dtype(col):
            digest.update(col.to_numpy("datetime64[ns]").astype("int64").tobytes())
        elif pd.api.types.is_float_dtype(col):
            digest.update(np.ascontiguousarray(col.to_numpy("float64")).tobytes())
        elif pd.api.types.is_bool_dtype(col) or pd.api.types.is_integer_dtype(col):
            digest.update(np.ascontiguousarray(col.to_numpy("int64")).tobytes())
        else:
            digest.update("\x1f".join(map(str, col.tolist())).encode())
    return digest.hexdigest()


def nwp_rows(
    frame: pd.DataFrame, sites: tuple[str, ...], day: pd.Timestamp
) -> pd.DataFrame:
    """The rows of an NWP frame an issue of ``day`` reads: ``sites``, and the valid
    hours D+1 00:00 .. D+2 00:00 BRT (the last one only for shortwave's next label)."""
    first = pd.Timestamp(day).tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=1)
    keep = frame["location_id"].isin(sites) & frame["timestamp"].between(
        first, first + pd.Timedelta(days=1)
    )
    return frame[keep].reset_index(drop=True)


def code_sha() -> str:
    """``git rev-parse HEAD`` of the running code, or ``"unknown"``."""
    try:
        out = subprocess.run(  # noqa: S603 -- fixed argv
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha if len(sha) == 40 else "unknown"


# --------------------------------------------------------------------------- #
# Encode / decode
# --------------------------------------------------------------------------- #


def _parquet_bytes(frame: pd.DataFrame, *, level: int = 19) -> bytes:
    """zstd parquet; floats byte-stream-split (much smaller for MW / weather)."""
    floats = [c for c in frame.columns if pd.api.types.is_float_dtype(frame[c])]
    others = [c for c in frame.columns if c not in floats]
    buf = io.BytesIO()
    frame.to_parquet(
        buf,
        engine="pyarrow",
        index=False,
        compression="zstd",
        compression_level=level,
        use_dictionary=others,
        use_byte_stream_split=floats,
    )
    return buf.getvalue()


def _long(series: Mapping[str, pd.Series]) -> pd.DataFrame:
    parts = [
        pd.DataFrame(
            {
                "series": name,
                "timestamp": pd.DatetimeIndex(s.index),
                "value": s.to_numpy("float64"),
            }
        )
        for name, s in sorted(series.items())
    ]
    return pd.concat(parts, ignore_index=True)


def encode(inputs: Inputs, boundary: pd.Timestamp | None = None) -> Encoded:
    """Serialize ``inputs``; ONS hours before ``boundary`` go to a shared base file."""
    long = _long(inputs.series)
    meta = {"schema": SCHEMA, **inputs.meta}
    bases: dict[str, bytes] = {}
    if boundary is not None:
        old = long["timestamp"] < boundary
        if old.any():
            base = long[old].reset_index(drop=True)
            digest = table_sha256(base)
            name = f"{BASE_PREFIX}{digest[:12]}.parquet"
            bases[name] = _parquet_bytes(base)
            meta["ons_base"] = {"file": name, "sha256": digest}
            long = long[~old]
    meta["extra_missing"] = sorted(m for m, f in inputs.extra.items() if f is None)
    meta["oni_name"] = [inputs.oni.name, inputs.oni.index.name]
    tables = {
        "nwp": inputs.nwp,
        "ons_tail": long.reset_index(drop=True),
        "oni": pd.DataFrame(
            {
                "month": pd.DatetimeIndex(inputs.oni.index),
                "oni_anom": inputs.oni.to_numpy("float64"),
            }
        ),
    }
    for model, frame in inputs.extra.items():
        if frame is not None:
            tables[f"extra:{model}"] = frame
    rows = [(name, _parquet_bytes(frame)) for name, frame in tables.items()]
    rows.append(("meta", json.dumps(meta, sort_keys=True).encode()))
    outer = io.BytesIO()
    pd.DataFrame(rows, columns=["name", "payload"]).to_parquet(
        outer, engine="pyarrow", index=False, compression="none"
    )
    blob = outer.getvalue()
    return Encoded(blob, hashlib.sha256(blob).hexdigest(), bases)


def decode(blob: bytes, read_base: Callable[[str], bytes]) -> Inputs:
    """Inverse of :func:`encode`. ``read_base(file name)`` returns a base file's bytes;
    its content hash is checked against the one the snapshot recorded."""
    outer = pd.read_parquet(io.BytesIO(blob), engine="pyarrow")
    payload = dict(zip(outer["name"], outer["payload"], strict=True))
    meta = json.loads(payload.pop("meta"))
    if meta.get("schema") != SCHEMA:
        raise SnapshotError(f"unknown snapshot schema {meta.get('schema')!r}")

    def table(name: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(payload[name]), engine="pyarrow")

    long = table("ons_tail")
    if "ons_base" in meta:
        ref = meta["ons_base"]
        base = pd.read_parquet(io.BytesIO(read_base(ref["file"])), engine="pyarrow")
        if table_sha256(base) != ref["sha256"]:
            raise SnapshotError(f"{ref['file']}: content does not match its hash")
        long = pd.concat([base, long], ignore_index=True)
    series = {
        name: pd.Series(
            g["value"].to_numpy("float64"),
            index=pd.DatetimeIndex(g["timestamp"]),
            name=name,
        )
        for name, g in long.groupby("series", sort=True)
    }
    oni_frame = table("oni")
    oni = pd.Series(
        oni_frame["oni_anom"].to_numpy("float64"),
        index=pd.DatetimeIndex(oni_frame["month"]).rename(meta["oni_name"][1]),
        name=meta["oni_name"][0],
    )
    extra: dict[str, pd.DataFrame | None] = {m: None for m in meta["extra_missing"]}
    for name in payload:
        if name.startswith("extra:"):
            extra[name.removeprefix("extra:")] = table(name)
    return Inputs(table("nwp"), extra, series, oni, meta)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def snapshot_path(inputs_dir: Path, day: pd.Timestamp, scope: str) -> Path:
    return Path(inputs_dir) / f"{pd.Timestamp(day):%Y-%m-%d}_{scope}.parquet"


def _write_once(path: Path, data: bytes) -> bool:
    """Write ``data`` to ``path`` only if it does not exist (atomic, no overwrite)."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        mask = os.umask(0)
        os.umask(mask)
        tmp.chmod(0o666 & ~mask)
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def publish(inputs_dir: Path, path: Path, enc: Encoded) -> None:
    """Write the base files and then the snapshot, each once. A file already there
    must be identical; a different one means two emissions disagree: refuse."""
    for name, data in enc.bases.items():
        target = Path(inputs_dir) / name
        if not _write_once(target, data) and target.read_bytes() != data:
            existing = pd.read_parquet(target)
            if table_sha256(existing) != name[len(BASE_PREFIX) : -len(".parquet")]:
                raise SnapshotError(f"{target} exists but its content is not {name}")
    if not _write_once(path, enc.blob) and (
        hashlib.sha256(path.read_bytes()).hexdigest() != enc.sha256
    ):
        raise SnapshotError(
            f"{path} already exists with other inputs (an emission died after writing "
            "it?). Not overwriting: inspect it, then remove it by hand if it has no log"
        )


def publish_seed(inputs_dir: Path, tech: str, seed: pd.DataFrame) -> Path:
    """Keep ``seed`` (the calibration seed one emission read) once, named by its hash;
    emissions that read the same seed share the file."""
    digest = table_sha256(seed)
    path = Path(inputs_dir) / f"{SEED_PREFIX}{tech}_{digest[:12]}.parquet"
    _write_once(path, _parquet_bytes(seed))
    if table_sha256(pd.read_parquet(path)) != digest:
        raise SnapshotError(f"{path} exists but its content is not {path.name}")
    return path


def stored_seeds(inputs_dir: Path, tech: str) -> list[pd.DataFrame]:
    """Every calibration seed of ``tech`` kept next to the snapshots, each checked
    against the hash in its name."""
    out = []
    for path in sorted(Path(inputs_dir).glob(f"{SEED_PREFIX}{tech}_*.parquet")):
        seed = pd.read_parquet(path)
        if not path.stem.endswith(table_sha256(seed)[:12]):
            raise SnapshotError(f"{path}: content does not match its name")
        out.append(seed)
    return out


def locate(inputs_dir: Path, day: pd.Timestamp, sha256: str) -> Path | None:
    """The snapshot of ``day`` whose file hash is ``sha256``."""
    for path in sorted(
        Path(inputs_dir).glob(f"{pd.Timestamp(day):%Y-%m-%d}_*.parquet")
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            return path
    return None


def load(path: Path, sha256: str | None = None) -> Inputs:
    """Read a snapshot (and its base files, from the same directory); with
    ``sha256``, refuse a file whose hash differs from the one the log recorded."""
    blob = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(blob).hexdigest() != sha256:
        raise SnapshotError(f"{path} does not match inputs_sha256 {sha256[:12]}")
    return decode(blob, lambda name: (Path(path).parent / name).read_bytes())


def load_by_sha(
    models_dir: Path, archive_dir: Path, names: tuple[str, ...], sha256: str
) -> tuple[Any, str]:
    """The artifact whose sha256 is ``sha256``: for each of ``names``, the active
    ``<models_dir>/<name>.json.gz`` if it is that one, else ``<archive_dir>/
    <name>_<sha12>.json.gz``. Returns ``(model, name)``; the hash is verified."""
    from models.d1 import D1QuantileModel

    for name in names:
        for path in (
            Path(models_dir) / f"{name}.json.gz",
            Path(archive_dir) / f"{name}_{sha256[:12]}.json.gz",
        ):
            if path.exists():
                model = D1QuantileModel.load(path)
                if model.meta["sha256"] == sha256:
                    return model, name
    raise SnapshotError(
        f"no artifact with sha256 {sha256[:12]} among {list(names)} in "
        f"{models_dir} or {archive_dir} (pruned from the archive? it is in git history)"
    )


def compare_exact(
    replayed: pd.DataFrame, logged: pd.DataFrame, keys: list[str]
) -> list[str]:
    """Columns of ``logged`` (but ``NOT_COMPARED``) that the replay does not reproduce
    exactly, row by row on ``keys``; ``[]`` means bit for bit."""
    cols = [c for c in logged.columns if c not in NOT_COMPARED]
    mine = replayed.set_index(keys)
    want = logged.set_index(keys)
    if len(mine) != len(want) or not mine.index.equals(want.index):
        return ["<rows>"]
    bad = []
    for col in [c for c in cols if c not in keys]:
        if col not in mine:
            bad.append(col)
            continue
        a, b = mine[col], want[col]
        if a.dtype.kind in "fc":
            same = (a.to_numpy().view("int64") == b.to_numpy().view("int64")) | (
                a.isna().to_numpy() & b.isna().to_numpy()
            )
            if not same.all():
                bad.append(col)
        elif not a.equals(b):
            bad.append(col)
    return bad
