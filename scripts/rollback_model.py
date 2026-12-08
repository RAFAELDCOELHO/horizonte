"""Roll one production artifact back to an archived version, by sha.

    python scripts/rollback_model.py <eol|sol|eol_gfs|sol_gfs|plant artifact> \\
        [--to <sha12>] --reason "<why>" --by "<who decided>"

``<name>`` is the artifact's name: ``eol``/``sol`` (and the ``_gfs`` twins) live in
``data/operational/models``; anything else (``cacimbas``, ``cacimbas_d2_gfs``...) in
``models/plants``. Without ``--to`` it goes to the newest archived version OLDER
than the active one (a candidate the promotion gate rejected is newer and is never
picked by default). The archived file is checked against its sha before it replaces
the active;
the replaced artifact is archived first (the rollback is itself reversible) and the
decision is appended to ``models/rollbacks.jsonl``. Wind-plant ensemble weights
are not touched.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

MODELS = Path("data/operational/models")
NATIONAL = {"eol", "sol", "eol_gfs", "sol_gfs"}


def _sha(path: Path) -> str:
    return hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()


def _created(path: Path) -> str:
    return json.loads(gzip.decompress(path.read_bytes()))["meta"]["created_at"]


def rollback(
    name: str, models: Path = MODELS, *, to: str | None = None, reason: str, by: str
) -> dict:
    active = models / ("" if name in NATIONAL else "plants") / f"{name}.json.gz"
    if not active.exists():
        sys.exit(f"{name}: no active artifact at {active}")
    archive = models / "archive"
    pattern = re.compile(rf"^{re.escape(name)}_([0-9a-f]{{12}})\.json\.gz$")
    versions = {
        m[1]: p
        for p in archive.glob(f"{name}_*.json.gz")
        if (m := pattern.match(p.name))
    }
    active_sha = _sha(active)
    if to:
        if to not in versions:
            sys.exit(f"{name}: no archived version with sha {to}")
        target = versions[to]
    else:
        older = [p for p in versions.values() if _created(p) < _created(active)]
        if not older:
            sys.exit(f"{name}: no archived version older than the active one")
        target = max(older, key=_created)
    target_sha = _sha(target)
    if not target_sha.startswith(pattern.match(target.name)[1]):
        sys.exit(
            f"{target.name}: content sha {target_sha[:12]} does not match its name"
        )
    if target_sha == active_sha:
        sys.exit(f"{name}: that version is already the active one")
    archive.mkdir(parents=True, exist_ok=True)
    kept = archive / f"{name}_{active_sha[:12]}.json.gz"
    if not kept.exists():
        shutil.copy2(active, kept)
    shutil.copy2(target, active)
    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": name,
        "from_sha256": active_sha,
        "to_sha256": target_sha,
        "reason": reason,
        "by": by,
    }
    with (models / "rollbacks.jsonl").open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name")
    ap.add_argument("--to", help="sha256 (12+ chars) of the archived version")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--by", required=True, help="who decided the rollback")
    ap.add_argument("--models-dir", type=Path, default=MODELS)
    a = ap.parse_args(argv)
    row = rollback(
        a.name, a.models_dir, to=a.to and a.to[:12], reason=a.reason, by=a.by
    )
    print(f"{row['name']}: {row['from_sha256'][:12]} -> {row['to_sha256'][:12]}")


if __name__ == "__main__":
    main()
