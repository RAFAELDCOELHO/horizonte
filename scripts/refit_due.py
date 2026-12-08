"""Is the monthly refit still due? Prints ``true``/``false`` (stdlib only: it runs
before ``pip install``, so a scheduled retry with nothing to do costs seconds).

refit-monthly is scheduled on days 2-6. GitHub cancels a pending run of the shared
``data-writer`` group as soon as another run queues, and the refit writes the same
files as the daily job, so it cannot leave the group. The retries cover a
cancelled or failed day; this guard makes every run after the first success a
no-op. Due = the artifact is trained through less than the last hour (23:00
UTC-3) of the previous month, or it does not exist. Not due either when the
promotion gate already rejected this month's candidate and kept the artifact
(``kept.json`` next to it, written by ``operational_d1.refit_artifact``): a
rejection is a decision, and retrying on days 3-6 would only repeat it.

    python scripts/refit_due.py data/operational/models/eol.json.gz [AAAA-MM-DD]

Several artifacts may be given (a directory stands for its ``*.json.gz``): the refit
is due if ANY of them is due or missing, each judged by its own ``trained_through``
(and its own ``kept.json`` entry). The NE and the plants are refit and gated
independently, so the NE artifact alone must not decide for the plants.
"""

from __future__ import annotations

import gzip
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BRT = timezone(timedelta(hours=-3))


def is_due(trained_through: str, today: date, kept: date | None = None) -> bool:
    if kept is not None and kept >= today.replace(day=1):
        return False  # the gate kept this artifact for this month's refit
    cutoff = datetime(today.year, today.month, 1, tzinfo=BRT) - timedelta(hours=1)
    return datetime.fromisoformat(trained_through) < cutoff


def kept_month(models: Path, trained_through: str) -> date | None:
    try:
        doc = json.loads((models / "kept.json").read_text())
        return date.fromisoformat(doc["confirmed"][trained_through])
    except (OSError, ValueError, KeyError):
        return None


def main(argv: list[str]) -> str:
    today = datetime.now(BRT).date()
    try:
        today, argv = date.fromisoformat(argv[-1]), argv[:-1]
    except ValueError:  # the last argument is a path, not the optional date
        pass
    paths = []
    for arg in map(Path, argv):
        found = sorted(arg.glob("*.json.gz")) if arg.is_dir() else [arg]
        if not found:
            return "true"  # a directory with no artifact is a missing artifact
        paths += found
    for path in paths:
        if not path.exists():
            return "true"
        meta = json.loads(gzip.decompress(path.read_bytes()))["meta"]
        trained = meta["trained_through"]
        # kept.json sits in models/; the plants' artifacts are one level down
        kept = kept_month(path.parent, trained) or kept_month(
            path.parent.parent, trained
        )
        if is_due(trained, today, kept):
            return "true"
    return "false"


if __name__ == "__main__":
    print(main(sys.argv[1:]))
