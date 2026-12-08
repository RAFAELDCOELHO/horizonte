"""Did a skew-guard run fail on a real divergence, or only on reaching the source?

Reads the JUnit XML of the guard's pytest run and prints ``real=true`` when any case
failed on an assertion (live single-runs != backtest previous-runs), ``real=false``
otherwise (passed, or failed only on the network, a 429, the quota, a setup error, or
no report at all). The daily workflow blocks a product's issue only on ``real=true``:
the user's decision of 2026-10-22, the day's data reaches the site unless the weather
it would be computed from is known to diverge from training.

    python scripts/skew_verdict.py skew_ne.xml >> "$GITHUB_OUTPUT"

``--network`` prints ``network=true`` only when the run failed and every failure
names a network or source error (``SourceError``, httpx, a timeout, a refused or
reset connection, SSL): the only failures scripts/ops/skew_guard.sh re-runs. A setup
error (an import, a missing file, a collection error) or no report is not network:
re-running it repeats the same failure (judge r7).

    python scripts/skew_verdict.py --network skew_ne.xml
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# What a failure's message must name to count as the network. SourceError is what
# data.sources.open_meteo raises on a failed request (HTTP status, timeout, quota).
NETWORK_MARKERS = (
    "SourceError",
    "httpx.",
    "TimeoutError",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionRefusedError",
    "SSLError",
)


def _messages(report: Path, tags: tuple[str, ...]) -> list[str] | None:
    """The ``message`` of every element named in ``tags``; None without a readable
    report."""
    if not report.exists():
        return None
    try:
        root = ET.parse(report).getroot()
    except ET.ParseError:
        return None
    return [(el.get("message") or "") for tag in tags for el in root.iter(tag)]


def real_skew(report: Path) -> bool:
    msgs = _messages(report, ("failure",))
    return any(m.startswith("AssertionError") for m in msgs or ())


def network_only(report: Path) -> bool:
    msgs = _messages(report, ("failure", "error"))
    return bool(msgs) and all(
        not m.startswith("AssertionError") and any(k in m for k in NETWORK_MARKERS)
        for m in msgs
    )


if __name__ == "__main__":
    if sys.argv[1] == "--network":
        print(f"network={'true' if network_only(Path(sys.argv[2])) else 'false'}")
    else:
        print(f"real={'true' if real_skew(Path(sys.argv[1])) else 'false'}")
