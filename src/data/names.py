"""Plant display names. Standard library only: scripts/notify.py imports it from a
bare ``python3`` (refit-monthly 'due' job) with no packages installed."""

from __future__ import annotations

import re


def name_parts(name: str) -> tuple[str, str | None]:
    """``(short name, complex)`` of a configured plant name, as the site shows it.

    "Complexo X - Cacimbas 2,3,4,5,7" -> ("Cacimbas", "Complexo X"); a name with no
    complex loses a leading UTE/UFV/EOL/Complexo and has no complex. Mirrors
    ``nameParts()`` in web/index.html: change both together.
    """
    head, sep, tail = name.replace(" - ", " – ").partition(" – ")
    if sep:
        return re.sub(r"[\s\d.,]+$", "", tail).strip() or tail, head
    return re.sub(r"^(UTE|UFV|EOL|Complexo)\s+", "", name, flags=re.I), None
