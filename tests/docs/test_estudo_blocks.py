"""docs/estudo: every ```python block of the study track still runs on the real code.

Each session's oracle imports the project's own functions and checks an answer worked
by hand; a block that stops printing "ok" means the code moved under the text (fix
the session). Blocks must not read files the bot rewrites (scoreboard.csv, ...): only
locked logs and code. The `path:N` refs are pinned to a commit by design (each file's
header says so) and are not checked here.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
BLOCKS = [
    pytest.param(code, id=f"{md.stem}-{k}")
    for md in sorted((ROOT / "docs" / "estudo").glob("*.md"))
    for k, code in enumerate(BLOCK.findall(md.read_text(encoding="utf-8")), 1)
]


def test_every_session_has_an_oracle() -> None:
    sessions = {p.id.rsplit("-", 1)[0] for p in BLOCKS}
    assert len(sessions) == 10, sorted(sessions)


@pytest.mark.parametrize("code", BLOCKS)
def test_block_runs_and_prints_ok(code: str) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(["src", "scripts"]),
        "MPLBACKEND": "Agg",
    }
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1:] == ["ok"], r.stdout[-500:]
