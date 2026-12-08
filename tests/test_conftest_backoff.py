"""The suite's no-sleep stub of the Open-Meteo backoff must never reach the live guard.

``scripts/ops/skew_guard.sh`` runs the network cases of
``tests/data/test_train_serve_skew.py`` under pytest with ``NETWORK_TESTS=1`` in
production (forecast-daily, forecast-morning, refit-monthly). On 2026-11-07 the stub
was autouse for every test, so each 429 of the NE guard was retried at once: "3 failed
in 12.97s" with "attempt 4 failed" lines, against the >= 10 s per retry (or the
Retry-After) the client asks for. The real conftest is copied next to two probe tests
and run in a child pytest, so the check exercises the file itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PROBE = """
import pytest
import tenacity
from data.sources import open_meteo


@pytest.mark.network
def test_network_case_keeps_the_real_backoff():
    assert open_meteo._get_json.retry.sleep is tenacity.nap.sleep


def test_offline_case_never_sleeps():
    assert open_meteo._get_json.retry.sleep is not tenacity.nap.sleep
"""


def _run(tmp_path: Path, network: bool) -> subprocess.CompletedProcess[str]:
    shutil.copy(REPO / "tests/conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_probe.py").write_text(PROBE)
    env = {k: v for k, v in os.environ.items() if k != "NETWORK_TESTS"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO / "scripts")])
    if network:
        env["NETWORK_TESTS"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs",
         "-o", "markers=network: live", "-o", "addopts=", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_the_live_guard_waits_between_retries(tmp_path: Path) -> None:
    out = _run(tmp_path, network=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "2 passed" in out.stdout, out.stdout


def test_the_offline_suite_still_never_sleeps(tmp_path: Path) -> None:
    out = _run(tmp_path, network=False)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 passed, 1 skipped" in out.stdout, out.stdout
