from pathlib import Path

import pytest
from skew_verdict import network_only, real_skew

CASES = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>
<testcase name="a">{a}</testcase><testcase name="b">{b}</testcase>
</testsuite></testsuites>"""
ASSERT = '<failure message="AssertionError: x: mean skew 0.55&#10;assert 0.55"/>'
NET = '<failure message="data.exceptions.SourceError: 429 Too Many Requests"/>'
SETUP = '<error message="failed on setup with &quot;httpx.ReadTimeout&quot;"/>'
IMPORT = "<error message=\"ModuleNotFoundError: No module named 'lightgbm'\"/>"
MISSING = '<failure message="FileNotFoundError: data/raw/x.parquet"/>'


def _report(tmp_path: Path, a: str, b: str = "") -> Path:
    path = tmp_path / "skew.xml"
    path.write_text(CASES.format(a=a, b=b))
    return path


def test_an_assertion_is_a_real_skew_even_next_to_a_network_error(
    tmp_path: Path,
) -> None:
    assert real_skew(_report(tmp_path, NET, ASSERT))


def test_network_quota_and_setup_errors_are_not(tmp_path: Path) -> None:
    assert not real_skew(_report(tmp_path, NET, SETUP))
    assert not real_skew(_report(tmp_path, ""))  # all passed


def test_no_report_or_a_broken_one_is_not(tmp_path: Path) -> None:
    assert not real_skew(tmp_path / "missing.xml")
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuites><testcase")
    assert not real_skew(broken)


@pytest.mark.parametrize(
    ("a", "b", "network"),
    [
        (NET, "", True),  # a 503/429 wrapped in SourceError
        (NET, SETUP, True),  # a fixture's read timeout is the network too
        ("", "", False),  # passed: nothing to re-run
        (NET, ASSERT, False),  # a divergence is never re-run
        (IMPORT, "", False),  # judge r7: a setup error would fail the same way again
        (NET, MISSING, False),  # one non-network failure is enough not to re-run
    ],
)
def test_only_a_run_that_failed_on_the_network_alone_is_network(
    tmp_path: Path, a: str, b: str, network: bool
) -> None:
    assert network_only(_report(tmp_path, a, b)) is network


def test_no_report_or_a_broken_one_is_not_network(tmp_path: Path) -> None:
    assert not network_only(tmp_path / "missing.xml")
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuites><testcase")
    assert not network_only(broken)
