"""refit_due: the scheduled refit retries on days 2-6 and runs only while due."""

from __future__ import annotations

import gzip
import json
from datetime import date
from pathlib import Path

import pytest
import refit_due


@pytest.mark.parametrize(
    ("trained_through", "today", "due"),
    [
        ("2026-09-30 23:00:00-03:00", date(2026, 10, 2), False),  # refit done
        ("2026-09-30 23:00:00-03:00", date(2026, 11, 2), True),  # November is due
        ("2026-08-31 23:00:00-03:00", date(2026, 10, 5), True),  # a missed month
        ("2026-12-31 23:00:00-03:00", date(2027, 1, 3), False),  # across the year
        ("2026-11-30 23:00:00-03:00", date(2027, 1, 3), True),
    ],
)
def test_due_until_trained_through_the_last_hour_of_the_previous_month(
    trained_through: str, today: date, due: bool
) -> None:
    assert refit_due.is_due(trained_through, today) is due


def test_reads_the_artifact_meta_and_a_missing_artifact_is_due(tmp_path: Path) -> None:
    path = tmp_path / "eol.json.gz"
    meta = {"meta": {"trained_through": "2026-09-30 23:00:00-03:00"}}
    path.write_bytes(gzip.compress(json.dumps(meta).encode()))
    assert refit_due.main([str(path), "2026-10-02"]) == "false"
    assert refit_due.main([str(path), "2026-11-02"]) == "true"
    assert refit_due.main([str(tmp_path / "none.json.gz"), "2026-11-02"]) == "true"


def test_a_rejected_refit_kept_by_the_gate_is_not_due_again(tmp_path: Path) -> None:
    """kept.json (written when the gate rejects the candidate) ends the day 3-6
    retries of that month, and only that month's."""
    trained = "2026-09-30 23:00:00-03:00"
    path = tmp_path / "eol.json.gz"
    path.write_bytes(
        gzip.compress(json.dumps({"meta": {"trained_through": trained}}).encode())
    )
    assert refit_due.main([str(path), "2026-11-03"]) == "true"
    (tmp_path / "kept.json").write_text(
        json.dumps({"confirmed": {trained: "2026-11-01"}})
    )
    assert refit_due.main([str(path), "2026-11-03"]) == "false"
    assert refit_due.main([str(path), "2026-12-02"]) == "true"  # December is due again


def _artifact(path: Path, trained_through: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"meta": {"trained_through": trained_through}}
    path.write_bytes(gzip.compress(json.dumps(meta).encode()))
    return path


OLD, NEW = "2026-09-30 23:00:00-03:00", "2026-10-31 23:00:00-03:00"


def test_due_if_any_artifact_is_behind_even_when_the_ne_one_was_refit(
    tmp_path: Path,
) -> None:
    """The NE refit succeeded but the plants' skew guard blocked theirs: the retries
    of days 3-6 must still run (they used to read only eol.json.gz)."""
    eol = _artifact(tmp_path / "eol.json.gz", NEW)
    plant = _artifact(tmp_path / "plants" / "cacimbas.json.gz", OLD)
    assert refit_due.main([str(eol), "2026-11-03"]) == "false"  # the old call
    assert refit_due.main([str(eol), str(plant), "2026-11-03"]) == "true"
    assert refit_due.main([str(eol), str(tmp_path / "plants"), "2026-11-03"]) == "true"
    _artifact(plant, NEW)
    assert refit_due.main([str(eol), str(plant), "2026-11-03"]) == "false"
    assert refit_due.main([str(eol), str(tmp_path / "plants"), "2026-11-03"]) == "false"


def test_a_missing_artifact_or_an_empty_directory_among_several_is_due(
    tmp_path: Path,
) -> None:
    eol = _artifact(tmp_path / "eol.json.gz", NEW)
    (tmp_path / "plants").mkdir()
    assert refit_due.main([str(eol), str(tmp_path / "plants"), "2026-11-03"]) == "true"
    assert refit_due.main([str(eol), str(tmp_path / "sol.json.gz"), "2026-11-03"]) == (
        "true"
    )


def test_kept_applies_to_each_artifact_by_its_own_trained_through(
    tmp_path: Path,
) -> None:
    eol = _artifact(tmp_path / "eol.json.gz", NEW)
    plant = _artifact(tmp_path / "plants" / "cacimbas.json.gz", OLD)
    args = [str(eol), str(plant), "2026-11-03"]
    (tmp_path / "kept.json").write_text(json.dumps({"confirmed": {NEW: "2026-11-01"}}))
    assert refit_due.main(args) == "true"  # the kept NE says nothing about the plant
    (tmp_path / "kept.json").write_text(json.dumps({"confirmed": {OLD: "2026-11-01"}}))
    assert refit_due.main(args) == "false"  # the gate kept the plant's old artifact
