"""MANIFEST.sha256: the locked forecast logs cannot change unnoticed (run by CI)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location(
    "update_manifest", REPO / "scripts" / "ops" / "update_manifest.py"
)
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)


def test_committed_logs_match_the_committed_manifest() -> None:
    """Fails if a listed log file (forecast or input snapshot) was changed or removed,
    or if a log file is committed without being listed (the emitting workflow runs
    ``scripts/ops/update_manifest.py`` before it commits)."""
    assert (REPO / "data/forecasts" / um.MANIFEST_NAME).exists()
    assert um.verify(REPO / "data/forecasts") == []


def _plants(rows: int = 2, plants: tuple[str, ...] = ("a",)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "plant_id": [p for p in plants for _ in range(rows)],
            "hour": list(range(rows)) * len(plants),
            "q50": [1.0 + h + 10 * ord(p) for p in plants for h in range(rows)],
        }
    )


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    (tmp_path / "plants").mkdir()
    (tmp_path / "inputs").mkdir()
    pd.DataFrame({"x": [1.0]}).to_parquet(tmp_path / "D+1_2026-01-10.parquet")
    _plants().to_parquet(tmp_path / "plants" / "D+1_2026-01-10.parquet")
    (tmp_path / "inputs" / "2026-01-10_ne.parquet").write_bytes(b"snapshot")
    (tmp_path / "scoreboard.csv").write_text("not a locked log")
    return tmp_path


def no_git(_root: Path, _rel: str) -> bytes | None:
    return None


def test_new_files_are_listed_and_the_rest_is_left_alone(root: Path) -> None:
    assert len(um.update(root, no_git)) == 3
    assert um.verify(root) == []
    assert "scoreboard.csv" not in (root / um.MANIFEST_NAME).read_text()
    assert um.update(root, no_git) == []  # idempotent
    pd.DataFrame({"x": [2.0]}).to_parquet(root / "D+1_2026-01-11.parquet")
    assert um.update(root, no_git) == ["D+1_2026-01-11.parquet"]


def test_a_changed_listed_file_fails_the_check_and_the_update(root: Path) -> None:
    um.update(root, no_git)
    before = (root / um.MANIFEST_NAME).read_text()
    pd.DataFrame({"x": [9.0]}).to_parquet(root / "D+1_2026-01-10.parquet")
    assert any("bytes changed" in p for p in um.verify(root))
    with pytest.raises(um.ManifestError, match="not an append"):
        um.update(root, no_git)
    assert (root / um.MANIFEST_NAME).read_text() == before  # nothing written


def test_a_removed_listed_file_and_an_unlisted_file_are_found(root: Path) -> None:
    um.update(root, no_git)
    (root / "inputs" / "2026-01-10_ne.parquet").unlink()
    (root / "D+1_2026-01-12.parquet").write_bytes(b"x")
    problems = um.verify(root)
    assert any("listed but missing" in p for p in problems)
    assert any("not listed" in p for p in problems)
    with pytest.raises(um.ManifestError, match="removed"):
        um.update(root, no_git)


def test_a_plant_appended_to_the_days_log_is_accepted_only_if_rows_are_kept(
    root: Path,
) -> None:
    um.update(root, no_git)
    path = root / "plants" / "D+1_2026-01-10.parquet"
    old = path.read_bytes()
    _plants(plants=("a", "b")).to_parquet(path)  # a's rows kept, b appended
    assert um.update(root, lambda r, rel: old) == ["plants/D+1_2026-01-10.parquet"]
    assert um.verify(root) == []
    # a locked row rewritten is refused even though the file is "appendable"
    listed_bytes = path.read_bytes()
    changed = _plants(plants=("a", "b")).assign(q50=lambda d: d["q50"] + 1)
    changed.to_parquet(path)
    with pytest.raises(um.ManifestError, match="locked row changed"):
        um.update(root, lambda r, rel: listed_bytes)


def test_append_check_needs_the_old_file_to_be_the_listed_one(root: Path) -> None:
    um.update(root, no_git)
    path = root / "plants" / "D+1_2026-01-10.parquet"
    _plants(plants=("a", "b")).to_parquet(path)
    with pytest.raises(um.ManifestError, match="not an append"):
        um.update(root, lambda r, rel: b"some other file")


# --- the morning and the week logs --------------------------------------------------


def _locked(root: Path) -> None:
    for sub in ("morning", "week"):
        (root / "plants" / sub).mkdir(exist_ok=True)
    _plants().to_parquet(root / "plants" / "morning" / "morning_2026-01-10.parquet")
    _plants().to_parquet(root / "plants" / "week" / "week_2026-01-10.parquet")
    (root / "plants" / "morning" / "latest.json").write_text("{}")  # not a log


def test_the_morning_and_week_logs_are_listed(root: Path) -> None:
    _locked(root)
    added = um.update(root, no_git)
    assert "plants/morning/morning_2026-01-10.parquet" in added
    assert "plants/week/week_2026-01-10.parquet" in added
    assert "latest.json" not in (root / um.MANIFEST_NAME).read_text()
    assert um.verify(root) == []
    pd.DataFrame({"x": [1.0]}).to_parquet(
        root / "plants" / "morning" / "morning_2026-01-11.parquet"
    )
    assert um.verify(root) == [
        "plants/morning/morning_2026-01-11.parquet: log file not listed"
    ]
    assert um.update(root, no_git) == ["plants/morning/morning_2026-01-11.parquet"]


@pytest.mark.parametrize("sub,stem", [("morning", "morning"), ("week", "week")])
def test_a_changed_morning_or_week_log_is_detected_and_never_re_listed(
    root: Path, sub: str, stem: str
) -> None:
    _locked(root)
    um.update(root, no_git)
    before = (root / um.MANIFEST_NAME).read_text()
    path = root / "plants" / sub / f"{stem}_2026-01-10.parquet"
    old = path.read_bytes()
    _plants().assign(q50=lambda d: d["q50"] + 1).to_parquet(path)
    assert any("bytes changed" in p for p in um.verify(root))
    with pytest.raises(um.ManifestError, match="not an append"):
        um.update(root, no_git)
    # not even an append of plants (allowed for the D+1 log) is accepted: write-once
    _plants(plants=("a", "b")).to_parquet(path)
    with pytest.raises(um.ManifestError, match="not an append"):
        um.update(root, lambda r, rel: old)
    assert (root / um.MANIFEST_NAME).read_text() == before  # nothing written
    path.unlink()
    assert any("listed but missing" in p for p in um.verify(root))


def test_update_only_adds_lines_to_a_manifest_another_workflow_extended(
    root: Path,
) -> None:
    """The daily and the morning workflows both write the manifest (serialized by the
    ``data-writer`` group, rebased on top of each other): whatever is already listed
    stays byte for byte and the update adds the missing lines only."""
    um.update(root, no_git)
    _locked(root)
    um.update(root, no_git)
    mine = (root / um.MANIFEST_NAME).read_text().splitlines()
    pd.DataFrame({"x": [3.0]}).to_parquet(root / "D+1_2026-01-11.parquet")
    um.update(root, no_git)  # the other workflow's issue lands in the same file
    merged = (root / um.MANIFEST_NAME).read_text().splitlines()
    assert set(mine) < set(merged) and len(merged) == len(mine) + 1
    assert merged == sorted(merged, key=lambda line: line.split("  ", 1)[1])
    assert um.update(root, no_git) == []


def test_the_committed_manifest_lists_every_committed_morning_and_week_log() -> None:
    data = REPO / "data/forecasts"
    listed = um.read_manifest(data / um.MANIFEST_NAME)
    for sub in ("morning", "week"):
        files = sorted((data / "plants" / sub).glob("*_*.parquet"))
        assert files, f"no {sub} log in the repo to check against"
        for log in files:
            assert log.relative_to(data).as_posix() in listed, log.name


# --- the workflows that write the manifest -------------------------------------------


def _steps(workflow: str) -> tuple[dict, list[dict]]:
    import yaml

    doc = yaml.safe_load((REPO / ".github/workflows" / workflow).read_text())
    return doc, [s for job in doc["jobs"].values() for s in job["steps"]]






