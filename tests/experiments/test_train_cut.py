"""scripts/experiments/train_cut.py: the wrapper that trained the first plan_cut_state
and ne_wind_combo artifacts (month 2026-10) on the Mac; the committed artifacts are
re-derived from the repo with it."""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import train_cut  # noqa: E402
import train_shadow  # noqa: E402

TZ = "America/Fortaleza"


def test_it_cuts_the_generation_at_the_month_cutoff_and_puts_the_reader_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idx = pd.date_range("2026-09-30 20:00", periods=8, freq="h", tz=TZ)
    gen = pd.Series(range(8), index=idx, dtype=float)
    monkeypatch.setattr(train_shadow, "load_store_generation", lambda tech: gen)
    reader = train_shadow.load_store_generation
    seen: dict = {}

    def fake_main(argv: list[str]) -> int:
        seen["argv"] = argv
        seen["gen"] = train_shadow.load_store_generation("eol")
        return 7

    monkeypatch.setattr(train_shadow, "main", fake_main)
    argv = ["--variant", "plan_cut_state", "--month", "2026-10-01"]
    assert train_cut.main(argv) == 7 and seen["argv"] == argv
    # by hand: issue month 2026-10 sees observations up to 2026-09-30 23:00 UTC-3 (the
    # artifact card's "treinado até"), so 20:00..23:00 stay and 00:00..03:00 go
    assert list(seen["gen"].index) == list(idx[:4])
    assert train_shadow.load_store_generation is reader


def test_without_a_month_there_is_no_cut_to_make() -> None:
    with pytest.raises(SystemExit, match="--month"):
        train_cut.main(["--variant", "plan_cut_state"])


@pytest.mark.skipif(
    os.environ.get("NEML_NWP_OFFLINE") != "1"
    or not (ROOT / "data" / "raw" / "open_meteo").is_dir(),
    reason="needs the local data/raw caches and NEML_NWP_OFFLINE=1 (no live fetch)",
)
@pytest.mark.parametrize(
    ("variant", "artifact"),
    [("plan_cut_state", "eol_plan"), ("ne_wind_combo", "eol_combo")],
)
def test_the_committed_2026_10_artifact_is_re_derived_from_the_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str, artifact: str
) -> None:
    monkeypatch.chdir(ROOT)
    argv = [
        "--variant",
        variant,
        "--month",
        "2026-10-01",
        "--models-dir",
        str(tmp_path),
    ]
    assert train_cut.main(argv) == 0
    want = _artifact(ROOT / f"data/operational/models/shadow/{artifact}.json.gz")
    got = _artifact(tmp_path / "shadow" / f"{artifact}.json.gz")
    for key in ("boosters", "features", "quantiles"):
        assert got[key] == want[key], key
    # the meta too, but the fields that name the run (its commit, its clock): the
    # recorded git_sha is the declaration's id before the 2026-11-23 rebase
    run = {"git_sha", "created_at"}
    assert {k: v for k, v in got["meta"].items() if k not in run} == {
        k: v for k, v in want["meta"].items() if k not in run
    }
    assert got["meta"]["train_data_sha256"] == want["meta"]["train_data_sha256"]


def _artifact(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)
