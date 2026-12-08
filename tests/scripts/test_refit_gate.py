"""refit_artifact: the promotion gate and the model card around a refit's save."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import operational_d1 as od
import pandas as pd
import pytest

from evaluation.promotion import missing_card_labels
from gate_data import ACTIVE_CUT, MONTH, fit, make_frame, save_active
from models.d1 import D1QuantileModel

META = {
    "tech": "sol",
    "trained_through": str(ACTIVE_CUT),  # overwritten below, per refit
    "issue_month": str(MONTH.date()),
    "train_start": "2024-03-01",
    "created_at": "2026-10-17T00:00:00+00:00",
}


def _refit(tmp_path: Path, frame: pd.DataFrame, *, noise: float = 0, force=False):
    """A refit of ``sol`` for July against the active artifact in ``tmp_path``."""
    candidate = fit(frame, MONTH, noise=noise)
    meta = {**META, "trained_through": "2025-06-30 23:00:00-03:00"}
    return od.refit_artifact(
        candidate,
        meta,
        tmp_path / "models" / "sol.json.gz",
        tmp_path / "models" / "archive",
        "sol",
        frame=frame,
        fit_shadow=partial(fit, frame, noise=noise),
        month=MONTH,
        tech="sol",
        force=force,
    )


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, pd.DataFrame, str]:
    frame = make_frame()
    active = save_active(tmp_path / "models" / "sol.json.gz", frame)
    sha = D1QuantileModel.load(active).meta["sha256"]
    return tmp_path, frame, sha


def _cards(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "models" / "cards").glob("*.md"))


def test_a_worse_candidate_keeps_the_active_warns_and_is_archived_as_rejected(
    workspace: tuple[Path, pd.DataFrame, str], capsys: pytest.CaptureFixture
) -> None:
    tmp_path, frame, active_sha = workspace
    live = tmp_path / "models" / "sol.json.gz"
    before = live.read_bytes()

    in_place = _refit(tmp_path, frame, noise=400)

    assert in_place == active_sha and live.read_bytes() == before  # untouched
    out = capsys.readouterr().out
    assert out.startswith("::warning::refit de 2025-07: sol rejeitado (piora ")
    assert "IC 95 %" in out and "rmse" in out
    # the candidate is only in the archive, and says it was rejected
    (archived,) = (tmp_path / "models" / "archive").glob("sol_*.json.gz")
    rejected = D1QuantileModel.load(archived)
    assert rejected.meta["promotion"]["decision"] == "rejected"
    assert rejected.meta["promotion"]["active_sha256"] == active_sha
    assert rejected.meta["sha256"] != active_sha
    # a card for the rejected candidate, complete
    (card,) = _cards(tmp_path)
    assert card.name == f"sol_{rejected.meta['sha256'][:12]}.md"
    assert missing_card_labels(card.read_text()) == []
    assert "rejected" in card.read_text()
    # and the ledger that stops this being read as a missed refit
    kept = json.loads((tmp_path / "models" / "kept.json").read_text())
    assert kept["confirmed"][str(ACTIVE_CUT)] == "2025-07-01"
    assert kept["history"][-1]["active_sha256"] == active_sha


def test_an_equal_candidate_replaces_the_active_with_a_complete_card(
    workspace: tuple[Path, pd.DataFrame, str], capsys: pytest.CaptureFixture
) -> None:
    tmp_path, frame, active_sha = workspace
    live = tmp_path / "models" / "sol.json.gz"

    in_place = _refit(tmp_path, frame)

    new = D1QuantileModel.load(live)
    assert in_place == new.meta["sha256"] != active_sha
    assert new.meta["promotion"]["decision"] == "promoted"
    assert new.meta["promotion"]["rmse"]["rel_change"] == pytest.approx(0, abs=1e-9)
    assert (tmp_path / "models" / "archive" / f"sol_{in_place[:12]}.json.gz").exists()
    assert not (tmp_path / "models" / "kept.json").exists()
    assert "::warning::" not in capsys.readouterr().out
    (card,) = _cards(tmp_path)
    text = card.read_text()
    assert card.name == f"sol_{in_place[:12]}.md"
    assert missing_card_labels(text) == []
    assert new.meta["git_sha"] in text and new.meta["features_sha256"] in text


def test_the_first_artifact_promotes_and_gets_a_card(tmp_path: Path) -> None:
    frame = make_frame()
    in_place = _refit(tmp_path, frame)
    assert (
        D1QuantileModel.load(tmp_path / "models" / "sol.json.gz")
        .meta["promotion"]["reason"]
        .startswith("primeiro artefato")
    )
    (card,) = _cards(tmp_path)
    assert card.name == f"sol_{in_place[:12]}.md"
    assert missing_card_labels(card.read_text()) == []


def test_force_promote_replaces_the_active_and_records_it(
    workspace: tuple[Path, pd.DataFrame, str], capsys: pytest.CaptureFixture
) -> None:
    tmp_path, frame, active_sha = workspace
    in_place = _refit(tmp_path, frame, noise=400, force=True)
    new = D1QuantileModel.load(tmp_path / "models" / "sol.json.gz")
    assert in_place == new.meta["sha256"] != active_sha
    promotion = new.meta["promotion"]
    assert promotion["forced"] is True and promotion["gate_decision"] == "rejected"
    assert "::warning::" not in capsys.readouterr().out
    assert "--force-promote" in _cards(tmp_path)[0].read_text()


def test_the_summary_file_collects_one_line_per_artifact(
    workspace: tuple[Path, pd.DataFrame, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path, frame, _ = workspace
    summary = tmp_path / "summary.txt"
    monkeypatch.setenv("REFIT_SUMMARY_FILE", str(summary))
    _refit(tmp_path, frame, noise=400)
    _refit(tmp_path, frame)
    lines = summary.read_text().splitlines()
    assert lines[0].startswith("refit de 2025-07: sol rejeitado (piora ")
    assert lines[1].startswith("refit de 2025-07: sol promovido (")


# --- a kept artifact is not a missed refit ---------------------------------------


def test_check_model_age_counts_a_kept_artifact_as_refit_for_that_month(
    workspace: tuple[Path, pd.DataFrame, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path, frame, _ = workspace
    monkeypatch.setattr(od, "MODELS_DIR", tmp_path / "models")
    stale = str(ACTIVE_CUT)  # trained through May 31
    day = pd.Timestamp("2025-08-01")  # August: due Jul 31, floor Jun 30
    with pytest.raises(RuntimeError, match="refit was missed"):
        od.check_model_age("sol", stale, day)
    _refit(tmp_path, frame, noise=400)  # July candidate rejected -> kept for July
    od.check_model_age("sol", stale, day)  # the gate decided: no longer "missed"
    with pytest.raises(RuntimeError, match="refit was missed"):
        od.check_model_age("sol", stale, pd.Timestamp("2025-09-01"))  # August not done


# --- every stage_refit writes a card per artifact ------------------------------------


def test_ne_stage_refit_writes_a_complete_card_for_every_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_operational_d1_guards import _model, _train_frame

    frame = _train_frame()
    monkeypatch.setattr(od, "NWP_VARIANTS_JSON", tmp_path / "no_variants.json")
    monkeypatch.setattr(od, "stage_nwp", lambda s: None)
    monkeypatch.setattr(od, "load_store_generation", lambda t: None)
    monkeypatch.setattr(od, "build_frames", lambda *a, **k: (frame, [], ["hour"]))
    monkeypatch.setattr(od, "fit_month_model", lambda *a: _model())
    models = tmp_path / "models"
    for _ in range(2):  # the second run meets an active artifact: the gate runs
        od.stage_refit(
            None,
            month=pd.Timestamp("2024-07-01"),
            models_dir=models,
            archive_dir=models / "archive",
        )
    cards = sorted((models / "cards").glob("*.md"))
    assert {c.name.rsplit("_", 1)[0] for c in cards} == {"sol", "eol"}
    assert len(cards) == 4  # two refits, two techs: one card per saved sha
    for card in cards:
        assert missing_card_labels(card.read_text()) == [], card.name
    for tech in ("sol", "eol"):
        meta = D1QuantileModel.load(models / f"{tech}.json.gz").meta
        assert meta["promotion"]["decision"] == "promoted"
        assert meta["promotion"]["evaluated"] is False  # same cutoff: no OOS day
