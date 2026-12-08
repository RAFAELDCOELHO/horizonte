"""The frozen evaluation protocol file: every required field is present."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from evaluation.protocol import PROTOCOL_PATH, ProtocolError, load_protocol, sha256_of


def test_committed_protocol_loads_and_declares_the_rules() -> None:
    p = load_protocol()
    assert p["protocol"]["version"] == 3
    assert p["metric"]["distribution"] == "aligned"
    dev, pro = p["holdout"]["development"], p["holdout"]["prospective"]
    assert dev["start"] == "2025-01-01" and dev["end"] == "2026-10-12"
    assert dev["status"] == "seen" and dev["usable_for_promotion"] is False
    assert pro["start"] == "2026-10-13" and pro["usable_for_promotion"] is True
    promo = p["promotion"]
    assert promo["min_days"] >= 90
    assert promo["primary_metric"] == "crps_full"
    assert promo["test"] == "dm_hln" and promo["multiplicity"] == "holm"
    assert promo["alpha"] == pytest.approx(0.05)


def test_two_holm_families_are_declared_and_only_one_promotes() -> None:
    p = load_protocol()
    assert p["holm"]["promotion"]["promotes"] is True
    assert p["holm"]["descriptive"]["promotes"] is False
    assert p["holm"]["promotion"]["scope"] == "candidate_vs_incumbent"
    assert p["promotion"]["comparisons"] == ["candidate_vs_incumbent"]
    assert p["report"]["baselines"] == [
        "persistence_d1",
        "climatology_hour_month",
        "nwp_raw_isotonic",
    ]
    m = p["metric"]
    assert m["interval_alpha"] == pytest.approx(0.2)
    assert m["issue_hour"] == 13 and m["lead_block_hours"] == 6
    assert p["protocol"]["changelog"][0].startswith("v3:")


def test_missing_field_fails(tmp_path: Path) -> None:
    text = PROTOCOL_PATH.read_text()
    broken = tmp_path / "eval_protocol.toml"
    broken.write_text(text.replace("min_days", "min_dias"))
    with pytest.raises(ProtocolError, match="promotion.min_days"):
        load_protocol(broken)


def test_missing_table_fails(tmp_path: Path) -> None:
    lines = [
        line
        for line in PROTOCOL_PATH.read_text().splitlines()
        if not line.startswith("alpha")
    ]
    broken = tmp_path / "p.toml"
    broken.write_text("\n".join(lines))
    with pytest.raises(ProtocolError, match="promotion.alpha"):
        load_protocol(broken)


def test_sha256_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    copy = tmp_path / "copy.toml"
    shutil.copy(PROTOCOL_PATH, copy)
    assert sha256_of(copy) == sha256_of(PROTOCOL_PATH)
    copy.write_text(copy.read_text() + "\n# touched\n")
    assert sha256_of(copy) != sha256_of(PROTOCOL_PATH)
