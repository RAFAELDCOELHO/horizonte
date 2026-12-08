"""Rollback of one production artifact to an archived version."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
import rollback_model as rb


def write(path: Path, created: str, tag: str = "") -> str:
    raw = json.dumps(
        {
            "features": ["a"],
            "boosters": {"t": tag or created},
            "meta": {"created_at": created},
        },
        sort_keys=True,
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, mtime=0))
    return hashlib.sha256(raw).hexdigest()


def sha_of(path: Path) -> str:
    return hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()


@pytest.fixture
def models(tmp_path: Path) -> dict:
    d = tmp_path / "models"
    old = write(
        d / "archive" / "cacimbas_x.json.gz", "2026-08-01T00:00:00+00:00", "old"
    )
    mid = write(
        d / "archive" / "cacimbas_y.json.gz", "2026-09-01T00:00:00+00:00", "mid"
    )
    active = write(
        d / "plants" / "cacimbas.json.gz", "2026-10-01T00:00:00+00:00", "new"
    )
    rejected = write(
        d / "archive" / "cacimbas_z.json.gz", "2026-10-10T00:00:00+00:00", "rej"
    )
    for name, sha in (
        ("x", old),
        ("y", mid),
        ("z", rejected),
    ):  # archive names carry the sha12
        (d / "archive" / f"cacimbas_{name}.json.gz").rename(
            d / "archive" / f"cacimbas_{sha[:12]}.json.gz"
        )
    # a sibling artifact whose name starts with the same word must never be picked
    write(
        d / "archive" / "cacimbas_d2_0123456789ab.json.gz", "2026-09-15T00:00:00+00:00"
    )
    return {"dir": d, "old": old, "mid": mid, "active": active, "rejected": rejected}


def test_default_goes_to_the_newest_version_older_than_the_active(models: dict) -> None:
    out = rb.rollback(
        "cacimbas", models["dir"], reason="CRPS 14 d pior, IC>0", by="Júlio"
    )
    active = models["dir"] / "plants" / "cacimbas.json.gz"
    assert (
        sha_of(active) == models["mid"] == out["to_sha256"]
    )  # not the rejected candidate
    assert out["from_sha256"] == models["active"]


def test_the_replaced_artifact_is_archived_and_the_reason_logged(models: dict) -> None:
    rb.rollback("cacimbas", models["dir"], reason="guarda de mediana", by="Júlio")
    assert (
        models["dir"] / "archive" / f"cacimbas_{models['active'][:12]}.json.gz"
    ).exists()
    [line] = (models["dir"] / "rollbacks.jsonl").read_text().splitlines()
    row = json.loads(line)
    assert row["name"] == "cacimbas" and row["reason"] == "guarda de mediana"
    assert row["by"] == "Júlio" and row["from_sha256"] == models["active"]
    assert row["to_sha256"] == models["mid"] and row["at"]


def test_to_sha_restores_that_exact_version(models: dict) -> None:
    rb.rollback("cacimbas", models["dir"], to=models["old"][:12], reason="r", by="b")
    assert sha_of(models["dir"] / "plants" / "cacimbas.json.gz") == models["old"]


def test_national_artifacts_live_in_the_models_dir(tmp_path: Path) -> None:
    d = tmp_path / "models"
    old = write(d / "archive" / "x.json.gz", "2026-08-01T00:00:00+00:00", "o")
    (d / "archive" / "x.json.gz").rename(d / "archive" / f"eol_{old[:12]}.json.gz")
    write(d / "eol.json.gz", "2026-09-01T00:00:00+00:00", "n")
    rb.rollback("eol", d, reason="r", by="b")
    assert sha_of(d / "eol.json.gz") == old


def test_corrupt_archive_is_refused_and_nothing_changes(models: dict) -> None:
    bad = models["dir"] / "archive" / f"cacimbas_{models['mid'][:12]}.json.gz"
    bad.write_bytes(gzip.compress(b'{"meta": {"created_at": "2026-09-01"}}', mtime=0))
    before = (models["dir"] / "plants" / "cacimbas.json.gz").read_bytes()
    with pytest.raises(SystemExit, match="sha"):
        rb.rollback(
            "cacimbas", models["dir"], to=models["mid"][:12], reason="r", by="b"
        )
    assert (models["dir"] / "plants" / "cacimbas.json.gz").read_bytes() == before
    assert not (models["dir"] / "rollbacks.jsonl").exists()


def test_unknown_sha_or_no_older_version_is_refused(models: dict) -> None:
    with pytest.raises(SystemExit):
        rb.rollback("cacimbas", models["dir"], to="ffffffffffff", reason="r", by="b")
    with pytest.raises(SystemExit):
        rb.rollback("nope", models["dir"], reason="r", by="b")
