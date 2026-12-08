"""Retention of ``data/operational/models/archive``: the 12 newest artifacts per model
name stay; the active one and any sha the current manifest references never go."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import operational_d1 as od
import pandas as pd
import plants_d1

from models import d1_ensemble as de


def _sha(i: int) -> str:
    return f"{i:012x}"


def write_model(archive: Path, name: str, i: int, *, ext: str = "json.gz") -> Path:
    """Artifact number ``i`` of ``name``; ``i`` is also its age order (created_at)."""
    path = archive / f"{name}_{_sha(i)}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    created = str(pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=i))
    if ext == "json.gz":
        with gzip.open(path, "wt") as f:
            json.dump({"meta": {"created_at": created}}, f)
    elif ext == "npz":
        np.savez(path, __meta__=np.array(json.dumps({"trained_through": created})))
    else:
        path.write_text(json.dumps({"created_at": created}))
    os.utime(path, (1_000, 1_000))  # a fresh clone: every mtime equal, content decides
    return path


def names(archive: Path) -> set[str]:
    return {p.name for p in archive.iterdir()}


def test_keeps_the_12_newest_per_name_by_content_not_by_mtime(tmp_path: Path) -> None:
    for i in range(15):
        write_model(tmp_path, "cacimbas", i)
    for i in range(3):
        write_model(tmp_path, "cacimbas_gfs", i)
    for i in range(14):
        write_model(tmp_path, "cacimbas_ens_nhits", i, ext="npz")
    (tmp_path / "README.txt").write_text("not an artifact")
    before = names(tmp_path)

    would = od.prune_archive(tmp_path, dry_run=True)
    assert names(tmp_path) == before  # dry run touches nothing
    assert sorted(p.name for p in would) == sorted(
        [f"cacimbas_{_sha(i)}.json.gz" for i in range(3)]
        + [f"cacimbas_ens_nhits_{_sha(i)}.npz" for i in range(2)]
    )

    gone = od.prune_archive(tmp_path)
    assert sorted(gone) == sorted(would)
    assert names(tmp_path) == before - {p.name for p in would}
    assert "README.txt" in names(tmp_path)  # unknown files are never deleted
    assert len([n for n in names(tmp_path) if n.startswith("cacimbas_gfs_")]) == 3


def test_protected_shas_stay_even_when_old(tmp_path: Path) -> None:
    for i in range(15):
        write_model(tmp_path, "cacimbas", i)
    od.prune_archive(tmp_path, protect={_sha(0) + "ffff"})  # a full sha: 12-char prefix
    left = names(tmp_path)
    assert f"cacimbas_{_sha(0)}.json.gz" in left  # protected, though the oldest
    assert f"cacimbas_{_sha(1)}.json.gz" not in left
    assert len(left) == 13  # 12 newest + the protected one


def test_names_restricts_the_prune_to_those_groups(tmp_path: Path) -> None:
    for i in range(14):
        write_model(tmp_path, "a", i)
        write_model(tmp_path, "b", i)
    od.prune_archive(tmp_path, names={"a"})
    assert len([n for n in names(tmp_path) if n.startswith("a_")]) == 12
    assert len([n for n in names(tmp_path) if n.startswith("b_")]) == 14


def test_archive_model_prunes_its_group_and_never_its_own_copy(tmp_path: Path) -> None:
    archive, src = tmp_path / "archive", tmp_path / "m.json.gz"
    for i in range(1, 14):
        write_model(archive, "eol", i)
    # the artifact being archived is the OLDEST by created_at (e.g. a re-fit backfill)
    with gzip.open(src, "wt") as f:
        json.dump({"meta": {"created_at": "2020-01-01T00:00:00+00:00"}}, f)
    dest = od.archive_model(src, archive, "eol", _sha(0) + "abcd")
    assert dest.exists()
    assert len([n for n in names(archive) if n.startswith("eol_")]) == 13  # 12 + own


def test_ensemble_prune_keeps_what_the_current_manifest_references(
    tmp_path: Path,
) -> None:
    models, archive = tmp_path / "m", tmp_path / "a"
    models.mkdir()
    for i in range(14):
        for k, member in enumerate(de.MEMBERS):  # distinct shas per member
            write_model(archive, f"p_ens_{member}", 100 * k + i, ext="npz")
        write_model(archive, "p_ensemble", i, ext="json")
        write_model(archive, "p", i)  # the LightGBM copies are another policy's group
    # the live manifest points at the OLDEST nhits copy
    manifest = {
        "members": {n: {"file": f"p_ens_{n}.npz", "sha256": _sha(99) + "ee"}
                    for n in de.MEMBERS},
        "prod_sha256": _sha(98) + "00",
    }  # fmt: skip
    nhits0 = 100 * de.MEMBERS.index("nhits")
    manifest["members"]["nhits"]["sha256"] = _sha(nhits0) + "aa"
    de.manifest_path(models, "p").write_text(json.dumps(manifest))
    tag = hashlib.sha256(de.manifest_path(models, "p").read_bytes()).hexdigest()[:12]
    write_model(archive, "p_ensemble", 0, ext="json")  # (re-)create the oldest copy...
    (archive / f"p_ensemble_{_sha(0)}.json").rename(archive / f"p_ensemble_{tag}.json")

    would = plants_d1.prune_ensemble_archive("p", models, archive, dry_run=True)
    gone = plants_d1.prune_ensemble_archive("p", models, archive)
    assert gone == would
    left = names(archive)
    assert f"p_ens_nhits_{_sha(nhits0)}.npz" in left  # referenced by the manifest
    assert f"p_ens_ae_{_sha(0)}.npz" not in left  # an old copy nobody references
    assert f"p_ensemble_{tag}.json" in left  # the manifest's own copy
    assert len([n for n in left if n.startswith("p_ens_ae_")]) == 12
    assert len([n for n in left if n.startswith("p_ens_nhits_")]) == 13
    assert len([n for n in left if n.startswith("p_") and n.endswith(".json.gz")]) == 14
