"""H147 (docs/results/ne_c9_finetune_seeds.md): the seed reaches the fine-tune and the
cache, equal arms are caught before any 2026 number, F0's walk path is checked against
its stored rows, F̄ is the plain mean, and the gate follows the pre-registration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_c9_finetune as h146  # noqa: E402
import ne_c9_finetune_seeds as h147  # noqa: E402
import ne_tsfm_chronos2 as h123  # noqa: E402

TZ = "-03:00"


class _StopError(Exception):
    pass


def test_the_seed_reaches_the_library_fit(monkeypatch, tmp_path):
    """Mutant: ``seed=SEED`` back in ``finetune`` sends 0 whatever the arm's seed."""
    chronos = pytest.importorskip("chronos")  # optional: requirements-experiments

    seen = {}

    class Pipe:
        def fit(self, *a, **kw):
            seen.update(kw)
            raise _StopError

    monkeypatch.setattr(
        chronos.Chronos2Pipeline, "from_pretrained", classmethod(lambda *a, **k: Pipe())
    )
    with pytest.raises(_StopError):
        h146.finetune([], [], tmp_path / "F1", seed=7)
    assert seen["seed"] == 7
    with pytest.raises(_StopError):
        h146.finetune([], [], tmp_path / "F0")
    assert seen["seed"] == 0  # H146 unchanged by default


def test_a_cached_checkpoint_of_another_seed_is_refused(tmp_path):
    items = [{"target": np.arange(3.0), "past_covariates": {"f": np.ones(3)}}]
    sel = {"items_sha": h146.items_sha(items), "recipe": {"seed": 0}, "step": 150}
    (tmp_path / "F1").mkdir()
    (tmp_path / "F1" / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(SystemExit, match="another seed"):
        h146._selection("F1", items, [], None, seed=1, out=tmp_path)
    assert h146._selection("F1", items, [], None, seed=0, out=tmp_path)["step"] == 150


def _sel(sha: str, loss: float | None, seed: int) -> dict:
    tl = {} if loss is None else {"5": loss, "10": 0.3}
    return {
        "sha256": {"model.safetensors": sha},
        "train_loss": tl,
        "recipe": {"seed": seed},
    }


def test_the_seed_check_catches_equal_arms():
    ok = h147.seed_check(
        {
            "F0": _sel("a" * 64, 0.24, 0),
            "F1": _sel("b" * 64, 0.31, 1),
            "F2": _sel("c" * 64, 0.27, 2),
        }
    )
    assert ok["ok"] and ok["seeds"] == {"F0": 0, "F1": 1, "F2": 2}
    same_w = {
        "F0": _sel("a" * 64, 0.24, 0),
        "F1": _sel("a" * 64, 0.31, 1),
        "F2": _sel("c" * 64, 0.27, 2),
    }
    assert not h147.seed_check(same_w)["ok"]
    same_l = {
        "F0": _sel("a" * 64, 0.24, 0),
        "F1": _sel("b" * 64, 0.31, 1),
        "F2": _sel("c" * 64, 0.31, 2),
    }
    assert not h147.seed_check(same_l)["ok"]
    no_log = {
        "F0": _sel("a" * 64, 0.24, 0),
        "F1": _sel("b" * 64, None, 1),
        "F2": _sel("c" * 64, 0.27, 2),
    }
    assert not h147.seed_check(no_log)["ok"]


def _world() -> tuple[pd.DataFrame, pd.Series]:
    t = pd.date_range("2023-06-01", "2024-07-01 23:00", freq="h", tz=TZ)
    y = pd.Series(np.arange(len(t), dtype=float), index=t)
    rows = []
    for d in pd.date_range("2024-06-01", "2024-06-20"):
        for h in range(24):
            tt = (d + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            rows.append(
                {
                    "issue_date": d,
                    "hour": h,
                    "target_time": tt,
                    "y": y[tt],
                    "f": 1.0 * h,
                }
            )
    return pd.DataFrame(rows), y


def test_the_path_check_compares_f0_with_its_stored_rows():
    """Oracle by hand: a predictor that returns fixed (3, 48) rows; the stored walk is
    their last 24 steps, sorted per level, written out directly."""
    frame, y = _world()
    arr = np.stack([np.arange(48.0) + 3, np.arange(48.0), np.arange(48.0) + 1])
    stored = pd.DataFrame(
        {"issue_date": pd.Timestamp("2024-06-10"), "hour": np.arange(24),
         "q0.1": np.arange(24.0, 48.0), "q0.5": np.arange(25.0, 49.0),
         "q0.9": np.arange(27.0, 51.0)}
    )  # fmt: skip
    out = h147.path_check(
        lambda inp: arr, frame, y, ["f"], stored, days=("2024-06-10",)
    )
    assert out == {"2024-06-10": 0.0, "ok": True}
    stored.loc[5, "q0.5"] += 0.01
    out = h147.path_check(
        lambda inp: arr, frame, y, ["f"], stored, days=("2024-06-10",)
    )
    assert not out["ok"] and out["2024-06-10"] == pytest.approx(0.01)
    with pytest.raises(SystemExit, match="no rows"):
        h147.path_check(lambda inp: arr, frame, y, ["f"], stored, days=("2024-06-11",))


def test_the_walk_day_refactor_keeps_the_walk():
    """``chronos_walk`` is the concatenation of ``walk_day`` over the issue days."""
    frame, y = _world()
    arr = np.stack([np.arange(48.0), np.arange(48.0) + 1, np.arange(48.0) + 2])
    old = h123.WARMUP_START
    try:
        h123.WARMUP_START = pd.Timestamp("2024-06-18")
        walk = h123.chronos_walk(frame, y, ["f"], lambda inp: arr)
    finally:
        h123.WARMUP_START = old
    assert list(walk["issue_date"].unique()) == list(
        pd.date_range("2024-06-18", "2024-06-20")
    )
    assert np.array_equal(walk["q0.9"].to_numpy()[:24], np.arange(26.0, 50.0))


def test_fbar_is_the_plain_mean_of_the_three_seeds():
    keys = {"issue_date": [pd.Timestamp("2026-01-01")] * 2, "hour": [0, 1]}

    def arm(v):
        return pd.DataFrame(
            {**keys, "q0.1": [v, v], "q0.5": [v + 1, v + 1], "q0.9": [v + 2, v + 2]}
        )

    fbar = h147.mean_arm([arm(1.0), arm(2.0), arm(6.0)])
    assert fbar["q0.1"].tolist() == [3.0, 3.0] and fbar["q0.9"].tolist() == [5.0, 5.0]


def _g(**over):
    g = {
        "skill": {"F1_C9": [0.06, 0.02, 0.09], "F2_C9": [0.05, 0.01, 0.08]},
        "coverage": {"F1": [0.80, 0, 0], "F2": [0.81, 0, 0]},
        "months": {
            "F1": {"2026-01": [0.0, -0.1, 0.1]},
            "F2": {"2026-01": [0.02, -0.03, 0.05]},
        },
    }
    g.update(over)
    return g


def test_gate_items_and_labels():
    assert (
        h147.gate(_g())["label"]
        == "o ganho do ajuste fino se repete nas sementes 1 e 2"
    )
    out = h147.gate(
        _g(skill={"F1_C9": [0.06, 0.02, 0.09], "F2_C9": [-0.05, -0.08, -0.01]})
    )
    assert out["label"] == "o ganho do ajuste fino não se repete" and not out["passes"]
    out = h147.gate(
        _g(skill={"F1_C9": [0.06, 0.02, 0.09], "F2_C9": [0.01, -0.01, 0.03]})
    )
    assert out["label"] == "inconclusivo (falha: F2_1_crps)"
    assert not h147.gate(_g(coverage={"F1": [0.83, 0, 0], "F2": [0.80, 0, 0]}))[
        "items"
    ]["F1_2_coverage"]
    months = {
        "F1": {"2026-01": [0.0, -0.1, 0.1]},
        "F2": {"2026-02": [-0.05, -0.08, -0.01]},
    }
    assert not h147.gate(_g(months=months))["items"]["F2_3_no_month_worse"]


def test_integrity_fails_before_any_f1_f2_number():
    span = [
        *pd.date_range("2025-06-01", periods=14),
        *pd.date_range("2026-01-01", periods=14),
    ]
    days = np.repeat(pd.DatetimeIndex(span).to_numpy(), 24)
    n = len(days)
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, n)
    grid = np.sort(rng.uniform(0, 100, (n, 99)), axis=1)
    row = {
        "y": y,
        "q50": grid[:, 49],
        "lo": grid[:, 9],
        "hi": grid[:, 89],
        "dense": grid,
    }
    rows = {k: row for k in ("A", "C9", "M", "F0", "F1", "F2", "Fbar", "MFbar")}
    with pytest.raises(SystemExit, match="integrity"):
        h147.evaluate(rows, days, None)  # H129's published numbers
    with pytest.raises(SystemExit, match="F0_matches_H146"):
        h147.evaluate(rows, days, 1e6, published=None)
    res = h147.evaluate(rows, days, None, published=None)
    assert res["gate"]["skill"]["F1_C9"][0] == 0.0  # F1 = C9 here: no gain
    assert res["gate"]["spread"] == 0.0
    assert set(res["gate"]["months"]) == {"F0", "F1", "F2"}
    assert not res["decision"]["passes"]


def test_the_pre_registration_sha_is_the_committed_one():
    import algo_gate

    assert algo_gate.prereg_sha(h147.DOC.read_text()) == h147.PREREG_SHA


def test_main_refuses_to_run_below_nice_15(monkeypatch):
    monkeypatch.setenv("NEML_NWP_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(h146.os, "nice", lambda inc: 0)
    with pytest.raises(SystemExit, match="nice -n 15"):
        h147.main([])


def test_f0_reference_reads_h146s_artifacts(tmp_path):
    (tmp_path / "F").mkdir()
    sel = {"sha256": {"model.safetensors": "c3d9ef8895da" + "0" * 52}, "items_sha": "x"}
    (tmp_path / "F" / "selection.json").write_text(json.dumps(sel))
    (tmp_path / "F_walk_c3d9ef8895da.parquet").write_bytes(b"walk")
    res = {"results": {"gate": {"crps": {"F": 848.123456}}}}
    (tmp_path / "results.json").write_text(json.dumps(res))
    out = h147.f0_reference(tmp_path)
    assert out["crps_2026"] == 848.123456
    assert out["walk"].endswith("F_walk_c3d9ef8895da.parquet")
    import hashlib

    assert out["walk_sha256"] == hashlib.sha256(b"walk").hexdigest()
