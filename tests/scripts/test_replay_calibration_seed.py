"""A replay uses the calibration seed of the emission, not the one on disk today.

The calibration history is ``backtest seed + earlier logs``. The logs are locked, the
seed (``data/operational/calib_seed_<tech>.parquet``) is rewritten by a refit. A
snapshot only pinned the *hash* of the history, so after a refit every older
emission replayed approximately. The emission now also keeps the seed it read,
content-addressed next to the snapshot (``inputs/calib_seed_<tech>_<h12>.parquet``,
one file per distinct seed).
"""

from __future__ import annotations

import logging
from pathlib import Path

import forecast_daily
import pandas as pd
import pytest
import replay_inputs as ri
import test_forecast_daily as t

# the NE tests' fixtures (synthetic models, store and seeds) and helpers
trained = t.trained
workspace = t.workspace
_run, _replay, _forbid_network = t._run, t._replay, t._forbid_network


def _seed(shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "hour": [0, 1],
            "target_time": pd.to_datetime(["2025-01-02", "2025-01-03"]).tz_localize(
                "America/Fortaleza"
            ),
            "q0.1": [1.0 + shift, 2.0],
            "q0.5": [1 / 3, 2.5],
            "q0.9": [3.0, 4.0],
        }
    )


def test_a_stored_seed_round_trips_exactly_and_is_written_once(tmp_path: Path) -> None:
    seed = _seed()
    path = ri.publish_seed(tmp_path, "sol", seed)
    assert path.parent == tmp_path
    assert path.name.startswith("calib_seed_sol_")
    assert ri.publish_seed(tmp_path, "sol", seed) == path  # same seed: same file
    (back,) = ri.stored_seeds(tmp_path, "sol")
    assert ri.table_sha256(back) == ri.table_sha256(seed)
    assert ri.stored_seeds(tmp_path, "eol") == []
    ri.publish_seed(tmp_path, "sol", _seed(shift=1.0))
    assert (
        len(ri.stored_seeds(tmp_path, "sol")) == 2
    )  # a rewritten seed is another file


def test_a_stored_seed_that_does_not_match_its_name_is_refused(tmp_path: Path) -> None:
    path = ri.publish_seed(tmp_path, "sol", _seed())
    _seed(shift=2.0).to_parquet(path)  # altered after the fact
    with pytest.raises(ri.SnapshotError, match="does not match"):
        ri.stored_seeds(tmp_path, "sol")


def _rewrite_seeds(workspace: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # noqa: ANN202
    """What a refit does: the seed on disk becomes another table."""
    new = {}
    for tech in ("sol", "eol"):
        seed = pd.read_parquet(forecast_daily.calib_seed_path(tech))
        seed["q0.5"] = seed["q0.5"] * 1.05 + 3.0  # the calibrator scores the median
        new[tech] = tmp_path / f"refit_{tech}.parquet"
        seed.to_parquet(new[tech])
    monkeypatch.setattr(forecast_daily, "calib_seed_path", lambda t: new[t])


def test_the_emission_keeps_the_seed_it_read(workspace: dict) -> None:
    _run(workspace)
    for tech in ("sol", "eol"):
        (stored,) = ri.stored_seeds(workspace["out"] / "inputs", tech)
        on_disk = pd.read_parquet(forecast_daily.calib_seed_path(tech))
        assert ri.table_sha256(stored) == ri.table_sha256(on_disk[list(stored.columns)])


def test_replay_after_a_seed_refit_is_still_bit_for_bit(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = _run(workspace)
    _rewrite_seeds(workspace, monkeypatch, tmp_path)
    _forbid_network(monkeypatch)
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


def test_a_snapshot_without_a_stored_seed_still_warns_and_does_not_crash(
    workspace: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Snapshots made before the seed was kept (the committed 2026-10-17 / 10-18)."""
    _run(workspace)
    for path in (workspace["out"] / "inputs").glob("calib_seed_*.parquet"):
        path.unlink()
    _rewrite_seeds(workspace, monkeypatch, tmp_path)
    _forbid_network(monkeypatch)
    with caplog.at_level(logging.WARNING):
        _, exact = _replay(workspace, tmp_path)
    assert exact is False
    assert "replay APPROXIMATE" in caplog.text
