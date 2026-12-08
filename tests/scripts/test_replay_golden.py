"""Golden replay: a committed snapshot + artifacts + log must reproduce bit for bit.

The fixture (``tests/fixtures/replay``, made by ``make_fixture.py``) is one real NE
issue run on synthetic data. Replaying it uses only the committed files. If any code
(features, calibration, clipping), dependency (numpy / pandas / lightgbm / pvlib) or
artifact changes a single bit of a published column, this test fails -- that is its
purpose. Do not regenerate the fixture to make it pass; first decide whether the
change of the numbers is intended.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import shutil
from pathlib import Path

import forecast_daily
import pandas as pd
import pytest
import replay_inputs as ri

from data.operational import obs_cutoff  # noqa: F401 -- documents the cutoff rule
from models.d1 import D1QuantileModel

FIXTURE = Path(__file__).parents[1] / "fixtures" / "replay"
FIXTURE_PLATFORM = ("Darwin", "arm64")  # where make_fixture.py wrote the fixture
DAY = pd.Timestamp("2026-01-10")


@pytest.fixture()
def fx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fx"
    shutil.copytree(FIXTURE, root)
    monkeypatch.setattr(
        forecast_daily, "calib_seed_path", lambda t: root / f"calib_seed_{t}.parquet"
    )

    def no_network(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("golden replay must not use network or the ONS store")

    for name in ("live_nwp_for_issue", "fetch_oni", "live_extra_nwp"):
        monkeypatch.setattr(forecast_daily, name, no_network)
    monkeypatch.setattr(forecast_daily, "ONS_STORE", root / "does-not-exist.parquet")
    return root


def _replay(root: Path, tmp_path: Path) -> tuple[pd.DataFrame, bool | None]:
    return forecast_daily.replay(
        DAY,
        tmp_path / "out",
        log_dir=root / "log",
        inputs_dir=root / "inputs",
        models_dir=root / "models",
    )


def test_fixture_is_consistent() -> None:
    log = pd.read_parquet(FIXTURE / "log" / "D+1_2026-01-10.parquet")
    (sha,) = log["inputs_sha256"].unique()
    snapshot = ri.locate(FIXTURE / "inputs", DAY, sha)
    assert snapshot is not None
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == sha
    for tech in ("sol", "eol"):
        model = D1QuantileModel.load(FIXTURE / "models" / f"{tech}.json.gz")
        assert model.meta["sha256"] in set(log["model_sha256"])


def test_replay_reproduces_the_logged_issue_bit_for_bit(
    fx: Path, tmp_path: Path
) -> None:
    replayed, exact = _replay(fx, tmp_path)
    logged = pd.read_parquet(fx / "log" / "D+1_2026-01-10.parquet")
    # Bit for bit holds on the platform that wrote the fixture (production emits
    # and replays on the same runner); libm/LightGBM may differ by an ulp elsewhere.
    same_platform = (platform.system(), platform.machine()) == FIXTURE_PLATFORM
    if same_platform:
        assert exact is True
        assert ri.compare_exact(replayed, logged, ["tech", "hour"]) == []
    pd.testing.assert_frame_equal(
        replayed.drop(columns="code_sha"),
        logged.drop(columns="code_sha"),
        check_exact=same_platform,
        rtol=1e-9,
    )


def test_a_one_ulp_change_anywhere_in_the_model_output_fails_the_golden(
    fx: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = D1QuantileModel.predict

    def drifted(self, frame):  # noqa: ANN001, ANN202
        out = real(self, frame)
        out.iloc[0, 0] = out.iloc[0, 0] * (1 + 2**-52)  # one ulp of one cell
        return out

    monkeypatch.setattr(D1QuantileModel, "predict", drifted)
    _, exact = _replay(fx, tmp_path)
    assert exact is False


def test_a_changed_model_artifact_is_not_silently_replayed(
    fx: Path, tmp_path: Path
) -> None:
    path = fx / "models" / "sol.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["meta"]["note"] = "refit"  # any change of content is another sha256
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    with pytest.raises(ri.SnapshotError, match="no artifact with sha256"):
        _replay(fx, tmp_path)


def test_a_changed_snapshot_is_not_used(fx: Path, tmp_path: Path) -> None:
    snapshot = next((fx / "inputs").glob("2026-01-10_ne.parquet"))
    blob = snapshot.read_bytes()
    snapshot.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ri.SnapshotError, match="missing or altered"):
        _replay(fx, tmp_path)
