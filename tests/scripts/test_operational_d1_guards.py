"""operational_d1 guards: NWP years/gaps, model age, sha archive, CLI, cache key."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import operational_d1 as od
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import NWP_FEATURE_PREFIX, obs_cutoff
from models.d1 import D1QuantileModel

# --- item 1: NWP years follow the clock; training on NWP gaps fails closed ------


def test_nwp_years_run_to_the_current_year() -> None:
    now = pd.Timestamp("2026-10-13", tz=FORTALEZA_TZ)
    assert od.nwp_years(now) == (2024, 2025, 2026)
    assert od.nwp_years(pd.Timestamp("2027-01-02", tz=FORTALEZA_TZ)) == (
        2024,
        2025,
        2026,
        2027,
    )
    assert not hasattr(od, "NWP_YEARS")


NWP_COL = f"{NWP_FEATURE_PREFIX}ghi"


def _train_frame(nwp_gap_at: pd.Timestamp | None = None) -> pd.DataFrame:
    days = pd.date_range("2024-02-01", "2024-07-31", freq="D")
    frame = pd.DataFrame(
        {
            "issue_date": np.repeat(days, 24),
            "hour": np.tile(np.arange(24), len(days)),
        }
    )
    frame["target_time"] = [
        (day + pd.Timedelta(days=1, hours=int(h))).tz_localize(FORTALEZA_TZ)
        for day, h in zip(frame["issue_date"], frame["hour"], strict=True)
    ]
    frame["y"] = 1.0 + (frame["hour"] % 5)
    frame["scale"] = 10.0
    frame[NWP_COL] = np.linspace(0, 1, len(frame))
    if nwp_gap_at is not None:
        frame.loc[frame["issue_date"] == nwp_gap_at, NWP_COL] = np.nan
    return frame


def test_fit_month_model_aborts_on_nwp_gaps_in_the_training_window() -> None:
    frame = _train_frame(nwp_gap_at=pd.Timestamp("2024-05-10"))
    with pytest.raises(RuntimeError, match="NWP.*NaN"):
        od.fit_month_model(
            frame, ["hour", NWP_COL], od.NWP_TRAIN_START, pd.Timestamp("2024-07-01")
        )


def test_fit_month_model_ignores_gaps_before_the_nwp_archive_start() -> None:
    frame = _train_frame(nwp_gap_at=pd.Timestamp("2024-02-10"))  # < 2024-03-01
    model = od.fit_month_model(
        frame, ["hour", NWP_COL], od.NWP_TRAIN_START, pd.Timestamp("2024-07-01")
    )
    assert model.features == ["hour", NWP_COL]


def test_fit_month_model_without_nwp_features_needs_no_nwp() -> None:
    frame = _train_frame(nwp_gap_at=pd.Timestamp("2024-05-10"))
    model = od.fit_month_model(
        frame, ["hour"], frame["issue_date"].min(), pd.Timestamp("2024-07-01")
    )
    assert model.features == ["hour"]


# --- item 3: artifact age -----------------------------------------------------


def test_check_model_age_levels(caplog: pytest.LogCaptureFixture) -> None:
    day = pd.Timestamp("2026-10-13")
    expected = str(obs_cutoff(pd.Timestamp("2026-10-01")))
    with caplog.at_level(logging.WARNING):
        od.check_model_age("sol", expected, day)
        od.check_model_age("sol", "2026-10-05 00:00:00-03:00", day)  # newer is fine
    assert caplog.text == ""
    behind = str(obs_cutoff(pd.Timestamp("2026-09-01")))  # last month's refit
    with caplog.at_level(logging.WARNING):
        od.check_model_age("sol", behind, day)
    assert "refit" in caplog.text and "2026-08-31" in caplog.text
    missed = str(obs_cutoff(pd.Timestamp("2026-09-01")) - pd.Timedelta(hours=1))
    with pytest.raises(RuntimeError, match="refit"):
        od.check_model_age("sol", missed, day)


# --- item 6: archive ----------------------------------------------------------


def _model() -> D1QuantileModel:
    return D1QuantileModel(["hour"], params={"n_estimators": 3}).fit(_train_frame())


def test_archive_model_copies_by_sha_and_never_overwrites(tmp_path: Path) -> None:
    src = tmp_path / "models" / "sol.json.gz"
    digest = _model().save(src, meta={"trained_through": "x"})
    archive = tmp_path / "archive"
    copy = od.archive_model(src, archive, "sol", digest)
    assert copy == archive / f"sol_{digest[:12]}.json.gz"
    assert copy.read_bytes() == src.read_bytes()
    copy.write_bytes(b"sentinel")  # an existing archive entry is immutable
    assert od.archive_model(src, archive, "sol", digest).read_bytes() == b"sentinel"


def test_ne_stage_refit_archives_what_it_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _train_frame()
    # no variants file: the GFS-only refit (the multi-NWP one is in test_nwp_variants)
    monkeypatch.setattr(od, "NWP_VARIANTS_JSON", tmp_path / "no_variants.json")
    monkeypatch.setattr(od, "stage_nwp", lambda s: None)
    monkeypatch.setattr(od, "load_store_generation", lambda t: None)
    monkeypatch.setattr(od, "build_frames", lambda *a, **k: (frame, [], ["hour"]))
    monkeypatch.setattr(od, "fit_month_model", lambda *a: _model())
    models, archive = tmp_path / "models", tmp_path / "archive"
    od.stage_refit(
        None, month=pd.Timestamp("2024-07-01"), models_dir=models, archive_dir=archive
    )
    for tech in ("sol", "eol"):
        live = models / f"{tech}.json.gz"
        sha = D1QuantileModel.load(live).meta["sha256"]
        assert (
            archive / f"{tech}_{sha[:12]}.json.gz"
        ).read_bytes() == live.read_bytes()


# --- item 9: CLI, docs, walk-forward cache key --------------------------------


def test_recompute_flag_with_hidden_refit_alias() -> None:
    parser = od.build_parser()
    assert parser.parse_args(["--recompute"]).recompute is True
    assert parser.parse_args(["--refit"]).recompute is True
    assert parser.parse_args([]).recompute is False
    assert parser.parse_args(["--stage", "refit"]).recompute is False
    assert "--refit" not in parser.format_help()
    assert "--recompute" in parser.format_help()


def test_assumptions_name_the_real_oni_cache() -> None:
    assert "enso_oni_cache_operational" not in od.ASSUMPTIONS
    assert "data/operational/oni.parquet" in od.ASSUMPTIONS


class _Settings:
    def __init__(self, root: Path) -> None:
        self.processed_dir = root


def test_walk_forward_cache_is_keyed_by_the_feature_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _train_frame()
    calls = []

    def fake_walk(frame, features, start):  # noqa: ANN001, ANN202
        calls.append(list(features))
        return frame.assign(**{"q0.5": 1.0})

    monkeypatch.setattr(od, "walk_forward", fake_walk)
    settings = _Settings(tmp_path)
    start = pd.Timestamp("2024-03-01")

    def get(features: list[str], *, recompute: bool = False) -> pd.DataFrame:
        return od.cached_walk_forward(
            settings, "x", frame, features, start, recompute=recompute
        )

    get(["hour"])
    get(["hour"])
    assert calls == [["hour"]]  # second call is a cache hit
    get(["hour", "other"])  # same last issue_date, different features
    assert calls == [["hour"], ["hour", "other"]]
    get(["hour", "other"])
    assert len(calls) == 2
    get(["hour", "other"], recompute=True)
    assert len(calls) == 3
