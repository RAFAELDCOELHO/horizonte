"""Multi-NWP plumbing shared by the week, the morning update and the NE system:
which extra NWPs a target runs on, archive gaps, and the GFS-only fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import operational_d1 as od
import pandas as pd
import plants_d1
import pytest

from data.operational import NWP_FEATURE_PREFIX

IFS, ICON = "ecmwf_ifs025", "icon_global"


def test_multi_nwp_models_match_the_plants_d1_set() -> None:
    assert od.MULTI_NWP_MODELS == plants_d1.EXTRA_NWP_MODELS


# --------------------------------------------------------------------------- #
# nwp_variants.json
# --------------------------------------------------------------------------- #


def test_variants_file_gives_extras_per_unit_and_gfs_for_anything_unknown(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nwp_variants.json"
    path.write_text(
        json.dumps(
            {
                "week": {"p": {"2": [IFS, ICON], "3": [], "4": [IFS]}},
                "morning": {"p": {"today": [ICON]}},
                "ne": {"sol": [IFS]},
            }
        )
    )
    get = lambda *k: od.nwp_extra_models(*k, path=path)  # noqa: E731
    assert get("week", "p", "2") == (IFS, ICON)
    assert get("week", "p", "3") == ()  # decided: GFS
    assert get("week", "p", "6") == ()  # not decided: GFS, never inherited
    assert get("week", "other", "2") == ()
    assert get("morning", "p", "today") == (ICON,)
    assert get("morning", "p", "tomorrow") == ()
    assert get("ne", "sol") == (IFS,)
    assert get("ne", "eol") == ()
    assert get("nothing", "x") == ()


def test_no_variants_file_means_gfs_only(tmp_path: Path) -> None:
    assert od.nwp_extra_models("ne", "sol", path=tmp_path / "missing.json") == ()


def test_the_default_path_is_read_at_call_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"ne": {"eol": [IFS]}}))
    monkeypatch.setattr(od, "NWP_VARIANTS_JSON", path)
    assert od.nwp_extra_models("ne", "eol") == (IFS,)


# --------------------------------------------------------------------------- #
# drop_nwp_gaps
# --------------------------------------------------------------------------- #

COL = f"{NWP_FEATURE_PREFIX}ifs_wind_x"


def _rows(n_days: int = 100, holes: int = 0) -> pd.DataFrame:
    days = pd.date_range("2024-06-01", periods=n_days, freq="D")
    frame = pd.DataFrame({"issue_date": np.repeat(days, 24), "hour": 0})
    frame["y"] = 1.0
    frame[COL] = 1.0
    frame.loc[frame.index[:holes], COL] = np.nan
    return frame


def test_drop_nwp_gaps_drops_the_holes_and_counts_them() -> None:
    kept, dropped = od.drop_nwp_gaps(_rows(holes=10), ["hour", COL], label="t")
    assert dropped == 10 and len(kept) == 2400 - 10 and kept[COL].notna().all()


def test_drop_nwp_gaps_keeps_the_unobserved_live_day() -> None:
    frame = _rows(holes=0)
    frame.loc[frame.index[-24:], ["y", COL]] = np.nan  # the issue day: no y yet
    kept, dropped = od.drop_nwp_gaps(frame, [COL], label="t")
    assert dropped == 0 and len(kept) == len(frame)


def test_drop_nwp_gaps_refuses_a_stale_cache() -> None:
    with pytest.raises(RuntimeError, match="archive gaps"):
        od.drop_nwp_gaps(_rows(holes=200), [COL], label="stale")  # 8 % of the rows


# --------------------------------------------------------------------------- #
# frame_or_fallback
# --------------------------------------------------------------------------- #


def _model(extra: list[str], features: list[str]) -> SimpleNamespace:
    return SimpleNamespace(meta={"nwp_extra": extra}, features=features)


def _builder(calls: list):  # noqa: ANN202
    def build(extra):  # noqa: ANN001, ANN202
        calls.append(None if extra is None else sorted(extra))
        cols = {"a": [1.0], "nwp_g": [1.0]}
        if extra:
            cols |= {f"nwp_{m}": [float(i)] for i, m in enumerate(sorted(extra))}
        return pd.DataFrame(cols)

    return build


GFS_ONLY = _model([], ["a", "nwp_g"])
MULTI = _model([IFS, ICON], ["a", "nwp_g", f"nwp_{IFS}", f"nwp_{ICON}"])
LIVE = {IFS: pd.DataFrame(), ICON: pd.DataFrame()}


def test_a_gfs_only_artifact_builds_without_extras() -> None:
    calls: list = []
    model, frame = od.frame_or_fallback("x", GFS_ONLY, None, {}, _builder(calls))
    assert model is GFS_ONLY and calls == [None] and list(frame) == ["a", "nwp_g"]


def test_a_multi_artifact_with_every_live_run_uses_the_primary() -> None:
    calls: list = []
    model, frame = od.frame_or_fallback("x", MULTI, GFS_ONLY, LIVE, _builder(calls))
    assert model is MULTI and calls == [[IFS, ICON]]
    assert not frame[MULTI.features].isna().any().any()


@pytest.mark.parametrize("down", [[IFS], [ICON], [IFS, ICON]])
def test_a_missing_live_run_falls_back_with_a_warning(
    down: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    live = {m: (None if m in down else LIVE[m]) for m in LIVE}
    calls: list = []
    with caplog.at_level(logging.WARNING, logger="operational_d1"):
        model, frame = od.frame_or_fallback(
            "w D+3", MULTI, GFS_ONLY, live, _builder(calls)
        )
    assert model is GFS_ONLY and calls == [None]
    assert "GFS-only fallback" in caplog.text and "w D+3" in caplog.text
    assert down[0] in caplog.text


def test_a_gap_in_a_model_feature_falls_back_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def build(extra):  # noqa: ANN001, ANN202
        frame = pd.DataFrame({"a": [1.0], "nwp_g": [1.0]})
        if extra:
            frame[f"nwp_{IFS}"] = np.nan  # a live gap
            frame[f"nwp_{ICON}"] = 1.0
        return frame

    with caplog.at_level(logging.WARNING, logger="operational_d1"):
        model, _ = od.frame_or_fallback("x", MULTI, GFS_ONLY, LIVE, build)
    assert model is GFS_ONLY and "live NWP gaps" in caplog.text


def _older_builder(extra):  # noqa: ANN001, ANN202
    frame = _builder([])(extra)
    frame["older_run_used"] = [True]  # fresh run had a hole
    return frame


@pytest.mark.parametrize("model, fallback", [(GFS_ONLY, None), (MULTI, GFS_ONLY)])
def test_a_live_row_on_the_older_run_warns_but_still_issues(
    model: SimpleNamespace,
    fallback: SimpleNamespace | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="operational_d1"):
        got, frame = od.frame_or_fallback(
            "w D+3", model, fallback, LIVE, _older_builder
        )
    assert got is model and len(frame) == 1  # warns, never blocks
    assert "w D+3: 1 live rows took the older NWP run" in caplog.text


def test_a_fallback_twin_frame_on_the_older_run_also_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="operational_d1"):
        od.frame_or_fallback(
            "x", MULTI, GFS_ONLY, {IFS: None, ICON: None}, _older_builder
        )
    assert "took the older NWP run" in caplog.text


def test_a_frame_on_the_fresh_run_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def build(extra):  # noqa: ANN001, ANN202
        frame = _builder([])(extra)
        frame["older_run_used"] = [False]
        return frame

    with caplog.at_level(logging.WARNING, logger="operational_d1"):
        od.frame_or_fallback("x", MULTI, GFS_ONLY, LIVE, build)
    assert "older NWP run" not in caplog.text


def test_no_fallback_artifact_means_no_issue() -> None:
    with pytest.raises(RuntimeError, match="no GFS-only fallback"):
        od.frame_or_fallback(
            "x", MULTI, None, {IFS: None, ICON: LIVE[ICON]}, _builder([])
        )


def test_a_model_whose_features_are_missing_from_the_frame_refuses() -> None:
    wrong = _model([IFS], ["a", "nwp_g", "nwp_zzz"])
    with pytest.raises(RuntimeError, match="missing features"):
        od.frame_or_fallback("x", wrong, GFS_ONLY, {IFS: LIVE[IFS]}, _builder([]))


# --------------------------------------------------------------------------- #
# NE refit: a promoted tech gets a primary and a GFS-only twin
# --------------------------------------------------------------------------- #


def test_ne_stage_refit_writes_a_twin_only_for_the_promoted_tech(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from data.config import Settings
    from data.contracts import FORTALEZA_TZ
    from data.locations import NE_LOCATIONS
    from data.operational import obs_cutoff
    from data.sources.open_meteo import NWP_VARIABLES, nwp_column
    from models.d1 import D1QuantileModel

    hours = pd.date_range(
        pd.Timestamp("2024-06-01", tz=FORTALEZA_TZ),
        pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
        freq="1h",
    )
    rng = np.random.default_rng(0)

    def nwp(seed: int) -> pd.DataFrame:
        valid = pd.date_range(hours[0], hours[-1] + pd.Timedelta(days=3), freq="1h")
        r = np.random.default_rng(seed)
        parts = []
        for loc in NE_LOCATIONS:
            part = pd.DataFrame({"timestamp": valid, "location_id": loc.location_id})
            for variable in NWP_VARIABLES:
                for version in (1, 2):
                    part[nwp_column(variable, version)] = r.uniform(0, 10, len(valid))
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    path = tmp_path / "v.json"
    path.write_text(json.dumps({"ne": {"eol": [IFS, ICON], "sol": []}}))
    monkeypatch.setattr(od, "NWP_VARIANTS_JSON", path)
    monkeypatch.setattr(od, "stage_nwp", lambda s: nwp(1))
    monkeypatch.setattr(
        od,
        "stage_nwp_extra",
        lambda s, models: {m: nwp(i + 2) for i, m in enumerate(models)},
    )
    monkeypatch.setattr(
        od,
        "fetch_oni",
        lambda **k: pd.Series(
            np.linspace(-1, 1, 40),
            index=pd.date_range("2023-01-31", periods=40, freq="ME"),
        ),
    )
    monkeypatch.setattr(
        od,
        "load_store_generation",
        lambda tech: pd.Series(rng.uniform(1000, 2000, len(hours)), index=hours),
    )
    monkeypatch.setattr(
        od,
        "fit_month_model",
        lambda frame, feats, start, month: D1QuantileModel(
            feats, params={"n_estimators": 5}
        ).fit(frame[frame["target_time"] <= obs_cutoff(month)]),
    )
    models = tmp_path / "models"
    od.stage_refit(
        Settings(_env_file=None),
        month=pd.Timestamp("2026-01-01"),
        models_dir=models,
        archive_dir=tmp_path / "archive",
    )
    eol = D1QuantileModel.load(models / "eol.json.gz")
    eol_gfs = D1QuantileModel.load(models / "eol_gfs.json.gz")
    sol = D1QuantileModel.load(models / "sol.json.gz")
    assert eol.meta["nwp_extra"] == [IFS, ICON] and eol_gfs.meta["nwp_extra"] == []
    assert sol.meta["nwp_extra"] == [] and not (models / "sol_gfs.json.gz").exists()
    assert any(f.startswith("nwp_ifs_") for f in eol.features)
    assert not any(f.startswith(("nwp_ifs_", "nwp_icon_")) for f in eol_gfs.features)
    assert len(list((tmp_path / "archive").glob("*.json.gz"))) == 3


def test_drop_nwp_gaps_sees_a_truncated_fresh_run_the_fallback_hid(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rows rescued by the older run have no NaN, but a fresh run missing from 8 %
    of the rows is a stale cache: refuse (training). A few are only logged."""
    stale = _rows()
    stale["older_run_used"] = False
    stale.loc[stale.index[:200], "older_run_used"] = True
    with pytest.raises(RuntimeError, match="older run"):
        od.drop_nwp_gaps(stale, [COL], label="stale")
    few = stale.assign(older_run_used=False)
    few.loc[few.index[:10], "older_run_used"] = True
    with caplog.at_level("INFO"):
        kept, dropped = od.drop_nwp_gaps(few, [COL], label="few")
    assert dropped == 0 and len(kept) == len(few)


def test_drop_nwp_gaps_only_warns_about_a_fallback_on_the_live_day(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = _rows()
    frame["older_run_used"] = False
    live = frame.index[-24:]
    frame.loc[live, "y"] = np.nan
    frame.loc[live[:6], "older_run_used"] = True  # 16/10: six hours of v1 missing
    with caplog.at_level("WARNING"):
        kept, dropped = od.drop_nwp_gaps(frame, [COL], label="live")
    assert dropped == 0 and len(kept) == len(frame)
    assert "older NWP run" in caplog.text
