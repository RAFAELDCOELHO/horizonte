# ruff: noqa: F811
"""ne_points_reg_bag (docs/results/ne_points_reg_bag.md, H103): ne_points' recipe with
H98's regularization R at 8 seeds, served as the mean of the members' quantiles, from
one artifact (the seed-0 model with the other seeds' boosters in its meta).

The same promises as ne_points: production is untouched (bit for bit, even when this
shadow fails), the 18 points are fetched once for both shadows, the log is write-once
and replays bit for bit, and the bag is exactly the H103 operation."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import forecast_daily
import numpy as np
import operational_d1
import pandas as pd
import pytest
import shadow
import train_shadow
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    DAY,
    _forbid_network,
    _revise_store,
    trained,
    workspace,
)
from test_shadow import (
    _no_snapshot_hash,
    _run,
    _shadow_file,
    _variant,
    assert_write_once,
    drop_production_log,
)
from test_shadow_points import (  # noqa: F401 -- the points fixtures
    BASE,
    COLS,
    EXTRAS,
    MODELS,
    POINTS,
    trained_points,
)

from data.operational import obs_cutoff
from models import d1
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_ensemble_control  # noqa: E402
import ne_nwp_points as pts  # noqa: E402
from ne_per_nwp import combine  # noqa: E402

BAG = "ne_points_reg_bag"
ALL = (*BASE, POINTS, BAG)
FEW = (0, 1, 2)  # 3 of the 8 seeds keep the synthetic fits fast; the registry pins 8
MONTH = DAY.to_period("M").to_timestamp()
SYNTH_WARMUP = pd.Timestamp("2025-06-01")  # the synthetic history starts 2025-04


@pytest.fixture(scope="module")
def trained_bag(trained_points: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_points_reg_bag`` published by ``train_shadow.publish_bag`` on
    the points frame, with its seed."""
    root = tmp_path_factory.mktemp("bag")
    frame, feats = trained_points["frame"], trained_points["features"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_shadow, "BAG_SEEDS", FEW)
        mp.setitem(d1._PARAMS, "n_estimators", 20)
        sha = train_shadow.publish_bag(frame, feats, MONTH, root, variant=BAG)
        bag = train_shadow.fit_bag(frame, feats, MONTH)
    train = frame[frame["target_time"] <= obs_cutoff(MONTH)]
    seed = pd.concat([train, bag.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "eol_points_reg_bag_seed.parquet")
    return {"dir": root, "sha": sha, "bag": bag, "frame": frame, "features": feats}


@pytest.fixture()
def bag_ws(
    workspace: dict,
    trained_points: dict,
    trained_bag: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """The NE workspace with ne_points and the bag active, a live Open-Meteo to fetch
    from (counting the calls)."""
    shutil.copytree(trained_points["dir"], workspace["models"] / "shadow")
    for f in trained_bag["dir"].iterdir():
        target = workspace["models"] / "shadow" / f.name
        if f.is_dir():
            shutil.copytree(f, target, dirs_exist_ok=True)
        else:
            shutil.copy(f, target)
    state: dict = {"calls": [], "frames": dict(trained_points["frames"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        if model is None:
            return workspace["nwp"]
        key = f"points:{model}" if len(locations) == len(pts.POINTS) else model
        frame = state["frames"][key]
        if isinstance(frame, Exception):
            raise frame
        return frame

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",))
        for n in (POINTS, BAG)
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state}


# --------------------------------------------------------------------------- #
# Registry and tables
# --------------------------------------------------------------------------- #


def test_the_registry_declares_the_bag_wind_only_descriptive_from_the_26th() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[BAG]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",) and variant.primary == "crps"
    assert variant.family is False and variant.versus == POINTS
    assert variant.start == pd.Timestamp("2026-10-26")
    assert "docs/results/ne_points_reg_bag.md" in variant.description
    assert shadow.BUILDERS[BAG] is shadow.BUILDERS[POINTS]
    fields = ("correct", "scaled", "own_seed", "own_grid", "hl", "scale_hl", "cutband")
    same = [
        getattr(shadow.RECIPES[BAG], f) == getattr(shadow.RECIPES[POINTS], f)
        for f in fields
    ]
    assert all(same) and shadow.RECIPES[BAG].own_seed
    assert shadow.SHADOW_POINTS[BAG] == shadow.SHADOW_POINTS[POINTS] == MODELS
    assert shadow.SHADOW_NWP[BAG] == shadow.SHADOW_NWP[POINTS]
    assert shadow.SHADOW_ARTIFACT[BAG] == "eol_points_reg_bag"
    assert shadow.OWN_TECH[BAG] == "eol"
    assert train_shadow.BAG_SEEDS == tuple(range(8))
    assert train_shadow.BAG_PARAMS == {"colsample_bytree": 0.7, "min_child_samples": 40}


# --------------------------------------------------------------------------- #
# The bag is H103's operation, and the artifact carries it
# --------------------------------------------------------------------------- #


def _finite(trained_bag: dict) -> pd.DataFrame:
    """300 rows with every feature finite (the first rows of the synthetic history
    have NaN lags, so ``head(300)`` compared nothing a member could vary on)."""
    frame, feats = trained_bag["frame"], trained_bag["features"]
    return frame[frame[feats].notna().all(axis=1)].tail(300)


def test_the_bag_predicts_the_h103_mean_of_the_members(trained_bag: dict) -> None:
    bag, frame = trained_bag["bag"], _finite(trained_bag)
    assert len(bag.members) == len(FEW)
    preds = [m.predict(frame)[COLS[3:]].to_numpy(float) for m in bag.members]
    assert all(np.isfinite(p).all() and p.std() > 0 for p in preds)  # not empty/flat
    want = combine(preds, [1 / len(preds)] * len(preds))
    np.testing.assert_array_equal(bag.predict(frame).to_numpy(float), want)
    for p in preds:  # a mean of all the members, not one of them nor a subset
        assert not np.allclose(want, p)
    for k in range(len(preds)):
        rest = [p for i, p in enumerate(preds) if i != k]
        assert not np.allclose(want, combine(rest, [1 / len(rest)] * len(rest)))


def test_a_bag_member_is_walk_forward_with_r_at_its_seed(
    trained_bag: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the H103 walk-forward (``walk_forward_with``) fits for the month."""
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    # the synthetic history starts in 2025-04: no month before it has training rows
    monkeypatch.setattr(operational_d1, "WARMUP_START", SYNTH_WARMUP)
    frame, feats = trained_bag["frame"], trained_bag["features"]
    month = MONTH - pd.DateOffset(months=1)
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    for k in (0, 2):
        member = train_shadow.fit_bag_member(frame, feats, month, k)
        walk = ne_ensemble_control.walk_forward_with(
            frame, feats, {**train_shadow.BAG_PARAMS, "random_state": k}
        )
        rows = walk[walk["issue_date"].dt.to_period("M") == month.to_period("M")]
        np.testing.assert_array_equal(
            member.predict(test)[COLS[3:]].to_numpy(float),
            rows[COLS[3:]].to_numpy(float),
        )


def test_the_artifact_loads_back_as_the_same_bag(trained_bag: dict) -> None:
    path = trained_bag["dir"] / "eol_points_reg_bag.json.gz"
    loaded = D1QuantileModel.load(path)
    assert loaded.meta["sha256"] == trained_bag["sha"]
    assert loaded.meta["bag_seeds"] == list(FEW)
    assert [m["random_state"] for m in loaded.meta["bag_members"]] == list(FEW[1:])
    assert loaded.meta["promotion"]["decision"] == "promoted"
    bag = shadow.BagModel.from_artifact(loaded)
    assert isinstance(bag, shadow.BagModel) and len(bag.members) == len(FEW)
    assert bag.meta is loaded.meta and bag.features == loaded.features
    frame = _finite(trained_bag)
    pd.testing.assert_frame_equal(
        bag.predict(frame), trained_bag["bag"].predict(frame), check_exact=True
    )
    assert (trained_bag["dir"] / "archive").is_dir()
    assert any((trained_bag["dir"] / "cards").iterdir())


def test_an_artifact_without_a_bag_is_served_as_it_is(trained_points: dict) -> None:
    plain = D1QuantileModel.load(trained_points["dir"] / "eol_points.json.gz")
    assert shadow.BagModel.from_artifact(plain) is plain


def test_the_seed_is_the_bags_walk_forward_cut_before_start(
    trained_bag: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_shadow, "BAG_SEEDS", (0, 1))
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 10)
    monkeypatch.setattr(train_shadow, "WARMUP_START", SYNTH_WARMUP)
    start = MONTH - pd.DateOffset(months=1) + pd.Timedelta(days=14)  # mid-month
    variant = shadow.Variant(BAG, "ne", "t", start, "active", ("eol",))
    monkeypatch.setattr(train_shadow, "load_registry", lambda *a, **k: [variant])
    frame, feats = trained_bag["frame"], trained_bag["features"]
    seed = train_shadow.bag_seed(frame, feats)
    assert list(seed.columns) == shadow.HISTORY_COLS
    assert seed["issue_date"].max() < start
    month = seed["issue_date"].max().to_period("M").to_timestamp()
    rows = seed[seed["issue_date"].dt.to_period("M") == month.to_period("M")]
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    test = test[test["issue_date"] < start]
    want = train_shadow.fit_bag(frame, feats, month).predict(test)
    np.testing.assert_array_equal(rows[COLS[3:]].to_numpy(), want.to_numpy())


# --------------------------------------------------------------------------- #
# Issue: next to production and ne_points, from the same snapshot
# --------------------------------------------------------------------------- #


def test_the_bag_is_issued_next_to_production_from_the_same_snapshot(
    bag_ws: dict, trained_bag: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[int] = []
    real = shadow.BagModel.predict

    def spy(self, frame):  # noqa: ANN001, ANN202
        served.append(len(self.members))
        return real(self, frame)

    monkeypatch.setattr(shadow.BagModel, "predict", spy)
    prod = _run(bag_ws)
    assert served == [len(FEW)]  # the issue served the bag, not its seed-0 member
    logged = pd.read_parquet(_shadow_file(bag_ws, BAG))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == BAG).all() and (logged["tech"] == "eol").all()
    assert len(logged) == 24
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(eol[col])
    assert (logged["model_sha256"] == trained_bag["sha"]).all()
    points = pd.read_parquet(_shadow_file(bag_ws, POINTS))
    assert not logged["q50"].equals(points["q50"])
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()


def test_the_18_points_are_fetched_once_for_both_shadows(bag_ws: dict) -> None:
    _run(bag_ws)
    calls = [c for c in bag_ws["state"]["calls"] if c[2] == len(pts.POINTS)]
    assert sorted(calls) == sorted((m, True, 18) for m in MODELS)
    assert _shadow_file(bag_ws, POINTS).exists() and _shadow_file(bag_ws, BAG).exists()


def test_the_bag_log_is_write_once(
    bag_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second emission of the day (production's log gone, so the run reaches the
    shadows again, with a new clock) finds the log and leaves it byte for byte."""
    assert_write_once(
        monkeypatch,
        _shadow_file(bag_ws, BAG),
        BAG,
        lambda i: _run(bag_ws),
        lambda: drop_production_log(bag_ws),
    )


def _without_bag(ws: dict, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    shutil.rmtree(ws["out"])
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(
            POINTS, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    out = _run(ws)
    points = pd.read_parquet(_shadow_file(ws, POINTS))
    shutil.rmtree(ws["out"])
    return out, points


@pytest.mark.parametrize("why", ["none", "artifact_missing", "artifact_corrupt"])
def test_the_bag_never_changes_production_nor_ne_points(
    bag_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """With the bag working, missing or broken, production's served rows and
    ne_points' log are bit for bit what they are without the bag; a broken bag only
    warns and writes no log."""
    path = bag_ws["models"] / "shadow" / "eol_points_reg_bag.json.gz"
    if why == "artifact_missing":
        path.unlink()
    elif why == "artifact_corrupt":
        path.write_bytes(b"not a gzip artifact")
    prod = _run(bag_ws)
    points = pd.read_parquet(_shadow_file(bag_ws, POINTS))
    bag_written = _shadow_file(bag_ws, BAG).exists()
    out = capsys.readouterr().out
    prod_without, points_without = _without_bag(bag_ws, monkeypatch)
    assert _no_snapshot_hash(prod, prod_without)
    pd.testing.assert_frame_equal(
        points.drop(columns=["issued_at"]),
        points_without.drop(columns=["issued_at"]),
        check_exact=True,
    )
    if why == "none":
        assert bag_written
    else:
        assert not bag_written and "::warning::" in out and BAG in out


def test_the_bag_replays_bit_for_bit_from_the_snapshot(
    bag_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(bag_ws)
    logged = pd.read_parquet(_shadow_file(bag_ws, BAG))
    _revise_store(bag_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=bag_ws["out"],
        models_dir=bag_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / BAG / _shadow_file(bag_ws, BAG).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_the_replay_finds_the_bag_by_the_sha_in_the_log(
    bag_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrained since the issue: the log's bag is in the shadow archive, and it is
    served as the bag, not as its seed-0 member."""
    _run(bag_ws)
    shadow_dir = bag_ws["models"] / "shadow"
    active = shadow_dir / "eol_points_reg_bag.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archived = shadow_dir / "archive" / f"eol_points_reg_bag_{sha[:12]}.json.gz"
    assert archived.exists()
    active.unlink()
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=bag_ws["out"],
        models_dir=bag_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)


def test_red_control_serving_the_seed0_member_alone_fails_the_replay(
    bag_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(bag_ws)
    monkeypatch.setattr(shadow.BagModel, "from_artifact", classmethod(lambda c, m: m))
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=bag_ws["out"],
        models_dir=bag_ws["models"],
        shadow_exact=exact,
    )
    assert exact[BAG] is False and exact[POINTS] is True


# --------------------------------------------------------------------------- #
# The extras are production's: no new Open-Meteo model
# --------------------------------------------------------------------------- #


def test_the_bag_reads_no_model_ne_points_does_not() -> None:
    assert set(shadow.SHADOW_NWP[BAG]) == set(EXTRAS)


def test_the_bag_refit_reads_the_index_cache_without_fetching_the_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ne_points step of the same refit job syncs the 18 points' index cache; the
    bag's step reads it as it is (no second Open-Meteo fetch on the runner)."""
    seen: dict = {}

    def frame_of(settings, gen, cache, *, sync=True):  # noqa: ANN001, ANN202
        seen["sync"] = sync
        return pd.DataFrame(), []

    def publish(frame, feats, month, models_dir, **kw):  # noqa: ANN001, ANN003, ANN202
        seen["variant"] = kw["variant"]
        return "0" * 64

    monkeypatch.setattr(train_shadow, "points_window_frame", frame_of)
    monkeypatch.setattr(train_shadow, "load_store_generation", lambda tech: pd.Series())
    monkeypatch.setattr(train_shadow, "bag_seed", lambda frame, feats: None)
    monkeypatch.setattr(train_shadow, "publish", publish)
    monkeypatch.setattr(pts, "sync_index", lambda *a, **k: pytest.fail("fetched"))
    train_shadow.main(
        ["--variant", BAG, "--month", "2026-11-01", "--models-dir", str(tmp_path)]
    )
    assert seen == {"sync": False, "variant": BAG}


def _refit_step(name: str) -> str:
    import re

    text = (
        Path(__file__).parents[2] / ".github/workflows/refit-monthly.yml"
    ).read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block


