# ruff: noqa: F811
"""sol_per_nwp (docs/results/ne_per_nwp.md, H91, arm C): the NE solar shadow that serves
the 1/4 mean of the raw quantiles of production's recipe P and of three one-NWP models
(GFS, IFS, ICON), each row sorted, production's calibrator on top, from one artifact (P
with the three one-NWP models in its meta).

The promises of the other own-model shadows: production and the other shadows' logs
are untouched (bit for bit, even when this one fails), no new input is fetched, the log
is write-once and replays bit for bit (also by the sha in the log), and the mean is
exactly H91's operation (``ne_per_nwp.combine``) on H91's members."""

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
    _gen,
    _oni,
    _revise_store,
    trained,
    workspace,
)
from test_shadow import (
    _run,
    _same_bits,
    _shadow_file,
    _variant,
    assert_write_once,
    drop_production_log,
)
from test_shadow_sol_points import (  # noqa: F401 -- sol_points runs next to it
    BASE,
    COLS,
    EXTRAS,
    N_POINTS,
    SOL,
    trained_sol,
)

from data.config import Settings
from data.merge import TECH_SITES
from data.operational import NWP_FEATURE_PREFIX, nwp_feature_names, obs_cutoff
from models import d1
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_per_nwp  # noqa: E402
from ne_per_nwp import combine  # noqa: E402

PER = "sol_per_nwp"
ALL = (*BASE, SOL, PER)
MONTH = DAY.to_period("M").to_timestamp()
SYNTH_WARMUP = pd.Timestamp("2025-06-01")  # the synthetic history starts 2025-04
ARMS = ("Mg", "Mi", "Mc")


@pytest.fixture(scope="module")
def trained_per(trained: dict, trained_sol: dict, tmp_path_factory) -> dict:  # noqa: ANN001
    """A synthetic ``sol_per_nwp`` published by ``train_shadow.publish_per_nwp`` on the
    solar production frame (GFS + IFS + ICON, the extras sol_points' fetch returns),
    with its seed."""
    root = tmp_path_factory.mktemp("per_nwp")
    extras = {m: trained_sol["frames"][m] for m in EXTRAS}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, feats = operational_d1._multi_frames(
            Settings(_env_file=None), "sol", trained["nwp"], extras, EXTRAS,
            gen=_gen("sol"),
        )  # fmt: skip
        mp.setitem(d1._PARAMS, "n_estimators", 20)
        sha = train_shadow.publish_per_nwp(frame, feats, MONTH, root)
        bag = train_shadow.fit_per_nwp(frame, feats, MONTH)
    train = frame[frame["target_time"] <= obs_cutoff(MONTH)]
    seed = pd.concat([train, bag.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "sol_per_nwp_seed.parquet")
    return {"dir": root, "sha": sha, "bag": bag, "frame": frame, "features": feats}


@pytest.fixture()
def per_ws(
    workspace: dict,
    trained_sol: dict,
    trained_per: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """The NE workspace with sol_points and sol_per_nwp active, a live Open-Meteo to
    fetch from (counting the calls)."""
    shutil.copytree(trained_sol["dir"], workspace["models"] / "shadow")
    for f in trained_per["dir"].iterdir():
        target = workspace["models"] / "shadow" / f.name
        if f.is_dir():
            shutil.copytree(f, target, dirs_exist_ok=True)
        else:
            shutil.copy(f, target)
    state: dict = {"calls": [], "frames": dict(trained_sol["frames"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        if model is None:
            return workspace["nwp"]
        prefix = "sol_points:" if len(locations) == N_POINTS else ""
        return state["frames"][f"{prefix}{model}"]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    _registry(monkeypatch, (SOL, PER))
    return {**workspace, "state": state}


def _registry(monkeypatch: pytest.MonkeyPatch, solar: tuple[str, ...]) -> None:
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("sol",))
        for n in solar
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)


def _sunny(trained_per: dict) -> pd.DataFrame:
    """300 daytime rows of the last training month, every feature finite (the first
    rows of the synthetic history have NaN lags, and a night row is 0 for every
    member: neither tells the members apart)."""
    frame, feats = trained_per["frame"], trained_per["features"]
    ok = frame[feats].notna().all(axis=1) & (frame["clearsky_ghi"] > 0)
    ok &= frame["issue_date"] >= MONTH - pd.DateOffset(months=1)
    return frame[ok].head(300)


# --------------------------------------------------------------------------- #
# Registry and tables
# --------------------------------------------------------------------------- #


def test_the_registry_declares_sol_per_nwp_solar_only_from_the_26th() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[PER]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("sol",) and variant.primary == "crps"
    assert variant.versus is None  # the incumbent is production
    assert variant.family is True  # the H91 rule, m = 12 (user decision)
    assert variant.start == pd.Timestamp("2026-10-26")
    assert "docs/results/ne_per_nwp.md" in variant.description
    assert shadow.RECIPES[PER].own_seed and not shadow.RECIPES[PER].own_grid
    assert shadow.BUILDERS[PER] is shadow.issue_ne_aifs  # production's frame
    assert shadow.SHADOW_ARTIFACT[PER] == "sol_per_nwp"
    assert shadow.OWN_TECH[PER] == "sol"
    # production's own NWPs only: no fetch it would not do anyway, no points
    assert shadow.SHADOW_NWP[PER] == operational_d1.nwp_extra_models("ne", "sol")
    assert PER not in shadow.SHADOW_POINTS and PER not in shadow.SHADOW_SOLAR_POINTS


def test_sol_per_nwp_fetches_nothing_production_does_not(per_ws: dict) -> None:
    _run(per_ws)
    with_per = sorted(map(str, per_ws["state"]["calls"]))
    shutil.rmtree(per_ws["out"])
    per_ws["state"]["calls"].clear()
    with pytest.MonkeyPatch.context() as mp:
        _registry(mp, (SOL,))
        _run(per_ws)
    assert sorted(map(str, per_ws["state"]["calls"])) == with_per


# --------------------------------------------------------------------------- #
# The members are H91's, the mean is H91's operation, the artifact carries them
# --------------------------------------------------------------------------- #


def test_the_members_partition_productions_nwp_columns(trained_per: dict) -> None:
    """P is production's feature list; each one-NWP member is P's non-NWP features
    plus only its model's columns, and the three NWP parts partition P's."""
    feats = trained_per["features"]
    members = trained_per["bag"].members
    assert members[0].features == feats
    base = [f for f in feats if not f.startswith(NWP_FEATURE_PREFIX)]
    parts: list[str] = []
    for member, arm in zip(members[1:], ARMS, strict=True):
        assert member.features[: len(base)] == base
        own = member.features[len(base) :]
        names = {
            n
            for s in TECH_SITES["sol"]
            for n in nwp_feature_names(s, ne_per_nwp.NWP[arm])
        }
        assert own and set(own) <= names
        parts += own
    nwp = [f for f in feats if f.startswith(NWP_FEATURE_PREFIX)]
    assert len(parts) == len(set(parts)) and sorted(parts) == sorted(nwp)


def test_the_mean_is_ne_per_nwp_combine_of_the_four_members(trained_per: dict) -> None:
    bag, frame = trained_per["bag"], _sunny(trained_per)
    assert len(bag.members) == 4
    preds = [m.predict(frame)[COLS[3:]].to_numpy(float) for m in bag.members]
    assert all(np.isfinite(p).all() and (p[:, 1] > 0).any() for p in preds)
    want = combine(preds, [0.25] * 4)
    np.testing.assert_array_equal(bag.predict(frame).to_numpy(float), want)
    for p in preds:  # four different members, not one of them
        assert not np.allclose(want, p)


def test_each_member_is_the_h91_walk_forward_fit_of_the_month(
    trained_per: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What ``ne_per_nwp.run_series`` fits for the month (``walk_forward`` on P's and
    on each one-NWP feature list), member by member and in the order P, Mg, Mi, Mc."""
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    monkeypatch.setattr(operational_d1, "WARMUP_START", SYNTH_WARMUP)
    frame, feats = trained_per["frame"], trained_per["features"]
    month = MONTH - pd.DateOffset(months=1)
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    bag = train_shadow.fit_per_nwp(frame, feats, month)
    lists = train_shadow.per_nwp_lists(feats)
    for member, f in zip(bag.members, (feats, *(lists[a] for a in ARMS)), strict=True):
        assert member.features == f
        walk = operational_d1.walk_forward(frame, f, operational_d1.NWP_TRAIN_START)
        rows = walk[walk["issue_date"].dt.to_period("M") == month.to_period("M")]
        np.testing.assert_array_equal(
            member.predict(test)[COLS[3:]].to_numpy(float),
            rows[COLS[3:]].to_numpy(float),
        )


def test_the_artifact_loads_back_as_the_same_four_members(trained_per: dict) -> None:
    path = trained_per["dir"] / "sol_per_nwp.json.gz"
    loaded = D1QuantileModel.load(path)
    assert loaded.meta["sha256"] == trained_per["sha"]
    assert loaded.meta["promotion"]["decision"] == "promoted"
    payloads = loaded.meta["bag_members"]
    assert [p["arm"] for p in payloads] == list(ARMS)
    assert [p["nwp"] for p in payloads] == [ne_per_nwp.NWP[a] for a in ARMS]
    bag = shadow.BagModel.from_artifact(loaded)
    assert isinstance(bag, shadow.BagModel) and len(bag.members) == 4
    assert bag.meta is loaded.meta and bag.features == loaded.features
    lists = train_shadow.per_nwp_lists(trained_per["features"])
    assert [m.features for m in bag.members[1:]] == [lists[a] for a in ARMS]
    frame = _sunny(trained_per)
    pd.testing.assert_frame_equal(
        bag.predict(frame), trained_per["bag"].predict(frame), check_exact=True
    )
    assert (trained_per["dir"] / "archive").is_dir()
    assert any((trained_per["dir"] / "cards").iterdir())


def test_the_seed_is_arm_cs_walk_forward_cut_before_start(
    trained_per: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 10)
    monkeypatch.setattr(train_shadow, "WARMUP_START", SYNTH_WARMUP)
    start = MONTH - pd.DateOffset(months=1) + pd.Timedelta(days=14)  # mid-month
    variant = shadow.Variant(PER, "ne", "t", start, "active", ("sol",))
    monkeypatch.setattr(train_shadow, "load_registry", lambda *a, **k: [variant])
    frame, feats = trained_per["frame"], trained_per["features"]
    seed = train_shadow.bag_seed(frame, feats, PER, fit=train_shadow.fit_per_nwp)
    assert list(seed.columns) == shadow.HISTORY_COLS
    assert seed["issue_date"].max() == start - pd.Timedelta(days=1)
    month = seed["issue_date"].max().to_period("M").to_timestamp()
    rows = seed[seed["issue_date"].dt.to_period("M") == month.to_period("M")]
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    # the walk predicts the whole month, then cuts (the same rows, the same summation
    # order of the mean: a shorter input can differ by 1 ulp)
    want = train_shadow.fit_per_nwp(frame, feats, month).predict(test)
    want = want[(test["issue_date"] < start).to_numpy()]
    np.testing.assert_array_equal(rows[COLS[3:]].to_numpy(), want.to_numpy())


# --------------------------------------------------------------------------- #
# Issue: next to production and sol_points, from the same snapshot
# --------------------------------------------------------------------------- #


def test_sol_per_nwp_is_issued_next_to_production_from_the_same_snapshot(
    per_ws: dict, trained_per: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[int] = []
    real = shadow.BagModel.predict

    def spy(self, frame):  # noqa: ANN001, ANN202
        served.append(len(self.members))
        return real(self, frame)

    monkeypatch.setattr(shadow.BagModel, "predict", spy)
    prod = _run(per_ws)
    assert served == [4]  # the issue served the mean, not P alone
    logged = pd.read_parquet(_shadow_file(per_ws, PER))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == PER).all() and (logged["tech"] == "sol").all()
    assert len(logged) == 24
    sol = prod[prod["tech"] == "sol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(sol[col])
    assert (logged["model_sha256"] == trained_per["sha"]).all()
    assert not logged["q50"].equals(sol["q50"])
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()


def test_the_sol_per_nwp_log_is_write_once(
    per_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second emission of the day (production's log gone, so the run reaches the
    shadows again, with a new clock) finds the log and leaves it byte for byte."""
    assert_write_once(
        monkeypatch,
        _shadow_file(per_ws, PER),
        PER,
        lambda i: _run(per_ws),
        lambda: drop_production_log(per_ws),
    )


def _without_per(ws: dict, monkeypatch: pytest.MonkeyPatch) -> tuple:
    shutil.rmtree(ws["out"])
    _registry(monkeypatch, (SOL,))
    out = _run(ws)
    others = {n: pd.read_parquet(_shadow_file(ws, n)) for n in (*BASE, SOL)}
    shutil.rmtree(ws["out"])
    return out, others


@pytest.mark.parametrize("why", ["none", "artifact_missing", "artifact_corrupt"])
def test_sol_per_nwp_never_changes_production_nor_the_other_shadows(
    per_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """With sol_per_nwp working, missing or broken, production's served rows and the
    other shadows' logs are bit for bit what they are without it (the snapshot too:
    it fetches nothing); a broken one only warns and writes no log."""
    path = per_ws["models"] / "shadow" / "sol_per_nwp.json.gz"
    if why == "artifact_missing":
        path.unlink()
    elif why == "artifact_corrupt":
        path.write_bytes(b"not a gzip artifact")
    prod = _run(per_ws)
    others = {n: pd.read_parquet(_shadow_file(per_ws, n)) for n in (*BASE, SOL)}
    per_written = _shadow_file(per_ws, PER).exists()
    out = capsys.readouterr().out
    prod_without, others_without = _without_per(per_ws, monkeypatch)
    assert _same_bits(prod, prod_without)
    for name, log in others.items():
        assert _same_bits(log, others_without[name]), name
    if why == "none":
        assert per_written
    else:
        assert not per_written and "::warning::" in out and PER in out


def test_sol_per_nwp_replays_bit_for_bit_from_the_snapshot(
    per_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(per_ws)
    logged = pd.read_parquet(_shadow_file(per_ws, PER))
    _revise_store(per_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=per_ws["out"],
        models_dir=per_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / PER / _shadow_file(per_ws, PER).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_the_replay_finds_sol_per_nwp_by_the_sha_in_the_log(
    per_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrained since the issue: the log's artifact is in the shadow archive, and it
    is served as the four-member mean, not as P."""
    _run(per_ws)
    shadow_dir = per_ws["models"] / "shadow"
    active = shadow_dir / "sol_per_nwp.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    assert (shadow_dir / "archive" / f"sol_per_nwp_{sha[:12]}.json.gz").exists()
    active.unlink()
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=per_ws["out"],
        models_dir=per_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)


def test_red_control_serving_p_alone_fails_the_replay(
    per_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(per_ws)
    monkeypatch.setattr(shadow.BagModel, "from_artifact", classmethod(lambda c, m: m))
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=per_ws["out"],
        models_dir=per_ws["models"],
        shadow_exact=exact,
    )
    assert exact[PER] is False and exact[SOL] is True


# --------------------------------------------------------------------------- #
# The refit
# --------------------------------------------------------------------------- #


def test_the_refit_uses_productions_frame_and_seeds_arm_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    def frame_of(settings, gen):  # noqa: ANN001, ANN202
        seen["frame"] = True
        return pd.DataFrame(), []

    def seed_of(frame, feats, variant, fit):  # noqa: ANN001, ANN202
        seen["seed"] = (variant, fit)

    def publish(frame, feats, month, models_dir, **kw):  # noqa: ANN001, ANN003, ANN202
        seen["variant"] = kw["variant"]
        return "0" * 64

    monkeypatch.setattr(train_shadow, "per_nwp_window_frame", frame_of)
    monkeypatch.setattr(train_shadow, "load_store_generation", lambda tech: pd.Series())
    monkeypatch.setattr(train_shadow, "bag_seed", seed_of)
    monkeypatch.setattr(train_shadow, "publish", publish)
    train_shadow.main(
        ["--variant", PER, "--month", "2026-11-01", "--models-dir", str(tmp_path)]
    )
    assert seen == {
        "frame": True,
        "seed": (PER, train_shadow.fit_per_nwp),
        "variant": PER,
    }


def _refit_step(name: str) -> str:
    import re

    text = (
        Path(__file__).parents[2] / ".github/workflows/refit-monthly.yml"
    ).read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block


