# ruff: noqa: F811
"""ne_scale_hl (docs/results/ne_scale_hl.md, H67): the NE wind shadow whose raw model
has a constant `scale` per fit (the H66 recipe) and whose median gets the H60 per-cell
correction. DESCRIPTIVE: declared with ``family = false``, outside the Holm family.

Pins: the ``family`` field (default true, validated, out of every Holm count), the
frozen parameters (read from the experiment script, not copied), the history of the
correction (seed + the log's raw columns), and, end to end, the promises of every
shadow: production untouched bit for bit, write-once, exact replay, the constant scale
really served."""

from __future__ import annotations

import gzip
import json
import re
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
    _nwp,
    _oni,
    _revise_store,
    trained,
    workspace,
)
from test_shadow import (
    _no_snapshot_hash,
    _run,
    _score,
    _shadow_file,
    _variant,
    _world,
    assert_write_once,
    drop_production_log,
)

from data.config import Settings
from data.operational import obs_cutoff
from evaluation.promotion import missing_card_labels
from evaluation.protocol import load_protocol
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_scale_const as sc  # noqa: E402
import ne_scale_hl as exp  # noqa: E402

X = "ne_scale_hl"
BASE = ("ne_bias", "ne_level")
ALL = (*BASE, X)
EXTRAS = ("ecmwf_ifs025", "icon_global")
COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
EXTRA_LOG_COLUMNS = {"base_q10", "base_q50", "base_q90", "c_fit", "scale_prod"}
MONTH = pd.Timestamp("2026-01-01")
ROOT = Path(__file__).resolve().parents[2]


def _x_variant(versus: str | None = "ne_bias_hl") -> shadow.Variant:
    return shadow.Variant(
        X,
        "ne",
        "test",
        pd.Timestamp("2026-01-01"),
        "active",
        ("eol",),
        "crps",
        versus,
        False,
    )


# --------------------------------------------------------------------------- #
# Registry, the family field
# --------------------------------------------------------------------------- #


def test_the_real_registry_declares_ne_scale_hl_descriptive() -> None:
    reg = {v.name: v for v in shadow.load_registry()}
    v = reg[X]
    assert v.scope == "ne" and v.status == "active" and v.techs == ("eol",)
    assert v.start == pd.Timestamp("2026-10-20")  # the pre-registered earliest start
    assert v.family is False and v.versus == "ne_bias_hl"
    assert "docs/results/ne_scale_hl.md" in v.description
    # the descriptive ones: H67, H74 (plants_cutband, gate G74 did not hold) and H76b
    # (ne_ens, the item 6 check did not hold); H90 (ne_ens_mos) by the user's decision
    # after H97 (docs/results/ne_ens_members.md, "Desvio da declaração"); H103
    # (ne_points_reg_bag, the item 6 check did not hold); H126 (ne_chronos_c9, the
    # item 6 check did not hold in 2026); H82b (ne_wind_combo, the H82 family rule did
    # not hold)
    descriptive = (
        X,
        "plants_cutband",
        "ne_ens",
        "ne_ens_mos",
        "ne_points_reg_bag",
        "ne_chronos_c9",
        "ne_wind_combo",
    )
    assert all(o.family is True for n, o in reg.items() if n not in descriptive)
    assert X in shadow.BUILDERS and shadow.RECIPES[X].own_seed
    assert shadow.RECIPES[X].scale_hl
    assert shadow.SHADOW_ARTIFACT[X] == "eol_scale_hl"
    assert shadow.OWN_TECH[X] == "eol"
    assert shadow.SHADOW_NWP[X] == EXTRAS


def test_family_defaults_to_true_and_must_be_a_boolean(tmp_path: Path) -> None:
    head = 'name = "a"\nscope = "ne"\ndescription = "d"\nstart = "2026-10-20"\n'
    path = tmp_path / "shadow.toml"
    path.write_text(f'[[variant]]\n{head}status = "active"\n')
    assert shadow.load_registry(path)[0].family is True
    path.write_text(f'[[variant]]\n{head}status = "active"\nfamily = false\n')
    assert shadow.load_registry(path)[0].family is False
    path.write_text(f'[[variant]]\n{head}status = "active"\nfamily = "no"\n')
    with pytest.raises(shadow.RegistryError, match="family"):
        shadow.load_registry(path)


def test_the_frozen_parameters_come_from_the_experiment_not_from_a_copy() -> None:
    fixed = exp.frozen()
    assert fixed["cuts"] == (9867.0, 14113.0) and fixed["beta"] == 0.75
    text = (ROOT / "scripts" / "shadow.py").read_text(encoding="utf-8")
    assert "9867" not in text and "14113" not in text
    preds = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-01-01"] * 2 + ["2026-01-05"] * 2),
            "hour": [3, 15, 3, 15],
            "target_time": pd.to_datetime(["2026-01-02"] * 4),
            "q0.1": [100.0, 12000.0, 100.0, 12000.0],
            "q0.5": [200.0, 13000.0, 200.0, 13000.0],
            "q0.9": [300.0, 14000.0, 300.0, 14000.0],
            "y": [250.0, 13500.0, np.nan, np.nan],
        }
    )
    got = shadow.scale_hl_corrector(preds, 25000.0)
    want = shadow.hl_bias_correct(
        preds, 25000.0, cuts=fixed["cuts"], beta=fixed["beta"]
    )
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_the_history_of_the_correction_is_the_seed_plus_the_logged_raw_columns() -> (
    None
):
    seed = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-01-01", "2026-01-02"]).repeat(2),
            "hour": [0, 1, 0, 1],
            "target_time": pd.to_datetime(["2026-01-02"] * 4),
            "q0.1": 1.0,
            "q0.5": 2.0,
            "q0.9": 3.0,
        }
    )
    own = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-01-02"] * 2),
            "hour": [0, 1],
            "target_time": pd.to_datetime(["2026-01-03"] * 2),
            "tech": "eol",
            "q10": 50.0,
            "q50": 60.0,
            "q90": 70.0,
            "base_q10": 10.0,
            "base_q50": 20.0,
            "base_q90": 30.0,
        }
    )
    hist = shadow.scale_hl_history(seed, own, "eol")
    assert list(hist.columns) == shadow.HISTORY_COLS
    day2 = hist[hist["issue_date"] == pd.Timestamp("2026-01-02")]
    assert (day2["q0.5"] == 20.0).all()  # the raw S column, not the delivered q50
    assert (hist[hist["issue_date"] == pd.Timestamp("2026-01-01")]["q0.5"] == 2.0).all()
    assert len(hist) == 4
    assert shadow.scale_hl_history(seed, pd.DataFrame(), "eol").equals(
        seed[shadow.HISTORY_COLS]
    )


# --------------------------------------------------------------------------- #
# The scoreboard: out of every Holm count
# --------------------------------------------------------------------------- #


def _add_base_columns(root: Path) -> None:
    for path in (root / "shadow" / X).glob("D+1_*.parquet"):
        log = pd.read_parquet(path)
        log["base_q10"], log["base_q50"], log["base_q90"] = (
            log["raw_q10"],
            log["q50"],
            log["raw_q90"],
        )
        log["c_fit"], log["scale_prod"] = 22000.0, 22500.0
        log.to_parquet(path)


def test_a_descriptive_variant_is_scored_but_outside_the_holm_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=("ne_bias", X))
    _add_base_columns(w["root"])
    shutil.copyfile(
        w["models"] / "shadow" / "eol_aifs_seed.parquet",
        w["models"] / "shadow" / "eol_scale_hl_seed.parquet",
    )
    w["registry"] = [_variant("ne_bias"), _x_variant("ne_bias")]
    res = _score(w, techs=("eol",))
    versus = f"{X} vs ne_bias"
    cells = res["cells"]
    assert (X, "eol") in cells and cells[(X, "eol")]["n_days"] == 12
    assert {c["family"] for c in cells.values()} == {1}  # only ne_bias counts
    assert cells[("ne_bias", "eol")].get("in_family", True) is True
    assert cells[(X, "eol")]["in_family"] is False
    assert np.isnan(cells[(X, "eol")]["p_holm"])
    assert cells[(X, "eol")]["verdict"].startswith("descritiva, fora do Holm")
    assert cells[("ne_bias", "eol")]["family"] == 1
    assert cells[(versus, "eol")]["in_family"] is False  # its versus cell too
    assert cells[(versus, "eol")]["n_days"] == 12
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=1)" in text and "1 comparações" in text
    assert f"| `{X}` | NE eólica | 12 |" in text
    assert "descritiva, fora do Holm" in text


def test_the_promotion_family_does_not_count_it_when_declared(
    tmp_path: Path,
) -> None:
    from test_shadow_plants import _plants

    registry = [v for v in shadow.load_registry() if v.status == "active"]
    assert X in {v.name for v in registry}
    gen = {"sol": _gen("sol"), "eol": _gen("eol")}
    (tmp_path / "forecasts").mkdir()
    res = shadow.scoreboard(
        tmp_path / "forecasts",
        gen,
        load_protocol(),
        registry,
        {"sol": 9000.0, "eol": 25000.0},
        models_dir=tmp_path,
        plants=_plants(),
    )
    cells = res["cells"]
    assert (X, "eol") in cells and (f"{X} vs ne_bias_hl", "eol") in cells
    members = [k for k, c in cells.items() if c.get("in_family", True)]
    # + 2 descriptive cells of plants_cutband (H74), one per plant, outside the family;
    # ne_ens_mos (H90, descriptive by the user's decision after H97) adds one cell
    # outside the family: m stays 11; ne_points_reg_bag (H103, descriptive) two more,
    # against production and against ne_points; sol_per_nwp (H91, in the family by the
    # H91 rule) one cell in it: m = 12; ne_chronos_c9 (H126, descriptive) two more,
    # against production and against ne_points: m stays 12; ne_c9_a_blend (H134, in
    # the family by the item 6 check) two more in it, against production and against
    # ne_points: m = 14; plan_cut_state (H81b, in the family by the H81 rule) one more
    # in it: m = 15; ne_wind_combo (H82b, descriptive) one more outside it: m stays 15
    assert len(members) == 15 and len(cells) == 26
    assert {c["family"] for c in cells.values()} == {15}
    assert X not in {k[0] for k in members}
    assert "plants_cutband" not in {k[0] for k in members}
    assert ("ne_ens_mos", "eol") in cells and ("ne_ens_mos", "eol") not in members
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=15)" in text and "15 comparações" in text


# --------------------------------------------------------------------------- #
# Emission: an artifact with a constant scale, the correction on top
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def trained_scale_hl(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_scale_hl`` (constant scale) and its seed."""
    root = tmp_path_factory.mktemp("scale_hl")
    extras = {m: _nwp(seed=10 + i) for i, m in enumerate(EXTRAS)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None),
            "eol",
            trained["nwp"],
            gen=_gen("eol"),
            extra_nwp=extras,
        )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model, c = sc.fit_const(train, feats, params={"n_estimators": 20})
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(EXTRAS),
        "scale_const": c,
    }
    model.save(root / "eol_scale_hl.json.gz", meta=meta)
    seed = pd.concat([train, sc.predict_const(model, c, train)], axis=1)
    seed[COLS].to_parquet(root / "eol_scale_hl_seed.parquet")
    return {"dir": root, "extras": extras, "frame": frame, "features": feats, "c": c}


@pytest.fixture()
def scale_ws(
    workspace: dict, trained_scale_hl: dict, monkeypatch: pytest.MonkeyPatch
) -> dict:
    """The NE workspace with ne_bias, ne_level and ne_scale_hl active."""
    shutil.copytree(trained_scale_hl["dir"], workspace["models"] / "shadow")
    state: dict = {"calls": [], "frames": dict(trained_scale_hl["extras"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        return workspace["nwp"] if model is None else state["frames"][model]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [_x_variant()]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state, "c": trained_scale_hl["c"]}


def test_ne_scale_hl_is_issued_next_to_production_from_the_same_snapshot(
    scale_ws: dict,
) -> None:
    prod = _run(scale_ws)
    logged = pd.read_parquet(_shadow_file(scale_ws, X))
    cols = list(logged.columns)
    assert cols[: len(prod.columns) + 1] == [*prod.columns, "variant"]
    assert set(cols[len(prod.columns) + 1 :]) == EXTRA_LOG_COLUMNS
    assert (logged["variant"] == X).all() and (logged["tech"] == "eol").all()
    assert len(logged) == 24  # wind only
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(eol[col])
    mine = D1QuantileModel.load(scale_ws["models"] / "shadow" / "eol_scale_hl.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert (logged["c_fit"] == mine.meta["scale_const"]).all()
    assert mine.meta["scale_const"] == scale_ws["c"]
    assert np.isfinite(logged["scale_prod"]).all()
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert logged["q90"].max() <= 25000.0 and logged["q10"].min() >= 0
    assert not logged["q50"].equals(eol["q50"])
    # the raw columns are the model's, before the per-cell correction
    assert (logged["base_q10"] <= logged["base_q50"]).all()
    assert all(_shadow_file(scale_ws, n).exists() for n in ALL)


def test_the_served_scale_is_the_fit_constant_of_the_artifact(
    scale_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tamper the artifact's constant: the shadow serves it, not the rolling max."""
    path = scale_ws["models"] / "shadow" / "eol_scale_hl.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["meta"]["scale_const"] = 12345.0
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    seen: list[float] = []
    original = D1QuantileModel.predict

    def spy(self, frame):  # noqa: ANN001, ANN202
        seen.append(float(frame["scale"].iloc[0]))
        return original(self, frame)

    monkeypatch.setattr(D1QuantileModel, "predict", spy)
    _run(scale_ws)
    logged = pd.read_parquet(_shadow_file(scale_ws, X))
    assert 12345.0 in seen and (logged["c_fit"] == 12345.0).all()
    assert (logged["scale_prod"] != 12345.0).all()


def test_the_ne_scale_hl_log_is_write_once(
    scale_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _shadow_file(scale_ws, X),
        X,
        lambda i: _run(scale_ws),
        lambda: drop_production_log(scale_ws),
    )


def test_production_and_the_other_shadows_are_the_same_with_and_without_it(
    scale_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_x = _run(scale_ws)
    ours = {n: _shadow_file(scale_ws, n).read_bytes() for n in BASE}
    shutil.rmtree(scale_ws["out"])
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    without = _run(scale_ws)
    assert _no_snapshot_hash(with_x, without)  # the snapshot also holds IFS/ICON runs
    for n in BASE:  # the existing shadows: same rows (the issue clock is the only move)
        a = pd.read_parquet(_shadow_file(scale_ws, n)).drop(
            columns=["issued_at", "inputs_sha256"]
        )
        b = pd.read_parquet(pd.io.common.BytesIO(ours[n])).drop(
            columns=["issued_at", "inputs_sha256"]
        )
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_a_failing_ne_scale_hl_never_touches_production(
    scale_ws: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = _run(scale_ws)
    shutil.rmtree(scale_ws["out"])

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("injected shadow failure")

    monkeypatch.setitem(shadow.BUILDERS, X, boom)
    prod = _run(scale_ws)
    assert _no_snapshot_hash(prod, reference)
    assert not _shadow_file(scale_ws, X).exists()
    assert _shadow_file(scale_ws, "ne_bias").exists()
    assert "::warning::" in capsys.readouterr().out


def test_no_row_is_issued_when_the_snapshot_lacks_an_nwp(
    scale_ws: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scale_ws["state"]["frames"]["icon_global"] = RuntimeError("fetch failed")

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        frame = scale_ws["state"]["frames"].get(model, scale_ws["nwp"])
        if isinstance(frame, Exception):
            raise frame
        return frame

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    prod = _run(scale_ws)
    assert len(prod) == 48 and not _shadow_file(scale_ws, X).exists()
    assert "::warning::" in capsys.readouterr().out


def test_ne_scale_hl_replays_bit_for_bit_and_a_tampered_log_fails(
    scale_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(scale_ws)
    logged = pd.read_parquet(_shadow_file(scale_ws, X))
    _revise_store(scale_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=scale_ws["out"],
        models_dir=scale_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / X / _shadow_file(scale_ws, X).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)
    bad = logged.copy()
    bad.loc[0, "base_q50"] += 1.0
    bad.to_parquet(_shadow_file(scale_ws, X))
    exact = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay2",
        log_dir=scale_ws["out"],
        models_dir=scale_ws["models"],
        shadow_exact=exact,
    )
    assert exact == {"ne_bias": True, "ne_level": True, X: False}


def test_the_replay_finds_the_artifact_by_the_sha_in_the_log(
    scale_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(scale_ws)
    active = scale_ws["models"] / "shadow" / "eol_scale_hl.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archive = scale_ws["models"] / "shadow" / "archive"
    archive.mkdir()
    shutil.move(active, archive / f"eol_scale_hl_{sha[:12]}.json.gz")
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=scale_ws["out"],
        models_dir=scale_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)


# --------------------------------------------------------------------------- #
# Training and the monthly refit
# --------------------------------------------------------------------------- #


def test_publish_trains_the_constant_scale_recipe_and_records_the_constant(
    trained_scale_hl: dict, tmp_path: Path
) -> None:
    frame, feats = trained_scale_hl["frame"], trained_scale_hl["features"]
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=X)
    root = tmp_path / "shadow"
    model = D1QuantileModel.load(root / "eol_scale_hl.json.gz")
    train = frame[
        (frame["issue_date"] >= operational_d1.NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(MONTH))
    ]
    assert model.meta["sha256"] == sha and model.meta["variant"] == X
    assert model.meta["scale_const"] == sc.c_fit(train)
    assert model.meta["nwp_extra"] == list(EXTRAS)
    assert model.meta["trained_through"] == str(obs_cutoff(MONTH))
    assert model.meta["train_start"] == "2024-03-01"
    assert model.meta["experiment"] == "docs/results/ne_scale_hl.md"
    assert (root / "archive" / f"eol_scale_hl_{sha[:12]}.json.gz").exists()
    (card,) = (root / "cards").glob("eol_scale_hl_*.md")
    assert missing_card_labels(card.read_text()) == []
    seed_path = root / "eol_scale_hl_seed.parquet"
    first = seed_path.read_bytes()
    assert list(pd.read_parquet(seed_path).columns) == shadow.HISTORY_COLS
    train_shadow.publish(
        frame, feats, MONTH, tmp_path, seed=seed.assign(**{"q0.5": 9.0}), variant=X
    )
    assert seed_path.read_bytes() == first  # the history that served stays
    assert not list(tmp_path.glob("*.json.gz"))  # nothing at the production level


def test_the_trained_constant_depends_only_on_the_training_window(
    trained_scale_hl: dict, tmp_path: Path
) -> None:
    frame, feats = trained_scale_hl["frame"], trained_scale_hl["features"]
    late = frame["target_time"] > obs_cutoff(MONTH)
    poisoned = frame.copy()
    poisoned.loc[late, ["scale", "y"]] = 1e9
    train_shadow.publish(frame, feats, MONTH, tmp_path / "a", variant=X)
    train_shadow.publish(poisoned, feats, MONTH, tmp_path / "b", variant=X)
    a = D1QuantileModel.load(tmp_path / "a" / "shadow" / "eol_scale_hl.json.gz")
    b = D1QuantileModel.load(tmp_path / "b" / "shadow" / "eol_scale_hl.json.gz")
    assert a.meta["scale_const"] == b.meta["scale_const"] < 1e6


def _step(name: str) -> str:
    text = (ROOT / ".github/workflows/refit-monthly.yml").read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block




def test_the_cli_accepts_the_variant() -> None:
    with pytest.raises(SystemExit):
        train_shadow.main(["--variant", "nope"])
    assert X in train_shadow.VARIANTS
