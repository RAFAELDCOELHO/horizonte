"""Shadow ``plants_cutband`` (H74, docs/results/plants_cutband.md).

The four tests the pre-registration demands before any number (section "Vazamento"):

1. poisoning everything after D-lag 23:00 of the first day of a month leaves the seed's
   P(corte), the cuts c1/c2, the class and V's band of every issue day up to that day
   identical (zero tolerance); poisoning six days earlier changes them;
2. a permanent red control: a version that classifies the day by the realised label of
   D+1 is caught by test 1;
3. the cuts of D come only from the past: changing P on D, D+1 or later leaves
   c1(D) and c2(D) as they were;
4. production is bit for bit the same with and without the shadow, a shadow log replays
   bit for bit, and the prospective P(corte) read is the one of the written JSON.

Plus the equality that makes the variant "production with another group key", and the
registry/builder/late-emission promises.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import forecast_plants
import numpy as np
import pandas as pd
import pytest
import replay_inputs as ri
import shadow
from operational_d1 import make_calibrator
from test_plants_d1_wind import DAY, WIND, wind  # noqa: F401 -- fixture + plant

from data.contracts import FORTALEZA_TZ
from data.sources.ons_curtailment import publication_cutoff
from models import curtailment_risk as cr
from models.d1 import MondrianMedian, conformalize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import plants_cutband as exp  # noqa: E402

REPO = Path(__file__).parents[2]
VAR = "plants_cutband"
REAL_REGISTRY = shadow.load_registry
PID = "p1"
CAP = 100.0
LAG = 1


# --------------------------------------------------------------------------- #
# A small synthetic world: ONS half-hours -> H18 walk-forward -> classes -> band
# --------------------------------------------------------------------------- #


def _halfhourly(start: str = "2024-09-01", days: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 48, freq="30min", tz=FORTALEZA_TZ)
    cut = np.where(rng.random(len(idx)) < 0.3, rng.uniform(1, 20, len(idx)), 0.0)
    return pd.DataFrame(
        {
            "plant_id": PID,
            "timestamp": idx,
            "gen_mw": rng.uniform(20, 60, len(idx)),
            "cut_ene_mw": cut,
            "cut_cnf_mw": 0.0,
            "cut_rel_mw": 0.0,
            "cut_other_mw": 0.0,
        }
    )


def _preds(issue: pd.DatetimeIndex) -> pd.DataFrame:
    """The plant's D+1 forecast rows (q0.5 and NWP wind vary by day, known at issue)."""
    rng = np.random.default_rng(7)
    wind_by_day = rng.uniform(4, 12, len(issue))
    q50_by_day = rng.uniform(20, 60, len(issue))
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(issue)),
        }
    )
    rows["target_time"] = rows["issue_date"].dt.tz_localize(
        FORTALEZA_TZ
    ) + pd.to_timedelta(24 + rows["hour"], unit="h")
    rows["q0.5"] = np.repeat(q50_by_day, 24)
    rows[f"nwp_wind_speed_100m_{PID}"] = np.repeat(wind_by_day, 24)
    return rows


def _raw_rows(issue: pd.DatetimeIndex, gen: pd.Series) -> pd.DataFrame:
    """Raw calibrator input (q0.1/q0.5/q0.9, never poisoned: it is the model's) + y."""
    t = _preds(issue)[["issue_date", "hour", "target_time", "q0.5"]].copy()
    t["q0.1"], t["q0.9"] = t["q0.5"] - 10.0, t["q0.5"] + 10.0
    t["y"] = gen.reindex(pd.DatetimeIndex(t["target_time"])).to_numpy()
    return t.sort_values(["issue_date", "hour"]).reset_index(drop=True)


def _world(hh: pd.DataFrame, *, leak: bool = False, labels_after=None):  # noqa: ANN001, ANN202
    """(P, classes, band of V) built exactly as the gate builds them. ``leak``: the
    red control, classes from the realised label of D+1 instead of the P(corte).
    ``labels_after``: flip every daily label of a target day after this one."""
    daily = cr.add_label(cr.daily_table(hh), 0.05).droplevel(0)
    if labels_after is not None:
        late = daily.index > labels_after
        daily.loc[late, "y"] = ~daily.loc[late, "y"].astype(bool)
    issue = pd.date_range("2024-10-01", daily.index.max() - pd.Timedelta(days=2))
    feat, _ = cr.plant_features(
        daily, _preds(issue), issue, plant_id=PID, capacity_mw=CAP, lag_days=LAG
    )
    wf = cr.walk_forward(
        feat, daily, capacity_mw=CAP, lag_days=LAG, first_month="2024-12",
        kinds=("logit",),
    ).assign(plant_id=PID)  # fmt: skip
    seed = shadow.pcut_seed_from_backtest(wf, {PID: {"use_model": True}})
    p = seed.set_index("issue_date")["p"]
    if leak:
        p = wf.set_index("issue_date")["y"].astype(float)  # D+1's realised label
    classes = shadow.cut_classes(p)
    gen = hh.set_index("timestamp")["gen_mw"].resample("1h").mean()
    band = exp.arm(_raw_rows(issue, gen), CAP, "V", classes)
    return p, classes, band


D0 = pd.Timestamp("2025-03-01")  # the first day of a month inside the world


def _poison(hh: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Every generation and every ONS cut after ``day``-lag 23:00 corrupted."""
    out = hh.copy()
    late = out["timestamp"] >= publication_cutoff(day, LAG) + pd.Timedelta(hours=1)
    out.loc[late, ["gen_mw", "cut_ene_mw"]] = 1e6
    return out


def _up_to(world, day: pd.Timestamp) -> tuple:  # noqa: ANN001
    p, classes, band = world
    return (
        p[p.index <= day],
        classes[classes.index <= day],
        band[band["issue_date"] <= day][["issue_date", "hour", "conf_lo", "conf_hi"]],
    )


def _assert_same(a: tuple, b: tuple) -> None:
    pd.testing.assert_series_equal(a[0], b[0], check_exact=True)
    pd.testing.assert_frame_equal(a[1], b[1], check_exact=True)
    pd.testing.assert_frame_equal(
        a[2].reset_index(drop=True), b[2].reset_index(drop=True), check_exact=True
    )


@pytest.fixture(scope="module")
def hh() -> pd.DataFrame:
    return _halfhourly()


@pytest.fixture(scope="module")
def clean(hh: pd.DataFrame) -> tuple:
    return _world(hh)


def test_the_world_is_not_vacuous(clean: tuple) -> None:
    """Before D0 there are classified days of all three classes and finite V bands."""
    _, classes, band = _up_to(clean, D0)
    assert set(classes["pclass"].dropna().astype(int)) == {0, 1, 2}
    assert np.isfinite(band["conf_lo"]).sum() >= 24 * 5


def test_1_poisoning_after_the_cutoff_leaves_everything_up_to_d0_identical(
    hh: pd.DataFrame, clean: tuple
) -> None:
    poisoned = _world(_poison(hh, D0), labels_after=D0 - pd.Timedelta(days=LAG))
    _assert_same(_up_to(poisoned, D0), _up_to(clean, D0))


def test_1b_poisoning_six_days_earlier_changes_them(
    hh: pd.DataFrame, clean: tuple
) -> None:
    early = D0 - pd.Timedelta(days=6)
    poisoned = _world(_poison(hh, early), labels_after=early - pd.Timedelta(days=LAG))
    with pytest.raises(AssertionError):
        _assert_same(_up_to(poisoned, D0), _up_to(clean, D0))


def test_2_a_class_from_the_realised_label_is_caught_by_test_1(
    hh: pd.DataFrame,
) -> None:
    """The permanent red control: the leaky version must FAIL the poisoning test."""
    leaky = _world(hh, leak=True)
    poisoned = _world(
        _poison(hh, D0), leak=True, labels_after=D0 - pd.Timedelta(days=LAG)
    )
    with pytest.raises(AssertionError):
        _assert_same(_up_to(poisoned, D0), _up_to(leaky, D0))


# --------------------------------------------------------------------------- #
# 3. The cuts of D come only from D-60 .. D-1
# --------------------------------------------------------------------------- #


def _p(days: int = 150, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days)
    return pd.Series(rng.uniform(0, 1, days), index=idx)


@pytest.mark.parametrize("offset", [0, 1, 5, 40])
def test_3_changing_p_on_d_or_later_leaves_the_cuts_of_d(offset: int) -> None:
    p = _p()
    day = p.index[100]
    base = shadow.cut_classes(p)
    moved = p.copy()
    moved[moved.index >= day + pd.Timedelta(days=offset)] = 0.999
    got = shadow.cut_classes(moved)
    assert got.loc[day, ["c1", "c2"]].tolist() == base.loc[day, ["c1", "c2"]].tolist()
    if offset > 0:
        assert got.loc[day, "pclass"] == base.loc[day, "pclass"]


def test_the_cuts_are_numpys_terciles_of_the_last_60_days() -> None:
    p = _p()
    day = p.index[100]
    window = p[(p.index >= day - pd.Timedelta(days=60)) & (p.index < day)]
    c1, c2 = np.quantile(window.to_numpy(), [1 / 3, 2 / 3])
    row = shadow.cut_classes(p).loc[day]
    assert (row["c1"], row["c2"]) == (c1, c2)
    assert row["p"] == p[day]


def test_the_class_boundaries_and_the_30_value_floor() -> None:
    idx = pd.date_range("2025-01-01", periods=31)
    p = pd.Series(np.r_[np.arange(30) / 29.0, 0.0], index=idx)
    c1, c2 = np.quantile(p.to_numpy()[:30], [1 / 3, 2 / 3])
    for value, want in ((c1 - 1e-9, 0), (c1, 1), (c2 - 1e-9, 1), (c2, 2)):
        p.iloc[30] = value
        assert shadow.cut_classes(p).iloc[30]["pclass"] == want
    classes = shadow.cut_classes(p)
    assert classes["pclass"].iloc[:30].isna().all()  # fewer than 30 past values
    gappy = p.drop(p.index[5])  # 29 values in the window of the last day
    assert np.isnan(shadow.cut_classes(gappy).iloc[-1]["pclass"])


def test_the_seed_takes_the_column_of_the_emitted_source() -> None:
    bt = pd.DataFrame(
        {
            "plant_id": ["a", "a", "b"],
            "issue_date": pd.to_datetime(["2026-01-01", "2026-10-13", "2026-01-01"]),
            "p_logit": [0.7, 0.8, 0.6],
            "p_clim": [0.2, 0.3, 0.1],
        }
    )
    seed = shadow.pcut_seed_from_backtest(
        bt, {"a": {"use_model": True}, "b": {"use_model": False}}
    )
    assert seed[["plant_id", "p", "source"]].values.tolist() == [
        ["a", 0.7, "modelo"],
        ["b", 0.1, "climatologia"],
    ]  # from 2026-10-13 on the JSON rules, never the backtest


# --------------------------------------------------------------------------- #
# The calibrator: production's, only the group key changes
# --------------------------------------------------------------------------- #


def _cal_world(days: int = 220, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2025-03-01", periods=days)
    t = _preds(issue)[["issue_date", "hour", "target_time", "q0.5"]].copy()
    t["q0.1"], t["q0.9"] = t["q0.5"] - 8.0, t["q0.5"] + 8.0
    t["y"] = np.clip(t["q0.5"] + rng.normal(0, 9, len(t)), 0, None)
    t["pclass"] = np.repeat(rng.integers(0, 3, days), 24).astype(float)
    return t


class _ByHour(shadow.PlantsCutband):
    """The same class keyed by the target hour: must be production bit for bit."""

    def _keys(self, rows: pd.DataFrame) -> np.ndarray:
        return rows["hour"].to_numpy(float)


def test_with_the_hour_as_key_it_is_production_bit_for_bit() -> None:
    rows = _cal_world()
    prod = conformalize(rows, make_calibrator("mondrian_median_aci"))
    mine = conformalize(rows, _ByHour(CAP, window=60, min_resid=0))
    for col in ("conf_lo", "conf_hi"):
        np.testing.assert_array_equal(mine[col].to_numpy(), prod[col].to_numpy())


def test_the_variant_is_the_production_rule_with_12_groups_and_120_residuals() -> None:
    cal = shadow.PlantsCutband(CAP)
    base = make_calibrator("mondrian_median_aci")
    assert type(cal.inner) is MondrianMedian
    assert (cal.inner.miscoverage, cal.inner.gamma) == (base.miscoverage, base.gamma)
    assert cal.inner._window == 120 and cal._min == 30
    assert shadow.CUTBAND == {
        "block": 6, "window": 120, "min_resid": 30, "tercile_days": 60,
        "min_tercile": 30, "v0_window": 360,
    }  # fmt: skip
    rows = _cal_world(days=2)
    keys = cal._keys(rows)
    assert set(keys) == {b * 3 + c for b in range(4) for c in set(rows["pclass"])}
    v0 = shadow.PlantsCutband(CAP, by_class=False, window=360)
    assert set(v0._keys(rows)) == {0, 1, 2, 3}


def test_a_group_below_30_residuals_blocks_the_whole_day() -> None:
    rows = _cal_world(days=40)
    out = conformalize(rows, shadow.PlantsCutband(CAP))
    by_day = out.groupby("issue_date")["conf_lo"].apply(lambda s: s.notna().all())
    some = out.groupby("issue_date")["conf_lo"].apply(lambda s: s.notna().any())
    assert (by_day == some).all()  # never a partial day
    assert not by_day.iloc[:5].any() and by_day.iloc[-5:].any()


def test_a_day_without_class_has_no_band_and_feeds_no_group() -> None:
    rows = _cal_world(days=120)
    hole = rows["issue_date"] == rows["issue_date"].unique()[100]
    rows.loc[hole, "pclass"] = np.nan
    out = conformalize(rows, shadow.PlantsCutband(CAP))
    assert out.loc[hole.to_numpy(), "conf_lo"].isna().all()
    ref = conformalize(rows[~hole].reset_index(drop=True), shadow.PlantsCutband(CAP))
    later = out[~hole.to_numpy()].reset_index(drop=True)
    np.testing.assert_array_equal(later["conf_lo"], ref["conf_lo"])


def test_the_placebo_shuffles_classes_within_each_month_with_seed_0() -> None:
    idx = pd.date_range("2025-01-01", periods=90)
    classes = pd.DataFrame({"pclass": np.tile([0.0, 1.0, 2.0], 30)}, index=idx)
    a, b = exp.placebo(classes), exp.placebo(classes)
    pd.testing.assert_frame_equal(a, b)
    month = idx.to_period("M")
    for m in month.unique():
        sel = month == m
        assert sorted(a["pclass"][sel]) == sorted(classes["pclass"][sel])
    assert not a["pclass"].equals(classes["pclass"])


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def test_registry_declares_plants_cutband_as_preregistered() -> None:
    (v,) = [v for v in REAL_REGISTRY() if v.name == VAR]
    assert (v.scope, v.techs, v.status, v.primary) == (
        "plants", ("eol",), "active", "interval_score",
    )  # fmt: skip
    assert v.start == pd.Timestamp("2026-10-26")
    assert "docs/results/plants_cutband.md" in v.description
    assert v.family is exp.gate_family()  # the gate decides, never a hand edit
    assert VAR in shadow.PLANT_BUILDERS and VAR in shadow.RECIPES
    assert VAR in shadow.LATE_PLANT_VARIANTS


def test_the_preregistration_text_is_unchanged() -> None:
    import hashlib

    text = (REPO / "docs/results/plants_cutband.md").read_text()
    body = text[text.index("## Pré-registro") : text.index("## Resultado")]
    digest = hashlib.sha256(body.strip().encode()).hexdigest()
    assert digest.startswith("b754a317b4b4") and digest.endswith("5b873")


# --------------------------------------------------------------------------- #
# 4. Production intact, late emission, exact replay, the JSON's P
# --------------------------------------------------------------------------- #


def _variant() -> shadow.Variant:
    return shadow.Variant(
        VAR, "plants", "test", pd.Timestamp("2026-01-01"), "active", ("eol",),
        "interval_score", None, False,
    )  # fmt: skip


@pytest.fixture()
def world(wind: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:  # noqa: F811
    """The plants fixture + a P(corte) seed (every day before DAY) + DAY's JSON."""
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [_variant()])
    monkeypatch.setattr(shadow, "PCUT_JSON_FROM", DAY)
    rng = np.random.default_rng(11)
    days = pd.date_range("2024-06-01", DAY - pd.Timedelta(days=1))
    seed_path = tmp_path / "pcut.parquet"
    pd.DataFrame(
        {
            "plant_id": WIND.id,
            "issue_date": days,
            "p": rng.uniform(0, 1, len(days)),
            "source": "modelo",
        }
    ).to_parquet(seed_path)
    monkeypatch.setattr(shadow, "PCUT_SEED_PATH", seed_path)
    curt = wind["out"] / "curtailment"
    curt.mkdir(parents=True)
    doc = {
        "issue_date": f"{DAY:%Y-%m-%d}",
        "plants": [{"plant_id": WIND.id, "probability": 0.731, "source": "modelo"}],
    }
    (curt / f"D+1_{DAY:%Y-%m-%d}.json").write_text(json.dumps(doc))
    wind["now"] = pd.Timestamp("2026-01-10 18:00", tz="UTC")
    wind["late_kw"] = {
        "cache_dir": wind["cache"],
        "models_dir": Path(wind["kwargs"]["models_dir"]),
        "now": wind["now"],
    }
    return wind


def _run(w: dict) -> pd.DataFrame:
    return forecast_plants.run(DAY, [WIND], w["out"], **w["kwargs"])


def _file(w: dict) -> Path:
    return w["out"] / "shadow" / VAR / f"D+1_{DAY:%Y-%m-%d}.parquet"


def test_the_inline_emission_skips_it_and_the_late_one_issues_it(world: dict) -> None:
    prod = _run(world)
    assert not _file(world).exists()  # before the P(corte) of D: never inline
    status = shadow.emit_late_plants(DAY, world["out"], **world["late_kw"])
    assert status == {VAR: "written"}
    logged = pd.read_parquet(_file(world))
    assert len(logged) == 24 and (logged["issued_at"] == world["now"]).all()
    for col in ("plant_id", "hour", "q50", "raw_q10", "raw_q90", "model_sha256"):
        assert logged[col].equals(prod[col]), col
    assert np.isfinite(logged[["q10", "q90"]].to_numpy()).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert set(logged["pcut_class"]) <= {"T1", "T2", "T3"}
    assert shadow.emit_late_plants(DAY, world["out"], **world["late_kw"]) == {}


def test_4_the_p_read_is_the_one_of_the_written_json(world: dict) -> None:
    _run(world)
    shadow.emit_late_plants(DAY, world["out"], **world["late_kw"])
    logged = pd.read_parquet(_file(world))
    assert (logged["pcut"] == 0.731).all() and (logged["pcut_source"] == "modelo").all()
    seed = pd.read_parquet(shadow.PCUT_SEED_PATH)
    window = seed[seed["issue_date"] >= DAY - pd.Timedelta(days=60)]["p"].to_numpy()
    c1, c2 = np.quantile(window, [1 / 3, 2 / 3])
    assert (logged["pcut_c1"] == c1).all() and (logged["pcut_c2"] == c2).all()
    want = "T1" if 0.731 < c1 else "T2" if 0.731 < c2 else "T3"
    assert (logged["pcut_class"] == want).all()


def test_4_production_is_bit_for_bit_the_same_with_and_without_the_shadow(
    world: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_shadow = _run(world)
    before = (world["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes()
    shadow.emit_late_plants(DAY, world["out"], **world["late_kw"])
    assert _file(world).exists()
    assert (world["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes() == before
    shutil.rmtree(world["out"] / "shadow")
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    (world["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").unlink()
    without = _run(world)
    drop = ["issued_at"]
    assert list(with_shadow.columns) == list(without.columns)
    assert (
        ri.compare_exact(
            with_shadow.drop(columns=drop), without.drop(columns=drop),
            ["plant_id", "hour"],
        )
        == []
    )  # fmt: skip


def test_4_the_shadow_log_replays_bit_for_bit(world: dict, tmp_path: Path) -> None:
    _run(world)
    shadow.emit_late_plants(DAY, world["out"], **world["late_kw"])
    logged = pd.read_parquet(_file(world))
    exact: dict = {}
    _, prod_exact = forecast_plants.replay(
        DAY, tmp_path / "replay", log_dir=world["out"], cache_dir=world["cache"],
        models_dir=Path(world["kwargs"]["models_dir"]),
        archive_dir=tmp_path / "no-archive", shadow_exact=exact,
    )  # fmt: skip
    assert prod_exact is True and exact == {VAR: True}
    again = pd.read_parquet(tmp_path / "replay" / "shadow" / VAR / _file(world).name)
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_without_the_json_or_after_the_target_day_started_nothing_is_issued(
    world: dict,
) -> None:
    _run(world)
    late = {**world["late_kw"], "now": pd.Timestamp("2026-01-11 03:00", tz="UTC")}
    assert shadow.emit_late_plants(DAY, world["out"], **late) == {}  # D+1 00h BRT
    (world["out"] / "curtailment" / f"D+1_{DAY:%Y-%m-%d}.json").unlink()
    status = shadow.emit_late_plants(DAY, world["out"], **world["late_kw"])
    assert status[VAR].startswith("failed") and not _file(world).exists()


def test_the_backfill_never_adds_a_day_of_it(world: dict) -> None:
    _run(world)
    assert shadow.backfill_plants(world["out"], **world["late_kw"]) == []
    assert not _file(world).exists()


def test_the_scoreboard_rebuilds_its_cells_with_the_class_of_each_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scoreboard's replay of the variant reads the same P(corte) classes: finite
    cells for both plants, descriptive (outside the Holm family)."""
    import test_shadow_plants as tsp

    w = tsp._world(tmp_path, days=20)
    src, dst = w["root"] / "shadow" / tsp.VAR, w["root"] / "shadow" / VAR
    dst.mkdir(parents=True)
    for path in src.glob("D+1_*.parquet"):
        pd.read_parquet(path).assign(variant=VAR).to_parquet(dst / path.name)
    shutil.rmtree(src)
    rng = np.random.default_rng(5)
    days = pd.date_range("2026-06-01", "2026-11-30")
    seed = pd.concat(
        pd.DataFrame(
            {
                "plant_id": pid,
                "issue_date": days,
                "p": rng.uniform(0, 1, len(days)),
                "source": "modelo",
            }
        )  # fmt: skip
        for pid in tsp.IDS
    )
    seed.to_parquet(tmp_path / "pcut.parquet")
    monkeypatch.setattr(shadow, "PCUT_SEED_PATH", tmp_path / "pcut.parquet")
    monkeypatch.setattr(shadow, "PCUT_JSON_FROM", pd.Timestamp("2027-01-01"))
    res = tsp._score(w, registry=[_variant()])
    assert list(res["cells"]) == [(VAR, "pa"), (VAR, "pb")]
    for cell in res["cells"].values():
        assert cell["n_days"] == 20 and not cell.get("in_family", True)
        assert np.isfinite(cell["is_var"]) and np.isfinite(cell["crps_var"])


