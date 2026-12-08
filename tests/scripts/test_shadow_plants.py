# ruff: noqa: F811
"""Shadow forecasts of the plants (``scope = "plants"``): ``plants_cqr``.

Pre-registered in docs/results/plants_cqr_shadow.md (H49). Same promises as the NE
shadow (tests/scripts/test_shadow.py): production is untouched bit for bit, even when
the shadow raises; the shadow replays bit for bit from the snapshot; a backfill never
invents a day; the scoreboard follows the protocol with a Holm family that grew.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import forecast_plants
import numpy as np
import pandas as pd
import plants_d1
import pytest
import replay_inputs as ri
import shadow
from operational_d1 import make_calibrator
from test_plants_d1_wind import DAY, WIND, wind  # noqa: F401 -- fixture + plant
from test_shadow import assert_write_once

from data.contracts import FORTALEZA_TZ
from data.plants import Plant
from evaluation.probabilistic import dense_walk_forward
from evaluation.protocol import load_protocol
from evaluation.significance import holm_adjust
from models.d1 import MondrianCQR

REPO = Path(__file__).parents[2]
VAR = "plants_cqr"
REAL_REGISTRY = shadow.load_registry
PRO_START = pd.Timestamp("2026-10-13")


def _variant(name: str = VAR, start: str = "2026-01-01") -> shadow.Variant:
    return shadow.Variant(
        name,
        "plants",
        "test",
        pd.Timestamp(start),
        "active",
        ("eol",),
        "interval_score",
    )


@pytest.fixture(autouse=True)
def _registry_started_before_the_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plants fixtures issue on 2026-01-10; the real variant starts 2026-10-18."""
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [_variant()])


def _run(w: dict) -> pd.DataFrame:
    return forecast_plants.run(DAY, [WIND], w["out"], **w["kwargs"])


def _file(w: dict, name: str = VAR) -> Path:
    return w["out"] / "shadow" / name / f"D+1_{DAY:%Y-%m-%d}.parquet"


def _same_bits(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Bit for bit but the wall clock (``issued_at`` is ``now()`` of each run)."""
    drop = ["issued_at"]
    return (
        list(a.columns) == list(b.columns)
        and ri.compare_exact(
            a.drop(columns=drop), b.drop(columns=drop), ["plant_id", "hour"]
        )
        == []
    )


def _replay_args(w: dict, tmp_path: Path, **extra: object) -> dict:
    return {
        "log_dir": w["out"],
        "cache_dir": w["cache"],
        "models_dir": Path(w["kwargs"]["models_dir"]),
        "archive_dir": tmp_path / "no-archive",
        **extra,
    }


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("no network in a replay from a snapshot")

    for name in ("live_nwp_for_issue", "fetch_oni", "refresh_plant_cache"):
        monkeypatch.setattr(forecast_plants, name, boom)


# --------------------------------------------------------------------------- #
# Registry and the calibrator
# --------------------------------------------------------------------------- #


def test_registry_declares_plants_cqr_as_a_wind_only_plants_variant() -> None:
    (v,) = [v for v in REAL_REGISTRY() if v.name == VAR]
    assert (v.name, v.techs, v.status) == (VAR, ("eol",), "active")
    assert v.start == pd.Timestamp("2026-10-18")
    assert v.primary == "interval_score"  # H49: the primary metric of this variant
    assert "docs/results/plants_cqr_shadow.md" in v.description
    assert VAR in shadow.PLANT_BUILDERS and VAR in shadow.RECIPES
    ne = [v for v in REAL_REGISTRY() if v.scope == "ne"]
    assert all(v.primary == "crps" for v in ne)  # the NE variants are unchanged


def test_primary_must_be_a_known_metric(tmp_path: Path) -> None:
    body = (
        '[[variant]]\nname = "v"\nscope = "plants"\ndescription = "d"\n'
        'start = "2026-10-18"\nstatus = "active"\nprimary = "mae"\n'
    )
    path = tmp_path / "shadow.toml"
    path.write_text(body)
    with pytest.raises(shadow.RegistryError):
        REAL_REGISTRY(path)


def test_the_calibrator_is_the_h48_variant_b_and_nothing_else() -> None:
    """MondrianCQR(60, miscoverage 0.2), by hour: no ACI, no tuning."""
    cal = shadow.PlantsCQR(86.1)
    base = make_calibrator("mondrian_cqr")
    assert type(cal.inner) is MondrianCQR
    assert (cal.inner._window, cal.inner.miscoverage, cal.inner._group_cols) == (
        base._window,
        base.miscoverage,
        base._group_cols,
    )
    assert (base._window, base.miscoverage) == (60, 0.2)
    assert shadow.OWN_GRID_FLOOR == 0.02  # the constant of H48 (c)


# --------------------------------------------------------------------------- #
# The builder (hand-checkable numbers)
# --------------------------------------------------------------------------- #

CAP = 100.0
PLANT = WIND.model_copy(update={"capacity_mw": CAP})
HDAY = pd.Timestamp("2026-03-31")
HOURS = np.arange(24)


def _rows(issue: pd.DatetimeIndex, q10: float, q50: float, q90: float) -> pd.DataFrame:
    t = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(HOURS, len(issue)),
        }
    )
    t["target_time"] = pd.to_datetime(t["issue_date"]).dt.tz_localize(
        FORTALEZA_TZ
    ) + pd.to_timedelta(24 + t["hour"], unit="h")
    t["q0.1"], t["q0.5"], t["q0.9"] = q10, q50, q90
    return t


def _hand(truth: float = 70.0, days: int = 70, today: tuple = (40.0, 50.0, 60.0)):
    """Raw band 40/50/60 on every past day, the plant produced ``truth``: every CQR
    score is max(40 - 70, 70 - 60) = 10 MW. Today's raw rows: ``today``."""
    issue = pd.date_range(HDAY - pd.Timedelta(days=days), periods=days)
    cal = _rows(issue, 40.0, 50.0, 60.0)
    idx = pd.date_range(
        cal["target_time"].min(),
        HDAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=2),
        freq="1h",
    )
    pre = _rows(pd.DatetimeIndex([HDAY]), *today)
    prod = pre.assign(
        plant_id=PLANT.id,
        q10=0.0,
        q50=today[1],
        q90=0.0,
        raw_q10=today[0],
        raw_q90=today[2],
    ).drop(columns=["q0.1", "q0.5", "q0.9"])
    return {
        "cal": cal,
        "gen": pd.Series(truth, index=idx),
        "pre": pre.drop(columns="issue_date"),
        "prod": prod,
    }


def _issue(w: dict, own: pd.DataFrame | None = None, outages=()) -> pd.DataFrame:
    return shadow.issue_plants_cqr(
        PLANT,
        HDAY,
        w["prod"],
        w["pre"],
        w["gen"],
        w["cal"],
        pd.DataFrame() if own is None else own,
        outages,
    )


def test_cqr_shifts_the_models_own_band_by_the_conformal_score() -> None:
    out = _issue(_hand())
    # every window score is 10 MW: the band [40, 60] becomes [30, 70]; q50 is untouched
    assert out["q10"].to_numpy() == pytest.approx(30.0)
    assert out["q90"].to_numpy() == pytest.approx(70.0)
    assert out["q50"].to_numpy() == pytest.approx(50.0)
    assert (out["variant"] == VAR).all()
    assert list(out.columns) == [*_hand()["prod"].columns, "variant"]


def test_cqr_keeps_the_row_adaptive_band_width() -> None:
    """The point of the variant (H48): a narrow-band hour stays narrower."""
    narrow = _issue(_hand(today=(45.0, 50.0, 55.0)))
    assert narrow["q10"].to_numpy() == pytest.approx(35.0)
    assert narrow["q90"].to_numpy() == pytest.approx(65.0)


def test_cqr_guard_keeps_the_interval_around_the_median_and_in_range() -> None:
    # raw q10 above q50 (crossing) -> lo is pulled down to the median, as in H48
    crossed = _issue(_hand(today=(52.0, 50.0, 60.0)))
    assert (crossed["q10"] <= crossed["q50"]).all()
    # a band that would pass 0 / the capacity is clipped to [0, capacity]
    low = _issue(_hand(today=(2.0, 5.0, 8.0)))
    assert low["q10"].min() >= 0.0
    high = _issue(_hand(today=(92.0, 95.0, 99.0)))
    assert high["q90"].max() <= CAP


def test_too_little_history_gives_no_interval_and_nothing_is_published() -> None:
    """k > n (one day of scores): an unbounded interval, refused, never invented."""
    w = _hand(days=1)
    with pytest.raises(RuntimeError, match="non-finite"):
        _issue(w)


def test_own_logs_replace_the_recomputed_history() -> None:
    """A day the shadow has a log for is calibrated on the log (the log rules): 15 known
    days whose own log has a raw q90 of 45 (score 25, not 10) move the rank-49 score of
    each hour's window of 60 from 10 to 25."""
    w = _hand()
    days = (
        w["cal"]["issue_date"].drop_duplicates().iloc[-16:-1]
    )  # known at issue (<= D-2)
    own = w["cal"][w["cal"]["issue_date"].isin(days)].rename(
        columns={"q0.1": "raw_q10", "q0.5": "q50", "q0.9": "raw_q90"}
    )
    own = own.assign(plant_id=PLANT.id, raw_q90=45.0)
    assert _issue(w)["q90"].to_numpy() == pytest.approx(70.0)  # no own log: 60 + 10
    assert _issue(w, own)["q90"].to_numpy() == pytest.approx(
        85.0
    )  # the log rules: 60 + 25
    # another plant's log says nothing about this one
    other = own.assign(plant_id="someone_else")
    assert _issue(w, other)["q90"].to_numpy() == pytest.approx(70.0)
    # and a log of a day that is not before the issue day is never read
    late = own.assign(issue_date=HDAY)
    assert _issue(w, late)["q90"].to_numpy() == pytest.approx(70.0)


def test_a_scheduled_stop_is_discounted_like_production() -> None:
    from data.outages import Outage

    stop = Outage(
        usina=PLANT.id,
        inicio=pd.Timestamp("2026-04-01 09:00:00").to_pydatetime(),
        fim=pd.Timestamp("2026-04-01 12:00:00").to_pydatetime(),
        mw=40,
        tipo="programada",
    )
    free = _issue(_hand())
    out = _issue(_hand(), outages=[stop])
    hit = out["hour"].between(9, 11)
    assert (out.loc[hit, "outage_mw"] == 40).all()
    assert out.loc[hit, "q50"].to_numpy() == pytest.approx(
        free.loc[hit, "q50"].to_numpy() * (CAP - 40) / CAP
    )
    assert (out.loc[hit, "q90"] <= CAP - 40 + 1e-9).all()
    assert (out["raw_q50"] == free["q50"]).all()
    for col in ("q10", "q50", "q90"):  # the other hours: exactly the free ones
        assert out.loc[~hit, col].equals(free.loc[~hit, col])


# --------------------------------------------------------------------------- #
# Emission next to production
# --------------------------------------------------------------------------- #


def test_one_run_issues_production_and_the_shadow(wind: dict) -> None:
    prod = _run(wind)
    logged = pd.read_parquet(_file(wind))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == VAR).all() and len(logged) == len(prod) == 24
    for col in (
        "plant_id",
        "issue_date",
        "hour",
        "inputs_sha256",
        "model_sha256",
        "issued_at",
        "q50",
        "raw_q10",
        "raw_q90",
    ):
        assert logged[col].equals(prod[col]), (
            col
        )  # same run, snapshot, artifact, median
    assert not logged[["q10", "q90"]].equals(prod[["q10", "q90"]])  # new interval
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] >= 0).all() and (logged["q90"] <= WIND.capacity_mw).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()


def test_the_plants_shadow_log_is_write_once(
    wind: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _file(wind),
        VAR,
        lambda i: _run(wind),
        lambda: (wind["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").unlink(),
    )


def test_production_is_bit_for_bit_the_same_with_and_without_the_shadow(
    wind: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_shadow = _run(wind)
    assert _file(wind).exists()
    shutil.rmtree(wind["out"])
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    without = _run(wind)
    assert not _file(wind).exists()
    assert _same_bits(with_shadow, without)


@pytest.mark.parametrize("where", ["build", "registry", "write", "emit"])
def test_a_failing_shadow_never_touches_production(
    wind: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    reference = _run(wind)
    shutil.rmtree(wind["out"])

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("injected shadow failure")

    if where == "build":
        monkeypatch.setitem(shadow.PLANT_BUILDERS, VAR, boom)
    elif where == "registry":
        monkeypatch.setattr(shadow, "load_registry", boom)
    elif where == "write":
        monkeypatch.setattr(shadow, "write_parquet_once", boom)
    else:  # even a bug in the emission wrapper itself
        monkeypatch.setattr(shadow, "_plant_rows", boom)
    prod = _run(wind)
    assert (wind["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    assert _same_bits(prod, reference)
    assert not _file(wind).exists()
    assert "::warning::" in capsys.readouterr().out
    assert not list(wind["out"].rglob("*.tmp"))  # nothing half-written is left


def test_production_is_on_disk_before_the_shadow_code_runs(
    wind: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def spy(day, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        seen["prod_exists"] = (wind["out"] / f"D+1_{day:%Y-%m-%d}.parquet").exists()
        return {}

    monkeypatch.setattr(shadow, "emit_plants", spy)
    _run(wind)
    assert seen == {"prod_exists": True}


def test_a_replay_from_before_snapshots_emits_no_shadow(
    wind: dict, tmp_path: Path
) -> None:
    forecast_plants.run(
        DAY, [WIND], tmp_path / "replay", record_inputs=False, **wind["kwargs"]
    )
    assert not (tmp_path / "replay" / "shadow").exists()


def test_a_stop_is_discounted_in_the_shadow_exactly_as_in_production(
    wind: dict, tmp_path: Path
) -> None:
    stops = tmp_path / "stops.toml"
    stops.write_text(
        f'[[parada]]\nusina = "{WIND.id}"\ninicio = 2026-01-11 09:00:00\n'
        'fim = 2026-01-11 12:00:00\nmw = 40\ntipo = "programada"\n'
    )
    prod = forecast_plants.run(
        DAY, [WIND], wind["out"], outages_path=stops, **wind["kwargs"]
    )
    logged = pd.read_parquet(_file(wind))
    assert list(logged.columns) == [*prod.columns, "variant"]
    hit = prod["hour"].between(9, 11)
    for col in ("outage_mw", "available_mw", "raw_q50", "q50"):
        assert logged[col].equals(prod[col]), col
    assert (logged.loc[hit, "outage_mw"] == 40).all()
    assert (logged.loc[hit, "q90"] <= prod.loc[hit, "available_mw"] + 1e-9).all()


def test_the_plants_shadow_is_invisible_to_the_flat_log_readers(wind: dict) -> None:
    """Site, scoreboard and the calibration history glob ``plants/D+1_*.parquet`` flat:
    the shadow lives next to it, never in it."""
    _run(wind)
    flat = {p.name for p in wind["out"].glob("D+1_*.parquet")}
    assert flat == {f"D+1_{DAY:%Y-%m-%d}.parquet"}
    assert _file(wind).exists() and not list(wind["out"].glob("shadow*.parquet"))
    hist = forecast_plants._calibration_history(
        WIND, DAY + pd.Timedelta(days=5), wind["cache"], wind["out"]
    )
    assert "variant" not in hist.columns and (hist["issue_date"] <= DAY).all()


def test_the_plants_emission_ignores_ne_variants_and_the_ne_one_ignores_ours(
    wind: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ne = shadow.Variant("ne_bias", "ne", "t", pd.Timestamp("2026-01-01"), "active")
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [ne, _variant()])
    _run(wind)
    assert _file(wind).exists() and not _file(wind, "ne_bias").exists()
    assert "::warning::" not in capsys.readouterr().out
    assert [v.name for v in shadow.active([ne, _variant()], DAY, "plants")] == [VAR]
    assert [v.name for v in shadow.active([ne, _variant()], DAY, "ne")] == ["ne_bias"]


def test_a_plant_appended_later_has_no_shadow_and_nothing_breaks(
    wind: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The day's shadow file is write-once: a plant added to the config after the issue
    gets none that day (never invented), the first plant's shadow is not touched, the
    production append works as before and the shadow replay of the day is exact."""
    from test_plants_d1_wind import _nwp, _oni

    from data.operational import obs_cutoff
    from models.d1 import D1QuantileModel

    other = WIND.model_copy(update={"id": "eol_z", "name": "eol_z"})
    cache, models = wind["cache"], Path(wind["kwargs"]["models_dir"])
    wind["gen"].rename("generation_mw").rename_axis(
        "timestamp"
    ).reset_index().to_parquet(cache / "eol_z.parquet", index=False)

    def nwp_for(locs, issue):  # noqa: ANN001, ANN202
        return pd.concat([_nwp().assign(location_id=loc.location_id) for loc in locs])

    monkeypatch.setattr(forecast_plants, "live_nwp_for_issue", nwp_for)
    frame, feats = plants_d1.plant_frame(
        other, wind["gen"], nwp_for([other.location], None), _oni()
    )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    model.save(
        models / "eol_z.json.gz",
        meta={"trained_through": str(obs_cutoff(DAY)), "nwp_extra": []},
    )
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        plants_d1.seed_path("eol_z", cache)
    )
    _run(wind)
    before = _file(wind).read_bytes()
    both = forecast_plants.run(DAY, [WIND, other], wind["out"], **wind["kwargs"])
    assert len(both) == 48  # production appended the new plant as it always did
    assert _file(wind).read_bytes() == before  # the shadow file: untouched
    assert set(pd.read_parquet(_file(wind))["plant_id"]) == {WIND.id}
    assert "::warning::" not in capsys.readouterr().out
    exact: dict = {}
    _forbid_network(monkeypatch)
    _, prod_exact = forecast_plants.replay(
        DAY,
        wind["out"].parent / "replay",
        shadow_exact=exact,
        **_replay_args(wind, wind["out"].parent),
    )
    assert prod_exact is True and exact == {VAR: True}


# --------------------------------------------------------------------------- #
# Replay and backfill
# --------------------------------------------------------------------------- #


def test_the_plants_shadow_replays_bit_for_bit_from_the_snapshot(
    wind: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(wind)
    logged = pd.read_parquet(_file(wind))
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_plants.replay(
        DAY, tmp_path / "replay", shadow_exact=exact, **_replay_args(wind, tmp_path)
    )
    assert prod_exact is True and exact == {VAR: True}
    again = pd.read_parquet(tmp_path / "replay" / "shadow" / VAR / _file(wind).name)
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_a_tampered_plants_shadow_log_makes_the_replay_fail(
    wind: dict, tmp_path: Path
) -> None:
    _run(wind)
    logged = pd.read_parquet(_file(wind))
    logged.loc[0, "q90"] += 1.0
    logged.to_parquet(_file(wind))
    exact: dict = {}
    forecast_plants.replay(
        DAY, tmp_path / "replay", shadow_exact=exact, **_replay_args(wind, tmp_path)
    )
    assert exact == {VAR: False}


def test_replay_without_a_plants_shadow_log_just_skips_it(
    wind: dict, tmp_path: Path
) -> None:
    _run(wind)
    _file(wind).unlink()
    exact: dict = {}
    _, prod_exact = forecast_plants.replay(
        DAY, tmp_path / "replay", shadow_exact=exact, **_replay_args(wind, tmp_path)
    )
    assert prod_exact is True and exact == {}
    assert not (tmp_path / "replay" / "shadow").exists()


def test_backfill_issues_only_for_days_with_a_snapshot(
    wind: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A day without a snapshot is never invented; one with a snapshot is rebuilt from
    it, stamped with the time of the backfill, and a second pass does nothing."""
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    prod = _run(wind)
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [_variant()])
    old = prod.drop(
        columns=["inputs_sha256", "code_sha"]
    ).copy()  # from before snapshots
    old["issue_date"] = old["issue_date"] + pd.Timedelta(days=1)
    old_path = wind["out"] / f"D+1_{(DAY + pd.Timedelta(days=1)):%Y-%m-%d}.parquet"
    old.to_parquet(old_path)
    assert not _file(wind).exists()
    stamp = pd.Timestamp("2026-01-10 20:00", tz="UTC")
    kw = {
        "cache_dir": wind["cache"],
        "models_dir": Path(wind["kwargs"]["models_dir"]),
        "now": stamp,
    }
    done = shadow.backfill_plants(wind["out"], **kw)
    assert done == [f"{DAY:%Y-%m-%d}"]
    logged = pd.read_parquet(_file(wind))
    assert (logged["issued_at"] == stamp).all()
    assert not (wind["out"] / "shadow" / VAR / old_path.name).exists()
    assert shadow.backfill_plants(wind["out"], **kw) == []  # idempotent


# --------------------------------------------------------------------------- #
# Manifest, workflow, leaks
# --------------------------------------------------------------------------- #

spec = importlib.util.spec_from_file_location(
    "update_manifest", REPO / "scripts" / "ops" / "update_manifest.py"
)
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)


def test_the_manifest_lists_and_guards_the_plants_shadow_logs(tmp_path: Path) -> None:
    (tmp_path / "shadow" / VAR).mkdir(parents=True)
    log = tmp_path / "shadow" / VAR / "D+1_2026-10-18.parquet"
    pd.DataFrame({"x": [2.0]}).to_parquet(log)
    assert f"shadow/{VAR}/D+1_2026-10-18.parquet" in um.update(
        tmp_path, lambda *_: None
    )
    assert um.verify(tmp_path) == []
    pd.DataFrame({"x": [3.0]}).to_parquet(log)
    assert any("bytes changed" in p for p in um.verify(tmp_path))




# --------------------------------------------------------------------------- #
# The variant's own CRPS grid
# --------------------------------------------------------------------------- #


def _grid_world(days: int = 40) -> pd.DataFrame:
    """Raw rows whose band width varies from day to day, y inside it."""
    rng = np.random.default_rng(3)
    issue = pd.date_range("2026-08-01", periods=days)
    t = _rows(issue, 0.0, 0.0, 0.0)
    half = np.repeat(rng.uniform(3.0, 15.0, days), 24)
    t["q0.5"] = 50.0
    t["q0.1"], t["q0.9"] = 50.0 - half, 50.0 + half
    t["y"] = 50.0 + half * rng.uniform(-1.2, 1.2, len(t))
    return t


def test_the_own_grid_is_anchored_on_the_variants_delivered_interval() -> None:
    raw = _grid_world()
    conf, own = shadow.own_grid_walk_forward(raw, shadow.PlantsCQR(CAP))
    ok = own.notna().all(axis=1)
    assert ok.sum() > 24 * 20  # past the warm-up
    sel = raw.index[ok]
    assert own.loc[sel, 0.1].to_numpy() == pytest.approx(conf.loc[sel, "conf_lo"])
    assert own.loc[sel, 0.5].to_numpy() == pytest.approx(raw.loc[sel, "q0.5"])
    assert own.loc[sel, 0.9].to_numpy() == pytest.approx(conf.loc[sel, "conf_hi"])
    assert (np.diff(own.loc[sel].to_numpy(), axis=1) >= -1e-12).all()  # a quantile fn
    assert (own.loc[sel].to_numpy() >= 0).all()
    assert own.shape == (len(raw), 99)


def test_the_own_grid_is_not_the_production_shape() -> None:
    """The point of H49: with a band that changes from row to row, the variant's own
    grid (residuals in units of the delivered half-width) differs from the grid shaped
    by the hour's residuals in MW (what H48 could only use)."""
    raw = _grid_world()
    conf, own = shadow.own_grid_walk_forward(raw, shadow.PlantsCQR(CAP))
    _, shape, _ = dense_walk_forward(raw, shadow.PlantsCQR(CAP))
    ok = own.notna().all(axis=1) & shape.notna().all(axis=1)
    assert ok.sum() > 24 * 20
    assert not np.allclose(own[ok].to_numpy(), shape[ok].to_numpy())
    # ... and both are anchored on the same interval, so only the shape moves
    assert own[ok][0.9].to_numpy() == pytest.approx(shape[ok][0.9].to_numpy())


# --------------------------------------------------------------------------- #
# Scoreboard
# --------------------------------------------------------------------------- #

IDS = ("pa", "pb")


def _plants() -> list[Plant]:
    return [
        WIND.model_copy(update={"id": i, "name": i.upper(), "capacity_mw": CAP})
        for i in IDS
    ]


def _world(
    tmp_path: Path,
    days: int,
    *,
    better: bool = True,
    with_shadow: bool = True,
    ids: tuple[str, ...] = IDS,
) -> dict:
    """Two synthetic wind plants: seed to 10-12, ``days`` prospective issue days. The
    production interval is wasteful (-12/+12 around a median that is 8 MW low); the
    shadow's (``better``) is [-2, +18]: narrower and still covering, or the same."""
    rng = np.random.default_rng(11)
    seed_days = pd.date_range("2026-08-01", "2026-10-12")
    issue = pd.date_range(PRO_START, periods=days)
    cache, root = tmp_path / "cache", tmp_path / "forecasts"
    for sub in ("plants", f"shadow/{VAR}"):
        (root / sub).mkdir(parents=True)
    cache.mkdir()
    idx = pd.date_range(
        pd.Timestamp("2026-08-02", tz=FORTALEZA_TZ),
        (issue[-1] + pd.Timedelta(days=2)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    gens, prod_days, shad_days = {}, {d: [] for d in issue}, {d: [] for d in issue}
    for pid in ids:
        base = 50 + 20 * np.sin((idx.hour.to_numpy() - 6) / 24 * 2 * np.pi)
        gen = pd.Series(base + rng.normal(0, 5, len(idx)), index=idx)
        gens[pid] = gen
        seed = _rows(seed_days, 0.0, 0.0, 0.0)
        med = 50 + 20 * np.sin((seed["hour"] + 18 - 6) / 24 * 2 * np.pi) - 8
        seed["q0.5"], seed["q0.1"], seed["q0.9"] = med, med - 10, med + 10
        seed.to_parquet(plants_d1.seed_path(pid, cache))
        for d in issue:
            t = _rows(pd.DatetimeIndex([d]), 0.0, 0.0, 0.0)[
                ["issue_date", "hour", "target_time"]
            ]
            truth = gen.reindex(pd.DatetimeIndex(t["target_time"])).to_numpy()
            m = truth - 8 + rng.normal(0, 2, 24)
            e = rng.normal(0, 0.5, 24)
            t = t.assign(
                plant_id=pid,
                tech="eol",
                capacity_mw=CAP,
                issued_at=(d + pd.Timedelta(hours=16)).tz_localize("UTC"),
                horizon_h=25 + t["hour"],
                persistence=truth,
                clearsky_ghi=0.0,
                calibrator="mondrian_median_aci",
                outage_mw=0.0,
                raw_q10=m - 10,
                raw_q90=m + 10,
            )
            prod_days[d].append(t.assign(q10=m - 12, q50=m, q90=m + 12))
            lo, hi = (m - 2 + e, m + 18 + e) if better else (m - 12, m + 12)
            shad_days[d].append(t.assign(q10=lo, q50=m, q90=hi, variant=VAR))
    for d in issue:
        pd.concat(prod_days[d]).to_parquet(
            root / "plants" / f"D+1_{d:%Y-%m-%d}.parquet"
        )
        if with_shadow:
            pd.concat(shad_days[d]).to_parquet(
                root / "shadow" / VAR / f"D+1_{d:%Y-%m-%d}.parquet"
            )
    return {
        "root": root,
        "cache": cache,
        "gen": gens,
        "plants": [p for p in _plants() if p.id in ids],
        "registry": [_variant()],
    }


def _score(w: dict, **kw) -> dict:  # noqa: ANN003
    kw.setdefault("techs", ())
    return shadow.scoreboard(
        w["root"],
        {"sol": pd.Series(dtype=float), "eol": pd.Series(dtype=float)},
        load_protocol(),
        kw.pop("registry", w["registry"]),
        {"sol": 9000.0, "eol": 25000.0},
        plants=w["plants"],
        plant_gen=w["gen"],
        cache_dir=w["cache"],
        **kw,
    )


def test_the_plants_cells_are_one_per_declared_plant(tmp_path: Path) -> None:
    res = _score(_world(tmp_path, days=25))
    assert list(res["cells"]) == [(VAR, "pa"), (VAR, "pb")]
    for cell in res["cells"].values():
        assert cell["n_days"] == 25 and cell["family"] == 2
        assert cell["verdict"] == "ainda não significativo (n=25)"
        assert (
            cell["d_is_pct"] < 0
        )  # the narrower, still covering interval scores better
        assert np.isfinite(cell["cov_var"]) and np.isfinite(cell["crps_var"])
        assert np.isfinite(cell["crps_shape_var"])  # production's shape, descriptive


def test_the_holm_p_of_a_plants_cell_is_the_interval_score_p(tmp_path: Path) -> None:
    res = _score(_world(tmp_path, days=40))
    cells = list(res["cells"].values())
    p_is = [c["dm_is"]["p"] for c in cells]
    assert [c["p_holm"] for c in cells] == pytest.approx(holm_adjust(p_is))
    assert all(c["dm"]["p"] != c["dm_is"]["p"] for c in cells)  # CRPS is another test


def test_a_clear_interval_score_winner_after_ninety_days(tmp_path: Path) -> None:
    res = _score(_world(tmp_path, days=95))
    for cell in res["cells"].values():
        assert cell["n_days"] == 95
        assert cell["dm_is"]["mean_diff_cap"] < 0 and cell["p_holm"] < 0.05
        assert 0.77 <= cell["cov_var"] <= 0.83 or cell["verdict"] != (
            "significativo: a variante é melhor"
        )


def test_an_identical_shadow_is_not_called_significant(tmp_path: Path) -> None:
    res = _score(_world(tmp_path, days=95, better=False))
    for cell in res["cells"].values():
        assert cell["dm_is"]["mean_diff_cap"] == pytest.approx(0.0, abs=1e-12)
        assert cell["verdict"] != "significativo: a variante é melhor"


def test_no_plants_shadow_log_reports_zero_days(tmp_path: Path) -> None:
    w = _world(tmp_path, days=5, with_shadow=False)
    res = _score(w)
    assert {c["n_days"] for c in res["cells"].values()} == {0}
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "ainda não significativo (n=0)" in text and "| pa |" in text


def test_the_own_grid_is_scored_on_the_band_the_variant_served(tmp_path: Path) -> None:
    """The variant's own grid (and the descriptive production-shape one) is
    re-aligned to the q10/q90 of its locked log, not to the band replayed today."""
    w = _world(tmp_path, days=12)
    before = _score(w)["cells"][(VAR, "pa")]
    for f in sorted((w["root"] / "shadow" / VAR).glob("D+1_*.parquet")):
        log = pd.read_parquet(f)
        log["q10"], log["q90"] = log["q10"] - 20.0, log["q90"] + 20.0
        f.unlink()
        log.to_parquet(f)
    after = _score(w)["cells"][(VAR, "pa")]
    assert after["n_hours"] == before["n_hours"] > 0
    assert after["crps_var"] > 1.2 * before["crps_var"]
    assert after["crps_shape_var"] > 1.2 * before["crps_shape_var"]
    assert after["crps_prod"] == pytest.approx(before["crps_prod"], rel=1e-12)


def test_only_late_locked_days_are_excluded(tmp_path: Path) -> None:
    w = _world(tmp_path, days=25)
    late = w["root"] / "shadow" / VAR / "D+1_2026-10-20.parquet"
    frame = pd.read_parquet(late)
    frame["issued_at"] = frame["target_time"].min() + pd.Timedelta(hours=3)
    late.unlink()
    frame.to_parquet(late)
    cell = _score(w)["cells"][(VAR, "pa")]
    assert cell["n_days"] == 24 and cell["n_late"] == 1


def test_hours_of_a_scheduled_stop_are_not_scored(tmp_path: Path) -> None:
    w = _world(tmp_path, days=25)
    for sub in ("plants", f"shadow/{VAR}"):
        path = w["root"] / sub / "D+1_2026-10-20.parquet"
        frame = pd.read_parquet(path)
        frame.loc[frame["hour"].between(9, 11), "outage_mw"] = 40.0
        path.unlink()
        frame.to_parquet(path)
    cell = _score(w)["cells"][(VAR, "pa")]
    assert cell["n_days"] == 25 and cell["n_hours"] == 25 * 24 - 3  # day kept, 3 h out


def _issue_variant_days(w: dict) -> None:
    """Issue the variant day by day with the emission function, so that its logs are
    what the scoreboard's replay rebuilds."""
    root = w["root"]
    for plant in w["plants"]:
        for path in sorted((root / "plants").glob("D+1_*.parquet")):
            day = pd.Timestamp(path.stem.removeprefix("D+1_"))
            prod = pd.read_parquet(path)
            rows = prod[prod["plant_id"] == plant.id].reset_index(drop=True)
            pre = pd.DataFrame(
                {
                    "hour": rows["hour"],
                    "target_time": rows["target_time"],
                    "q0.1": rows["raw_q10"],
                    "q0.5": rows["q50"],
                    "q0.9": rows["raw_q90"],
                }
            )
            own = shadow._own_logs(root / "shadow" / VAR, day)
            cal = forecast_plants._calibration_history(
                plant, day, w["cache"], root / "plants"
            )
            gen = w["gen"][plant.id]
            out = shadow.issue_plants_cqr(
                plant,
                day,
                rows,
                pre,
                gen[gen.index <= pd.Timestamp(day).tz_localize(FORTALEZA_TZ)],
                cal,
                own,
                (),
            )
            target = root / "shadow" / VAR / path.name
            parts = (
                [out]
                if not target.exists()
                else [
                    pd.read_parquet(target).query("plant_id != @plant.id"),
                    out,
                ]
            )
            target.unlink(missing_ok=True)
            pd.concat(parts, ignore_index=True).to_parquet(target)


def test_the_scoreboard_rebuilds_exactly_what_the_emission_built(
    tmp_path: Path,
) -> None:
    """Issue the variant day by day with the emission function; the scoreboard rebuilds
    the whole series at once and must reproduce every delivered interval."""
    w = _world(tmp_path, days=12, better=False)
    _issue_variant_days(w)
    res = _score(w)
    for cell in res["cells"].values():
        assert cell["n_days"] == 12
        assert cell["check_var_mw"] < 1e-6


def test_the_family_grows_to_seven_with_the_plants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ne_bias and ne_level x 2 + ne_aifs x 1 + plants_cqr x 2 plants = m = 7."""
    w = _world(tmp_path, days=12)
    ne = [
        shadow.Variant(n, "ne", "t", pd.Timestamp("2026-01-01"), "active", t)
        for n, t in (
            ("ne_bias", ("sol", "eol")),
            ("ne_level", ("sol", "eol")),
            ("ne_aifs", ("eol",)),
        )
    ]
    res = _score(w, registry=[*ne, _variant()], techs=("sol", "eol"))
    assert list(res["cells"]) == [
        ("ne_bias", "sol"),
        ("ne_bias", "eol"),
        ("ne_level", "sol"),
        ("ne_level", "eol"),
        ("ne_aifs", "eol"),
        (VAR, "pa"),
        (VAR, "pb"),
    ]
    assert {c["family"] for c in res["cells"].values()} == {7}
    assert res["cells"][(VAR, "pa")]["n_days"] == 12
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=7)" in text and "7 comparações" in text
    assert f"| `{VAR}` | pa | 12 |" in text and f"| `{VAR}` | pb | 12 |" in text
    assert "| `ne_aifs` | NE solar" not in text


def test_a_declared_plant_without_log_still_counts_in_the_family(
    tmp_path: Path,
) -> None:
    w = _world(tmp_path, days=12, ids=("pa",))
    w["plants"] = _plants()  # pb is declared in the config but has no log at all
    res = _score(w)
    assert {c["family"] for c in res["cells"].values()} == {2}
    assert res["cells"][(VAR, "pb")]["n_days"] == 0


# --- the verdict is the pre-registered rule (docs/results/plants_cqr_shadow.md) ----


def _cell(**kw: object) -> dict:
    base = {
        "n_days": 120,
        "dm": {"mean_diff_cap": -0.001, "p": 0.2, "stat": -1.0, "n": 120},
        "dm_is": {"mean_diff_cap": -0.01, "p": 0.001, "stat": -4.0, "n": 120},
        "p_holm": 0.01,
        "p_holm_crps": 0.4,
        "cov_var": 0.805,
    }
    return {**base, **kw}


def test_verdict_accepts_only_when_every_pre_registered_criterion_holds() -> None:
    v = lambda **kw: shadow._verdict(_cell(**kw), 0.05, 90, "interval_score")  # noqa: E731
    assert v() == "significativo: a variante é melhor"
    assert v(n_days=60) == "ainda não significativo (n=60)"
    assert v(p_holm=0.2) == "não significativo"
    assert (
        v(p_holm=0.01, dm_is={"mean_diff_cap": 0.01, "p": 0.001, "stat": 4, "n": 120})
        == "significativo: a variante é pior"
    )
    assert v(cov_var=0.76).startswith("interval score melhor, mas a cobertura")
    assert v(cov_var=0.831).startswith("interval score melhor, mas a cobertura")
    assert v(cov_var=0.829) == "significativo: a variante é melhor"
    assert (
        v(cov_var=0.77) == "significativo: a variante é melhor"
    )  # the band is inclusive
    worse = {"mean_diff_cap": 0.001, "p": 0.001, "stat": 3, "n": 120}
    assert v(dm=worse, p_holm_crps=0.01).startswith("interval score melhor, mas o CRPS")
    # a worse-but-not-significant CRPS does not block (the criterion is significance)
    assert v(dm=worse, p_holm_crps=0.4) == "significativo: a variante é melhor"


def test_the_ne_verdict_is_unchanged() -> None:
    cell = _cell(
        p_holm=0.01, dm={"mean_diff_cap": -0.1, "p": 0.001, "stat": -4, "n": 9}
    )
    assert shadow._verdict(cell, 0.05, 90) == "significativo: a variante é melhor"


def test_a_plants_ons_revision_after_the_issue_is_not_a_failure_but_a_divergence_is(
    tmp_path: Path,
) -> None:
    """The plants' side of the replay check (malhadinha 10-22..10-27, 1.0-1.3 MW): an
    emission rebuilt from its own snapshot (the plant's ONS it read, the history whose
    hash it recorded) is its logged band, so a gap from a later ONS revision is no
    FALHA; a band that does not come back from those inputs still fails."""
    from data.operational import obs_cutoff

    w = _world(tmp_path, days=12, ids=("pa",))
    day, plant, root = PRO_START + pd.Timedelta(days=11), w["plants"][0], w["root"]
    path = root / "plants" / f"D+1_{day:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path)
    hist = forecast_plants._calibration_history(plant, day, w["cache"], root / "plants")
    read = w["gen"]["pa"][w["gen"]["pa"].index <= obs_cutoff(day)]
    today = forecast_plants.logged_history(log, "pa")
    conf = shadow.conformalize(
        pd.concat(
            [
                hist.assign(
                    y=read.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()
                ),
                today,
            ],
            ignore_index=True,
        ),
        make_calibrator("mondrian_median_aci"),
    )
    conf = conf[conf["issue_date"] == day]
    oni = pd.Series([0.1], pd.DatetimeIndex(["2026-09-01"], name="month"), name="oni")
    enc = ri.encode(
        ri.Inputs(
            pd.DataFrame({"x": [0.0]}),
            {},
            {"pa": read},
            oni,
            {"history_sha256": {"pa": {"cal": ri.table_sha256(hist)}}},
        )
    )
    (root / "inputs").mkdir()
    ri.publish(root / "inputs", ri.snapshot_path(root / "inputs", day, "plants"), enc)
    log = log.assign(
        q10=conf["conf_lo"].clip(0, CAP).to_numpy(),
        q90=conf["conf_hi"].clip(0, CAP).to_numpy(),
        served_by="primary",
        inputs_sha256=enc.sha256,
    )
    path.unlink()
    log.to_parquet(path)

    def failed(res: dict) -> list[str]:
        return [
            m
            for m in shadow.replay_failures(res)
            if m.startswith("produção") and f"{day:%Y-%m-%d}" in m
        ]

    assert failed(_score(w)) == []  # unrevised: the board's replay is the band
    late = (w["gen"]["pa"].index >= pd.Timestamp("2026-10-20", tz=FORTALEZA_TZ)) & (
        w["gen"]["pa"].index <= obs_cutoff(day)
    )
    w["gen"]["pa"] = w["gen"]["pa"].where(~late, w["gen"]["pa"] + 25.0)
    res = _score(w)
    assert res["cells"][(VAR, "pa")]["check_prod_by_day"][day][0] > 0.03 * CAP
    assert failed(res) == []
    assert "revisou o gerado depois da emissão" in shadow.render_replay_check(res)
    log["q10"] = log["q10"] - 10.0
    path.unlink()
    log.to_parquet(path)
    assert failed(_score(w))


def test_a_shadow_band_an_ons_revision_moved_is_no_failure_but_a_diverged_one_is(
    tmp_path: Path,
) -> None:
    """plants_cutband / malhadinha 2026-11-04 and 11-05 (1.5 and 2.0 MW on 2026-11-09):
    the board rebuilt only production from the emission's own inputs, so a shadow band
    that a later ONS revision moved was a FALHA, although the same day's production was
    cleared as a revision. Rebuilt with the realized that the day's snapshot holds, the
    shadow's band comes back, so the gap is the revision; a shadow band that does not
    come back from those inputs still fails."""
    from data.operational import obs_cutoff

    w = _world(tmp_path, days=12, ids=("pa",), better=False)
    day, root = PRO_START + pd.Timedelta(days=11), w["root"]
    read = w["gen"]["pa"][w["gen"]["pa"].index <= obs_cutoff(day)]
    oni = pd.Series([0.1], pd.DatetimeIndex(["2026-09-01"], name="month"), name="oni")
    enc = ri.encode(ri.Inputs(pd.DataFrame({"x": [0.0]}), {}, {"pa": read}, oni, {}))
    (root / "inputs").mkdir()
    ri.publish(root / "inputs", ri.snapshot_path(root / "inputs", day, "plants"), enc)
    path = root / "plants" / f"D+1_{day:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path).assign(inputs_sha256=enc.sha256)
    path.unlink()
    log.to_parquet(path)
    _issue_variant_days(w)
    shad = root / "shadow" / VAR / path.name
    vlog = pd.read_parquet(shad).assign(inputs_sha256=enc.sha256)
    shad.unlink()
    vlog.to_parquet(shad)

    def failed(res: dict) -> list[str]:
        return [
            m
            for m in shadow.replay_failures(res)
            if m.startswith(f"{VAR} / pa {day:%Y-%m-%d}")
        ]

    assert failed(_score(w)) == []  # unrevised: the board's replay is the band
    late = (w["gen"]["pa"].index >= pd.Timestamp("2026-10-20", tz=FORTALEZA_TZ)) & (
        w["gen"]["pa"].index <= obs_cutoff(day)
    )
    w["gen"]["pa"] = w["gen"]["pa"].where(~late, w["gen"]["pa"] + 25.0)
    res = _score(w)
    assert res["cells"][(VAR, "pa")]["check_var_by_day"][day][0] > 0.03 * CAP
    assert failed(res) == []
    assert res["exact"][(VAR, "pa", day)] < 1e-6
    text = shadow.render_replay_check(res)
    assert "toda emissão da produção com snapshot (1 hoje)" in text
    assert "emissão de sombra acima da tolerância (1 hoje)" in text
    vlog["q10"] = vlog["q10"] - 10.0
    shad.unlink()
    vlog.to_parquet(shad)
    assert failed(_score(w))
