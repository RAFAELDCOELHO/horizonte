"""Curtailment-risk model: labels, point-in-time features, scoring, emission."""

from __future__ import annotations

import json

import curtailment_risk as script
import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.plants import Plant
from data.sources.ons_curtailment import publication_cutoff
from models import curtailment_risk as cr
from models.forecasting import LeakageError

PID = "p1"
CAP = 100.0


def _halfhourly(start="2025-01-01", days=40, seed=0) -> pd.DataFrame:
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


def _preds(issue_days, wind=8.0, q50=40.0) -> pd.DataFrame:
    rows = []
    for d in issue_days:
        for h in range(24):
            rows.append(
                {
                    "issue_date": d,
                    "hour": h,
                    "target_time": (d + pd.Timedelta(days=1, hours=h)).tz_localize(
                        FORTALEZA_TZ
                    ),
                    "q0.5": q50,
                    f"nwp_wind_speed_100m_{PID}": wind,
                }
            )
    return pd.DataFrame(rows)


def test_daily_table_drops_incomplete_days_and_sums_mwh():
    hh = _halfhourly(days=3)
    hh = hh.iloc[:-5]  # last day incomplete
    daily = cr.daily_table(hh)
    assert len(daily) == 2
    first = hh[hh["timestamp"] < pd.Timestamp("2025-01-02", tz=FORTALEZA_TZ)]
    assert daily.iloc[0]["cut_mwh"] == pytest.approx(first["cut_ene_mw"].sum() / 2)
    assert daily.iloc[0]["pot_mwh"] == pytest.approx(
        (first["gen_mw"].sum() + first["cut_ene_mw"].sum()) / 2
    )


def test_label_uses_documented_threshold():
    daily = pd.DataFrame(
        {"cut_mwh": [0.0, 4.9, 5.1], "pot_mwh": [100.0] * 3},
        index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
    )
    assert cr.label(daily, 0.05).tolist() == [False, False, True]


def _features(hh, issue_days, lag=1, preds=None):
    daily = cr.add_label(cr.daily_table(hh), 0.05).droplevel(0)
    preds = _preds(issue_days) if preds is None else preds
    return cr.plant_features(
        daily, preds, pd.DatetimeIndex(issue_days), plant_id=PID,
        capacity_mw=CAP, lag_days=lag,
    )  # fmt: skip


@pytest.mark.parametrize("lag", [1, 2])
def test_features_ignore_everything_after_the_publication_cutoff(lag):
    hh = _halfhourly(days=40)
    issue = pd.DatetimeIndex(["2025-02-05", "2025-02-06"])
    base, _ = _features(hh, issue, lag)
    # poison all data from the first unpublished half hour onwards
    for d in issue:
        cutoff = publication_cutoff(d, lag) + pd.Timedelta(hours=1)
        poisoned = hh.copy()
        late = poisoned["timestamp"] >= cutoff
        poisoned.loc[late, ["gen_mw", "cut_ene_mw"]] = 1e6
        got, _ = _features(poisoned, issue, lag)
        mine = got["issue_date"] == d
        pd.testing.assert_frame_equal(
            got[mine].reset_index(drop=True),
            base[base["issue_date"] == d].reset_index(drop=True),
        )


def test_provenance_never_exceeds_cutoff():
    hh = _halfhourly(days=40)
    issue = pd.DatetimeIndex(["2025-02-05"])
    feat, prov = _features(hh, issue, 1)
    cr.assert_point_in_time(feat["issue_date"], prov, lag_days=1)  # passes
    prov = prov.copy()
    prov["cut_frac_last"] = prov["cut_frac_last"] + pd.Timedelta(days=1)
    with pytest.raises(LeakageError):
        cr.assert_point_in_time(feat["issue_date"], prov, lag_days=1)


def test_gen_forecast_must_target_the_next_day():
    hh = _halfhourly(days=40)
    issue = pd.DatetimeIndex(["2025-02-05"])
    bad = _preds(issue)
    bad["target_time"] = bad["target_time"] + pd.Timedelta(days=1)
    with pytest.raises(LeakageError):
        _features(hh, issue, 1, preds=bad)


def test_features_values():
    hh = _halfhourly(days=40)
    issue = pd.DatetimeIndex(["2025-02-05"])  # target Wed 2025-02-06
    feat, _ = _features(hh, issue, 1)
    row = feat.iloc[0]
    assert row["gen_cf"] == pytest.approx(40.0 / CAP)
    assert row["wind_mean"] == pytest.approx(8.0)
    assert row["is_sat"] == 0 and row["is_sun"] == 0
    last = cr.daily_table(hh).droplevel(0).loc[pd.Timestamp("2025-02-04")]
    assert row["cut_frac_last"] == pytest.approx(last["cut_mwh"] / last["pot_mwh"])


def test_holiday_and_weekend_flags_describe_the_target_day():
    hh = _halfhourly(start="2025-04-01", days=40)
    # target 2025-04-20 is a Sunday (Easter); 2025-04-21 Tiradentes (Monday)
    feat, _ = _features(hh, pd.DatetimeIndex(["2025-04-19", "2025-04-20"]), 1)
    sun, tira = feat.iloc[0], feat.iloc[1]
    assert sun["is_sun"] == 1
    assert tira["hol_today"] == 1


def test_climatology_is_shrunk_and_only_sees_given_history():
    days = pd.date_range("2025-01-01", periods=70, freq="D")
    y = pd.Series(False, index=days)
    clim = cr.Climatology.fit(y)
    p = clim.predict(pd.DatetimeIndex(["2025-03-10"]))
    assert 0 <= p[0] < 0.05
    y[:] = True
    assert cr.Climatology.fit(y).predict(pd.DatetimeIndex(["2025-03-10"]))[0] > 0.9
    # unseen month falls back to the dow rate, not to NaN
    assert np.isfinite(clim.predict(pd.DatetimeIndex(["2025-11-10"]))[0])


def test_bss_ci_detects_skill_and_no_skill():
    rng = np.random.default_rng(1)
    n = 400
    days = pd.date_range("2025-01-01", periods=n, freq="D")
    p_true = rng.uniform(0.1, 0.9, n)
    y = (rng.random(n) < p_true).astype(float)
    clim = np.full(n, y.mean())
    good = cr.bss_ci(y, p_true, clim, days, n_boot=300, seed=0)
    assert good["bss"] > 0 and good["lo"] > 0
    noise = np.clip(clim + rng.normal(0, 0.05, n), 0.01, 0.99)
    bad = cr.bss_ci(y, noise, clim, days, n_boot=300, seed=0)
    assert bad["lo"] < 0 < bad["hi"] or bad["hi"] < 0


def test_reliability_deciles_cover_all_rows():
    rng = np.random.default_rng(2)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(float)
    table = cr.reliability(y, p)
    assert table["n"].sum() == 500
    assert (table["obs"] - table["pred"]).abs().max() < 0.2


def test_level_thresholds():
    assert cr.level(0.1) == "baixo"
    assert cr.level(0.5) == "medio"
    assert cr.level(0.9) == "alto"


def test_emit_is_idempotent_and_append_only(tmp_path):
    path = tmp_path / "D+1_2026-10-13.json"
    a = {"plant_id": "a", "probability": 0.4}
    b = {"plant_id": "b", "probability": 0.7}
    head = {"issue_date": "2026-10-13", "target_date": "2026-10-14"}
    cr.emit(path, head, [a])
    cr.emit(path, head, [{"plant_id": "a", "probability": 0.99}, b])
    out = json.loads(path.read_text())
    assert [p["plant_id"] for p in out["plants"]] == ["a", "b"]
    assert out["plants"][0]["probability"] == 0.4  # locked row untouched
    assert cr.emit(path, head, [a, b]) is False  # nothing new, nothing written


def _dataset(days=400, seed=3):
    rng = np.random.default_rng(seed)
    hh = _halfhourly(start="2024-02-01", days=days, seed=seed)
    # cut only on Sundays: weekday-driven signal the model should find
    sun = hh["timestamp"].dt.dayofweek == 6
    hh["cut_ene_mw"] = np.where(sun, 15.0, 0.0)
    daily = cr.add_label(cr.daily_table(hh), 0.05).droplevel(0)
    issue = pd.date_range("2024-10-01", daily.index.max() - pd.Timedelta(days=2))
    preds = _preds(issue, wind=rng.uniform(4, 12))
    feat, _ = cr.plant_features(
        daily, preds, issue, plant_id=PID, capacity_mw=CAP, lag_days=1
    )
    return feat, daily


def test_walk_forward_scores_and_finds_the_weekday_signal():
    feat, daily = _dataset()
    wf = cr.walk_forward(
        feat, daily, capacity_mw=CAP, lag_days=1, first_month="2025-01"
    )
    assert wf["issue_date"].min() >= pd.Timestamp("2025-01-01")
    assert cr.brier(wf["y"], wf["p_logit"]) < cr.brier(wf["y"], wf["p_clim"]) + 0.02
    assert cr.auc(wf["y"], wf["p_logit"]) > 0.95
    assert wf[["mwh_clim", "mwh_logit", "mwh_persist"]].notna().all().all()


def test_walk_forward_never_trains_on_unpublished_labels():
    feat, daily = _dataset()
    kw = dict(capacity_mw=CAP, lag_days=1, first_month="2025-03", kinds=("logit",))
    base = cr.walk_forward(feat, daily, **kw)
    first = base[base["issue_date"] < "2025-04-01"]
    poisoned = daily.copy()
    late = poisoned.index > pd.Timestamp("2025-02-28")  # published only on Mar 1+
    poisoned.loc[late, "y"] = ~poisoned.loc[late, "y"]
    got = cr.walk_forward(feat, poisoned, **kw)
    got = got[got["issue_date"] < "2025-04-01"]
    np.testing.assert_allclose(got["p_logit"], first["p_logit"])
    np.testing.assert_allclose(got["p_clim"], first["p_clim"])


def test_issue_row_falls_back_to_climatology_and_reports_factors():
    feat, daily = _dataset()
    feat = cr.attach_targets(feat, daily)
    train = feat.dropna(subset=[*cr.FEATURES, "y"]).iloc[:-30]
    row = feat.iloc[-1].copy()
    row["hol_today"], row["is_sun"] = 1, 1
    rec = cr.issue_row(
        PID, row, train, daily, capacity_mw=CAP, lag_days=1, use_model=False
    )
    assert rec["source"] == "climatologia" and rec["level"] in {
        "baixo",
        "medio",
        "alto",
    }
    assert "feriado" in rec["factors"] and "vento forte previsto" not in rec["factors"]
    rec = cr.issue_row(
        PID, row, train, daily, capacity_mw=CAP, lag_days=1, use_model=True
    )
    assert rec["source"] == "modelo"
    lo, hi = rec["mwh_if_cut_range"]
    assert 0 <= lo <= hi and 0 <= rec["probability"] <= 1


PLANT = Plant(
    id=PID, name=PID, tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.9, lon=-41.0, capacity_mw=CAP, ons_names=["X"],
)  # fmt: skip


def test_render_reports_table_verdict_and_reliability():
    feat, daily = _dataset()
    wf = cr.walk_forward(feat, daily, capacity_mw=CAP, lag_days=1).assign(plant_id=PID)
    verdicts = {PID: {"use_model": True}}
    text = script.render(wf, wf, verdicts, lag=1)
    assert "**Veredito:**" in text and "BSS vs clim." in text
    assert text.count("| 10 |") == 1  # reliability has ten deciles
    assert f"| {PID} / logistic |" in text and "pooled / persistence" in text


def test_issue_is_idempotent_and_leaves_locked_rows(tmp_path, monkeypatch):
    feat, daily = _dataset()
    daily.index = pd.MultiIndex.from_product(
        [[PID], daily.index], names=["plant_id", "day"]
    )
    day = feat["issue_date"].max()
    monkeypatch.setattr(script, "load_daily", lambda *a, **k: daily)
    monkeypatch.setattr(script, "plant_dataset", lambda *a, **k: feat)
    monkeypatch.setattr(
        script, "_live_preds", lambda plant, d, use: _preds([d], wind=9.0)
    )
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    script.VERDICT.write_text(json.dumps({PID: {"use_model": True}}))
    first = script.stage_issue([PLANT], day, 1, tmp_path)
    rec = first["plants"][0]
    assert rec["source"] == "modelo" and 0 <= rec["probability"] <= 1
    assert first["target_date"] == f"{day + pd.Timedelta(days=1):%Y-%m-%d}"
    path = tmp_path / f"D+1_{day:%Y-%m-%d}.json"
    before = path.read_text()
    script.stage_issue([PLANT], day, 1, tmp_path)
    assert path.read_text() == before and np.isfinite(rec["mwh_expected"])


def test_first_issue_after_the_target_day_started_is_refused(tmp_path, monkeypatch):
    """A P(corte) written after D+1 00:00 is not prospective (the plants_cutband shadow
    reads every JSON as known at issue): refused on the FIRST write too, not only when
    part of the file exists (as forecast_plants and thermal_dispatch already do)."""
    feat, daily = _dataset()
    daily.index = pd.MultiIndex.from_product(
        [[PID], daily.index], names=["plant_id", "day"]
    )
    day = feat["issue_date"].max()
    monkeypatch.setattr(script, "load_daily", lambda *a, **k: daily)
    monkeypatch.setattr(script, "plant_dataset", lambda *a, **k: feat)
    monkeypatch.setattr(
        script, "_live_preds", lambda plant, d, use: _preds([d], wind=9.0)
    )
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    monkeypatch.setattr(script, "FORECAST_DIR", tmp_path)
    target_start = (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    monkeypatch.setattr(script, "_now", lambda: target_start + pd.Timedelta(hours=1))
    with pytest.raises(SystemExit, match="not prospective"):
        script.stage_issue([PLANT], day, 1, tmp_path)
    assert not (tmp_path / f"D+1_{day:%Y-%m-%d}.json").exists()
    # one minute before the target day: issued as always
    monkeypatch.setattr(script, "_now", lambda: target_start - pd.Timedelta(minutes=1))
    assert script.stage_issue([PLANT], day, 1, tmp_path)["plants"][0]["plant_id"] == PID


def test_relative_level_band():
    assert cr.relative_level(0.80, 0.67) == "acima do normal"
    assert cr.relative_level(0.70, 0.67) == "dentro do normal"
    assert cr.relative_level(0.50, 0.67) == "abaixo do normal"
    assert cr.relative_level(0.78, 0.67) == "acima do normal"  # band is 0.10


def test_daily_table_keeps_the_reason_split():
    daily = cr.daily_table(_halfhourly(days=2))
    parts = [f"{c[:-3]}_mwh" for c in cr.CUT_COLUMNS]
    assert daily[parts].sum(axis=1).to_numpy() == pytest.approx(
        daily["cut_mwh"].to_numpy()
    )


def test_merge_daily_keeps_history_and_takes_republished_days():
    idx = pd.date_range("2025-01-01", periods=5, name="day")
    old = pd.DataFrame({"cut_mwh": [1.0] * 5}, index=idx)
    new = pd.DataFrame(
        {"cut_mwh": [9.0, 9.0, 9.0]},
        index=idx[3:].append(pd.DatetimeIndex(["2025-01-06"]))[:3],
    )
    out = cr.merge_daily(old, new)
    assert len(out) == 6
    assert out.loc["2025-01-01", "cut_mwh"] == 1.0  # history preserved
    assert out.loc["2025-01-04", "cut_mwh"] == 9.0  # republished day replaced
    assert cr.merge_daily(None, new).equals(new.sort_index())


def test_issue_row_carries_recent_rate_relative_level_and_evidence():
    feat, daily = _dataset()
    feat = cr.attach_targets(feat, daily)
    train = feat.dropna(subset=[*cr.FEATURES, "y"]).iloc[:-30]
    rec = cr.issue_row(
        PID, feat.iloc[-1], train, daily, capacity_mw=CAP, lag_days=1,
        use_model=True, evidence="ev",
    )  # fmt: skip
    known = feat.iloc[-1]["issue_date"] - pd.Timedelta(days=1)
    recent = daily[daily.index <= known]["y"].astype(float).tail(30).mean()
    assert rec["recent_rate"] == pytest.approx(recent, abs=1e-3)
    assert rec["relative_level"] == cr.relative_level(rec["probability"], recent)
    assert rec["evidence"] == "ev"


def test_load_daily_reads_the_committed_cache_when_raw_is_absent(tmp_path, monkeypatch):
    daily = cr.add_label(cr.daily_table(_halfhourly(days=10)), 0.05).droplevel(0)
    daily.rename_axis("day").reset_index().to_parquet(
        script.cache_path(PID, tmp_path), index=False
    )
    monkeypatch.setattr(
        script.oc, "load_plant_halfhourly", lambda *a, **k: pd.DataFrame()
    )
    got = script.load_daily([PLANT], pd.Timestamp("2025-01-10"), 0.05, tmp_path)
    assert got.loc[PID].index.equals(daily.index)
    # a fresh month is folded in without dropping the cached days
    fresh = _halfhourly(start="2025-01-09", days=4, seed=5)
    monkeypatch.setattr(script.oc, "load_plant_halfhourly", lambda *a, **k: fresh)
    got = script.load_daily([PLANT], pd.Timestamp("2025-01-12"), 0.05, tmp_path)
    assert got.loc[PID].index.min() == daily.index.min()
    assert got.loc[PID].index.max() == pd.Timestamp("2025-01-12")
    assert script.evidence_text(True, False).startswith("melhor que a média do mês;")
    for text in (
        script.evidence_text(True, True),
        script.evidence_text(False, False),
        script.NO_VERDICT,
    ):
        assert "backtest" not in text  # reader wording: "teste com dados passados"


def test_plant_without_history_is_unknown_not_high_and_stays_valid_json():
    # a new plant has no ONS days yet: climatology is NaN. The record must not
    # claim "alto" / "dentro do normal", and NaN must not reach the JSON (the
    # browser's JSON.parse rejects it and the whole file would be lost)
    import json

    row = pd.Series(
        {"issue_date": "2026-10-15", "target_date": "2026-10-16"}
        | {f: np.nan for f in cr.FEATURES}
    )
    daily = pd.DataFrame(
        {"y": pd.Series(dtype=bool), "cut_mwh": pd.Series(dtype=float),
         "pot_mwh": pd.Series(dtype=float)},
        index=pd.DatetimeIndex([]),
    )  # fmt: skip
    rec = cr.issue_row(
        "x", row, pd.DataFrame(), daily, capacity_mw=100, lag_days=1, use_model=False
    )
    assert rec["probability"] is None
    assert rec["level"] is None and rec["relative_level"] is None
    json.dumps(rec, allow_nan=False)


def test_model_fallback_to_climatology_does_not_claim_the_models_evidence():
    """use_model but a NaN feature (02-03/11/2026: a hole in the cache): the record says
    the model did not run today, not the backtest line about the model."""
    feat, daily = _dataset()
    feat = cr.attach_targets(feat, daily)
    train = feat.dropna(subset=[*cr.FEATURES, "y"]).iloc[:-30]
    claim = "melhor que a média do mês (teste com dados passados)"
    row = feat.iloc[-1].copy()
    ok = cr.issue_row(
        PID, row, train, daily, capacity_mw=CAP, lag_days=1, use_model=True,
        evidence=claim,
    )  # fmt: skip
    assert ok["source"] == "modelo" and ok["evidence"] == claim
    row["cut_frac_7d"] = np.nan
    rec = cr.issue_row(
        PID, row, train, daily, capacity_mw=CAP, lag_days=1, use_model=True,
        evidence=claim,
    )  # fmt: skip
    assert rec["source"] == "climatologia"
    assert rec["evidence"] == cr.FALLBACK_EVIDENCE and claim not in rec["evidence"]
    # the verdict's own "no gain" line (use_model False) is kept: it is true
    plain = cr.issue_row(
        PID, row, train, daily, capacity_mw=CAP, lag_days=1, use_model=False,
        evidence="sem ganho",
    )  # fmt: skip
    assert plain["evidence"] == "sem ganho"


def test_a_log_with_the_wrong_row_count_warns_and_returns_the_nan_stub(
    tmp_path, monkeypatch, caplog
):
    day = pd.Timestamp("2026-01-10")
    log = tmp_path / f"D+1_{day:%Y-%m-%d}.parquet"
    pd.DataFrame({"plant_id": PID, "target_time": range(10), "q50": 1.0}).to_parquet(
        log
    )
    monkeypatch.setattr(script, "PLANT_LOG_DIR", tmp_path)
    with caplog.at_level("WARNING", logger="curtailment_risk"):
        out = script._live_preds(PLANT, day, True)
    assert out["q0.5"].isna().all() and len(out) == 24
    assert f"{PID}: 10 q50 rows in the log (expected 24)" in caplog.text


def test_a_nan_feature_with_the_model_on_warns_and_falls_back_to_climatology(
    tmp_path, monkeypatch, caplog
):
    feat, daily = _dataset()
    daily.index = pd.MultiIndex.from_product(
        [[PID], daily.index], names=["plant_id", "day"]
    )
    day = feat["issue_date"].max()
    monkeypatch.setattr(script, "load_daily", lambda *a, **k: daily)
    monkeypatch.setattr(script, "plant_dataset", lambda *a, **k: feat)
    monkeypatch.setattr(
        script, "_live_preds", lambda plant, d, use: _preds([d], wind=np.nan)
    )
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    script.VERDICT.write_text(json.dumps({PID: {"use_model": True}}))
    with caplog.at_level("WARNING", logger="curtailment_risk"):
        rec = script.stage_issue([PLANT], day, 1, tmp_path)["plants"][0]
    assert rec["source"] == "climatologia"  # issued, never blocked
    assert f"{PID}: model features have NaN" in caplog.text


def _month_harness(tmp_path, monkeypatch, cached, published, last_out):
    """stage_issue with the ONS faked: ``cached`` = days already in the committed cache,
    ``published`` = months whose file exists (any other is the real 404), ``last_out``
    = last day inside the files. Returns the months asked for."""
    feat, daily = _dataset()
    asked: list[pd.Period] = []
    folded: set[pd.Period] = set()

    def load(*_a, **_k):
        in_file = daily.index.to_period("M").isin(list(folded)) & (
            daily.index <= last_out
        )
        out = daily[daily.index.isin(cached) | in_file]
        return pd.concat({PID: out}, names=["plant_id"])

    def download(_tech, month, _root, **_k):
        asked.append(month)
        if month not in published:
            raise SourceError(f"404 {month}")
        folded.add(month)

    monkeypatch.setattr(script, "load_daily", load)
    monkeypatch.setattr(script.oc, "download_month", download)
    monkeypatch.setattr(script, "plant_dataset", lambda *a, **k: feat)
    monkeypatch.setattr(
        script, "_live_preds", lambda plant, d, use: _preds([d], wind=9.0)
    )
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    script.VERDICT.write_text(json.dumps({PID: {"use_model": True}}))
    return asked


JAN, FEB = pd.Period("2025-01", "M"), pd.Period("2025-02", "M")


def test_issue_on_the_first_of_the_month_reads_the_previous_months_file(
    tmp_path, monkeypatch
):
    # 2026-11-01: D-1 lives in October's file, November's does not exist yet (404)
    asked = _month_harness(
        tmp_path, monkeypatch,
        cached=pd.date_range("2024-02-01", "2025-01-30"),
        published={JAN}, last_out=pd.Timestamp("2025-01-31"),
    )  # fmt: skip
    rec = script.stage_issue([PLANT], pd.Timestamp("2025-02-01"), 1, tmp_path)
    assert asked == [JAN]
    assert rec["plants"][0]["source"] == "modelo"


def test_issue_on_the_second_folds_both_months_so_no_day_is_lost(tmp_path, monkeypatch):
    # the 1st failed, so the last day of the month is still out of the cache: asking
    # only for the new month would pass the D-1 check and leave a hole, and the 7-day
    # features would be NaN (climatology) for the next 6 issues
    asked = _month_harness(
        tmp_path, monkeypatch,
        cached=pd.date_range("2024-02-01", "2025-01-30"),
        published={JAN, FEB}, last_out=pd.Timestamp("2025-02-01"),
    )  # fmt: skip
    rec = script.stage_issue([PLANT], pd.Timestamp("2025-02-02"), 1, tmp_path)
    assert asked == [JAN, FEB]
    assert rec["plants"][0]["source"] == "modelo"


def test_a_hole_left_by_an_earlier_run_is_healed_from_its_own_month(
    tmp_path, monkeypatch
):
    asked = _month_harness(
        tmp_path, monkeypatch,
        cached=pd.date_range("2024-02-01", "2025-02-05").drop("2025-01-31"),
        published={JAN, FEB}, last_out=pd.Timestamp("2025-02-05"),
    )  # fmt: skip
    rec = script.stage_issue([PLANT], pd.Timestamp("2025-02-06"), 1, tmp_path)
    assert asked == [JAN]
    assert rec["plants"][0]["source"] == "modelo"


def test_a_mid_month_issue_asks_only_for_its_month_and_nothing_when_complete(
    tmp_path, monkeypatch
):
    asked = _month_harness(
        tmp_path, monkeypatch,
        cached=pd.date_range("2024-02-01", "2025-02-13"),
        published={FEB}, last_out=pd.Timestamp("2025-02-14"),
    )  # fmt: skip
    script.stage_issue([PLANT], pd.Timestamp("2025-02-15"), 1, tmp_path)
    assert asked == [FEB]
    asked.clear()
    script.stage_issue([PLANT], pd.Timestamp("2025-02-14"), 1, tmp_path)
    assert asked == []


def test_issue_still_refuses_when_the_ons_has_not_published_d_minus_lag(
    tmp_path, monkeypatch
):
    _month_harness(
        tmp_path, monkeypatch,
        cached=pd.date_range("2024-02-01", "2025-02-13"),
        published={FEB}, last_out=pd.Timestamp("2025-02-13"),
    )  # fmt: skip
    with pytest.raises(SystemExit, match="not out through D-1"):
        script.stage_issue([PLANT], pd.Timestamp("2025-02-15"), 1, tmp_path)
