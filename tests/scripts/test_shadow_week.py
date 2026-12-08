"""shadow sol_week (H142, docs/results/ne_week_shadow.md): hand-made cases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plants_week  # noqa: E402
import shadow_week as sw  # noqa: E402
import strong_baseline as h57  # noqa: E402


def _xy(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.uniform(size=n), "const": 1.0})
    x.loc[3, "a"] = np.nan  # a hole the median fills
    y = (0.4 + 0.2 * x["b"] + 0.05 * rng.normal(size=n)).clip(0, 1).to_numpy()
    return x, y


@pytest.mark.parametrize("case", ["qr", "zero", "empirical"])
def test_stored_r_reproduces_h57_fit_predict_hour(case: str) -> None:
    x, y = _xy(80)
    if case == "zero":
        y = np.zeros_like(y)
    if case == "empirical":
        x, y = x.iloc[:12], y[:12]
    x_te, _ = _xy(15, seed=1)
    want = h57.fit_predict_hour(x, y, x_te, sw.ALPHA)
    got = sw.predict_hour(sw.fit_hour(x, y, sw.ALPHA), x_te)
    assert np.allclose(got, want, atol=1e-9)


def test_merge_runs_unions_the_versions_and_refuses_a_disagreement() -> None:
    t = pd.date_range("2026-11-11", periods=3, freq="h", tz="-03:00")
    a = pd.DataFrame({"timestamp": t, "location_id": "cacimbas", "v4": [1.0, 2, 3]})
    b = pd.DataFrame(
        {"timestamp": t[2:], "location_id": "cacimbas", "v4": [3.0], "v5": [9.0]}
    )
    m = sw.merge_runs([a, b])
    assert m["v4"].tolist() == [1, 2, 3] and m["v5"].isna().tolist() == [
        True,
        True,
        False,
    ]
    with pytest.raises(RuntimeError):
        sw.merge_runs([a, b.assign(v4=4.0)])
    assert sw.merge_runs([]).empty


def test_daily_energy_needs_24_hours() -> None:
    idx = pd.date_range("2026-11-01", periods=48, freq="h", tz="-03:00")
    gen = pd.Series(1.0, index=idx).drop(idx[30])
    e = sw.daily_energy(gen)
    assert e.iloc[0] == 24.0 and np.isnan(e.iloc[1])


def _logs(rows: list[tuple]) -> pd.DataFrame:
    """(issue, arm, k, day_q50, clim, issued_at hours after the issue day 00:00)."""
    out = []
    for issue, arm, k, q, c, after in rows:
        d = pd.Timestamp(issue)
        out.append(
            {
                "issue_date": d,
                "arm": arm,
                "lead_days": k,
                "target_date": d + pd.Timedelta(days=k),
                "day_q50_mwh": q,
                "day_clim_mwh": c,
                "issued_at": (d + pd.Timedelta(hours=after))
                .tz_localize("-03:00")
                .tz_convert("UTC"),
            }
        )
    return pd.DataFrame(out)


def test_scored_days_keeps_only_both_arms_locked_before_the_target_and_observed() -> (
    None
):
    energy = pd.Series(
        [100.0, 200.0, np.nan],
        index=pd.to_datetime(["2026-11-03", "2026-11-04", "2026-11-05"]),
    )
    logs = _logs(
        [
            ("2026-11-01", "W", 2, 90.0, 80.0, 14),
            ("2026-11-01", "R", 2, 95.0, 80.0, 14),
            ("2026-11-02", "W", 2, 190.0, 70.0, 14),
            ("2026-11-02", "R", 2, 210.0, 70.0, 49),
            ("2026-11-03", "W", 2, 1.0, 1.0, 14),
            ("2026-11-03", "R", 2, 2.0, 1.0, 14),
            ("2026-11-02", "W", 3, 5.0, 5.0, 14),
        ]
    )
    d = sw.scored_days(logs, energy, 2)
    # 11-02's R was locked at D+2 01:00 (49 h): out; 11-03's target is unobserved: out
    assert list(d.index) == [pd.Timestamp("2026-11-01")]
    assert d.iloc[0][["W", "R", "C", "y"]].tolist() == [90.0, 95.0, 80.0, 100.0]


class _W:
    features = ["f1", "f2"]
    meta = {"sha256": "w" * 64}

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        v = frame["f1"].to_numpy(float)
        return pd.DataFrame(
            {"q0.1": v - 1, "q0.5": v, "q0.9": v + 1}, index=frame.index
        )


_R = {
    "features": ["f1", "f2"],
    "sha256": "r" * 64,
    "trained_through": "2026-10-31 23:00",
    "hours": {str(h): {"kind": "zero"} for h in range(24)},
    "clim": {},
    "clim_fallback": 0.5,
}


def _frame(day: pd.Timestamp, k: int, nan_at: int | None = None) -> pd.DataFrame:
    target = pd.date_range(
        day + pd.Timedelta(days=k), periods=24, freq="h", tz="-03:00"
    )
    f = pd.DataFrame(
        {
            "issue_date": day,
            "hour": np.arange(24),
            "target_time": target,
            "scale": 10.0,
            "f1": float(k),
            "f2": 1.0,
            "dow": 0,
        }
    )
    if nan_at is not None:
        f.loc[nan_at, "f2"] = np.nan
    return f


def test_issue_rows_skips_a_lead_with_a_nan_and_refuses_without_ons(
    monkeypatch,
) -> None:
    day = pd.Timestamp("2026-11-10")
    monkeypatch.setattr(
        sw,
        "week_frame",
        lambda gen, days, gfs, ifs, oni, k: (
            _frame(day, k, 5 if k == 4 else None),
            ["f1", "f2"],
        ),
    )
    monkeypatch.setattr(
        sw,
        "r_predict",
        lambda r, frame: pd.DataFrame(
            np.zeros((len(frame), 3)), columns=sw.Q, index=frame.index
        ),
    )
    gen = pd.Series(
        1.0,
        index=pd.date_range("2026-10-01", "2026-11-09 23:00", freq="h", tz="-03:00"),
    )
    models = {k: (_W(), _R) for k in sw.LEADS}
    now = pd.Timestamp("2026-11-10 17:00", tz="UTC")
    rows = sw.issue_rows(day, gen, None, None, None, models, issued_at=now)
    assert sorted(set(rows["lead_days"])) == [2, 3, 5, 6]  # D+4 had a NaN feature
    w2 = rows[(rows["arm"] == "W") & (rows["lead_days"] == 2)]
    assert len(w2) == 24 and w2["day_q50_mwh"].iloc[0] == 48.0  # 24 h x f1 = 2
    assert (rows[rows["arm"] == "R"]["day_q50_mwh"] == 0).all()
    assert rows["day_clim_mwh"].iloc[0] == 24 * 0.5 * 10.0  # fallback x scale x 24 h
    with pytest.raises(RuntimeError, match="no ONS solar"):
        sw.issue_rows(day, gen.iloc[:-1], None, None, None, models, issued_at=now)


def test_issue_is_write_once(monkeypatch, tmp_path: Path) -> None:
    day = pd.Timestamp("2026-11-10")
    calls = []
    fake = pd.DataFrame({"issue_date": [day], "lead_days": [2]})
    monkeypatch.setattr(sw, "live_inputs", lambda d: calls.append(d) or (None, None))
    monkeypatch.setattr(sw, "issue_rows", lambda *a, **k: fake)
    monkeypatch.setattr(sw, "load_models", dict)
    monkeypatch.setattr(sw, "load_store_generation", lambda tech: None)
    import data.sources.enso as enso

    monkeypatch.setattr(enso, "fetch_oni", lambda **k: None)
    sw.issue(day, tmp_path)
    sw.issue(day, tmp_path)  # the locked log is read back, nothing recomputed
    assert len(calls) == 1 and sw.log_path(day, tmp_path).exists()


def test_week_nwp_table_keeps_every_fetched_model_and_skips_a_failed_one() -> None:
    t = pd.date_range("2026-11-12", periods=2, freq="h", tz="-03:00")
    gfs = pd.DataFrame({"timestamp": t, "location_id": "cacimbas", "x": [1.0, 2.0]})
    ifs = gfs.assign(x=[3.0, 4.0])
    out = plants_week.week_nwp_table(gfs, {"ecmwf_ifs025": ifs, "icon_global": None})
    assert out["model"].tolist() == ["gfs_global"] * 2 + ["ecmwf_ifs025"] * 2
    assert out["x"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_a_failing_week_nwp_write_is_only_a_warning(tmp_path: Path, capsys) -> None:
    def boom() -> pd.DataFrame:
        raise ValueError("no frame")

    plants_week.write_weather_snapshot(tmp_path / "week_nwp_x.parquet", boom)
    assert "::warning::" in capsys.readouterr().out
    assert not (tmp_path / "week_nwp_x.parquet").exists()


def test_issue_census_counts_each_lead_day_by_the_reason_it_was_not_issued() -> None:
    # H142 "Descritivo": "a fração de dias não emitidos por k, com o motivo". The days
    # run from the first log to the last; 11-02 has no log at all.
    logs = _logs(
        [
            ("2026-11-01", "W", 2, 1.0, 1.0, 14),
            ("2026-11-01", "R", 2, 1.0, 1.0, 14),
            ("2026-11-03", "W", 2, 1.0, 1.0, 14),  # R missing: one arm
            ("2026-11-04", "W", 2, 1.0, 1.0, 14),
            ("2026-11-04", "R", 2, 1.0, 1.0, 49),  # locked after D+2 00:00: late
            ("2026-11-04", "W", 3, 1.0, 1.0, 14),
            ("2026-11-04", "R", 3, 1.0, 1.0, 14),
        ]
    )
    assert sw.issue_census(logs, 2) == {
        "days": 4, "issued": 1, "no_log": 1, "lead_skipped": 0, "one_arm": 1, "late": 1,
    }  # fmt: skip
    # lead 5 is in no log: skipped at issue (a NaN feature) on every day with a log
    assert sw.issue_census(logs, 5) == {
        "days": 4, "issued": 0, "no_log": 1, "lead_skipped": 3, "one_arm": 0, "late": 0,
    }  # fmt: skip


def test_score_reports_the_census_of_every_lead(tmp_path: Path, monkeypatch) -> None:
    logs = _logs(
        [
            ("2026-11-01", "W", 2, 90.0, 80.0, 14),
            ("2026-11-01", "R", 2, 95.0, 80.0, 14),
        ]
    )
    logs.to_parquet(tmp_path / "week_2026-11-01.parquet")
    idx = pd.date_range("2026-10-01", "2026-11-05 23:00", freq="h", tz="-03:00")
    monkeypatch.setattr(sw, "load_store_generation", lambda tech: pd.Series(1.0, idx))
    res = sw.score(tmp_path)
    assert res["leads"]["2"]["census"]["issued"] == 1
    assert res["leads"]["6"]["census"] == {
        "days": 1, "issued": 0, "no_log": 0, "lead_skipped": 1, "one_arm": 0, "late": 0,
    }  # fmt: skip


def _holm_by_hand(p: list[float], m: int) -> list[float]:
    """Holm's step-down (Holm 1979), written out: the i-th smallest p times (m - i),
    running maximum, capped at 1; returned in the input order."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def test_g142_reads_k_2_to_4_with_holm_m_3_and_shows_5_6_out_of_the_gate(
    tmp_path: Path, monkeypatch
) -> None:
    # Deviation of 2026-11-23 (docs/results/ne_week_shadow.md, "Desvio"): k = 5 and 6
    # are never issued live (the IFS 06/18z runs end at 144 h), so the gate reads
    # k = 2..4 with Holm m = 3; k = 5 and 6 stay in the output, labelled, never dropped.
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-10-01", "2027-03-01 23:00", freq="h", tz="-03:00")
    level = 1.0 + 0.1 * (idx.dayofyear % 5)  # MW, varies by day so P7 != y
    gen = pd.Series(level, idx)
    rows = []
    for d in pd.date_range("2026-11-01", periods=100, freq="D"):
        for k in (2, 3, 4):
            y = 24.0 * (1.0 + 0.1 * ((d + pd.Timedelta(days=k)).dayofyear % 5))
            rows.append((d, "W", k, y + rng.normal(0, 0.5), 20.0, 14))
            rows.append((d, "R", k, y + rng.normal(0, 3.0), 20.0, 14))
    _logs(rows).to_parquet(tmp_path / "week_x.parquet")
    monkeypatch.setattr(sw, "load_store_generation", lambda tech: gen)
    res = sw.score(tmp_path)
    leads = res["leads"]
    assert res["ready"] is True  # k = 5 and 6 have n = 0 and do not hold it back
    assert res["holm_m"] == 3 and res["gate_leads"] == [2, 3, 4]
    raw = [leads[str(k)]["W_R"]["p"] for k in (2, 3, 4)]
    holm = _holm_by_hand(raw, m=3)
    for k, want in zip((2, 3, 4), holm, strict=True):
        assert leads[str(k)]["gate"] == "G142"
        assert leads[str(k)]["n"] == 100
        assert leads[str(k)]["p_holm"] == pytest.approx(want, rel=1e-12)
    for k in ("5", "6"):
        assert leads[k]["gate"] == "fora do portão (desvio 2026-11-23)"
        assert leads[k]["n"] == 0 and "p_holm" not in leads[k]
        assert leads[k]["census"]["lead_skipped"] == 100
    assert res["product"] == [2, 3, 4]  # W is better in every gate lead
