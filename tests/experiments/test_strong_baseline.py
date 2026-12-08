"""Closed forms of strong_baseline.py: design matrix, per-hour quantile regression,
walk-forward cut-off (no leakage) and the pre-registered reading."""

# ruff: noqa: E501
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import strong_baseline as sb  # noqa: E402

TZ = "UTC-03:00"


def _frame(n_days: int = 120, seed: int = 0) -> pd.DataFrame:
    """Hourly D+1 rows: y = scale * (0.2 + 0.5 * w) with w one NWP column."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-03-01", periods=n_days, freq="D")
    rows = []
    for d in days:
        for h in range(24):
            w = rng.uniform(0, 1)
            rows.append((d, h, w, rng.uniform(0, 1)))
    f = pd.DataFrame(rows, columns=["issue_date", "hour", "nwp_w", "noise"])
    f["target_time"] = (f["issue_date"] + pd.Timedelta(days=1)).dt.tz_localize(
        TZ
    ) + pd.to_timedelta(f["hour"], unit="h")
    f["scale"] = 100.0
    f["y"] = 100.0 * (0.2 + 0.5 * f["nwp_w"])
    f["dow"] = f["issue_date"].dt.dayofweek
    f["last_obs"] = 50.0
    return f


def test_design_drops_hour_expands_dow_and_scales_the_mw_lags() -> None:
    f = _frame(3)
    x = sb.design(f, ["hour", "dow", "last_obs", "nwp_w"])
    assert "hour" not in x
    assert [c for c in x if c.startswith("dow")] == [f"dow{d}" for d in range(1, 7)]
    assert np.allclose(x["last_obs"], 0.5)  # 50 MW / scale 100
    assert np.array_equal(x["nwp_w"], f["nwp_w"])
    assert (x.filter(like="dow").sum(axis=1) <= 1).all()


def test_fit_predict_hour_recovers_a_linear_signal_sorted_and_clipped() -> None:
    f = _frame(200)
    f = f[f["hour"] == 12]
    x = f[["nwp_w", "noise"]]
    y = (f["y"] / f["scale"]).to_numpy()
    q = sb.fit_predict_hour(x.iloc[:150], y[:150], x.iloc[150:], alpha=1e-4)
    assert q.shape == (50, 3)
    assert (np.diff(q, axis=1) >= 0).all()  # no crossing
    assert q.min() >= 0 and q.max() <= 1
    assert np.abs(q[:, 1] - y[150:]).max() < 0.02  # noiseless linear target


def test_fit_predict_hour_edge_rules() -> None:
    x = pd.DataFrame({"a": np.arange(40.0)})
    assert (sb.fit_predict_hour(x, np.zeros(40), x.iloc[:5], 1e-3) == 0).all()
    few = sb.fit_predict_hour(x.iloc[:10], np.linspace(0, 1, 10), x.iloc[:2], 1e-3)
    assert np.allclose(few[0], np.quantile(np.linspace(0, 1, 10), sb.TAUS))
    with pytest.raises(ValueError):
        sb.fit_predict_hour(x.iloc[:0], np.array([]), x.iloc[:2], 1e-3)
    # a NaN in a feature is filled with the training median, not propagated
    y = np.linspace(0.1, 0.9, 40)
    xn = x.copy()
    xn.iloc[3, 0] = np.nan
    assert np.isfinite(sb.fit_predict_hour(xn, y, xn.iloc[:5], 1e-3)).all()


def test_walk_forward_uses_only_targets_observed_before_the_month() -> None:
    f = _frame(150)
    first, start = pd.Timestamp("2024-06-01"), pd.Timestamp("2024-03-01")
    base = sb.qr_walk_forward(f, ["nwp_w"], 1e-3, first_month=first, train_start=start)
    # poison every y whose target is on or after 2024-06-15: June (cut-off 05-31)
    # must not change
    cut = pd.Timestamp("2024-06-15", tz=TZ)
    poisoned = f.copy()
    poisoned.loc[poisoned["target_time"] >= cut, "y"] *= 3.0
    alt = sb.qr_walk_forward(
        poisoned, ["nwp_w"], 1e-3, first_month=first, train_start=start
    )
    june = base["issue_date"].dt.month == 6
    cols = ["q0.1", "q0.5", "q0.9"]
    assert june.any()
    assert np.array_equal(base.loc[june, cols], alt.loc[june, cols])
    # ... and July does (its cut-off, 06-30, includes the poisoned half of June)
    july = base["issue_date"].dt.month == 7
    assert not np.allclose(base.loc[july, cols], alt.loc[july, cols])
    assert (base[cols] >= 0).all().all()


def test_reading_is_the_pre_registered_rule() -> None:
    ok = {"ci": [0.01, 0.05]}
    assert sb.reading(ok, 0.01, 0.02) == "P acima da referência forte"
    assert sb.reading(ok, 0.2, 0.02) == "empate"  # Holm fails
    assert sb.reading(ok, 0.01, -0.01) == "empate"  # loses to the best R
    assert sb.reading({"ci": [-0.05, -0.01]}, 0.01, -0.03) == "P abaixo da referência forte"
    assert sb.reading({"ci": [-0.02, 0.03]}, 0.5, 0.0) == "empate"


def test_decide_applies_holm_m4_and_the_reproduction_check() -> None:
    res = {
        s: {
            "skill": {"point": 0.1, "ci": [0.05, 0.15], "p": p},
            "skill_vs_best": 0.05,
            "crps_P_own_rows": sb.PUBLISHED_CRPS[s] + d,
        }
        for s, p, d in zip(
            sb.SERIES, (0.001, 0.01, 0.02, 0.4), (0.0, 0.0001, 0.001, 0.0), strict=True
        )
    }
    sb.decide(res)
    assert [round(res[s]["skill"]["p_holm"], 3) for s in sb.SERIES] == [
        0.004,
        0.03,
        0.04,
        0.4,
    ]
    assert [res[s]["repro_ok"] for s in sb.SERIES] == [True, True, False, True]
    assert res["cacimbas"]["reading"] == "P acima da referência forte"
    assert res["malhadinha"]["reading"] == "empate"


def test_write_doc_keeps_the_pre_registration_and_replaces_the_result(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "d.md"
    doc.write_text(
        "# T\n\n## Pré-registro\n\ncongelado, antes de \"## Resultado\" e `/^## Resultado/`\n\n## Resultado\n\nvelho\n"
    )
    sb.write_doc("## Resultado\n\nnovo\n", doc)
    text = doc.read_text()
    assert "congelado, antes de" in text and "/^## Resultado/`" in text and "novo" in text and "velho" not in text
    sb.write_doc("## Resultado\n\nnovo2\n", doc)
    assert doc.read_text().splitlines().count("## Resultado") == 1
    doc.write_text(doc.read_text() + "\n## Leitura\n\nnota\n")
    sb.write_doc("## Resultado\n\nnovo3\n", doc)
    assert "novo3" in doc.read_text() and "nota" in doc.read_text()
    assert "novo2" not in doc.read_text()
