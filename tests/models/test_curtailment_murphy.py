"""Murphy decomposition of the curtailment-risk Brier score, with fixed bins.

Oracle: the numbers of the small case are computed by hand below; the identity
BS = REL - RES + UNC + residual is checked against an independent formula for the
residual (the within-bin terms), not against the function's own remainder.
"""

from __future__ import annotations

import json
from pathlib import Path

import curtailment_risk as script
import numpy as np
import pandas as pd
import pytest

from models import curtailment_risk as cr


def test_murphy_hand_computed() -> None:
    # p 0.2, 0.2 -> bin [0.2, 0.3); p 0.81, 0.89 -> bin [0.8, 0.9)
    y = np.array([0, 1, 1, 0])
    p = np.array([0.2, 0.2, 0.81, 0.89])
    m = cr.murphy(y, p)
    # BS = (0.04 + 0.64 + 0.0361 + 0.7921) / 4
    assert m["brier"] == pytest.approx(0.37705)
    # REL = (2 (0.2 - 0.5)^2 + 2 (0.85 - 0.5)^2) / 4 = (0.18 + 0.245) / 4
    assert m["reliability"] == pytest.approx(0.10625)
    assert m["resolution"] == pytest.approx(0.0)  # both bins observe 0.5 = base rate
    assert m["uncertainty"] == pytest.approx(0.25)  # 0.5 (1 - 0.5)
    # within bin 8: sum (p - 0.85)^2 = 0.0032, -2 sum (p - 0.85) y = +0.08; / 4
    assert m["binning_residual"] == pytest.approx(0.0208)
    assert m["n"] == 4 and m["n_per_bin"] == [0, 0, 2, 0, 0, 0, 0, 0, 2, 0]


def test_murphy_bins_are_ten_fixed_equal_width_left_closed() -> None:
    assert list(cr.MURPHY_EDGES) == [k / 10 for k in range(11)]
    p = np.array([0.0, 0.1, 0.3, 0.7, 0.99, 1.0])
    m = cr.murphy(np.zeros(len(p)), p)
    # 0.3 and 0.7 land in their own bins (no float drift at the edges); 1.0 in the last
    assert m["n_per_bin"] == [1, 1, 0, 1, 0, 0, 0, 1, 0, 2]


def test_murphy_identity_with_an_independent_residual() -> None:
    rng = np.random.default_rng(3)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(float)
    m = cr.murphy(y, p)
    k = np.minimum((p * 10).astype(int), 9)  # equal-width bin, written another way
    pbar = np.array([p[k == j].mean() if (k == j).any() else 0.0 for j in range(10)])[k]
    resid = np.mean((p - pbar) ** 2 - 2 * (p - pbar) * y)
    assert m["binning_residual"] == pytest.approx(resid, abs=1e-12)
    total = m["reliability"] - m["resolution"] + m["uncertainty"] + resid
    assert m["brier"] == pytest.approx(total, abs=1e-12)
    assert m["brier"] == pytest.approx(cr.brier(y, p))
    # p constant within each bin: the binned decomposition is exact
    q = (k + 0.5) / 10
    assert cr.murphy(y, q)["binning_residual"] == pytest.approx(0.0, abs=1e-12)


def test_skill_text_is_built_from_the_numbers() -> None:
    m = {"reliability": 0.0061, "resolution": 0.0523, "uncertainty": 0.2201}
    assert script.skill_text(m) == (
        "De onde vem a habilidade (Brier do teste com dados passados, em 10 faixas "
        "fixas de probabilidade): resolução 0,052 (separa dias com e sem corte) "
        "contra confiabilidade 0,006 (erro de calibração; menor é melhor); "
        "incerteza 0,220."
    )


def _backtest(tmp_path: Path) -> tuple[Path, dict]:
    rng = np.random.default_rng(1)
    n = 60
    wf = pd.DataFrame({
        "plant_id": "p1",
        "target_date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "y": (rng.random(n) < 0.4).astype(float),
        "p_logit": rng.random(n),
        "p_clim": np.full(n, 0.4),
        "p_trail30": np.clip(rng.random(n), 0.05, 0.95),
    })  # fmt: skip
    path = tmp_path / "bt.parquet"
    wf.to_parquet(path)
    days = pd.DatetimeIndex(wf["target_date"])
    s = cr.bss_ci(wf["y"], wf["p_logit"], wf["p_clim"], days)
    r = cr.bss_ci(wf["y"], wf["p_logit"], wf["p_trail30"], days)
    return path, {
        "p1": {
            "use_model": True,
            "bss": s["bss"],
            "bss_vs_recent": r["bss"],
            "bss_vs_recent_ci": [r["lo"], r["hi"]],
            "evidence": "e",
        }
    }


def test_stage_murphy_backfills_only_the_matching_evaluation(tmp_path, monkeypatch):
    bt, verdict = _backtest(tmp_path)
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    script.VERDICT.write_text(json.dumps(verdict))
    script.stage_murphy(bt)
    got = json.loads(script.VERDICT.read_text())["p1"]
    wf = pd.read_parquet(bt)
    assert got["murphy"] == cr.murphy(wf["y"], wf["p_logit"])
    assert got["use_model"] is True and got["bss"] == verdict["p1"]["bss"]  # untouched
    assert got["murphy_source"].startswith("bt.parquet sha256 ")
    verdict["p1"]["bss"] += 1e-9  # another evaluation: refuse, write nothing
    script.VERDICT.write_text(json.dumps(verdict))
    with pytest.raises(SystemExit, match="BSS"):
        script.stage_murphy(bt)
    assert "murphy" not in json.loads(script.VERDICT.read_text())["p1"]


def test_stage_murphy_also_recomputes_the_skill_against_trail30(tmp_path, monkeypatch):
    bt, verdict = _backtest(tmp_path)
    monkeypatch.setattr(script, "VERDICT", tmp_path / "verdict.json")
    verdict["p1"]["bss_vs_recent_ci"][1] += 1e-9  # not this evaluation's trail30 CI
    script.VERDICT.write_text(json.dumps(verdict))
    with pytest.raises(SystemExit, match="trail30"):
        script.stage_murphy(bt)
    assert "murphy" not in json.loads(script.VERDICT.read_text())["p1"]


def test_bss_against_trail30_hand_computed() -> None:
    # se_model = 0.1^2 + 0.2^2 = 0.05; se_trail30 = 0.5^2 + 0.5^2 = 0.5; 1 - 0.05/0.5
    y, p, ref = np.array([1.0, 0.0]), np.array([0.9, 0.2]), np.array([0.5, 0.5])
    days = pd.DatetimeIndex(["2025-01-01", "2025-01-02"])
    assert cr.bss_ci(y, p, ref, days)["bss"] == pytest.approx(0.9)


def test_skill_text_says_the_gain_over_trail30_only_when_proven() -> None:
    m = {"reliability": 0.0061, "resolution": 0.0523, "uncertainty": 0.2201}
    head = script.skill_text(m)[:-1]  # without the final period
    crossing = {"bss_vs_recent": 0.0234, "bss_vs_recent_ci": [-0.0554, 0.1019]}
    assert script.skill_text(m, crossing) == (
        f"{head}; contra a taxa dos últimos 30 dias: +0,023 [−0,055; +0,102], "
        "sem ganho comprovado."
    )
    proven = {"bss_vs_recent": 0.0712, "bss_vs_recent_ci": [0.0104, 0.1302]}
    assert script.skill_text(m, proven) == (
        f"{head}; contra a taxa dos últimos 30 dias: +0,071 [+0,010; +0,130]."
    )
    worse = {"bss_vs_recent": -0.0712, "bss_vs_recent_ci": [-0.1302, -0.0104]}
    assert script.skill_text(m, worse).endswith(
        "−0,071 [−0,130; −0,010], pior que essa taxa."
    )
    v = {"murphy": m, **crossing}
    assert script.skill_block(v) == {
        "murphy": m,
        "bss_vs_trail30": {"point": 0.0234, "ci95": [-0.0554, 0.1019]},
        "text": script.skill_text(m, crossing),
    }


def test_issue_row_skill_comes_from_the_verdict_only() -> None:
    m = {"reliability": 0.0061, "resolution": 0.0523, "uncertainty": 0.2201}
    assert script.skill_block({"murphy": m}) == {
        "murphy": m,
        "text": script.skill_text(m),
    }
    assert script.skill_block({"use_model": True}) is None


