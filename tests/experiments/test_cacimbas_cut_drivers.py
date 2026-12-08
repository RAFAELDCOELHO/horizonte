# ruff: noqa: E501
"""scripts/experiments/cacimbas_cut_drivers.py (H73): the tercile-within-hour x month
estimator, the 7-day block bootstrap and the report tables, on small synthetic frames.
The real run reads local caches (scripts/experiments/README.md); no network here."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import cacimbas_cut_drivers as ex  # noqa: E402


def _frame(days: int = 120, seed: int = 0, wind_effect: float = 0.0) -> pd.DataFrame:
    """06-17 h of ``days`` days. ``swn`` (sun) is pure noise; the cut probability rises with
    ``wsn`` (wind) by ``wind_effect`` (logit per SD) on top of an hour profile."""
    rng = np.random.default_rng(seed)
    day = pd.date_range("2025-01-01", periods=days)
    d = pd.DataFrame({"day": np.repeat(day.to_numpy(), len(ex.HOURS)), "hour": np.tile(ex.HOURS, days)})
    d["month"] = pd.DatetimeIndex(d["day"]).month
    for v in ex.LEVELS:
        d[v] = rng.normal(100.0, 20.0, len(d))
    z = (d["wsn"] - 100.0) / 20.0
    logit = -0.5 + 1.2 * np.sin(np.pi * (d["hour"] - 6) / 11) + wind_effect * z
    cut = rng.uniform(size=len(d)) < 1 / (1 + np.exp(-logit))
    d["all"] = cut
    for k in ("ene", "cnf", "rel"):
        d[k] = cut & (rng.uniform(size=len(d)) < 0.5)
    d["any"] = cut
    d["dayoff"] = (pd.DatetimeIndex(d["day"]).dayofweek >= 5).astype(int)
    return ex.add_blocks(ex.add_levels(d))


def test_tercile_boundaries():
    r = pd.Series([0.01, 0.33, 0.34, 0.66, 0.67, 1.0])
    assert ex.tercile(r).tolist() == [0, 0, 1, 1, 2, 2]


def test_terciles_are_balanced_within_hour_and_hour_month():
    d = _frame()
    for col, keys in (("swn_t", ["hour"]), ("swn_tm", ["hour", "month"])):
        n = d.groupby([*keys, col]).size().unstack()
        assert set(d[col].unique()) == {0.0, 1.0, 2.0}
        assert (n.max(axis=1) - n.min(axis=1) <= 1).all(), col
    z = d.groupby("hour")["swn_z"].agg(["mean", "std"])
    assert np.allclose(z["mean"], 0, atol=1e-9) and np.allclose(z["std"], 1)


def test_tercile_within_hour_removes_the_hour_profile():
    d = _frame(days=60)
    d["eol"] = 1000.0 * d["hour"] + np.random.default_rng(3).normal(0, 1, len(d))  # level = hour
    d = ex.add_levels(d)
    # a plain tercile of eol would put hours 6-9 in T1 and 14-17 in T3; within the hour it is balanced
    assert (d.groupby(["hour", "eol_t"]).size().unstack().nunique(axis=1) == 1).all()


def test_nan_levels_stay_nan():
    d = _frame(days=30)
    d.loc[d.index[:5], "solf"] = np.nan
    d = ex.add_levels(d)
    assert d.loc[d.index[:5], ["solf_t", "solf_tm", "solf_z"]].isna().all().all()
    assert d["solf_t"].notna().sum() == len(d) - 5


def test_blocks_are_seven_consecutive_days():
    d = _frame(days=30)
    n = d.groupby("blk")["day"].nunique()
    assert n.iloc[:-1].eq(ex.BLOCK).all() and n.iloc[-1] == 30 % ex.BLOCK
    assert d["blk"].is_monotonic_increasing


def test_block_bootstrap_keeps_whole_blocks():
    d = _frame(days=42)
    blk = d["blk"].to_numpy()
    idx = ex.resample_rows(blk, np.random.default_rng(0))
    counts = np.bincount(blk[idx], minlength=blk.max() + 1)
    size = np.bincount(blk)
    assert (counts % size == 0).all()  # a drawn block comes with all its rows
    assert counts.sum() == len(idx) == size.sum()  # 6 blocks drawn, all 7 days each
    assert not np.array_equal(np.sort(idx), np.arange(len(d)))  # with replacement: not a permutation


def test_pooled_shapes_and_reproducible_seed():
    d = _frame()
    a = ex.pooled(d, "swn_t", "all", ex.HOURS, np.random.default_rng(1), 40)
    b = ex.pooled(d, "swn_t", "all", ex.HOURS, np.random.default_rng(1), 40)
    p0, sims, dif, rat = a
    assert p0.shape == (3,) and sims.shape == (40, 3) and dif.shape == rat.shape == (40,)
    assert np.array_equal(sims, b[1])
    assert np.allclose(dif, sims[:, 2] - sims[:, 0])
    lo, hi = ex.ci(sims[:, 0])
    assert lo <= p0[0] <= hi


def test_std_probs_finds_the_wind_effect_and_not_the_noise_sun():
    d = _frame(days=300, wind_effect=1.5)
    wind = ex.std_probs(d, "wsn_tm", "all", ex.HOURS)
    sun = ex.std_probs(d, "swn_tm", "all", ex.HOURS)
    assert wind[2] - wind[0] > 0.25
    assert abs(sun[2] - sun[0]) < 0.1
    p0, _, _, rat = ex.pooled(d, "swn_tm", "all", ex.HOURS, np.random.default_rng(0), 100)
    lo, hi = ex.ci(rat)
    assert lo < 1 < hi
    _, _, _, rat_w = ex.pooled(d, "wsn_tm", "all", ex.HOURS, np.random.default_rng(0), 100)
    assert ex.ci(rat_w)[0] > 1


def test_std_probs_weights_by_hour_share():
    d = pd.DataFrame(
        {"hour": [6, 6, 6, 6, 7, 7], "t": [0, 0, 2, 2, 0, 2], "all": [1, 0, 1, 1, 0, 1], "blk": 0}
    )
    p = ex.std_probs(d, "t", "all", [6, 7])  # h6 weighs 4/6, h7 2/6
    assert np.isclose(p[0], 4 / 6 * 0.5 + 2 / 6 * 0.0)
    assert np.isclose(p[2], 4 / 6 * 1.0 + 2 / 6 * 1.0)
    assert p[1] == 0.0  # no T2 rows: contributes nothing


def test_logit_recovers_the_wind_sign():
    d = _frame(days=300, wind_effect=1.0)
    rows, n = ex.logit_boot(d, "all", ["swn_z", "wsn_z"], False, np.random.default_rng(0), 30)
    by = {r["feat"]: r for r in rows}
    assert n == len(d)
    assert by["wsn_z"]["OR"] > 1.5 and by["wsn_z"]["OR_ci"][0] > 1
    assert by["wsn_z"]["AME"] > 0.05
    assert by["swn_z"]["OR_ci"][0] < 1 < by["swn_z"]["OR_ci"][1]


def test_cv_scores_prefer_the_informative_feature():
    d = _frame(days=300, wind_effect=1.5)
    base = ex.cv_scores(d, [], np.random.default_rng(0))
    wind = ex.cv_scores(d, ["wsn_z"], np.random.default_rng(0))
    assert wind[0] < base[0] and wind[1] > base[1]


def test_report_tables_are_well_formed():
    d = _frame(days=120, wind_effect=1.5)
    lines = ex.render_plant(d, "Planta", 86.1, "CE", np.random.default_rng(0), 20, full=True)
    text = "\n".join(lines)
    for title in ("## Planta", "### Por hora", "### Efeito agregado", "Logística: hora como fator", "validação cruzada", "Por motivo do corte", "Sensibilidade", "Frases candidatas"):
        assert title in text, title
    # every markdown table: same number of columns in every row
    block: list[str] = []
    for line in [*lines, ""]:
        if line.startswith("|"):
            block.append(line)
        elif block:
            assert len({r.count("|") for r in block}) == 1, block[0]
            block = []
    hourly = [x for x in lines if x.startswith("| 06h") or x.startswith("| 17h")]
    assert len(hourly) == 2 * 6  # sol, solf, eol, eolf, swn, wsn
    assert any(x.startswith("| 12h") for x in lines)
    # the wind sentence finds a clear link, the noise sun does not
    wind = next(x for x in lines if "o vento NWP previsto" in x)
    sun = next(x for x in lines if "a radiação NWP prevista" in x and x.startswith("* "))
    assert "mais frequente" in wind and "Não há associação clara" in sun
    row = next(x for x in lines if x.startswith("| 12h"))
    assert "," in row and "." not in row  # decimal comma


def test_compact_section_skips_the_realized_hour_tables():
    d = _frame(days=60)
    full = ex.render_plant(d, "A", 50.0, "CE", np.random.default_rng(0), 10, full=True)
    short = ex.render_plant(d, "B", 50.0, "CE", np.random.default_rng(0), 10, full=False)
    assert sum(x.startswith("| 06h") for x in short) == 2  # only the two NWP tables
    assert sum(x.startswith("| 06h") for x in full) == 6


def test_sentence_three_outcomes():
    ctl = "a hora"
    up = ex.sentence("X", np.array([0.5, 0.6, 0.8]), (1.2, 1.9), "o vento", "vento forte", "vento fraco", ctl)
    down = ex.sentence("X", np.array([0.8, 0.6, 0.5]), (0.5, 0.9), "o vento", "vento forte", "vento fraco", ctl)
    flat = ex.sentence("X", np.array([0.6, 0.6, 0.6]), (0.9, 1.1), "o vento", "vento forte", "vento fraco", ctl)
    assert "mais frequente" in up and "menos frequente" in down and flat.startswith("Não há associação clara")
    assert "1,6×" in up  # decimal comma, 0.8 / 0.5


def test_number_helpers():
    assert ex.num(1.234, 2) == "1,23" and ex.num(0.5, 1, True) == "+0,5"
    assert ex.pct(0.1234) == "12,3%" and ex.pct(float("nan")) == "n/d"
    assert ex.ci_str((0.5, 1.5)) == "[0,50; 1,50]" and ex.ci_str((np.nan, 1.0)) == "[n/d]"
    assert all(np.isnan(ex.ci(np.arange(10.0))))  # fewer than 20 draws: no interval


def test_report_header_and_committed_doc_state_the_scope():
    head = "\n".join(ex.header("2026-10-20"))
    assert "Descritivo, período de desenvolvimento 2025-01-01..2026-10-12, sem veredito nem p-valor de promoção" in head
    for must in ("líquida do corte solar", "NWP", "Limitações", "H18"):
        assert must in head
    doc = ROOT / "docs" / "results" / "cacimbas_cut_drivers.md"
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        assert ex.HEADER in text and "## Cacimbas" in text and "## Malhadinha" in text
