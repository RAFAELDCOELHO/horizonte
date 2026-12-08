#!/usr/bin/env python
"""Curtailment-aware D+1 tournament on the production multi-NWP frame (GFS+IFS+ICON).

Head-to-head, same protocol as ``potential_target.py --multi-nwp`` (issue D 13:00 BRT,
target D+1 00-23 h, observations <= D-1 23:00, monthly-refit LightGBM quantile with
``models.d1._PARAMS`` untouched, production calibrator, scored from 2025-01-01).
All scored against the REALIZED series. No hyper-parameter is tuned.

- ``a``  production (reference).
- ``d``  a + 13 cut-state/calendar columns, lag 1 (previous winner, the one to beat).
- ``e``  hurdle/mixture: possible-generation quantile model (as ``b``) x a two-part
         retention: P(cut > 1 % cap) from a LightGBM classifier, and retention given
         a cut from a weighted quantile model fitted on cut hours only. Retention is
         exactly 1 when there is no cut. Monte Carlo with the seed/latin hypercube of
         ``potential_target.mc_product``; the mixture inverse CDF uses the same
         uniform ``u2``: ``R = Fc^-1(u2 / p)`` if ``u2 < p`` else 1.
- ``f``  stacking: ``d`` + the out-of-sample walk-forward q50 of the possible model
         (the month-M column comes from a model fitted with targets <= obs_cutoff(M)).
- ``*_placebo``  the new columns with whole days shuffled (``shuffle_days``, seed 0).

The promotion criterion is declared in ``docs/results/curtailment_tournament.md``
(written before the first run) and encoded in :func:`gates`.

    PYTHONPATH=src:scripts .venv/bin/python \
        scripts/experiments/curtailment_tournament.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import operational_d1 as od
import pandas as pd
import plants_d1 as pd1
import potential_target as pt

from data.config import Settings
from data.operational import obs_cutoff
from data.plants import Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.ons import FORECAST_CACHE_DIR, load_forecast_cache
from evaluation.metrics import rmse
from models.d1 import QUANTILES

logger = logging.getLogger("curtailment_tournament")

PREFIX = "curtailment_tournament"
OUT_JSON = Path("docs/results/curtailment_tournament.json")
CHALLENGERS = ("d", "e", "f")
PLACEBO = {"d": "d_placebo", "e": "e_placebo", "f": "f_placebo"}
VARIANTS = ("a", "d", "e", "f", "d_placebo", "e_placebo", "f_placebo")
N_BOOT = pt.N_BOOT
LEVEL_BONF = 1.0 - 0.05 / len(CHALLENGERS)  # 98.33 %
COVER_BAND = pt.CRITERION_COVER
YEARS = (2025, 2026)
ANCHOR_RMSE = {
    "cacimbas": 18.46,
    "malhadinha": 5.23,
}  # potential_target.md, multi-NWP (a)
Q3 = pt.Q3


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def gain_ci(
    y: np.ndarray, new: np.ndarray, old: np.ndarray, days: np.ndarray, *, seed: int = 0
) -> dict:
    """1 - RMSE(new)/RMSE(old) with day-block bootstrap CIs at 95 % and Bonferroni.

    Same draws as ``models.d1.block_bootstrap_skill`` (seed 0), so the 95 % limits
    are identical to ``potential_target.paired_gain``.
    """
    y, new, old = (np.asarray(a, dtype=float) for a in (y, new, old))
    point = 1.0 - rmse(y, new) / rmse(y, old)
    unique, inverse = np.unique(np.asarray(days), return_inverse=True)
    err_n = np.bincount(inverse, (y - new) ** 2)
    err_o = np.bincount(inverse, (y - old) ** 2)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(N_BOOT, len(unique)))
    g = 1.0 - np.sqrt(err_n[draws].sum(axis=1) / err_o[draws].sum(axis=1))
    half = 100.0 * (1.0 - LEVEL_BONF) / 2.0
    lo95, hi95 = np.percentile(g, [2.5, 97.5])
    lob, hib = np.percentile(g, [half, 100.0 - half])
    return {
        "gain": float(point),
        "lo95": float(lo95),
        "hi95": float(hi95),
        "loB": float(lob),
        "hiB": float(hib),
    }


# --------------------------------------------------------------------------- #
# E: hurdle mixture
# --------------------------------------------------------------------------- #


def _interp_levels(knots: np.ndarray, values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Row-wise piecewise-linear inverse CDF at per-row levels ``u`` (m, draws)."""
    idx = np.clip(np.searchsorted(knots, u, side="right"), 1, len(knots) - 1)
    w = (u - knots[idx - 1]) / (knots[idx] - knots[idx - 1])
    lo = np.take_along_axis(values, idx - 1, axis=1)
    hi = np.take_along_axis(values, idx, axis=1)
    return lo * (1 - w) + hi * w


def mc_hurdle(
    pot_q: np.ndarray,
    ret_q: np.ndarray,
    p_cut: np.ndarray,
    taus: tuple[float, ...],
    capacity: float,
    *,
    draws: int = pt.MC_DRAWS,
    seed: int = 0,
    out_q: tuple[float, ...] = QUANTILES,
    chunk: int = 2000,
) -> np.ndarray:
    """Quantiles ``out_q`` of possible x (1 w.p. 1-p, retention | cut w.p. p).

    ``pot_q`` (m, K) MW and ``ret_q`` (m, K) in [0, 1] are quantiles at ``taus``
    (flat tails, as in ``potential_target.mc_product``); ``p_cut`` (m,) is the
    probability of a cut hour. Same seed and latin hypercube as ``mc_product``:
    ``u1`` drives the possible, ``u2`` the mixture. With ``p_cut = 1`` the result is
    exactly ``mc_product``; with ``p_cut = 0`` it is the possible alone.
    """
    rng = np.random.default_rng(seed)
    u1 = (rng.permutation(draws) + 0.5) / draws
    u2 = (rng.permutation(draws) + 0.5) / draws
    knots = np.array([0.0, *taus, 1.0])
    kp = pt._knots(pot_q, 0.0, capacity, flat=True)
    kr = pt._knots(ret_q, 0.0, 1.0, flat=True)
    p_all = np.clip(np.asarray(p_cut, dtype=float), 0.0, 1.0)
    out = np.empty((len(pot_q), len(out_q)))
    for lo in range(0, len(pot_q), chunk):
        sl = slice(lo, lo + chunk)
        p = p_all[sl, None]
        pot = pt._interp_rows(knots, kp[sl], u1)
        hit = u2[None, :] < p
        level = np.where(hit, u2[None, :] / np.where(p > 0, p, 1.0), 0.5)
        ret = np.where(hit, _interp_levels(knots, kr[sl], level), 1.0)
        out[sl] = np.quantile(pot * ret, out_q, axis=1).T
    return out


def walk_forward_hurdle(
    frame: pd.DataFrame, feats: list[str], hot: pd.Series
) -> pd.Series:
    """P(cut hour) by a monthly-refit LightGBM classifier (``hot`` 0/1, NaN = unknown).

    Training rows: ``target_time <= obs_cutoff(month)`` (the label is the cut of the
    target hour, known only then) and a known label. Same refit calendar as every
    other walk-forward here.
    """
    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    design = frame[feats].astype(float)
    for month in pd.date_range(od.WARMUP_START, last, freq="MS"):
        sel = frame["issue_date"].dt.to_period("M") == month.to_period("M")
        if not sel.any():
            continue
        train = (
            (frame["issue_date"] >= od.NWP_TRAIN_START)
            & (frame["target_time"] <= obs_cutoff(month))
            & hot.notna()
        )
        labels = hot[train].astype(int)
        if labels.nunique() < 2:  # degenerate window: constant probability
            prob = np.full(
                int(sel.sum()), float(labels.iloc[0]) if len(labels) else 0.0
            )
        else:
            clf = lgb.LGBMClassifier(**pt._PARAMS).fit(design[train], labels)
            prob = clf.predict_proba(design[sel])[:, 1]
        out.append(pd.Series(prob, index=frame.index[sel], name="p_cut"))
    return pd.concat(out)


# --------------------------------------------------------------------------- #
# Inputs and walk-forwards (pure on frames: testable without the data lake)
# --------------------------------------------------------------------------- #


def prepare_inputs(
    frame_a: pd.DataFrame,
    frame_p: pd.DataFrame,
    feats: list[str],
    feats_p: list[str],
    cut: pd.Series,
    cap: float,
    uf: str,
    keep: pd.Index,
) -> dict:
    """Frames and targets of every variant; ``frame_p`` rows align with ``frame_a``."""
    frame_d, frame_x, _lag2, feats_d, extra_cols = pt.cut_variant_frames(
        frame_a, feats, cut, cap, uf
    )
    pot_hour = frame_p["y"]
    cut_h = cut.reindex(pd.DatetimeIndex(frame_a["target_time"])).to_numpy(dtype=float)
    hot = pd.Series(
        np.where(np.isnan(cut_h), np.nan, (cut_h > pt.CUT_HOT * cap).astype(float)),
        index=frame_a.index,
    )
    ret = (frame_a["y"] / pot_hour).clip(0, 1).where(pot_hour >= pt.POT_FLOOR * cap)
    ret_feats = [
        "hour", "dow", "doy_sin", "doy_cos", "hol_today", *pt.CUT_COLS, *pt.CAL_COLS,
        *[c for c in feats if c.startswith("nwp_")],
    ]  # fmt: skip
    return {
        "keep": keep,
        "cap": cap,
        "frame_a": frame_a,
        "frame_p": frame_p,
        "frame_d": frame_d,
        "frame_x": frame_x,
        "feats": feats,
        "feats_p": feats_p,
        "feats_d": feats_d,
        "extra_cols": extra_cols,
        "ret_feats": ret_feats,
        "hot": hot,
        "ret_cond": ret.where(hot == 1),
        "weight": (pot_hour / cap).fillna(0.0),
    }


def _hurdle_preds(
    raw_pot: pd.DataFrame, raw_ret: pd.DataFrame, p_cut: pd.Series, cap: float
) -> pd.DataFrame:
    idx = raw_pot.index
    mc = mc_hurdle(
        raw_pot.to_numpy(),
        raw_ret.loc[idx].to_numpy(),
        p_cut.loc[idx].to_numpy(),
        pt.MC_TAUS,
        cap,
    )
    return pd.DataFrame(mc, index=idx, columns=Q3)


def run_walks(
    inp: dict, cache: Callable[[str, Callable[[], pd.DataFrame]], pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every walk-forward of the tournament (raw quantiles per variant)."""
    keep, cap = inp["keep"], inp["cap"]
    fa, fp, fd, fx = (
        inp[k].loc[keep] for k in ("frame_a", "frame_p", "frame_d", "frame_x")
    )
    feats, feats_d = inp["feats"], inp["feats_d"]
    hot, ret_c, weight, rf = (
        inp["hot"].loc[keep],
        inp["ret_cond"].loc[keep],
        inp["weight"].loc[keep],
        inp["ret_feats"],
    )
    wf = pt.walk_forward_q
    raw: dict[str, pd.DataFrame] = {}
    raw["a"] = cache("a", lambda: wf(fa, feats, QUANTILES))
    raw["d"] = cache("d", lambda: wf(fd, feats_d, QUANTILES))
    raw["d_placebo"] = cache("dx", lambda: wf(fx, feats_d, QUANTILES))
    raw_pot = cache("pot", lambda: wf(fp, inp["feats_p"], pt.MC_TAUS))
    # --- E (and its placebo): only the state/calendar inputs of the hurdle and of
    # the retention are shuffled; the possible model and all labels stay real.
    for tag, frame in (("e", fd), ("e_placebo", fx)):
        p_cut = cache(
            f"p_{tag}", lambda fr=frame: walk_forward_hurdle(fr, rf, hot).to_frame()
        )["p_cut"]
        ret = cache(
            f"ret_{tag}",
            lambda fr=frame: pt.walk_forward_retention(
                fr, rf, ret_c, weight, pt.MC_TAUS
            ),
        )
        raw[tag] = _hurdle_preds(raw_pot, ret, p_cut, cap)
    # --- F: stack the out-of-sample q50 of the possible model (month-M column from a
    # model fitted with targets <= obs_cutoff(M), i.e. earlier months only).
    col = raw_pot["q0.5"].reindex(inp["frame_a"].index).rename("pot_q50")
    extra = pd.concat([inp["frame_d"][inp["extra_cols"]], col], axis=1)
    placebo = pt.shuffle_days(extra, inp["frame_a"]["issue_date"], seed=0)
    ff = pd.concat([inp["frame_a"], extra], axis=1).loc[keep]
    ffx = pd.concat([inp["frame_a"], placebo], axis=1).loc[keep]
    feats_f = [*feats_d, "pot_q50"]
    raw["f"] = cache("f", lambda: wf(ff, feats_f, QUANTILES))
    raw["f_placebo"] = cache("fx", lambda: wf(ffx, feats_f, QUANTILES))
    return raw


# --------------------------------------------------------------------------- #
# Per-plant run
# --------------------------------------------------------------------------- #


def run_plant(
    settings: Settings,
    plant: Plant,
    nwp: pd.DataFrame,
    extra_nwp: dict[str, pd.DataFrame],
    oni: pd.Series,
    *,
    recompute: bool,
) -> dict:
    t0 = time.time()
    gen = load_plant_series(plant)
    cut = pt.load_cut_hourly(plant)
    cap = plant.capacity_mw
    pot = pt.potential_series(gen, cut, cap)
    frame_a, feats = pd1.plant_frame(plant, gen, nwp, oni, extra_nwp=extra_nwp)
    frame_p, feats_p = pd1.plant_frame(
        plant,
        pot,
        nwp,
        oni,
        issue_dates=pd.DatetimeIndex(frame_a["issue_date"].unique()),
        extra_nwp=extra_nwp,
    )
    keys = ["issue_date", "hour", "target_time"]
    if not frame_a[keys].equals(frame_p[keys]) or feats != feats_p:
        raise RuntimeError("realized and possible frames are misaligned")
    keep = pd1.complete_rows(frame_a, feats).index
    inp = prepare_inputs(frame_a, frame_p, feats, feats_p, cut, cap, plant.uf, keep)
    tag = pt._key(
        feats,
        inp["extra_cols"],
        str(frame_a["issue_date"].max()),
        float(gen.sum()),
        float(cut.sum()),
        "v1",
    )

    def cache(name: str, fn: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        path = Path(f"{settings.processed_dir}/{PREFIX}_{plant.id}_{name}.parquet")
        return pt.cached(path, tag, fn, recompute=recompute)

    raw = run_walks(inp, cache)
    logger.info("%s: walk-forwards done in %.0fs", plant.id, time.time() - t0)
    idx = raw["a"].index
    meta = frame_a.loc[idx, ["issue_date", "hour", "target_time", "y", "same_hour_d1"]]
    meta = meta.copy()
    meta["cut_mw"] = cut.reindex(pd.DatetimeIndex(meta["target_time"])).to_numpy()
    meta["pot"] = np.nan
    preds = {
        name: pt.calibrate(meta.join(raw[name].loc[idx, Q3]), plant.tech)
        for name in VARIANTS
    }
    return {
        "plant": plant,
        "meta": meta,
        "preds": preds,
        "seconds": time.time() - t0,
        "features": {
            "base": feats,
            "cut_added": inp["extra_cols"],
            "retention": inp["ret_feats"],
            "stack": "pot_q50",
        },
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def pin_mean(m: dict) -> float:
    return (m["pin10"] + m["pin50"] + m["pin90"]) / 3.0


def ons_block(result: dict, rows: pd.DataFrame, cache_dir: Path) -> dict | None:
    """Same cut as ``ons_compare.md``: complete days with every method, ONS ``cut``."""
    plant = result["plant"]
    cap = plant.capacity_mw
    try:
        ons = load_forecast_cache(plant.id, cache_dir)
    except FileNotFoundError:
        return None
    df = pd.DataFrame(
        {n: result["preds"][n].loc[rows.index, "q0.5"].to_numpy() for n in VARIANTS},
        index=pd.DatetimeIndex(rows["target_time"]),
    )
    df["y"] = rows["y"].to_numpy()
    df = df.join(
        pd.DataFrame(
            {
                "prev": ons["prev_mw"],
                "cut": ons["cut_mw"] if "cut_mw" in ons else np.nan,
            }
        )
    )
    ok = df.dropna(subset=["y", "prev", *VARIANTS])
    day = ok.index.strftime("%Y-%m-%d")
    ok = ok[(ok.groupby(day).size() == 24).reindex(day).to_numpy()]
    out = {}
    for label, part in (
        ("todas", ok),
        ("sem_corte", ok[ok["cut"].notna() & (ok["cut"] <= pt.CUT_HOT * cap)]),
    ):
        days = part.index.strftime("%Y-%m-%d").to_numpy()
        y = part["y"].to_numpy()
        prev = part["prev"].to_numpy()
        out[label] = {
            "n_dias": int(len(np.unique(days))),
            "n_horas": len(part),
            "rmse_ons_prev": rmse(y, prev),
            "rmse": {n: rmse(y, part[n].to_numpy()) for n in ("a", "d", "e", "f")},
            "skill_vs_ons_prev": {
                n: gain_ci(y, part[n].to_numpy(), prev, days)
                for n in ("a", "d", "e", "f")
            },
        }
    return out


def evaluate(result: dict, cache_dir: Path = FORECAST_CACHE_DIR) -> dict:
    cap = result["plant"].capacity_mw
    rows = pt.scored_rows(result, VARIANTS)
    res = {
        "n_hours": len(rows),
        "n_days": int(rows["issue_date"].nunique()),
        "variants": {n: pt.variant_metrics(result, n, rows, cap) for n in VARIANTS},
    }
    y = rows["y"].to_numpy()
    days = rows["issue_date"].to_numpy()
    q50 = {n: result["preds"][n].loc[rows.index, "q0.5"].to_numpy() for n in VARIANTS}
    res["gain"] = {n: gain_ci(y, q50[n], q50["a"], days) for n in VARIANTS[1:]}
    res["gain_vs_placebo"] = {
        c: gain_ci(y, q50[c], q50[PLACEBO[c]], days) for c in CHALLENGERS
    }
    res["gain_vs_d"] = {n: gain_ci(y, q50[n], q50["d"], days) for n in ("e", "f")}
    year = rows["issue_date"].dt.year.to_numpy()
    res["by_year"] = {
        yr: {
            n: gain_ci(y[year == yr], q50[n][year == yr], q50["a"][year == yr],
                       days[year == yr])
            for n in VARIANTS[1:]
        }
        for yr in YEARS
    }  # fmt: skip
    res["ons"] = ons_block(result, rows, cache_dir)
    return res


def gates(per_plant: dict[str, dict]) -> dict:
    """The declared criterion; every gate is checked in every plant."""
    out: dict = {}
    for c in CHALLENGERS:
        g = {
            "g1_ic_bonferroni": {
                p: r["gain"][c]["loB"] > 0 for p, r in per_plant.items()
            },
            "g2_ganho_2025_2026": {
                p: all(r["by_year"][yr][c]["gain"] > 0 for yr in YEARS)
                for p, r in per_plant.items()
            },
            "g3_cobertura": {
                p: COVER_BAND[0] <= r["variants"][c]["cover"] <= COVER_BAND[1]
                for p, r in per_plant.items()
            },
            "g4_pinball": {
                p: pin_mean(r["variants"][c]) <= pin_mean(r["variants"]["a"])
                for p, r in per_plant.items()
            },
            "g5_placebo": {
                p: r["gain_vs_placebo"][c]["lo95"] > 0 for p, r in per_plant.items()
            },
        }
        out[c] = {
            **g,
            "mean_gain": float(
                np.mean([r["gain"][c]["gain"] for r in per_plant.values()])
            ),
            "promote": all(all(v.values()) for v in g.values()),
        }
    passed = [c for c in CHALLENGERS if out[c]["promote"]]
    winner = max(passed, key=lambda c: out[c]["mean_gain"]) if passed else None
    return {"challengers": out, "winner": winner}


# --------------------------------------------------------------------------- #
# Report (tables only; the narrative lives in docs/results/curtailment_tournament.md)
# --------------------------------------------------------------------------- #

NAMES = {
    "a": "A produção",
    "d": "D produção + corte",
    "e": "E hurdle",
    "f": "F stacking",
    "d_placebo": "D placebo",
    "e_placebo": "E placebo",
    "f_placebo": "F placebo",
}
_n = pt._n


def _g(t: dict, d: int = 3, *, bonf: bool = False) -> str:
    lo, hi = (t["loB"], t["hiB"]) if bonf else (t["lo95"], t["hi95"])
    return f"{t['gain']:+.{d}f} ({lo:+.{d}f}; {hi:+.{d}f})".replace(".", ",")


def _yn(ok: bool) -> str:
    return "sim" if ok else "não"


def render(per_plant: dict, verd: dict) -> str:
    lines: list[str] = []
    lines += ["### Resultados por usina (contra o REALIZADO)", ""]
    lines += [
        "| usina | variante | RMSE (MW) | ganho vs A, IC 95 % | ganho vs A, IC 98,33 % "
        "| ganho 2025 | ganho 2026 | cobertura 80 % | pinball q10 / q50 / q90 (média) "
        "| viés com / sem corte |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for n in VARIANTS:
            m = r["variants"][n]
            gain = _g(r["gain"][n]) if n != "a" else "—"
            gainb = _g(r["gain"][n], bonf=True) if n != "a" else "—"
            y25, y26 = (
                (
                    f"{r['by_year'][yr][n]['gain']:+.3f}".replace(".", ",")
                    if n != "a"
                    else "—"
                )
                for yr in YEARS
            )
            lines.append(
                f"| {pid} | {NAMES[n]} | {_n(m['rmse'], 2)} | {gain} | {gainb} | "
                f"{y25} | {y26} | {_n(m['cover'])} | "
                f"{_n(m['pin10'], 2)} / {_n(m['pin50'], 2)} / "
                f"{_n(m['pin90'], 2)} ({_n(pin_mean(m), 3)}) | "
                f"{_n(m['bias_cut'], 2)} / {_n(m['bias_nocut'], 2)} |"
            )
    lines += ["", "### Ganho de cada desafiante sobre o próprio placebo (IC 95 %)", ""]
    lines += ["| usina | D | E | F | E vs D | F vs D |", "|---|---|---|---|---|---|"]
    for pid, r in per_plant.items():
        gp, gd = r["gain_vs_placebo"], r["gain_vs_d"]
        lines.append(
            f"| {pid} | {_g(gp['d'])} | {_g(gp['e'])} | {_g(gp['f'])} | "
            f"{_g(gd['e'])} | {_g(gd['f'])} |"
        )
    lines += ["", "### Ganho por ano do dia de emissão (IC 95 %)", ""]
    lines += ["| usina | ano | D | E | F |", "|---|---|---|---|---|"]
    for pid, r in per_plant.items():
        for yr in YEARS:
            b = r["by_year"][yr]
            lines.append(
                f"| {pid} | {yr} | {_g(b['d'])} | {_g(b['e'])} | {_g(b['f'])} |"
            )
    lines += ["", "### RMSE por tipo de hora (MW; corte = > 1 % da capacidade)", ""]
    lines += [
        "| usina | variante | com corte (n) | sem corte (n) |",
        "|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for n in VARIANTS:
            m = r["variants"][n]
            lines.append(
                f"| {pid} | {NAMES[n]} | {_n(m['rmse_cut'], 2)} ({m['n_cut']}) | "
                f"{_n(m['rmse_nocut'], 2)} ({m['n_nocut']}) |"
            )
    lines += ["", "### Contra o `val_previsao` do ONS (recorte `ons_compare.md`)", ""]
    lines += [
        "Dias completos com todos os métodos; skill = 1 − RMSE nossa / RMSE ONS, "
        "IC 95 % por blocos de dias. 'Sem corte' = corte conhecido e <= 1 % da "
        "capacidade (corte do cache do ONS).",
        "",
        "| usina | recorte | dias / horas | RMSE ONS "
        "| skill A | skill D | skill E | skill F |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for label, b in (r["ons"] or {}).items():
            s = b["skill_vs_ons_prev"]
            lines.append(
                f"| {pid} | {label} | {b['n_dias']} / {b['n_horas']} | "
                f"{_n(b['rmse_ons_prev'], 2)} | "
                + " | ".join(_g(s[n]) for n in ("a", "d", "e", "f"))
                + " |"
            )
    lines += ["", "### Portões", ""]
    lines += [
        "| desafiante | 1 IC 98,33 % > 0 (C / M) | 2 ganho 2025 e 2026 > 0 (C / M) "
        "| 3 cobertura 0,75–0,85 (C / M) | 4 pinball <= A (C / M) "
        "| 5 vence o placebo, IC 95 % (C / M) | ganho médio | promove |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, v in verd["challengers"].items():

        def cell(key: str, v=v) -> str:
            return " / ".join(_yn(ok) for ok in v[key].values())

        lines.append(
            f"| {NAMES[c]} | {cell('g1_ic_bonferroni')} | "
            f"{cell('g2_ganho_2025_2026')} | {cell('g3_cobertura')} | "
            f"{cell('g4_pinball')} | {cell('g5_placebo')} | "
            f"{v['mean_gain']:+.4f} | **{_yn(v['promote'])}** |".replace(".", ",")
        )
    lines += ["", f"Vencedor: **{verd['winner'] or 'nenhum (manter a produção)'}**", ""]
    return "\n".join(lines) + "\n"


def to_jsonable(obj):  # noqa: ANN001, ANN201
    return pt.to_jsonable(obj)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plant", action="append", help="plant id (repeatable)")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    warnings.filterwarnings("ignore")
    t0 = time.time()
    plants = load_plants(pt.PLANTS_CONFIG, args.plant)
    settings = Settings()
    nwp = pd1.stage_nwp(settings, plants)
    extra = pd1.stage_nwp_extra(settings, plants)
    oni = fetch_oni(cache_path=od.ONI_CACHE)
    results, per_plant = {}, {}
    for plant in plants:
        results[plant.id] = run_plant(
            settings, plant, nwp, extra, oni, recompute=args.recompute
        )
        per_plant[plant.id] = evaluate(results[plant.id])
        logger.info("%s: %.0fs", plant.id, results[plant.id]["seconds"])
    verd = gates(per_plant)
    repro = {
        pid: {
            "rmse_a": r["variants"]["a"]["rmse"],
            "rmse_anchor": ANCHOR_RMSE[pid],
            "rel_diff": r["variants"]["a"]["rmse"] / ANCHOR_RMSE[pid] - 1.0,
        }
        for pid, r in per_plant.items()
        if pid in ANCHOR_RMSE
    }
    for pid, v in repro.items():
        logger.info("%s: A rmse %.3f vs %.2f (%+.2f %%)", pid, v["rmse_a"],
                    v["rmse_anchor"], 100 * v["rel_diff"])  # fmt: skip
    text = render(per_plant, verd)
    (settings.processed_dir / f"{PREFIX}_tables.md").write_text(text)
    payload = {
        "per_plant": per_plant,
        "gates": verd,
        "reproduction_of_a": repro,
        "bonferroni_level": LEVEL_BONF,
        "n_boot": N_BOOT,
        "features": {k: v["features"] for k, v in results.items()},
        "seconds": {k: v["seconds"] for k, v in results.items()},
        "total_seconds": time.time() - t0,
    }
    OUT_JSON.write_text(json.dumps(to_jsonable(payload), indent=1))
    print(text)
    print(f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
