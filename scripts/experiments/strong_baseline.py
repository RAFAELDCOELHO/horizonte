#!/usr/bin/env python
"""A strong, simple reference: per-hour linear quantile regression vs the production model (H57).

Pre-registered in ``docs/results/strong_baseline.md`` (section "Pré-registro", frozen
before any accuracy number of the reference existed). Descriptive family: nothing is
promoted. For each of the 4 series (NE solar, NE wind, Cacimbas, Malhadinha) the
reference R takes the production features (``BASE_FEATURES`` minus ``hour``, plus every
``nwp_*`` column of the production frame), fits one L1-penalised linear quantile
regression per target hour and level (monthly walk-forward, same cut-off as
production), passes its raw quantiles through the SAME conformal calibrator as
production, and is scored against the model that is delivered today with the full CRPS
of the 99-level aligned grid, the RMSE of the median and the 80 % coverage.

Reused as it is: ``operational_d1._multi_frames`` / ``plants_d1.plant_frame``
(point-in-time gate), ``eval_report`` / ``conformal_level.load_rows`` (the delivered
production rows and the eligibility mask), ``evaluation.probabilistic.dense_walk_forward``
(calibrator + dense grid), ``evaluation.significance`` (DM-HLN, Holm), ``aifs_d1.gain_draws``
(7-day block bootstrap). New here: the design matrix, the quantile regression, the verdict.
No API call: local caches only.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/strong_baseline.py [--workers 8]
"""

# ruff: noqa: E501
# (long markdown rows and transcribed p-value rows)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from data.operational import obs_cutoff
from evaluation.significance import dm_test_by_day, holm_adjust

logger = logging.getLogger("strong_baseline")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "strong_baseline.md"
OUT_DIR = ROOT / "data" / "processed" / "strong_baseline"
RESULTS = OUT_DIR / "results.json"
HEADER = "## Resultado"

# Pre-registered (docs/results/strong_baseline.md). Do not change after a result.
SERIES = ("ne_sol", "ne_eol", "cacimbas", "malhadinha")
LABELS = {
    "ne_sol": "NE solar",
    "ne_eol": "NE eólica",
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
}
TAUS = (0.1, 0.5, 0.9)
ALPHA_PRIMARY = 1e-3
ALPHAS = (1e-4, ALPHA_PRIMARY, 1e-2)  # sensitivity arms: the outer two
POSTHOC_ALPHAS = (1e-2, 3e-2, 1e-1)  # --posthoc: added AFTER the result, no role in the rule
MIN_ROWS = 30  # fewer training rows in an hour: empirical quantile of y / scale
LAG_COLS = ("last_obs", "mean_24h", "same_hour_d1", "same_hour_d7")  # MW -> / scale
N_BOOT, SEED = 1000, 0
PUBLISHED_CRPS = {  # docs/results/probabilistic_eval.md, "completo, grade alinhada"
    "ne_sol": 0.0619,
    "ne_eol": 0.0374,
    "cacimbas": 0.1126,
    "malhadinha": 0.1153,
}
REPRO_TOL = 0.0005


# --------------------------------------------------------------------------- #
# The reference (pure, unit-tested in tests/experiments/test_strong_baseline.py)
# --------------------------------------------------------------------------- #


def design(frame: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Linear-model inputs of the production feature list: ``hour`` dropped (one model
    per hour), ``dow`` as 6 indicators (1..6 against 0), the four MW lags divided by
    ``scale`` (the target is ``y / scale``), every other column as it is."""
    scale = frame["scale"].to_numpy(float)
    cols: dict[str, pd.Series | np.ndarray] = {}
    for c in feats:
        if c == "hour":
            continue
        if c == "dow":
            for d in range(1, 7):
                cols[f"dow{d}"] = (frame["dow"] == d).astype(float)
        elif c in LAG_COLS:
            cols[c] = frame[c].to_numpy(float) / scale
        else:
            cols[c] = frame[c].astype(float)
    return pd.DataFrame(cols, index=frame.index)


def fit_predict_hour(
    x_tr: pd.DataFrame, y_tr: np.ndarray, x_te: pd.DataFrame, alpha: float
) -> np.ndarray:
    """``(len(x_te), 3)`` quantiles of ``y / scale`` at ``TAUS``, sorted per row and
    clipped to [0, 1]. Edge rules (pre-registered): all-zero training target -> 0;
    fewer than ``MIN_ROWS`` rows -> empirical quantiles of the training target."""
    n = len(x_te)
    if len(y_tr) == 0:
        raise ValueError("no training rows for this hour")
    if float(np.max(y_tr)) <= 0.0:
        return np.zeros((n, len(TAUS)))
    if len(y_tr) < MIN_ROWS:
        return np.tile(np.quantile(y_tr, TAUS), (n, 1)).clip(0.0, 1.0)
    med = x_tr.median()
    x_tr, x_te = x_tr.fillna(med), x_te.fillna(med)
    mu, sd = x_tr.mean(), x_tr.std(ddof=0)
    keep = (sd > 1e-12) & med.notna()
    z_tr = ((x_tr - mu) / sd)[keep[keep].index].to_numpy()
    z_te = ((x_te - mu) / sd)[keep[keep].index].to_numpy()
    out = np.column_stack(
        [
            QuantileRegressor(quantile=tau, alpha=alpha, solver="highs")
            .fit(z_tr, y_tr)
            .predict(z_te)
            for tau in TAUS
        ]
    )
    return np.sort(out, axis=1).clip(0.0, 1.0)


def qr_walk_forward(
    frame: pd.DataFrame,
    feats: list[str],
    alpha: float,
    *,
    first_month: pd.Timestamp,
    train_start: pd.Timestamp,
) -> pd.DataFrame:
    """Monthly refit like ``operational_d1.walk_forward``: the model of a month trains
    on targets <= D-1 23:00 of the month's first issue day (``obs_cutoff``) and on
    issues >= ``train_start``. Returns the test rows (``issue_date``, ``hour``,
    ``target_time``) with raw ``q0.1/q0.5/q0.9`` in MW."""
    x_all = design(frame, feats)
    scale = frame["scale"].to_numpy(float)
    month_of = frame["issue_date"].dt.to_period("M")
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    parts = []
    for month in pd.date_range(first_month, last, freq="MS"):
        test = (month_of == month.to_period("M")).to_numpy()
        if not test.any():
            continue
        train = (
            (frame["issue_date"] >= train_start)
            & (frame["target_time"] <= obs_cutoff(month))
            & frame["y"].notna()
            & (frame["scale"] > 0)
        ).to_numpy()
        pred = np.full((len(frame), len(TAUS)), np.nan)
        for h in range(24):
            at_h = (frame["hour"] == h).to_numpy()
            tr, te = train & at_h, test & at_h
            if not te.any():
                continue
            y_tr = (frame["y"].to_numpy(float) / scale)[tr]
            pred[te] = fit_predict_hour(x_all[tr], y_tr, x_all[te], alpha)
        sel = test
        out = frame.loc[sel, ["issue_date", "hour", "target_time"]].copy()
        for j, tau in enumerate(TAUS):
            out[f"q{tau}"] = pred[sel, j] * scale[sel]
        parts.append(out)
        logger.info("  %s: test %d", month.date(), int(sel.sum()))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Frames (local caches, the production builders)
# --------------------------------------------------------------------------- #


def load_frame(series: str) -> tuple[pd.DataFrame, list[str]]:
    """The production frame and feature list of a series, read from local caches."""
    from multi_nwp_extend import read_cache
    from operational_d1 import ONI_CACHE, _multi_frames, nwp_extra_models
    from plants_d1 import EXTRA_NWP_MODELS, complete_rows, plant_frame

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.plants import PLANT_CACHE_DIR, load_plant_series, load_plants
    from data.sources.enso import fetch_oni
    from data.sources.open_meteo import NWP_MODEL

    settings = Settings()
    if series.startswith("ne_"):
        tech = series.removeprefix("ne_")
        locs = list(NE_LOCATIONS)
        gfs = read_cache(settings, NWP_MODEL, locs)
        extra = {m: read_cache(settings, m, locs) for m in EXTRA_NWP_MODELS}
        models = nwp_extra_models("ne", tech)
        if set(models) != set(EXTRA_NWP_MODELS):
            raise RuntimeError(f"NE {tech} production NWPs changed: {models}")
        return _multi_frames(settings, tech, gfs, extra, models)
    plant = {p.id: p for p in load_plants()}[series]
    gfs = read_cache(settings, NWP_MODEL, [plant.location])
    extra = {m: read_cache(settings, m, [plant.location]) for m in EXTRA_NWP_MODELS}
    oni = fetch_oni(cache_path=ONI_CACHE)
    gen = load_plant_series(plant, PLANT_CACHE_DIR)
    frame, feats = plant_frame(plant, gen, gfs, oni, extra_nwp=extra)
    return complete_rows(frame, feats), feats


def cache_path(series: str, alpha: float, key: str) -> Path:
    return OUT_DIR / f"{series}_a{alpha:g}_{key}.parquet"


def run_job(job: tuple[str, float]) -> str:
    """One (series, alpha) walk-forward, cached. Returns the cache path."""
    from operational_d1 import NWP_TRAIN_START, WARMUP_START

    series, alpha = job
    frame, feats = load_frame(series)
    blob = json.dumps([feats, alpha, str(frame["issue_date"].max()), list(TAUS)])
    path = cache_path(series, alpha, hashlib.sha256(blob.encode()).hexdigest()[:12])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        preds = qr_walk_forward(
            frame, feats, alpha, first_month=WARMUP_START, train_start=NWP_TRAIN_START
        )
        preds.to_parquet(path)
    return str(path)


# --------------------------------------------------------------------------- #
# Scoring against production
# --------------------------------------------------------------------------- #


def score_arm(rows: pd.DataFrame, spec, tech_calibrator) -> dict:
    """Calibrate + dense grid for a rows frame; per-row arrays on the eligible rows."""
    from eval_report import eligible

    from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward

    conf, aligned, _ = dense_walk_forward(rows, tech_calibrator)
    f = rows.copy()
    f["conf_lo"], f["conf_hi"] = conf["conf_lo"], conf["conf_hi"]
    f.attrs["dense"] = aligned.to_numpy()
    ok = eligible(f, "dev", spec).to_numpy()
    crps = np.full(len(f), np.nan)
    crps[ok] = crps_dense_per_obs(f.loc[ok, "y"], f.attrs["dense"][ok])
    return {
        "ok": ok,
        "crps": crps,
        "q50": f["q0.5"].to_numpy(float),
        "lo": f["conf_lo"].to_numpy(float),
        "hi": f["conf_hi"].to_numpy(float),
    }


def block_ci(days, loss_p, loss_r, *, root: bool) -> tuple[float, float, float]:
    from aifs_d1 import gain_draws

    a, r = np.asarray(loss_p, float), np.asarray(loss_r, float)
    ratio = a.sum() / r.sum()
    point = 1.0 - (np.sqrt(ratio) if root else ratio)
    draws = gain_draws(np.asarray(days), a, r, root=root, n_boot=N_BOOT)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def evaluate_series(
    spec, protocol: dict, paths: dict[float, str], primary_alpha: float = ALPHA_PRIMARY
) -> dict:
    from conformal_level import load_rows
    from operational_d1 import CALIBRATOR, make_calibrator

    from evaluation.probabilistic import interval_score

    rows = load_rows(spec, protocol)
    q_cols = ["q0.1", "q0.5", "q0.9"]
    arms: dict[str, dict] = {
        "P": score_arm(rows, spec, make_calibrator(CALIBRATOR[spec.tech]))
    }
    for alpha, path in paths.items():
        qr = pd.read_parquet(path)
        keyed = rows.drop(columns=q_cols).merge(
            qr[["issue_date", "hour", *q_cols]], on=["issue_date", "hour"], how="left"
        )
        if len(keyed) != len(rows) or keyed[q_cols].isna().any().any():
            raise RuntimeError(f"{spec.id}: the reference misses production rows")
        keyed.index = rows.index
        arms[f"R{alpha:g}"] = score_arm(keyed, spec, make_calibrator(CALIBRATOR[spec.tech]))
    primary = f"R{primary_alpha:g}"
    ok = np.logical_and.reduce([a["ok"] for a in arms.values()])
    cap = spec.capacity
    y = rows["y"].to_numpy(float)[ok]
    days = rows["issue_date"].to_numpy()[ok]
    own = arms["P"]["ok"]
    res: dict = {
        "n_days": int(pd.Series(days).nunique()),
        "n_hours": int(ok.sum()),
        "crps_P_own_rows": float(np.mean(arms["P"]["crps"][own]) / cap),
        "crps": {k: float(np.mean(a["crps"][ok]) / cap) for k, a in arms.items()},
        "arms": {},
    }
    for k, a in arms.items():
        lo, hi = a["lo"][ok], a["hi"][ok]
        res["arms"][k] = {
            "rmse_mw": float(np.sqrt(np.mean((y - a["q50"][ok]) ** 2))),
            "coverage": float(np.mean((y >= lo) & (y <= hi))),
            "width_cap": float(np.mean(hi - lo) / cap),
            "interval_score_cap": float(np.mean(interval_score(y, lo, hi, 0.2)) / cap),
        }
    p, r = arms["P"], arms[primary]
    point, lo, hi = block_ci(days, p["crps"][ok], r["crps"][ok], root=False)
    metric = protocol["metric"]
    dm = dm_test_by_day(
        p["crps"][ok],
        r["crps"][ok],
        days,
        lag=int(metric["dm_hac_lag_days"]),
        horizon=int(metric["dm_horizon"]),
    )
    res["skill"] = {"point": point, "ci": [lo, hi], "p": float(dm.p_value)}
    res["rmse_gain"] = dict(
        zip(
            ("point", "lo", "hi"),
            block_ci(days, (y - p["q50"][ok]) ** 2, (y - r["q50"][ok]) ** 2, root=True),
            strict=True,
        )
    )
    res["skill_by_alpha"] = {
        k: 1.0 - res["crps"]["P"] / res["crps"][k] for k in arms if k != "P"
    }
    best = min((k for k in arms if k != "P"), key=lambda k: res["crps"][k])
    res["best_reference"] = best
    res["skill_vs_best"] = res["skill_by_alpha"][best]
    return res


def reading(skill: dict, p_holm: float, skill_vs_best: float) -> str:
    """The pre-registered reading, applied mechanically."""
    lo, hi = skill["ci"]
    if lo > 0 and p_holm < 0.05 and skill_vs_best > 0:
        return "P acima da referência forte"
    if hi < 0:
        return "P abaixo da referência forte"
    return "empate"


def decide(results: dict[str, dict], m: int = len(SERIES)) -> None:
    ps = holm_adjust([results[s]["skill"]["p"] for s in SERIES], m=m)
    for s, p_h in zip(SERIES, ps, strict=True):
        r = results[s]
        r["skill"]["p_holm"] = float(p_h)
        r["reading"] = reading(r["skill"], float(p_h), r["skill_vs_best"])
        r["repro_ok"] = bool(
            abs(r["crps_P_own_rows"] - PUBLISHED_CRPS[s]) < REPRO_TOL
        )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def render(results: dict[str, dict]) -> str:
    pc = lambda v: f"{100 * v:+.2f} %"  # noqa: E731
    lines = [
        HEADER,
        "",
        "Executado por `scripts/experiments/strong_baseline.py`. Desenvolvimento "
        "(2025-01-01 a 2026-10-12), já visto: descritivo, nada é promovido. R = "
        f"regressão quantílica linear por hora, `alpha = {ALPHA_PRIMARY:g}`; P = modelo "
        "entregue em produção; mesmo calibrador conformal nos dois.",
        "",
        "### Skill de CRPS completo de P sobre R",
        "",
        "| série | dias | CRPS/cap P | CRPS/cap R | skill de P (IC 95 %) | p DM-HLN | p Holm (m = 4) | leitura |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in SERIES:
        r = results[s]
        k = r["skill"]
        lines.append(
            f"| {LABELS[s]} | {r['n_days']} | {r['crps']['P']:.4f} | "
            f"{r['crps'][f'R{ALPHA_PRIMARY:g}']:.4f} | {pc(k['point'])} "
            f"({100 * k['ci'][0]:+.2f}; {100 * k['ci'][1]:+.2f}) | {k['p']:.4f} | "
            f"{k['p_holm']:.4f} | {r['reading']} |"
        )
    lines += [
        "",
        "### RMSE do q50, cobertura de 80 % e largura",
        "",
        "| série | RMSE P (MW) | RMSE R (MW) | ganho de P (IC 95 %) | cobertura P | cobertura R | largura/cap P | largura/cap R | interval score/cap P | interval score/cap R |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SERIES:
        r, g = results[s], results[s]["rmse_gain"]
        a, b = r["arms"]["P"], r["arms"][f"R{ALPHA_PRIMARY:g}"]
        lines.append(
            f"| {LABELS[s]} | {a['rmse_mw']:.1f} | {b['rmse_mw']:.1f} | "
            f"{pc(g['point'])} ({100 * g['lo']:+.2f}; {100 * g['hi']:+.2f}) | "
            f"{a['coverage']:.3f} | {b['coverage']:.3f} | {a['width_cap']:.3f} | "
            f"{b['width_cap']:.3f} | {a['interval_score_cap']:.4f} | "
            f"{b['interval_score_cap']:.4f} |"
        )
    lines += [
        "",
        "### Sensibilidade ao `alpha` de R (CRPS/cap e skill de P)",
        "",
        "| série | "
        + " | ".join(f"CRPS R {a:g} | skill {a:g}" for a in ALPHAS)
        + " | melhor R | skill sobre o melhor |",
        "|---|" + "---|---|" * len(ALPHAS) + "---|---|",
    ]
    for s in SERIES:
        r = results[s]
        cells = " | ".join(
            f"{r['crps'][f'R{a:g}']:.4f} | {pc(r['skill_by_alpha'][f'R{a:g}'])}"
            for a in ALPHAS
        )
        lines.append(
            f"| {LABELS[s]} | {cells} | {r['best_reference']} | "
            f"{pc(r['skill_vs_best'])} |"
        )
    lines += [
        "",
        "### Teste de reprodução da produção",
        "",
        "| série | CRPS/cap de P (linhas de P) | publicado | diferença | passa (< 0,0005) |",
        "|---|---|---|---|---|",
    ]
    for s in SERIES:
        r = results[s]
        d = r["crps_P_own_rows"] - PUBLISHED_CRPS[s]
        lines.append(
            f"| {LABELS[s]} | {r['crps_P_own_rows']:.4f} | {PUBLISHED_CRPS[s]:.4f} | "
            f"{d:+.4f} | {'sim' if r['repro_ok'] else 'NÃO'} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_posthoc(post: dict[str, dict[float, dict]]) -> str:
    pc = lambda v: f"{100 * v:+.2f} %"  # noqa: E731
    lines = [
        "### Pós-hoc: o teto de R (acrescentado DEPOIS do resultado; fora da regra de leitura)",
        "",
        "O CRPS de R caiu a cada aumento de `alpha` até a borda da grade pré-registrada "
        "(1e-2), então o melhor R estava na borda. Aqui a grade vai além (3e-2 e 1e-1) e "
        "cada R tem o seu skill de P com IC de bloco de 7 dias. É descrição, não critério.",
        "",
        "| série | " + " | ".join(f"R {a:g}: CRPS/cap, skill de P (IC 95 %)" for a in POSTHOC_ALPHAS) + " |",
        "|---|" + "---|" * len(POSTHOC_ALPHAS),
    ]
    for s in SERIES:
        cells = []
        for a in POSTHOC_ALPHAS:
            r = post[s][a]
            k = r["skill"]
            cells.append(
                f"{r['crps'][f'R{a:g}']:.4f}, {pc(k['point'])} "
                f"({100 * k['ci'][0]:+.2f}; {100 * k['ci'][1]:+.2f})"
            )
        lines.append(f"| {LABELS[s]} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


NOTES = "\n## Leitura"  # hand-written section after the result: survives a re-run


def write_doc(text: str, doc: Path = DOC) -> None:
    body = doc.read_text(encoding="utf-8")
    # the heading is a whole line: the pre-registration quotes "## Resultado" in prose
    cut = re.search(rf"^{re.escape(HEADER)}$", body, flags=re.MULTILINE)
    head, tail = (body[: cut.start()], body[cut.start() :]) if cut else (body, "")
    notes = tail[tail.index(NOTES) :] if NOTES in tail else ""
    doc.write_text(head + text.rstrip("\n") + "\n" + notes, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--posthoc",
        action="store_true",
        help="also score R with alpha beyond the pre-registered grid (appended)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from eval_report import specs

    from evaluation.protocol import load_protocol

    protocol = load_protocol()
    jobs = [(s, a) for s in SERIES for a in ALPHAS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        paths = dict(zip(jobs, pool.map(run_job, jobs), strict=True))
    by_id = {s.id: s for s in specs()}
    results = {}
    for s in SERIES:
        logger.info("scoring %s", s)
        results[s] = evaluate_series(
            by_id[s], protocol, {a: paths[(s, a)] for a in ALPHAS}
        )
    decide(results)
    post_text = ""
    if args.posthoc:
        extra = [(s, a) for s in SERIES for a in POSTHOC_ALPHAS if (s, a) not in paths]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            paths.update(zip(extra, pool.map(run_job, extra), strict=True))
        post = {
            s: {
                a: evaluate_series(by_id[s], protocol, {a: paths[(s, a)]}, primary_alpha=a)
                for a in POSTHOC_ALPHAS
            }
            for s in SERIES
        }
        results["posthoc"] = {
            s: {f"{a:g}": post[s][a]["skill"] | {"crps": post[s][a]["crps"]} for a in post[s]}
            for s in SERIES
        }
        post_text = render_posthoc(post)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    text = render({k: v for k, v in results.items() if k != "posthoc"}) + post_text
    write_doc(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
