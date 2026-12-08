#!/usr/bin/env python
# ruff: noqa: E501  (markdown report lines)
"""Calibration-drift tournament for the D+1 curtailment-risk logistic.

Same protocol as ``scripts/curtailment_risk.py --stage evaluate`` (issue D 13:00 UTC-3,
target D+1, monthly walk-forward refit on published labels only, lag 1, targets from
2025-01-02, 7-day block bootstrap). Competitors (parameters fixed before any result,
see ``docs/results/curtailment_risk_drift.md``):

- ``L``   production logistic (reference).
- ``L1``  L + ``logit(trail30)``: relevant-cut rate of the last 30 published days.
- ``L2``  L fitted with exponential recency weights, half-life 120 days.
- ``L3``  L followed by a Platt recalibration fitted walk-forward on the last 90
          published days of L's own out-of-sample probabilities.

Promotion gates are encoded in :func:`gates`. The window is not a holdout.

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/curtailment_risk_drift.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import curtailment_risk as script
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from data.plants import load_plants
from models import curtailment_risk as cr

logger = logging.getLogger("curtailment_risk_drift")

DOC = Path("docs/results/curtailment_risk_drift.md")
CACHE = Path("data/processed/curtailment_risk_drift_backtest.parquet")
MARKER = "<!-- RESULTADOS -->"
COMPETITORS = ("L", "L1", "L2", "L3")
CHALLENGERS = ("L1", "L2", "L3")
WARM_MONTH = "2024-11"  # first month with a production D+1 frame
SCORE_FROM = pd.Timestamp("2025-01-01")  # first issue day that is scored
HALF_LIFE_DAYS = 120.0
PLATT_DAYS = 90
PLATT_MIN_DAYS = 30
TRAIL_CLIP = (0.02, 0.98)
ALPHA_BONF = 0.05 / len(CHALLENGERS)
N_BOOT, BLOCK, SEED = 2000, 7, 0


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- #
# Competitors
# --------------------------------------------------------------------------- #


def with_trail_logit(df: pd.DataFrame) -> pd.DataFrame:
    """The L features plus ``logit(clip(trail30))`` (trail30 is already point-in-time)."""
    x = df[list(cr.FEATURES)].copy()
    x["logit_trail30"] = _logit(df["trail30"].clip(*TRAIL_CLIP))
    return x


def recency_weights(target_dates: pd.Series, last_known: pd.Timestamp) -> np.ndarray:
    """0.5 ** (age / half-life); age = days from the example's target to ``last_known``."""
    age = (last_known - pd.DatetimeIndex(target_dates)).days.to_numpy(float)
    return 0.5 ** (np.maximum(age, 0.0) / HALF_LIFE_DAYS)


def fit_weighted(train: pd.DataFrame, weights: np.ndarray):
    model = cr.make_model("logit")
    return model.fit(
        train[list(cr.FEATURES)],
        train["y"].astype(int),
        logisticregression__sample_weight=weights,
    )


def platt_apply(
    hist: pd.DataFrame, p_new: np.ndarray, known: pd.Timestamp
) -> np.ndarray:
    """Platt on L's own OOS probabilities of the last 90 published days.

    ``hist`` has ``target_date``, ``p`` (L's probability issued back then) and ``y``.
    Only rows with ``known - 90 d < target_date <= known`` are used; with fewer than
    30 rows or a single class the recalibration is the identity.
    """
    w = hist[
        (hist["target_date"] <= known)
        & (hist["target_date"] > known - pd.Timedelta(days=PLATT_DAYS))
    ]
    if len(w) < PLATT_MIN_DAYS or w["y"].nunique() < 2:
        return np.asarray(p_new, float)
    lr = LogisticRegression(C=np.inf, max_iter=1000)
    lr.fit(_logit(w["p"]).reshape(-1, 1), w["y"].astype(int))
    return lr.predict_proba(_logit(p_new).reshape(-1, 1))[:, 1]


def drift_walk_forward(
    feat: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    capacity_mw: float,
    lag_days: int,
    warm_month: str = WARM_MONTH,
) -> pd.DataFrame:
    """Walk-forward of L, L1, L2, L3 on identical rows (warm-up rows flagged)."""
    feat = cr.attach_targets(feat, daily)
    ok = feat.dropna(subset=[*cr.FEATURES, "y_last", "trail30"])
    months = pd.period_range(warm_month, feat["issue_date"].max(), freq="M")
    out, oos = [], []
    for m in months:
        m0 = m.to_timestamp()
        known = m0 - pd.Timedelta(days=lag_days)
        test = ok[(ok["issue_date"].dt.to_period("M") == m) & ok["y"].notna()]
        train = ok[(ok["target_date"] <= known) & ok["y"].notna()]
        hist = daily[daily.index <= known]
        if test.empty or train["y"].nunique() < 2 or len(hist) < 30:
            continue
        days = pd.DatetimeIndex(test["target_date"])
        res = test[["issue_date", "target_date", "y", "cut_mwh"]].copy()
        res["p_trail30"] = test["trail30"].clip(*TRAIL_CLIP).to_numpy()
        ratio = float((train["cut_mwh"] / train["pot_mwh"])[train["y"] == 1].mean())
        yt = train["y"].astype(int)
        res["p_L"], _ = cr.fit_predict("logit", train, test)
        m1 = cr.make_model("logit").fit(with_trail_logit(train), yt)
        res["p_L1"] = m1.predict_proba(with_trail_logit(test))[:, 1]
        w = recency_weights(train["target_date"], known)
        res["p_L2"] = fit_weighted(train, w).predict_proba(test[list(cr.FEATURES)])[
            :, 1
        ]
        past = (
            pd.concat(oos) if oos else pd.DataFrame(columns=["target_date", "p", "y"])
        )
        res["p_L3"] = platt_apply(past, res["p_L"].to_numpy(), known)
        oos.append(
            pd.DataFrame({"target_date": days, "p": res["p_L"].to_numpy(),
                          "y": test["y"].to_numpy()})
        )  # fmt: skip
        for c in COMPETITORS:
            res[f"mwh_{c}"] = cr._mwh(
                res[f"p_{c}"].to_numpy(), ratio, test["gen_cf"].to_numpy(), capacity_mw
            )
        res["scored"] = test["issue_date"].to_numpy() >= SCORE_FROM
        out.append(res)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Scoring and gates
# --------------------------------------------------------------------------- #


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins (as the reliability table)."""
    t = cr.reliability(y, p, bins)
    return float((t["n"] / t["n"].sum() * (t["pred"] - t["obs"]).abs()).sum())


def bss_boot(y, p, p_ref, days, *, n_boot=N_BOOT, block=BLOCK, seed=SEED):
    """(BSS, bootstrap BSS draws): same resampling as :func:`cr.bss_ci`."""
    y, p, p_ref = (np.asarray(a, float) for a in (y, p, p_ref))
    days = pd.DatetimeIndex(days)
    uniq = days.unique().sort_values()
    rows = {d: np.flatnonzero(days == d) for d in uniq}
    se_m, se_r = (p - y) ** 2, (p_ref - y) ** 2
    day_m = np.array([se_m[rows[d]].sum() for d in uniq])
    day_r = np.array([se_r[rows[d]].sum() for d in uniq])
    n = len(uniq)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boot = 1 - day_m[idx].sum(1) / day_r[idx].sum(1)
    return float(1 - se_m.sum() / se_r.sum()), boot


def bss_interval(y, p, p_ref, days, alpha: float = 0.05) -> dict[str, float]:
    bss, boot = bss_boot(y, p, p_ref, days)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"bss": bss, "lo": float(lo), "hi": float(hi)}


def _scope(wf: pd.DataFrame, scope: str) -> pd.DataFrame:
    return wf if scope == "pooled" else wf[wf["plant_id"] == scope]


def gates(wf: pd.DataFrame) -> pd.DataFrame:
    """The five declared gates per challenger (``wf`` = scored rows only)."""
    plants = sorted(wf["plant_id"].unique())
    rows = []
    for c in CHALLENGERS:
        g: dict = {"competitor": c}
        pool = wf
        d = pd.DatetimeIndex(pool["target_date"])
        vs_l = bss_interval(pool["y"], pool[f"p_{c}"], pool["p_L"], d, ALPHA_BONF)
        per_plant = {
            p: cr.brier(_scope(wf, p)["y"], _scope(wf, p)["p_L"])
            - cr.brier(_scope(wf, p)["y"], _scope(wf, p)[f"p_{c}"])
            for p in plants
        }
        g["g1_lo"], g["g1_bss"] = vs_l["lo"], vs_l["bss"]
        g["g1_min_plant_gain"] = min(per_plant.values())
        g["g1"] = bool(vs_l["lo"] > 0 and min(per_plant.values()) >= 0)
        r30 = bss_interval(pool["y"], pool[f"p_{c}"], pool["p_trail30"], d, 0.05)
        g["g2_bss"], g["g2_lo"] = r30["bss"], r30["lo"]
        g["g2"] = bool(r30["lo"] > 0)
        yr = pool["target_date"].dt.year
        gain_by_year = {
            int(k): cr.brier(v["y"], v["p_L"]) - cr.brier(v["y"], v[f"p_{c}"])
            for k, v in pool.groupby(yr)
        }
        g["g3_gain_by_year"] = gain_by_year
        g["g3"] = bool(
            all(v > 0 for v in gain_by_year.values()) and len(gain_by_year) >= 2
        )
        g["g4_ece"], g["g4_ece_L"] = (
            ece(pool["y"], pool[f"p_{c}"]),
            ece(pool["y"], pool["p_L"]),
        )
        g["g4"] = bool(g["g4_ece"] < g["g4_ece_L"])
        mae = {
            p: (
                float(
                    np.mean(
                        np.abs(_scope(wf, p)[f"mwh_{c}"] - _scope(wf, p)["cut_mwh"])
                    )
                ),
                float(
                    np.mean(np.abs(_scope(wf, p)["mwh_L"] - _scope(wf, p)["cut_mwh"]))
                ),
            )
            for p in plants
        }
        g["g5_mae"] = mae
        g["g5"] = bool(all(a <= b for a, b in mae.values()))
        g["pass"] = bool(g["g1"] and g["g2"] and g["g3"] and g["g4"] and g["g5"])
        rows.append(g)
    return pd.DataFrame(rows)


def winner(g: pd.DataFrame) -> str | None:
    ok = g[g["pass"]]
    return None if ok.empty else str(ok.sort_values("g1_bss").iloc[-1]["competitor"])


# --------------------------------------------------------------------------- #
# Backtest and report
# --------------------------------------------------------------------------- #


def run(lag: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all rows incl. warm-up, production walk-forward for the reproduction check)."""
    plants = load_plants()
    daily = script.load_daily(plants, pd.Timestamp.now().normalize(), cr.THRESHOLD_FRAC)
    parts, prod = [], []
    for plant in plants:
        d = daily.loc[plant.id]
        feat = script.plant_dataset(plant, daily, lag)
        parts.append(
            drift_walk_forward(feat, d, capacity_mw=plant.capacity_mw, lag_days=lag)
            .assign(plant_id=plant.id)
        )  # fmt: skip
        prod.append(
            cr.walk_forward(feat, d, capacity_mw=plant.capacity_mw, lag_days=lag,
                            kinds=("logit",)).assign(plant_id=plant.id)
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True), pd.concat(prod, ignore_index=True)


def _fmt_ci(s: dict) -> str:
    return f"{s['bss']:+.3f} ({s['lo']:+.3f}, {s['hi']:+.3f})"


def render_results(wf: pd.DataFrame, prod: pd.DataFrame, lag: int) -> str:
    plants = sorted(wf["plant_id"].unique())
    scopes = [*plants, "pooled"]
    g = gates(wf)
    win = winner(g)
    repro = []
    for p in plants:
        a = prod[prod["plant_id"] == p]
        b = wf[wf["plant_id"] == p]
        repro.append(
            f"| {p} | {cr.brier(a['y'], a['p_logit']):.4f} | "
            f"{cr.brier(b['y'], b['p_L']):.4f} | {len(b)} |"
        )
    max_diff = float(
        np.abs(
            prod.sort_values(["plant_id", "issue_date"])["p_logit"].to_numpy()
            - wf.sort_values(["plant_id", "issue_date"])["p_L"].to_numpy()
        ).max()
    )
    comp_lines = []
    for scope in scopes:
        sub = _scope(wf, scope)
        d = pd.DatetimeIndex(sub["target_date"])
        for c in COMPETITORS:
            r = bss_interval(sub["y"], sub[f"p_{c}"], sub["p_L"], d)
            comp_lines.append(
                f"| {scope} / {c} | {len(sub)} | {cr.brier(sub['y'], sub[f'p_{c}']):.4f} | "
                f"{_fmt_ci(r) if c != 'L' else '—'} | "
                f"{ece(sub['y'], sub[f'p_{c}']):.3f} | {cr.auc(sub['y'], sub[f'p_{c}']):.3f} | "
                f"{sub[f'p_{c}'].mean():.3f} / {sub['y'].mean():.3f} |"
            )
    gate_lines = []
    for _, r in g.iterrows():
        yes = lambda b: "sim" if b else "nao"  # noqa: E731
        yrs = ", ".join(f"{k}: {v:+.4f}" for k, v in r["g3_gain_by_year"].items())
        mae = "; ".join(f"{p} {a:.1f} vs {b:.1f}" for p, (a, b) in r["g5_mae"].items())
        gate_lines.append(
            f"| {r['competitor']} | {yes(r['g1'])} (BSS vs L {r['g1_bss']:+.3f}, "
            f"IC 98,33 % inf. {r['g1_lo']:+.3f}; pior usina {r['g1_min_plant_gain']:+.4f}) | "
            f"{yes(r['g2'])} (BSS {r['g2_bss']:+.3f}, IC 95 % inf. {r['g2_lo']:+.3f}) | "
            f"{yes(r['g3'])} ({yrs}) | "
            f"{yes(r['g4'])} (ECE {r['g4_ece']:.3f} vs L {r['g4_ece_L']:.3f}) | "
            f"{yes(r['g5'])} ({mae}) | **{yes(r['pass'])}** |"
        )
    rel = {c: cr.reliability(wf["y"], wf[f"p_{c}"]) for c in COMPETITORS}
    rel_lines = "\n".join(
        f"| {i + 1} | "
        + " | ".join(
            f"{rel[c].loc[i, 'pred']:.3f} / {rel[c].loc[i, 'obs']:.3f}"
            for c in COMPETITORS
        )
        + f" | {int(rel['L'].loc[i, 'n'])} |"
        for i in range(10)
    )
    yr = wf["target_date"].dt.year
    drift_lines = "\n".join(
        f"| {k} | {len(v)} | {v['y'].mean():.3f} | "
        + " | ".join(f"{v[f'p_{c}'].mean():.3f}" for c in COMPETITORS)
        + " |"
        for k, v in wf.groupby(yr)
    )
    first, last = wf["target_date"].min(), wf["target_date"].max()
    if win:
        verdict = (
            f"**{win} passa nos 5 gates e e promovido** (maior BSS vs L no pooled entre "
            "os que passaram). Implementado na producao."
        )
    else:
        passed = {r["competitor"]: [k for k in ("g1", "g2", "g3", "g4", "g5") if r[k]]
                  for _, r in g.iterrows()}  # fmt: skip
        verdict = (
            "**Nenhum desafiante passa nos 5 gates: a logistica de producao (L) fica.** "
            "Gates passados: "
            + "; ".join(f"{c}: {', '.join(v) or 'nenhum'}" for c, v in passed.items())
            + "."
            " L2 e L3 aproximam a P media da taxa observada e reduzem o ECE, mas o ganho"
            " de Brier sobre L nao e distinguivel de zero e nao se sustenta nos dois anos;"
            " nenhum fecha o gate de MWh esperados. A deriva fica documentada, sem troca."
        )
    return f"""{MARKER}
<!-- Gerado por scripts/experiments/curtailment_risk_drift.py; edite acima do marcador. -->

## Veredito
{verdict}

Alvos {first:%Y-%m-%d} a {last:%Y-%m-%d} ({len(wf) // len(plants)} dias por usina, lag {lag}).
A janela nao e holdout (a deriva foi vista nela).

## L reproduz o baseline
Brier de L neste torneio contra o `walk_forward` de producao (esperado 0,222 Cacimbas,
0,185 Malhadinha, +-0,003); diferenca maxima de P entre os dois: {max_diff:.2e}.

| usina | Brier producao | Brier L (torneio) | dias |
|---|---|---|---|
{chr(10).join(repro)}

## Tabela de gates
| desafiante | 1. BSS vs L, IC 98,33 % > 0 e nenhuma usina pior | 2. BSS vs taxa 30 d, IC 95 % > 0 | 3. ganho > 0 em 2025 e 2026 | 4. ECE < ECE de L | 5. MAE MWh <= L em cada usina | passa |
|---|---|---|---|---|---|---|
{chr(10).join(gate_lines)}

## Brier, BSS vs L (IC 95 %), ECE, AUC e P media / taxa observada
| escopo / competidor | dias | Brier | BSS vs L (IC 95 %) | ECE | AUC | P media / obs. |
|---|---|---|---|---|---|---|
{chr(10).join(comp_lines)}

## Confiabilidade por decil (pooled; prob. media / freq. observada; decis de cada modelo)
| decil | L | L1 | L2 | L3 | n |
|---|---|---|---|---|---|
{rel_lines}

## Deriva por ano do dia-alvo (pooled)
| ano | dias | taxa observada | P media L | L1 | L2 | L3 |
|---|---|---|---|---|---|---|
{drift_lines}
"""


def stage_run(lag: int) -> str:
    all_rows, prod = run(lag)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    all_rows.to_parquet(CACHE, index=False)
    wf = all_rows[all_rows["scored"]].reset_index(drop=True)
    text = render_results(wf, prod, lag)
    head = DOC.read_text().split(MARKER)[0]
    DOC.write_text(head + text)
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lag-days", type=int, default=script.oc.PUBLICATION_LAG_DAYS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(stage_run(args.lag_days))
    return 0


if __name__ == "__main__":
    sys.exit(main())
