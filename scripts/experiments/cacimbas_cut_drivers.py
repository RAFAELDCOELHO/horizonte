#!/usr/bin/env python
"""H73: does NE solar (or wind) level go with the ONS constrained-off of a wind plant?

Descriptive, development period 2025-01-01..2026-10-12, no verdict and no promotion
p-value. For each hour 06h-17h the plant has a cut (hourly constrained-off > 1 % of
capacity) or not; the NE level (solar, wind) is cut in terciles within the hour (and
within hour x calendar month as a season control). Effects are hour-standardised
P(cut | tercile) ratios, hour-factor logistics and a week-blocked cross-validation,
with 95 % intervals from a bootstrap of 7-day blocks. Only local caches are read: the
ONS ``restricao_coff`` CSVs, ``ons_hourly.parquet`` and the D+1 backtest frames.

    PYTHONPATH=src:scripts python scripts/experiments/cacimbas_cut_drivers.py
        [--plant cacimbas --plant malhadinha] [--out docs/results/cacimbas_cut_drivers.md]
        [--boot 1000] [--no-write]
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import logging
import warnings
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from data.holidays_br import holiday_features
from data.plants import load_plants
from data.sources import ons_curtailment as oc

logger = logging.getLogger("cacimbas_cut_drivers")
ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "docs" / "results" / "cacimbas_cut_drivers.md"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12")
HOURS = list(range(6, 18))
CUT_FRAC = 0.01  # "with cut" = hourly cut > 1 % of capacity (pit_by_cut_state, ons_compare)
BLOCK = 7  # days per bootstrap block
LEVELS = ["sol", "solf", "solp", "swn", "eol", "eolf", "eolp", "wsn"]
HEADER = "Descritivo, período de desenvolvimento 2025-01-01..2026-10-12, sem veredito nem p-valor de promoção."
TARGETS = [
    ("all", "qualquer motivo"),
    ("ene", "ENE energético"),
    ("cnf", "CNF configuração/confiabilidade"),
    ("rel", "REL elétrico"),
]


# ----------------------------------------------------------------- formatting
def num(v: float, dec: int = 2, sign: bool = False) -> str:
    if not np.isfinite(v):
        return "n/d"
    return f"{v:+.{dec}f}".replace(".", ",") if sign else f"{v:.{dec}f}".replace(".", ",")


def pct(v: float) -> str:
    return "n/d" if not np.isfinite(v) else num(100 * v, 1) + "%"


def ci_str(t: tuple[float, float], dec: int = 2, mult: float = 1.0) -> str:
    if not np.all(np.isfinite(t)):
        return "[n/d]"
    return f"[{num(mult * t[0], dec)}; {num(mult * t[1], dec)}]"


def pct_ci(t: tuple[float, float]) -> str:
    return ci_str(t, 1, 100.0)


# ----------------------------------------------------------------- levels and blocks
def tercile(rank_pct: pd.Series) -> pd.Series:
    """0, 1, 2 from a (0, 1] rank percentile."""
    return np.minimum(np.ceil(rank_pct * 3) - 1, 2)


def add_levels(d: pd.DataFrame, levels: Sequence[str] = LEVELS) -> pd.DataFrame:
    """Per level ``v``: ``v_t`` tercile within hour, ``v_tm`` tercile within hour x
    calendar month (season control), ``v_z`` z-score within hour. Needs ``hour``,
    ``month`` and the level columns; NaN levels stay NaN."""
    d = d.copy()
    for v in levels:
        for suffix in ("t", "tm", "z"):
            d[f"{v}_{suffix}"] = np.nan
        ok = d[v].notna()
        if not ok.any():
            continue
        by_hour = d.loc[ok].groupby("hour")[v]
        d.loc[ok, f"{v}_t"] = tercile(by_hour.rank(pct=True, method="first"))
        d.loc[ok, f"{v}_z"] = (d.loc[ok, v] - by_hour.transform("mean")) / by_hour.transform("std")
        by_cell = d.loc[ok].groupby(["hour", "month"])[v]
        d.loc[ok, f"{v}_tm"] = tercile(by_cell.rank(pct=True, method="first"))
    return d


def add_blocks(d: pd.DataFrame, block: int = BLOCK) -> pd.DataFrame:
    """``blk``: consecutive-calendar-day block id (``block`` days each) from ``day``."""
    d = d.copy()
    order = {k: i for i, k in enumerate(sorted(d["day"].unique()))}
    d["blk"] = d["day"].map(order) // block
    return d


def resample_rows(blk: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Positional row indices of a whole-block bootstrap resample (blocks drawn with
    replacement; every row of a drawn block comes along)."""
    ids = np.unique(blk)
    where = {b: np.flatnonzero(blk == b) for b in ids}
    pick = rng.choice(ids, size=len(ids), replace=True)
    return np.concatenate([where[b] for b in pick])


def ci(vals: np.ndarray | Sequence[float]) -> tuple[float, float]:
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    if len(a) < 20:
        return (np.nan, np.nan)
    lo, hi = np.percentile(a, [2.5, 97.5])
    return (float(lo), float(hi))


# ----------------------------------------------------------------- estimators
def hour_cells(df: pd.DataFrame, tcol: str, tgt: str) -> pd.DataFrame:
    """P(cut) per hour (rows 06-17) x tercile (columns 0, 1, 2)."""
    m = df[df[tcol].notna()]
    return m.groupby(["hour", m[tcol].astype(int)])[tgt].mean().unstack().reindex(index=HOURS, columns=[0, 1, 2])


def std_probs(df: pd.DataFrame, tcol: str, tgt: str, hours: Sequence[int]) -> np.ndarray:
    """Hour-standardised P(cut | tercile) [T1, T2, T3]: each hour weighs its share of rows."""
    hours = list(hours)
    m = df[df[tcol].notna() & df["hour"].isin(hours)]
    p = m.groupby(["hour", m[tcol].astype(int)])[tgt].mean().unstack().reindex(index=hours, columns=[0, 1, 2])
    w = m.groupby("hour").size().reindex(hours).fillna(0).to_numpy(float)
    w = w / w.sum()
    return np.nansum(p.to_numpy() * w[:, None], axis=0)


def pooled(
    df: pd.DataFrame,
    tcol: str,
    tgt: str,
    hours: Sequence[int],
    rng: np.random.Generator,
    n_boot: int,
):
    """Point estimate [T1, T2, T3], ``sims`` (n_boot, 3), T3-T1 difference and T3/T1 ratio draws."""
    m = df[df[tcol].notna()].reset_index(drop=True)
    p0 = std_probs(m, tcol, tgt, hours)
    blk = m["blk"].to_numpy()
    sims = np.array([std_probs(m.iloc[resample_rows(blk, rng)], tcol, tgt, hours) for _ in range(n_boot)])
    dif = sims[:, 2] - sims[:, 0]
    rat = np.divide(sims[:, 2], sims[:, 0], out=np.full(n_boot, np.nan), where=sims[:, 0] > 0)
    return p0, sims, dif, rat


def design(df: pd.DataFrame, feats: Sequence[str], month: bool = False) -> np.ndarray:
    """Hour dummies (carry the intercept), optional month dummies (first dropped), features."""
    parts = [pd.get_dummies(pd.Categorical(df["hour"], categories=HOURS), dtype=float)]
    if month:
        parts.append(pd.get_dummies(pd.Categorical(df["month"], categories=range(1, 13)), dtype=float).iloc[:, 1:])
    if feats:
        parts.append(df[list(feats)].astype(float))
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1).to_numpy()


def fit_logit(df: pd.DataFrame, tgt: str, feats: Sequence[str], month: bool = False):
    x = design(df, feats, month)
    m = LogisticRegression(C=np.inf, max_iter=2000, fit_intercept=False)
    m.fit(x, df[tgt].astype(int).to_numpy())
    return m, x


def ame(m: LogisticRegression, x: np.ndarray, col: int) -> float:
    """Average change of P(cut) for +1 in column ``col``."""
    x1 = x.copy()
    x1[:, col] += 1.0
    return float(np.mean(m.predict_proba(x1)[:, 1] - m.predict_proba(x)[:, 1]))


def logit_boot(df: pd.DataFrame, tgt: str, feats: Sequence[str], month: bool, rng: np.random.Generator, n_boot: int):
    """OR per SD and AME for each feat, with block-bootstrap intervals; and the n used."""
    ok = df.dropna(subset=list(feats)).reset_index(drop=True)
    k = len(feats)
    m0, x0 = fit_logit(ok, tgt, feats, month)
    cols = [x0.shape[1] - k + i for i in range(k)]
    or0 = np.exp(m0.coef_[0][cols])
    ame0 = [ame(m0, x0, c) for c in cols]
    blk = ok["blk"].to_numpy()
    ors, ames = [], []
    for _ in range(n_boot):
        s = ok.iloc[resample_rows(blk, rng)].reset_index(drop=True)
        m, x = fit_logit(s, tgt, feats, month)
        ors.append(np.exp(m.coef_[0][cols]))
        ames.append([ame(m, x, c) for c in cols])
    ors_a, ames_a = np.array(ors), np.array(ames)
    out = [
        {"feat": f, "OR": float(or0[i]), "OR_ci": ci(ors_a[:, i]), "AME": ame0[i], "AME_ci": ci(ames_a[:, i])}
        for i, f in enumerate(feats)
    ]
    return out, len(ok)


def cv_scores(df: pd.DataFrame, feats: Sequence[str], rng: np.random.Generator, folds: int = 10):
    """Out-of-sample (whole 7-day blocks held out) log-loss and AUC of hour + feats."""
    d = df.reset_index(drop=True).copy()
    ids = rng.permutation(np.unique(d["blk"].to_numpy()))
    d["fold"] = d["blk"].map({b: i % folds for i, b in enumerate(ids)})
    pred = np.zeros(len(d))
    for f in range(folds):
        tr, te = d[d["fold"] != f], d[d["fold"] == f]
        if te.empty:
            continue
        m = LogisticRegression(C=np.inf, max_iter=2000, fit_intercept=False).fit(design(tr, feats), tr["all"].astype(int))
        pred[te.index] = m.predict_proba(design(te, feats))[:, 1]
    yt = d["all"].astype(int)
    return float(log_loss(yt, pred)), float(roc_auc_score(yt, pred))


# ----------------------------------------------------------------- data
def load_frame(plant_id: str, root: Path = ROOT) -> tuple[pd.DataFrame, object]:
    """Hourly frame 06-17 h of the dev window: cut flags of ``plant_id`` and NE levels."""
    plant = load_plants(root / "config" / "plants.toml", ids=[plant_id])[0]
    if plant.tech != "eol":
        raise SystemExit(f"{plant_id} is not a wind plant")
    cap = plant.capacity_mw
    months = list(pd.period_range("2024-12", "2026-10", freq="M"))
    raw = root / "data" / "raw" / "ons_curtailment"
    half = oc.load_plant_halfhourly([plant], raw, months).set_index("timestamp")
    reasons = {"cut_ene_mw": "ene", "cut_cnf_mw": "cnf", "cut_rel_mw": "rel"}
    half["all"] = half[list(reasons)].sum(axis=1) + half["cut_other_mw"]
    hh = half[[*reasons, "all"]].rename(columns=reasons)
    g = hh.groupby(hh.index.floor("h"))
    cut_h = g.mean()[g.size() == 2]  # hours with both half hours only
    y = pd.DataFrame({k: cut_h[k] > CUT_FRAC * cap for k in ["all", "ene", "cnf", "rel"]})
    y["any"] = cut_h["all"] > 0

    ons = pd.read_parquet(root / "data" / "operational" / "ons_hourly.parquet").set_index("timestamp")
    x = pd.DataFrame({"sol": ons["ne_sol"], "eol": ons["ne_eol"]})
    for tech, name in (("sol", "solp"), ("eol", "eolp")):  # potential = generation + cut
        x[name] = oc.load_hourly(tech, raw, months)["potential_mw"]
    frames = {}
    for tech in ("sol", "eol"):
        p = pd.read_parquet(root / "data" / "processed" / f"operational_d1_preds_{tech}_b.parquet")
        frames[tech] = p.set_index("target_time")
        x[f"{tech}f"] = frames[tech]["q0.5"]  # model D+1 median (MW)
    # NWP (GFS of the day before; no feedback from curtailment)
    x["swn"] = frames["sol"][[f"nwp_shortwave_radiation_{k}" for k in ("juazeiro", "petrolina", "caetite")]].mean(axis=1)
    x["wsn"] = frames["eol"][[f"nwp_wind_speed_100m_{k}" for k in ("fortaleza", "mossoro", "caetite")]].mean(axis=1)

    d = y.join(x, how="inner")
    wall = d.index.tz_localize(None)
    d = d[(wall >= START) & (wall < END + pd.Timedelta(days=1))].copy()
    d["hour"] = d.index.hour
    d["day"] = d.index.tz_localize(None).normalize()
    d["month"] = d.index.month
    d = d[d["hour"].isin(HOURS)].copy()
    hol = holiday_features(pd.DatetimeIndex(d["day"].unique()), uf=plant.uf)
    off = (hol.iloc[:, 0].astype(bool) | (hol.index.dayofweek >= 5)).astype(int)
    d["dayoff"] = d["day"].map(off)
    return add_blocks(add_levels(d)), plant


# ----------------------------------------------------------------- report
def header(today: str) -> list[str]:
    return [
        "# Corte da Cacimbas e da Malhadinha × nível de sol e de vento do NE (H73)",
        "",
        f"Gerado por `scripts/experiments/cacimbas_cut_drivers.py` em {today}. **{HEADER}** "
        "Associação, não causa; nada vai para a produção.",
        "",
        "**Por que o sol realizado e a previsão de sol do modelo não servem aqui.** A geração solar realizada do NE (`ne_sol`) é "
        "líquida do corte solar do próprio ONS, e esse corte sobe nos mesmos dias em que o subsistema satura e corta a eólica; "
        "então o sol realizado aparece mecanicamente *negativo* contra o corte da eólica. A previsão D+1 do modelo "
        "(`operational_d1_preds_sol_b`) herda o mesmo viés pelas defasagens do realizado (`last_obs`, `same_hour_d1`, `same_hour_d7`). "
        "O potencial (geração + corte da frota) inverte o sinal pelo mesmo motivo. A medida limpa é a **radiação de onda curta do "
        "NWP (GFS) da véspera**, média de Juazeiro, Petrolina e Caetité (`swn`), e o vento a 100 m do NWP em Fortaleza, Mossoró e "
        "Caetité (`wsn`): meteorologia pura, sem realimentação do corte. As frases candidatas usam só essas duas.",
        "",
        "**Limitações.**",
        "",
        "* O corte realizado não é conhecido na emissão: é o desfecho aqui. Só o NWP e a previsão D+1 são sabidos na véspera.",
        "* Correlação não é causa. O corte energético (ENE) depende do balanço do subsistema (geração × carga × intercâmbio) e de restrições de rede locais; sol e vento do NE são proxies de oferta renovável total, nebulosidade e estação. Não há série de carga do NE nem de intercâmbio localmente, então não dá para separar.",
        "* O realizado é líquido do corte (acima). As linhas `potencial` (geração + corte, só usinas Tipo I, II-B e II-C, sem geração distribuída) são a alternativa.",
        "* Tercis com limiares da própria amostra (in-sample); cada célula hora × tercil tem cerca de 1/3 dos dias (coluna n mín.). 06h e 17h têm poucos casos e ICs largos.",
        "* Horas autocorrelacionadas dentro do dia e entre dias vizinhos: o bloco de 7 dias cobre isso só em parte. Mudanças de regra ou de rede do ONS em 2025–2026 (regime não estacionário) não são modeladas.",
        "* Período de desenvolvimento, já visto por dezenas de estudos; nada aqui é confirmação. O ONS reprocessa meses antigos: o backtest vê a versão consolidada.",
        "* A previsão D+1 vem do backtest walk-forward local (`operational_d1_preds_{sol,eol}_b.parquet`), não das emissões travadas em `data/forecasts` (poucas semanas).",
        "* O site mostra o produto de risco de corte D+1 já existente (H18), não um número deste estudo.",
        "",
    ]


def _levels_table(d: pd.DataFrame, lv: str, label: str, rng, n_boot: int) -> list[str]:
    tcol = f"{lv}_t"
    m = d[d[tcol].notna()].reset_index(drop=True)
    blk = m["blk"].to_numpy()
    arr = np.stack([hour_cells(m.iloc[resample_rows(blk, rng)], tcol, "all").to_numpy() for _ in range(n_boot)])
    pr = hour_cells(m, tcol, "all")
    nmin = m.groupby(["hour", m[tcol].astype(int)]).size().unstack().min(axis=1)
    out = [f"#### {label}", "", "| hora | n mín./tercil | T1 baixo | T2 médio | T3 alto | T3−T1 (p.p.) | T3/T1 |", "|---|---|---|---|---|---|---|"]
    for i, h in enumerate(HOURS):
        p = pr.loc[h].to_numpy()
        dif = arr[:, i, 2] - arr[:, i, 0]
        rat = np.divide(arr[:, i, 2], arr[:, i, 0], out=np.full(n_boot, np.nan), where=arr[:, i, 0] > 0)
        cells = " | ".join(f"{pct(p[t])} {pct_ci(ci(arr[:, i, t]))}" for t in range(3))
        rt = f"{num(p[2] / p[0])} {ci_str(ci(rat))}" if p[0] > 0 else "n/d (T1 = 0)"
        out.append(f"| {h:02d}h | {int(nmin.get(h, 0))} | {cells} | {num(100 * (p[2] - p[0]), 1, True)} {ci_str(ci(100 * dif), 1)} | {rt} |")
    return [*out, ""]


def _pooled_table(d: pd.DataFrame, title: str, specs: list[tuple[str, str]], rng, n_boot: int) -> list[str]:
    out = [
        f"#### {title}",
        "",
        "P(corte) padronizada por hora (peso = participação de cada hora). T3/T1 = razão de frequência do tercil alto sobre o baixo.",
        "",
        "| nível | horas | n | T1 | T2 | T3 | T3−T1 (p.p.) | T3/T1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, tcol in specs:
        for hl, hrs in (("06–17", HOURS), ("06–11", HOURS[:6]), ("12–17", HOURS[6:])):
            n = int((d[tcol].notna() & d["hour"].isin(hrs)).sum())
            p0, sims, dif, rat = pooled(d, tcol, "all", hrs, rng, n_boot)
            cells = " | ".join(f"{pct(p0[t])} {pct_ci(ci(sims[:, t]))}" for t in range(3))
            r = p0[2] / p0[0] if p0[0] > 0 else np.nan
            out.append(f"| {label} | {hl} | {n} | {cells} | {num(100 * (p0[2] - p0[0]), 1, True)} {ci_str(ci(100 * dif), 1)} | {num(r)} {ci_str(ci(rat))} |")
    return [*out, ""]


MODELS: list[tuple[str, list[str], bool]] = [
    ("M1", ["sol_z"], False),
    ("M2", ["eol_z"], False),
    ("M3", ["sol_z", "eol_z"], False),
    ("M4", ["sol_z", "eol_z", "dayoff"], False),
    ("M5", ["sol_z", "eol_z", "dayoff"], True),
    ("M6 potencial", ["solp_z", "eolp_z"], False),
    ("M7 previsto D+1", ["solf_z", "eolf_z"], False),
    ("M8 previsto D+1", ["solf_z", "eolf_z", "dayoff"], True),
    ("M9 tempo NWP", ["swn_z", "wsn_z"], False),
    ("M10 tempo NWP", ["swn_z", "wsn_z", "dayoff"], True),
]
SOL_KEYS, WIND_KEYS = ("sol_z", "solp_z", "solf_z", "swn_z"), ("eol_z", "eolp_z", "eolf_z", "wsn_z")


def _logit_table(d: pd.DataFrame, rng, n_boot: int) -> list[str]:
    out = [
        "#### Logística: hora como fator + nível normalizado (z dentro da hora)",
        "",
        "`OR` = razão de chances por +1 desvio-padrão do nível dentro da hora. `AME` = variação média de P(corte), em p.p., por +1 DP.",
        "",
        "| modelo | covariáveis | n | OR sol [IC] | AME sol (p.p.) [IC] | OR vento [IC] | AME vento (p.p.) [IC] |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(x):
        if x is None:
            return "—", "—"
        return f"{num(x['OR'])} {ci_str(x['OR_ci'])}", f"{num(100 * x['AME'], 1, True)} {ci_str(x['AME_ci'], 1, 100.0)}"

    for name, feats, month in MODELS:
        r, n = logit_boot(d, "all", feats, month, rng, n_boot // 2)
        row = {x["feat"]: x for x in r}
        s = next((row[k] for k in SOL_KEYS if k in row), None)
        e = next((row[k] for k in WIND_KEYS if k in row), None)
        cs, ce = cell(s), cell(e)
        cov = "hora" + (" + mês" if month else "") + " + " + " + ".join(feats)
        out.append(f"| {name} | {cov} | {n} | {cs[0]} | {cs[1]} | {ce[0]} | {ce[1]} |")
    return [*out, ""]


def _cv_table(d: pd.DataFrame, rng) -> list[str]:
    out = [
        "#### Informação além da hora (validação cruzada por blocos de 7 dias, 10 dobras)",
        "",
        "Log-loss e AUC fora da amostra (blocos inteiros ficam fora do ajuste). Mede só associação preditiva.",
        "",
        "| modelo | log-loss | AUC |",
        "|---|---|---|",
    ]
    dcv = d.dropna(subset=["sol_z", "eol_z", "solf_z", "eolf_z", "swn_z", "wsn_z"]).reset_index(drop=True)
    for name, feats in [
        ("só hora", []),
        ("hora + sol realizado", ["sol_z"]),
        ("hora + eólica NE realizada", ["eol_z"]),
        ("hora + sol + eólica realizados", ["sol_z", "eol_z"]),
        ("hora + sol previsto D+1", ["solf_z"]),
        ("hora + eólica prevista D+1", ["eolf_z"]),
        ("hora + sol NWP", ["swn_z"]),
        ("hora + vento NWP", ["wsn_z"]),
        ("hora + sol + vento NWP", ["swn_z", "wsn_z"]),
    ]:
        ll, auc = cv_scores(dcv, feats, rng)
        out.append(f"| {name} | {num(ll, 4)} | {num(auc, 3)} |")
    return [*out, ""]


def _reason_tables(d: pd.DataFrame, rng, n_boot: int) -> list[str]:
    out = [
        "#### Por motivo do corte (> 1 % da capacidade)",
        "",
        "Logística hora + `sol_z` + `eol_z` (realizado), 06–17h:",
        "",
        "| motivo | taxa | OR sol [IC] | AME sol (p.p.) | OR eólica NE [IC] | AME eólica NE (p.p.) |",
        "|---|---|---|---|---|---|",
    ]
    for tgt, tl in TARGETS:
        (s, e), _ = logit_boot(d, tgt, ["sol_z", "eol_z"], False, rng, n_boot // 2)
        out.append(
            f"| {tl} | {pct(d[tgt].mean())} | {num(s['OR'])} {ci_str(s['OR_ci'])} | {num(100 * s['AME'], 1, True)} {ci_str(s['AME_ci'], 1, 100.0)} "
            f"| {num(e['OR'])} {ci_str(e['OR_ci'])} | {num(100 * e['AME'], 1, True)} {ci_str(e['AME_ci'], 1, 100.0)} |"
        )
    cols = [("sol real", "sol_t"), ("sol prev. D+1", "solf_t"), ("sol NWP", "swn_t"), ("eólica real", "eol_t"), ("eólica prev. D+1", "eolf_t"), ("vento NWP", "wsn_t")]
    out += ["", "T3/T1 padronizado por hora (06–17), por motivo:", "", "| motivo | " + " | ".join(f"{c} [IC]" for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for tgt, tl in TARGETS:
        cells = []
        for _, tc in cols:
            p0, _, _, rat = pooled(d, tc, tgt, HOURS, rng, n_boot)
            cells.append(f"{num(p0[2] / p0[0])} {ci_str(ci(rat))}" if p0[0] > 0 else "n/d")
        out.append(f"| {tl} | " + " | ".join(cells) + " |")
    return [*out, ""]


def sentence(name: str, p0: np.ndarray, rci: tuple[float, float], what: str, strong: str, weak: str, ctl: str) -> str:
    """Candidate site sentence for one level: more frequent, less frequent, or no clear link."""
    r, (lo, hi) = p0[2] / p0[0], rci
    if lo > 1:
        return f"Nas horas de 06h a 17h em que {what} indicava {strong}, o corte da {name} foi {num(r, 1)}× mais frequente que nas de {weak} (IC 95 % {num(lo, 1)}–{num(hi, 1)}; {num(100 * p0[2], 0)}% contra {num(100 * p0[0], 0)}% das horas), já descontada {ctl}."
    if hi < 1:
        return f"Nas horas de 06h a 17h em que {what} indicava {strong}, o corte da {name} foi menos frequente que nas de {weak} ({num(r)}×, IC 95 % {num(lo)}–{num(hi)}; {num(100 * p0[2], 0)}% contra {num(100 * p0[0], 0)}% das horas), já descontada {ctl}."
    return f"Não há associação clara entre {what} e o corte da {name}, descontada {ctl}: razão alto/baixo {num(r)}× (IC 95 % {num(lo)}–{num(hi)})."


def _sentences(d: pd.DataFrame, name: str, rng, n_boot: int) -> list[str]:
    ctl = "a hora do dia e a estação (mês do ano)"
    keys = [
        ("swn_tm", "a radiação NWP prevista na véspera", "sol forte", "sol fraco"),
        ("wsn_tm", "o vento NWP previsto na véspera", "vento forte", "vento fraco"),
    ]
    out = ["#### Frases candidatas (associação, não causa; tercil dentro de hora × mês, 06–17h)", ""]
    for tc, what, strong, weak in keys:
        p0, _, _, rat = pooled(d, tc, "all", HOURS, rng, n_boot)
        out += [f"* {sentence(name, p0, ci(rat), what, strong, weak, ctl)}", ""]
    p0, _, _, rat = pooled(d, "swn_t", "all", HOURS, rng, n_boot)
    out += [
        f"Sem o controle de mês (só a hora; mistura estação com tempo), a radiação NWP dá {num(p0[2] / p0[0])}× {ci_str(ci(rat))} ({pct(p0[2])} contra {pct(p0[0])}).",
        "",
    ]
    return out


def render_plant(d: pd.DataFrame, name: str, cap: float, uf: str, rng: np.random.Generator, n_boot: int, full: bool = True) -> list[str]:
    """One plant's section (headings level 2/3/4). ``full`` adds the per-hour tables of
    the realized and model levels; the compact form keeps the NWP hours."""
    n_days = d["day"].nunique()
    rate = ", ".join(f"{k.upper()} {pct(d[k].mean())}" for k in ("ene", "cnf", "rel"))
    out = [
        f"## {name}",
        "",
        f"{name} ({uf}, {num(cap, 1)} MW). Horas 06h–17h (UTC-3): {len(d)} horas em {n_days} dias. Com corte = corte horário (média das duas meias horas do `restricao_coff_eolica` do ONS, via `data.sources.ons_curtailment`) acima de {num(100 * CUT_FRAC, 0)} % da capacidade: {pct(d['all'].mean())} das horas (qualquer corte > 0 MW: {pct(d['any'].mean())}). Por motivo: {rate}; os motivos não se excluem. "
        f"Dia de folga = fim de semana ou feriado nacional/estadual de {uf} (`data.holidays_br`). IC 95 %: bootstrap de blocos de {BLOCK} dias consecutivos ({n_boot} réplicas, {n_boot // 2} nas logísticas), percentis 2,5–97,5.",
        "",
        "### Por hora: P(corte | hora, tercil do nível)",
        "",
    ]
    if full:
        out += _levels_table(d, "sol", "NE solar realizado (`ne_sol`; contaminado pelo corte solar)", rng, n_boot)
        out += _levels_table(d, "solf", "NE solar previsto D+1 do modelo (`solf`; contaminado pelas defasagens)", rng, n_boot)
        out += _levels_table(d, "eol", "NE eólica realizada (`ne_eol`)", rng, n_boot)
        out += _levels_table(d, "eolf", "NE eólica prevista D+1 (`eolf`)", rng, n_boot)
    out += _levels_table(d, "swn", "Radiação NWP prevista na véspera (sol meteorológico limpo)", rng, n_boot)
    out += _levels_table(d, "wsn", "Vento NWP a 100 m previsto na véspera", rng, n_boot)
    out += ["### Efeito agregado depois de controlar a hora", ""]
    out += _pooled_table(
        d,
        "Tercil dentro da hora",
        [("sol realizado", "sol_t"), ("sol potencial", "solp_t"), ("sol previsto D+1 (modelo)", "solf_t"), ("sol NWP (radiação)", "swn_t"),
         ("eólica NE realizada", "eol_t"), ("eólica NE potencial", "eolp_t"), ("eólica NE prevista D+1", "eolf_t"), ("vento NWP 100 m", "wsn_t")],
        rng, n_boot,
    )
    out += _pooled_table(
        d,
        "Controle de estação: tercil dentro de hora × mês do ano",
        [("sol realizado", "sol_tm"), ("sol previsto D+1 (modelo)", "solf_tm"), ("sol NWP (radiação)", "swn_tm"),
         ("eólica NE realizada", "eol_tm"), ("eólica NE prevista D+1", "eolf_tm"), ("vento NWP 100 m", "wsn_tm")],
        rng, n_boot,
    )
    out += _logit_table(d, rng, n_boot) + _cv_table(d, rng) + _reason_tables(d, rng, n_boot)
    p0, _, _, rat = pooled(d, "swn_t", "any", HOURS, rng, n_boot)
    q0, _, _, rat_w = pooled(d, "wsn_t", "any", HOURS, rng, n_boot)
    out += [
        "#### Sensibilidade: qualquer corte > 0 MW (T3/T1 padronizado, 06–17h, tercil dentro da hora)",
        "",
        f"* Radiação NWP: {num(p0[2] / p0[0])} {ci_str(ci(rat))} ({pct(p0[2])} contra {pct(p0[0])}).",
        f"* Vento NWP: {num(q0[2] / q0[0])} {ci_str(ci(rat_w))} ({pct(q0[2])} contra {pct(q0[0])}).",
        "",
    ]
    return out + _sentences(d, name, rng, n_boot)


def build_report(plants: Sequence[str], n_boot: int, root: Path = ROOT, seed: int = 0) -> str:
    lines = header(date.today().isoformat())
    for i, pid in enumerate(plants):
        d, plant = load_frame(pid, root)
        rng = np.random.default_rng(seed)
        logger.info("%s: %d hours", pid, len(d))
        lines += render_plant(d, plant.id.capitalize(), plant.capacity_mw, plant.uf, rng, n_boot, full=i == 0)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--plant", action="append", help="plant id in config/plants.toml (repeat; default cacimbas)")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    parser.add_argument("--no-write", action="store_true", help="print instead of writing the doc")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = build_report(args.plant or ["cacimbas"], args.boot)
    if args.no_write:
        print(text)
    else:
        args.out.write_text(text, encoding="utf-8")
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
