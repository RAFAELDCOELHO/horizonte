#!/usr/bin/env python
"""Why the NE wind median (q50) is high and growing, and a cut-split correction of it.

Descriptive study, no verdict and no pre-registration: docs/results/ne_median_bias.md.
Local caches only (every socket is refused); no refit, no Open-Meteo.

* ``--stage decompose``: the served q50 of production against the realized ``y`` and the
  ONS potential ``T = y + cut`` (``RESTRICAO_COFF_EOLICA``), by year, same months, month,
  target hour, forecast level, realized and ex-ante cut state, with 95 % moving-block
  bootstrap CIs (7 days); the constant-scale seed of H66 (``ne_scale_const``) splits the
  part of the level that the rolling ``scale`` adds.
* ``--stage evaluate``: production (P), ``ne_bias`` (B), ``ne_bias_hl`` (H), the
  candidate C (``cut_split_correct``), its placebo Cp and the lag-1 variant C1, all with
  the production conformal replayed on the corrected residuals; beta of C chosen on the
  2025 issue days, holdout 2026-01-01..2026-10-11.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ne_median_bias.py
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S_SEED = ROOT / "data/processed/ne_scale_const/ne_eol.parquet"  # H66 walk-forward seed
P_CACHE = ROOT / "data/processed/operational_d1_preds_eol_b_mnwp.parquet"  # its `scale`
KEYS = ["issue_date", "hour"]
TRAIN = ("2025-01-01", "2025-12-31")  # issue days where beta is chosen
HOLDOUT = "2026-01-01"  # first issue day the choice never saw
BETA_GRID = (0.25, 0.5, 0.75, 1.0)
LONG_DAYS, SHORT_DAYS, LAG, BLOCK, PLACEBO_OFFSET = 60, 7, 2, 6, 28
CUT_FRAC = 0.01  # cut state threshold, as standard_metrics / ons_compare


# --------------------------------------------------------------------------- #
# The candidate correction
# --------------------------------------------------------------------------- #


def _window_sums(
    values: np.ndarray, lag: int, days: int, offset: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Per row i (issue day D) the NaN-skipping sum and count of rows (issue days)
    i-lag-offset-days .. i-lag-offset-1, column by column: the issue day D-lag-1 has the
    target day D-lag, the newest one read."""
    ok = np.isfinite(values)
    zero = np.zeros((1, values.shape[1]))
    s = np.vstack([zero, np.cumsum(np.where(ok, values, 0.0), axis=0)])
    c = np.vstack([zero, np.cumsum(ok, axis=0)])
    i = np.arange(len(values))
    hi = np.clip(i - lag - offset, 0, len(values))
    lo = np.clip(i - lag - offset - days, 0, len(values))
    return s[hi] - s[lo], c[hi] - c[lo]


def cut_split_correct(
    preds: pd.DataFrame,
    capacity: float,
    *,
    beta: float,
    long_days: int = LONG_DAYS,
    short_days: int = SHORT_DAYS,
    lag: int = LAG,
    block: int = BLOCK,
    offset: int = 0,
) -> pd.DataFrame:
    """Shift q10/q50/q90 by ``-beta * (a + c)``, the two terms of
    ``q50 - y = (q50 - T) + cut`` (``T = y + cut``, the ONS potential) forecast apart.

    ``preds``: one row per (issue day, target hour), ``issue_date, hour, y, cut, q0.1,
    q0.5, q0.9`` (``y``/``cut`` NaN where not observed). The newest target day read at
    issue day D is D-lag, the forecast of issue day D-lag-1 (lag 1: the y of D-1, what
    production's ``ne_bias`` reads; lag 2: the cut of D-2, never the ONS monthly file of
    D-1). ``a``: mean of ``q0.5 - y - cut`` over the ``long_days`` issue days up to
    D-lag-1, pooled over the row's ``block`` target hours (the stable level). ``c``: mean
    ``cut`` at the row's target hour over the ``short_days`` issue days up to
    D-lag-1-offset (the recent cut regime; ``offset`` > 0 is the placebo). A term
    without data is 0. Quantiles clipped to [0, capacity] and kept ordered; the result is
    sorted by (issue day, hour) and keeps ``preds``' index.

    With ``long_days == short_days``, ``block == 1``, ``offset == 0`` and ``y``, ``cut``
    observed on the same rows this is ``recent_bias_correct(k=long_days, beta,
    offset=lag - 1)`` (the identity above sums back to ``q50 - y``).
    """
    if 24 % block:
        raise ValueError(f"block must divide 24, got {block}")
    out = preds.sort_values(KEYS)  # keeps the caller's index
    issue = pd.DatetimeIndex(pd.to_datetime(out["issue_date"]))
    days = pd.date_range(issue.min(), issue.max(), freq="D")
    hour = out["hour"].to_numpy(int)

    def table(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame({"d": issue, "h": hour, "v": values})
        wide = frame.pivot(index="d", columns="h", values="v")
        return wide.reindex(index=days, columns=range(24)).to_numpy(float)

    cut = out["cut"].to_numpy(float)
    gap = out["q0.5"].to_numpy(float) - out["y"].to_numpy(float) - cut
    s, n = _window_sums(table(gap), lag, long_days)
    nb = 24 // block
    s_b = s.reshape(len(days), nb, block).sum(axis=2)
    n_b = n.reshape(len(days), nb, block).sum(axis=2)
    level = np.where(n_b > 0, s_b / np.maximum(n_b, 1), 0.0)
    s_c, n_c = _window_sums(table(cut), lag, short_days, offset)
    recent = np.where(n_c > 0, s_c / np.maximum(n_c, 1), 0.0)
    pos = days.get_indexer(issue)
    shift = -beta * (level[pos, hour // block] + recent[pos, hour])
    cols = ["q0.1", "q0.5", "q0.9"]
    moved = np.clip(out[cols].to_numpy(float) + shift[:, None], 0.0, capacity)
    out[cols] = np.sort(moved, axis=1)
    return out


# --------------------------------------------------------------------------- #
# Block bootstrap (moving 7-day blocks, the resampling of standard_metrics/H60)
# --------------------------------------------------------------------------- #


def mean_draws(values, days, *, seed: int = 0) -> tuple[float, np.ndarray | None]:
    """Pooled mean of ``values`` and its block-bootstrap draws (None under 14 days)."""
    from standard_metrics import block_index

    v = np.asarray(values, float)
    codes, uniq = pd.factorize(np.asarray(days), sort=True)
    point = float(v.mean())
    if len(uniq) < 14:
        return point, None
    idx = block_index(len(uniq), seed=seed)
    tot, cnt = np.bincount(codes, weights=v), np.bincount(codes)
    return point, tot[idx].sum(axis=1) / cnt[idx].sum(axis=1)


def ci_text(point: float, draws: np.ndarray | None, fmt: str = "{:.0f}") -> str:
    if draws is None:
        return fmt.format(point) + " (sem IC, < 14 dias)"
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return f"{fmt.format(point)} [{fmt.format(lo)}; {fmt.format(hi)}]"


def mean_ci(values, days, fmt: str = "{:.0f}") -> str:
    return ci_text(*mean_draws(values, days), fmt)


def diff_ci(a, days_a, b, days_b, fmt: str = "{:+.0f}") -> str:
    """mean(b) - mean(a) of two independent periods, independent bootstraps."""
    pa, da = mean_draws(a, days_a, seed=0)
    pb, db = mean_draws(b, days_b, seed=1)
    return ci_text(pb - pa, None if da is None or db is None else db - da, fmt)


def paired_diff_ci(a, b, days, fmt: str = "{:+.3f}") -> str:
    """mean(a - b) on the same rows (paired, one bootstrap)."""
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), days, fmt)


def loss_skill_ci(loss, ref, days) -> str:
    """``1 - mean(loss)/mean(ref)`` in %, positive = ``loss`` better (H66's CRPS skill)."""
    from ne_scale_const import crps_block_skill

    s, lo, hi = crps_block_skill(loss, ref, days)
    return f"{100 * s:+.2f} % [{100 * lo:+.2f}; {100 * hi:+.2f}]"


def rmse_skill_ci(y, pred, ref, days) -> str:
    from models.d1 import block_bootstrap_skill

    s, lo, hi = block_bootstrap_skill(y, pred, ref, days)
    return f"{100 * s:+.2f} % [{100 * lo:+.2f}; {100 * hi:+.2f}]"


# --------------------------------------------------------------------------- #
# Data (local caches only)
# --------------------------------------------------------------------------- #


def load() -> tuple[pd.DataFrame, float]:
    """eval_report's NE wind frame (warm-up, dev, prospective) with SIGA capacity, ONS
    ``prog``/``prev``, the hourly cut, the H66 constant-scale q0.5 and production's
    ``scale``; sorted by (issue day, hour)."""
    import standard_metrics as sm
    from eval_report import specs

    from evaluation.protocol import load_protocol

    sm._forbid_network()  # noqa: SLF001
    spec = next(s for s in specs() if s.id == "ne_eol")
    rows, _dense, _info, frame = sm.series_rows(spec, load_protocol())
    assert len(rows) == len(frame)
    assert np.allclose(rows["y"], frame["y"], equal_nan=True)
    out = frame[
        ["issue_date", "hour", "target_time", "phase", "y", "q0.1", "q0.5", "q0.9"]
    ].copy()
    for col in ("cap", "cut", "prog", "prev"):
        out[col] = rows[col].to_numpy(float)
    out["issue_date"] = pd.to_datetime(out["issue_date"]).astype("datetime64[ns]")
    extra = pd.read_parquet(S_SEED)[["issue_date", "hour", "q0.5"]].rename(
        columns={"q0.5": "s50"}
    )
    extra = extra.merge(
        pd.read_parquet(P_CACHE)[["issue_date", "hour", "scale"]], on=KEYS
    )
    extra["issue_date"] = pd.to_datetime(extra["issue_date"]).astype("datetime64[ns]")
    out = out.merge(extra, on=KEYS, how="left", validate="one_to_one")
    out = out.sort_values(KEYS).reset_index(drop=True)
    out.attrs = {}
    return out, float(spec.capacity)


# --------------------------------------------------------------------------- #
# Stage 1: the decomposition
# --------------------------------------------------------------------------- #


def _rows(data: pd.DataFrame, cap: float) -> pd.DataFrame:
    d = data[data["phase"] != "warmup"].copy()
    d["q50"] = d["q0.5"].clip(0, cap)
    d["e"] = d["q50"] - d["y"]  # positive = forecast above the realized
    d["le"] = (d["y"] <= d["q50"]).astype(float)
    d["T"] = d["y"] + d["cut"]
    tt = pd.DatetimeIndex(d["target_time"])
    d["year"] = np.where(
        d["phase"] == "prospective", "prospectivo", tt.year.astype(str)
    )
    d["month"] = tt.strftime("%Y-%m")
    d["mon"] = tt.month
    d["hblock"] = (d["hour"] // 6).map({0: "00-05", 1: "06-11", 2: "12-17", 3: "18-23"})
    # ex-ante cut state: the same target hour two target days earlier (lag 2)
    wide = d.pivot(index="issue_date", columns="hour", values="cut")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    capw = d.pivot(index="issue_date", columns="hour", values="cap").reindex(wide.index)
    frac = (wide / capw).shift(LAG + 1)  # issue day D-3 has the target day D-2
    lagged = frac.stack(future_stack=True).rename("cut_frac_lag2").reset_index()
    lagged.columns = ["issue_date", "hour", "cut_frac_lag2"]
    d = d.merge(lagged, on=KEYS, how="left")
    d["cut_now"] = np.where(
        d["cut"].isna(),
        "desconhecido",
        np.where(d["cut"] > CUT_FRAC * d["cap"], "com corte", "sem corte"),
    )
    d["cut_ex_ante"] = np.where(
        d["cut_frac_lag2"].isna(),
        "desconhecido",
        np.where(d["cut_frac_lag2"] > CUT_FRAC, "corte em D-2", "sem corte em D-2"),
    )
    return d


def _ci_of(values: pd.Series, days: pd.Series, fmt: str = "{:.0f}") -> str:
    """``mean_ci`` on the rows where ``values`` exists; 'n/d' when none."""
    ok = values.notna().to_numpy()
    return mean_ci(values[ok], days[ok], fmt) if ok.any() else "n/d"


def strata(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Each column on the rows where it exists (y observed; cut, S seed, ONS may lack)."""
    out = {}
    for key, g in d[d["y"].notna()].groupby(by, sort=True):
        days = g["issue_date"]
        out[key] = {
            "n": len(g),
            "dias": g["issue_date"].nunique(),
            "P(y<=q50)": _ci_of(g["le"], days, "{:.3f}"),
            "viés q50-y (MW)": _ci_of(g["e"], days),
            "viés % de y": f"{100 * g['e'].sum() / g['y'].sum():+.1f}",
            "q50-T (MW)": _ci_of(g["q50"] - g["T"], days),
            "corte médio (MW)": f"{g['cut'].mean():.0f}"
            if g["cut"].notna().any()
            else "n/d",
            "P-S, escala (MW)": _ci_of(g["q50"] - g["s50"], days),
            "S-y, escala constante (MW)": _ci_of(g["s50"] - g["y"], days),
            "viés prog ONS (MW)": _ci_of(g["prog"] - g["y"], days),
        }
    t = pd.DataFrame(out).T
    t.index.names = by
    return t


def same_months(d: pd.DataFrame) -> str:
    """2026 minus 2025 on the same target months (Jan..Sep), independent bootstraps;
    the identity q50 - y = (q50 - T) + cut splits the change."""
    a = d[(d["year"] == "2025") & (d["mon"] <= 9)]
    b = d[(d["year"] == "2026") & (d["mon"] <= 9)]
    items: list[tuple[str, Callable[[pd.DataFrame], pd.Series], str]] = [
        ("P(y ≤ q50)", lambda g: g["le"], "{:+.3f}"),
        ("viés q50 − y (MW)", lambda g: g["e"], "{:+.0f}"),
        (
            "  = q50 − T (MW): erro contra o potencial",
            lambda g: g["q50"] - g["T"],
            "{:+.0f}",
        ),
        ("  + corte (MW)", lambda g: g["cut"], "{:+.0f}"),
        ("q50 da escala constante S − y (MW)", lambda g: g["s50"] - g["y"], "{:+.0f}"),
        ("  = S − T (MW)", lambda g: g["s50"] - g["T"], "{:+.0f}"),
        (
            "P − S: o que a escala móvel soma (MW)",
            lambda g: g["q50"] - g["s50"],
            "{:+.0f}",
        ),
        ("viés do `prog` do ONS (MW)", lambda g: g["prog"] - g["y"], "{:+.0f}"),
        ("viés do `prev` do ONS (MW)", lambda g: g["prev"] - g["y"], "{:+.0f}"),
        ("y realizado (MW)", lambda g: g["y"], "{:+.0f}"),
        ("potencial T (MW)", lambda g: g["T"], "{:+.0f}"),
        ("capacidade SIGA (MW)", lambda g: g["cap"], "{:+.0f}"),
        ("`scale` de produção (MW)", lambda g: g["scale"], "{:+.0f}"),
    ]
    lines = [
        "Cada linha nas horas em que a quantidade existe (o `prog`/`prev` do ONS falta em algumas).\n",
        f"| quantidade | jan–set 2025 ({len(a)} h) | jan–set 2026 ({len(b)} h) | 2026 − 2025, IC 95 % |",
        "|---|---|---|---|",
    ]
    for label, f, fmt in items:
        sa, sb = f(a), f(b)
        ka, kb = sa.notna().to_numpy(), sb.notna().to_numpy()
        va, vb = sa.to_numpy(float)[ka], sb.to_numpy(float)[kb]
        diff = diff_ci(va, a["issue_date"][ka], vb, b["issue_date"][kb], fmt)
        lines.append(
            f"| {label} | {fmt.format(va.mean()).lstrip('+')} | {fmt.format(vb.mean()).lstrip('+')} | {diff} |"
        )
    return "\n".join(lines)


def nmae_gap(d: pd.DataFrame) -> pd.DataFrame:
    """NMAE (% of SIGA capacity) of the served q50 and of the ONS ``prog`` by cut state."""
    out = {}
    dev = d[(d["phase"] == "dev") & d["prog"].notna()]
    for key, g in [("todas", dev), *dev.groupby("cut_now")]:
        days = g["issue_date"].to_numpy()
        ours = (g["q50"] - g["y"]).abs() / g["cap"] * 100
        prog = (g["prog"] - g["y"]).abs() / g["cap"] * 100
        out[key] = {
            "n": len(g),
            "NMAE nossa %": f"{ours.mean():.2f}",
            "NMAE prog %": f"{prog.mean():.2f}",
            "nossa − prog (pp)": paired_diff_ci(ours, prog, days, "{:+.2f}"),
            "viés nosso (MW)": mean_ci(g["e"], days),
            "viés prog (MW)": mean_ci(g["prog"] - g["y"], days),
        }
    return pd.DataFrame(out).T


def decompose(data: pd.DataFrame, cap: float) -> str:
    d = _rows(data, cap)
    dev = d[d["phase"] == "dev"]
    lines = [
        f"linhas: dev {len(dev)} h ({dev['issue_date'].nunique()} dias de emissão, "
        f"{dev['issue_date'].min().date()}..{dev['issue_date'].max().date()}), prospectivo "
        f"{(d['phase'] == 'prospective').sum()} h ({d.loc[d['phase'] == 'prospective', 'issue_date'].nunique()} dias); "
        f"corte conhecido até {d.loc[d['cut'].notna(), 'target_time'].max()}; "
        f"semente S em {d['s50'].notna().sum()} linhas\n",
        "### D1. Por ano do alvo (dev) e prospectivo\n",
        strata(d, ["year"]).to_markdown(),
        "\n### D2. Mesmos meses (alvos de jan a set), 2026 − 2025: a identidade q50 − y = (q50 − T) + corte\n",
        same_months(d),
        "\n### D3. Por mês do alvo\n",
        strata(d, ["month"]).to_markdown(),
        "\n### D4. Por bloco de hora-alvo × ano (dev)\n",
        strata(dev, ["hblock", "year"]).to_markdown(),
        "\n### D5. Por quintil do q50 previsto (ex ante; cortes nos quintis do dev) × ano\n",
    ]
    q = dev.copy()
    q["nível"] = pd.qcut(q["q50"], 5, labels=["Q1 fraco", "Q2", "Q3", "Q4", "Q5 forte"])
    lines += [
        strata(q, ["nível", "year"]).to_markdown(),
        "\n### D6. Por estado de corte realizado na hora-alvo (condiciona no resultado: só descreve) × ano\n",
        strata(dev, ["cut_now", "year"]).to_markdown(),
        "\n### D7. Por estado de corte ex ante (mesma hora, alvo de D−2, > 1 % da capacidade) × ano\n",
        strata(dev, ["cut_ex_ante", "year"]).to_markdown(),
        "\n### D8. Regressão mensal do viés (dev): inclinação e r\n",
    ]
    mon = dev.groupby("month").agg(e=("e", "mean"), cut=("cut", "mean"))
    mon["prog"] = dev.assign(pe=dev["prog"] - dev["y"]).groupby("month")["pe"].mean()
    mon["ps"] = dev.assign(ps=dev["q50"] - dev["s50"]).groupby("month")["ps"].mean()
    mon["gapT"] = dev.assign(g=dev["q50"] - dev["T"]).groupby("month")["g"].mean()
    for col, label in (
        ("cut", "corte médio do mês"),
        ("prog", "viés do `prog` do ONS"),
        ("ps", "P − S (escala)"),
        ("gapT", "q50 − T"),
    ):
        m = mon[[col, "e"]].dropna()
        slope, icpt = np.polyfit(m[col], m["e"], 1)
        r = np.corrcoef(m[col], m["e"])[0, 1]
        lines.append(
            f"* viés do mês = {icpt:.0f} {slope:+.2f} × {label}; r = {r:.2f} (n = {len(m)} meses)"
        )
    lines.append(
        f"* P − S > 0 (a escala móvel sobe a mediana) em {int((mon['ps'] > 0).sum())} de {int(mon['ps'].notna().sum())} meses"
    )
    lines += [
        "\n### D9. NMAE (% da capacidade SIGA) contra o `prog` do ONS por estado de corte realizado (dev)\n",
        nmae_gap(d).to_markdown(),
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Stage 2: the candidate against production and the incumbents
# --------------------------------------------------------------------------- #


def choose_beta(preds: pd.DataFrame, cap: float) -> tuple[float, dict[float, float]]:
    """beta of the grid with the lowest q50 RMSE on the 2025 issue days (tie: smaller)."""
    day = preds["issue_date"]
    rows = (day >= TRAIN[0]) & (day <= TRAIN[1]) & preds["y"].notna()
    y = preds.loc[rows, "y"].to_numpy(float)
    res = {}
    for beta in BETA_GRID:
        fixed = cut_split_correct(preds, cap, beta=beta).loc[rows[rows].index]
        res[beta] = float(np.sqrt(np.mean((y - fixed["q0.5"].to_numpy(float)) ** 2)))
    return min(res, key=lambda b: (res[b], b)), res


def build_arms(preds: pd.DataFrame, cap: float, beta: float) -> dict:
    import shadow

    from models.d1 import WIND_BIAS, recent_bias_correct

    base = preds[["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]]
    fixed = {
        "P": base,
        "B": recent_bias_correct(base, cap, **WIND_BIAS),
        "H": shadow.hl_bias_correct(base, cap),
        "C": cut_split_correct(preds, cap, beta=beta),
        "Cp": cut_split_correct(preds, cap, beta=beta, offset=PLACEBO_OFFSET),
        "C1": cut_split_correct(preds, cap, beta=beta, lag=1),
    }
    out = {}
    for name, raw in fixed.items():
        raw = raw.loc[preds.index][base.columns]
        assert (raw[KEYS].to_numpy() == preds[KEYS].to_numpy()).all()
        out[name] = shadow._frame(raw, "eol")  # noqa: SLF001
    return out


ARMS = ("P", "B", "H", "C", "Cp", "C1")


def evaluate(data: pd.DataFrame, cap: float) -> str:
    from evaluation.probabilistic import crps_dense_per_obs

    preds = data[
        ["issue_date", "hour", "target_time", "y", "cut", "q0.1", "q0.5", "q0.9"]
    ].copy()
    beta, grid = choose_beta(preds, cap)
    built = build_arms(preds, cap, beta)
    is_dev = (data["phase"] == "dev").to_numpy()
    gap = np.abs(built["P"][0]["conf_lo"].to_numpy(float) - _replayed_lo(data))
    same = f"máx. |Δ| no dev = {np.nanmax(gap[is_dev]):.4f} MW"
    day = preds["issue_date"]
    ok = (day >= "2025-01-01") & (day <= "2026-10-12") & preds["y"].notna()
    ok &= (data["phase"] == "dev").to_numpy()
    for name in ARMS:
        fr, dense = built[name]
        ok &= (
            np.isfinite(dense).all(axis=1)
            & fr["conf_lo"].notna()
            & fr["conf_hi"].notna()
        )
    y_all = preds["y"].to_numpy(float)
    crps = {n: crps_dense_per_obs(y_all, built[n][1]) for n in ARMS}
    q50 = {n: built[n][0]["q0.5"].clip(0, cap).to_numpy(float) for n in ARMS}
    lo = {n: built[n][0]["conf_lo"].clip(0, cap).to_numpy(float) for n in ARMS}
    hi = {n: built[n][0]["conf_hi"].clip(0, cap).to_numpy(float) for n in ARMS}
    capr = data["cap"].to_numpy(float)
    lines = [
        f"beta escolhido em {TRAIN[0]}..{TRAIN[1]} (RMSE do q50, MW): "
        + ", ".join(f"{b}: {v:.1f}" for b, v in grid.items())
        + f" -> beta* = {beta}",
        f"braço P = intervalo conformal do eval_report: {same}; linhas elegíveis: {int(ok.sum())}\n",
    ]
    periods = {
        "2025 (in-sample do beta)": ok & (day <= TRAIN[1]).to_numpy(),
        "2026 holdout (fora da seleção)": ok & (day >= HOLDOUT).to_numpy(),
        "dev total": ok,
    }
    for label, sel in periods.items():
        sel = np.asarray(sel)
        days = day[sel].to_numpy()
        y = y_all[sel]
        rows = {}
        for n in ARMS:
            ae = np.abs(q50[n][sel] - y) / capr[sel] * 100
            rows[n] = {
                "NMAE % cap": f"{ae.mean():.3f}",
                "RMSE q50": f"{np.sqrt(np.mean((q50[n][sel] - y) ** 2)):.1f}",
                "CRPS": f"{crps[n][sel].mean():.1f}",
                "P(y≤q50)": mean_ci(y <= q50[n][sel], days, "{:.3f}"),
                "viés q50−y": mean_ci(q50[n][sel] - y, days),
                "cobertura 80 %": mean_ci(
                    (y >= lo[n][sel]) & (y <= hi[n][sel]), days, "{:.3f}"
                ),
            }
        lines += [
            f"### {label}: {int(sel.sum())} h, {len(np.unique(days))} dias\n",
            pd.DataFrame(rows).T.to_markdown(),
            "",
        ]
        pairs = [
            ("C", "P"),
            ("C", "B"),
            ("C", "H"),
            ("C", "Cp"),
            ("C1", "C"),
            ("B", "P"),
            ("H", "P"),
        ]
        sk = {}
        for a, b in pairs:
            ae_a = np.abs(q50[a][sel] - y) / capr[sel]
            ae_b = np.abs(q50[b][sel] - y) / capr[sel]
            sk[f"{a} contra {b}"] = {
                "NMAE (ganho %)": loss_skill_ci(ae_a, ae_b, days),
                "RMSE q50 (ganho %)": rmse_skill_ci(y, q50[a][sel], q50[b][sel], days),
                "CRPS completo (ganho %)": loss_skill_ci(
                    crps[a][sel], crps[b][sel], days
                ),
            }
        lines += [
            f"ganho (positivo = o primeiro melhor), IC 95 % de bloco de 7 dias, {label}:\n",
            pd.DataFrame(sk).T.to_markdown(),
            "",
        ]
    # by month of the holdout: point gains of C
    hold = periods["2026 holdout (fora da seleção)"]
    month = pd.DatetimeIndex(data["target_time"]).strftime("%Y-%m").to_numpy()
    rows = {}
    for m in sorted(set(month[hold])):
        sel = hold & (month == m)
        y = y_all[sel]

        def r(n: str, sel: np.ndarray = sel, y: np.ndarray = y) -> float:
            return float(np.sqrt(np.mean((q50[n][sel] - y) ** 2)))

        rows[m] = {
            "n": int(sel.sum()),
            "P(y≤q50) P": f"{np.mean(y <= q50['P'][sel]):.3f}",
            "P(y≤q50) C": f"{np.mean(y <= q50['C'][sel]):.3f}",
            "RMSE C/P −1 %": f"{100 * (r('C') / r('P') - 1):+.1f}",
            "RMSE C/B −1 %": f"{100 * (r('C') / r('B') - 1):+.1f}",
            "CRPS C/P −1 %": f"{100 * (crps['C'][sel].mean() / crps['P'][sel].mean() - 1):+.1f}",
            "CRPS C/B −1 %": f"{100 * (crps['C'][sel].mean() / crps['B'][sel].mean() - 1):+.1f}",
        }
    lines += [
        "### holdout 2026 por mês (negativo = C melhor)\n",
        pd.DataFrame(rows).T.to_markdown(),
    ]
    return "\n".join(lines) + "\n"


def _replayed_lo(data: pd.DataFrame) -> np.ndarray:
    """eval_report's conformal lower bound of the same rows (the machinery check)."""
    from eval_report import build_series_frame, specs

    from evaluation.protocol import load_protocol

    spec = next(s for s in specs() if s.id == "ne_eol")
    frame = build_series_frame(spec, load_protocol())
    frame["issue_date"] = pd.to_datetime(frame["issue_date"]).astype("datetime64[ns]")
    frame = frame.sort_values(KEYS).reset_index(drop=True)
    assert (frame[KEYS].to_numpy() == data[KEYS].to_numpy()).all()
    return frame["conf_lo"].to_numpy(float)


STAGES: Mapping[str, Callable[[pd.DataFrame, float], str]] = {
    "decompose": decompose,
    "evaluate": evaluate,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    args = parser.parse_args(argv)
    data, cap = load()
    for name, stage in STAGES.items():
        if args.stage in (name, "all"):
            print(f"## {name}\n\n{stage(data, cap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
