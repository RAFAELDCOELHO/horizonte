#!/usr/bin/env python
"""Cacimbas: ramp coverage (H59, Mondrian by PREDICTED ramp) and the -2.3 % against the ONS.

Part 1 is pre-registered in ``docs/results/cacimbas_ramps.md`` (section "Pré-registro",
frozen with a sha256 and a UTC time before this code existed). Part 2 is descriptive
(``docs/results/cacimbas_vs_ons.md``). Development window (already seen): never promotes.
Only local caches are read (no Open-Meteo call).

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/cacimbas_ramps.py
        [--part 1|2|all] [--no-write]
"""

# ruff: noqa: E501
# (the reports' markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import logging
import re
from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd
from conformal_level import load_rows, winkler
from eval_report import ROOT, specs

from data.plants import load_plants
from evaluation.probabilistic import ramp_mask
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day
from models.d1 import MondrianMedian, block_bootstrap_skill, conformalize

logger = logging.getLogger("cacimbas_ramps")
DOC1 = ROOT / "docs" / "results" / "cacimbas_ramps.md"
DOC2 = ROOT / "docs" / "results" / "cacimbas_vs_ons.md"
PROCESSED = ROOT / "data" / "processed"
ONS_DIR = ROOT / "data" / "operational" / "ons_forecast"
PLANT = "cacimbas"
MARK = ("<!-- GERADO:INICIO -->", "<!-- GERADO:FIM -->")
# --- constants fixed in the pre-registration (do not tune) ---
WINDOW_BASE, WINDOW_V1 = 60, 120
MISCOVERAGE, GAMMA = 0.2, 0.005
TAU_QUANTILE, MIN_DELTAS, MIN_GROUP = 0.80, 240, 10
COVER_RAMP, COVER_ALL = (0.75, 0.85), (0.77, 0.83)
WIDTH_X = 0.03  # X: V1 may widen the mean band by at most 3 %
GAIN_REALIZED = 0.03
N_BOOT, BLOCK = 2000, 7
PREREG_SHA = "8e82535f6a59e5ca3a87cee23d87c33735fa327a15c8429514adf2762467e981"
CUT_FRAC = 0.01  # ons_compare: an hour "with cut" has cut > 1 % of capacity
HOUR_BLOCKS = ((0, 5), (6, 11), (12, 17), (18, 23))


# --------------------------------------------------------------------------- #
# Calibrator V1: Mondrian by (hour, predicted-ramp block)
# --------------------------------------------------------------------------- #


def centered_delta(rows: pd.DataFrame, capacity: float) -> np.ndarray:
    """``|q50(h+1) - q50(h-1)| / capacity`` within the same issue (NaN at hours 0 and 23)."""
    hours = rows["hour"].to_numpy(int)
    issue = rows["issue_date"].to_numpy()
    q50 = pd.Series(
        rows["q0.5"].to_numpy(float), index=pd.MultiIndex.from_arrays([issue, hours])
    )
    nxt = q50.reindex(pd.MultiIndex.from_arrays([issue, hours + 1])).to_numpy()
    prv = q50.reindex(pd.MultiIndex.from_arrays([issue, hours - 1])).to_numpy()
    return np.abs(nxt - prv) / capacity


class RampMondrian(MondrianMedian):
    """Mondrian split conformal by (target hour, predicted-ramp block), with ACI per hour.

    A row is in the ramp block when its centred delta is at or above ``tau``, the
    ``quantile`` of every delta stored so far (observed targets only; no split before
    ``min_deltas``). Rows already in the hour's window are re-classified with the
    current ``tau``. The offset comes from the window residuals in the row's block, or
    from the whole window of the hour if that block has fewer than ``min_group``.
    """

    def __init__(
        self,
        window: int,
        *,
        capacity: float,
        quantile: float = TAU_QUANTILE,
        min_deltas: int = MIN_DELTAS,
        min_group: int = MIN_GROUP,
        **kwargs,
    ) -> None:
        super().__init__(window, **kwargs)
        self._capacity = capacity
        self._quantile = quantile
        self._min_deltas = min_deltas
        self._min_group = min_group
        self._deltas: dict[int, deque[float]] = {}
        self._seen: list[float] = []

    def update(self, rows: pd.DataFrame) -> None:
        super().update(rows)
        residuals = (
            rows["y"].to_numpy(float) - rows["q0.5"].to_numpy(float)
        ) / self._spread(rows)
        deltas = centered_delta(rows, self._capacity)
        for hour, residual, delta in zip(
            rows["hour"].to_numpy(int), residuals, deltas, strict=True
        ):
            if np.isnan(residual):  # same filter as the base: deques stay aligned
                continue
            self._deltas.setdefault(int(hour), deque(maxlen=self._window)).append(
                float(delta)
            )
            if not np.isnan(delta):
                self._seen.append(float(delta))

    def tau(self) -> float | None:
        if len(self._seen) < self._min_deltas:
            return None
        return float(np.quantile(self._seen, self._quantile))

    def _window_for(self, hour: int, delta: float, tau: float | None) -> np.ndarray:
        window = self._residuals.get(int(hour))
        if not window:
            return np.empty(0)
        ranked = np.fromiter(window, float)
        if tau is not None:
            stored = np.fromiter(self._deltas[int(hour)], float)
            stored_ramp = np.nan_to_num(stored, nan=-1.0) >= tau
            row_ramp = bool(not np.isnan(delta) and delta >= tau)
            same = stored_ramp == row_ramp
            if same.sum() >= self._min_group:
                ranked = ranked[same]
        return np.sort(ranked)

    def _offsets_row(
        self, hour: int, delta: float, tau: float | None
    ) -> tuple[float, float]:
        ranked = self._window_for(hour, delta, tau)
        n = len(ranked)
        if n == 0:
            return float("nan"), float("nan")
        a = float(np.clip(self.alpha(hour), 1e-9, 1.0))
        k_lo = int(np.floor((n + 1) * a / 2))
        k_hi = int(np.ceil((n + 1) * (1 - a / 2)))
        low = ranked[k_lo - 1] if k_lo >= 1 else -np.inf
        high = ranked[k_hi - 1] if k_hi <= n else np.inf
        return float(low), float(high)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        tau = self.tau()
        offsets = np.array(
            [
                self._offsets_row(h, d, tau)
                for h, d in zip(
                    rows["hour"].to_numpy(int),
                    centered_delta(rows, self._capacity),
                    strict=True,
                )
            ]
        )
        offsets = offsets * self._spread(rows)[:, None]
        median = rows["q0.5"].to_numpy(float)
        lo = np.minimum(median + offsets[:, 0], median)
        hi = np.maximum(median + offsets[:, 1], median)
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


def calibrator(kind: str, capacity: float) -> MondrianMedian:
    kw = {"miscoverage": MISCOVERAGE, "gamma": GAMMA}
    if kind == "base":
        return MondrianMedian(WINDOW_BASE, **kw)
    if kind == "C":
        return MondrianMedian(WINDOW_V1, **kw)
    return RampMondrian(WINDOW_V1, capacity=capacity, **kw)


# --------------------------------------------------------------------------- #
# Small statistics helpers
# --------------------------------------------------------------------------- #


def mean_ci(
    values: np.ndarray, day: np.ndarray, seed: int = 0, n_boot: int = 1000
) -> tuple[float, float, float]:
    """Mean of ``values`` with a 95 % CI from moving blocks of 7 days (labels sort in time)."""
    values = np.asarray(values, float)
    unique, inverse = np.unique(np.asarray(day), return_inverse=True)
    total = np.bincount(inverse, values)
    count = np.bincount(inverse).astype(float)
    n_days = len(unique)
    width = max(1, min(BLOCK, n_days // 2))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, -(-n_days // width)))
    draws = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]
    boot = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def diff_ci(
    diff_daily: np.ndarray, base_mean: float, seed: int = 0
) -> tuple[float, float, float]:
    """Mean daily difference and 95 % CI (7-day blocks, 2000 draws), in % of ``base_mean``."""
    m = len(diff_daily)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, m - BLOCK + 1, size=(N_BOOT, int(np.ceil(m / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :m]
    lo, hi = np.percentile(diff_daily[idx].mean(axis=1), [2.5, 97.5])
    return tuple(100 * x / base_mean for x in (diff_daily.mean(), lo, hi))  # type: ignore[return-value]


def covered(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return ((y >= lo) & (y <= hi)).astype(float)


def selection_placebo(
    q50: np.ndarray,
    y: np.ndarray,
    hour: np.ndarray,
    cap: float,
    seed: int = 0,
) -> np.ndarray:
    """``clip(q50 + r_perm, 0, cap)``: residuals ``y - q50`` shuffled across rows within each hour."""
    rng = np.random.default_rng(seed)
    resid = y - q50
    perm = resid.copy()
    for h in np.unique(hour):
        at = np.flatnonzero(hour == h)
        perm[at] = resid[rng.permutation(at)]
    return np.clip(q50 + perm, 0.0, cap)


# --------------------------------------------------------------------------- #
# Part 1
# --------------------------------------------------------------------------- #


def cacimbas_spec():
    return next(s for s in specs() if s.id == PLANT)


def part1() -> dict:
    protocol = load_protocol()
    spec = cacimbas_spec()
    rows = load_rows(spec, protocol).reset_index(drop=True)
    cap = float(spec.capacity)
    out = {}
    for kind in ("base", "C", "V1"):
        done = conformalize(rows, calibrator(kind, cap)).reindex(rows.index)
        out[kind] = done[["conf_lo", "conf_hi"]]
    ok = (rows["phase"] == "dev").to_numpy() & rows["y"].notna().to_numpy()
    for kind in out:
        ok &= np.isfinite(out[kind]["conf_lo"]) & np.isfinite(out[kind]["conf_hi"])
    r = rows[ok].reset_index(drop=True)
    y, hour = r["y"].to_numpy(float), r["hour"].to_numpy(int)
    issue = r["issue_date"].to_numpy()
    day = pd.DatetimeIndex(r["issue_date"]).strftime("%Y-%m-%d").to_numpy()
    q50 = r["q0.5"].to_numpy(float)
    kw = {
        "quantile": float(protocol["metric"]["ramp_quantile"]),
        "horizon": int(protocol["metric"]["ramp_horizon_hours"]),
    }
    masks = {
        "todas": np.ones(len(r), bool),
        "rampa prevista (decil)": ramp_mask(q50, issue, hour, **kw),
        "rampa realizada (protocolo)": ramp_mask(y, issue, hour, **kw),
    }
    masks["fora da rampa prevista"] = ~masks["rampa prevista (decil)"]
    masks["fora da rampa realizada"] = ~masks["rampa realizada (protocolo)"]
    delta = centered_delta(r, cap)
    block = np.nan_to_num(delta, nan=-1.0) >= np.nanquantile(delta, TAU_QUANTILE)
    masks["bloco de rampa de V1 (Δc ≥ τ final, descritivo)"] = block
    iv = {
        k: (v["conf_lo"].to_numpy()[ok], v["conf_hi"].to_numpy()[ok])
        for k, v in out.items()
    }
    res: dict = {
        "n_rows": len(r),
        "n_days": len(np.unique(day)),
        "masks_n": {k: int(m.sum()) for k, m in masks.items()},
    }
    target = pd.DatetimeIndex(r["target_time"])
    res["cov"], res["width"], res["tails"] = {}, {}, {}
    for kind, (lo, hi) in iv.items():
        hit = covered(y, lo, hi)
        res["cov"][kind] = {
            k: mean_ci(hit[m], day[m]) for k, m in masks.items() if m.any()
        }
        res["width"][kind] = float((hi - lo).mean())
        res["tails"][kind] = (float((y < lo).mean()), float((y > hi).mean()))
        res["cov"][kind]["2025"] = mean_ci(
            hit[target.year == 2025], day[target.year == 2025]
        )
        res["cov"][kind]["2026"] = mean_ci(
            hit[target.year == 2026], day[target.year == 2026]
        )
        res["cov"][kind]["rampa prevista 2025"] = mean_ci(
            hit[masks["rampa prevista (decil)"] & (target.year == 2025)],
            day[masks["rampa prevista (decil)"] & (target.year == 2025)],
        )
        res["cov"][kind]["rampa prevista 2026"] = mean_ci(
            hit[masks["rampa prevista (decil)"] & (target.year == 2026)],
            day[masks["rampa prevista (decil)"] & (target.year == 2026)],
        )
    months = target.strftime("%Y-%m").to_numpy()
    res["monthly"] = {
        kind: {
            m: float(covered(y, *iv[kind])[months == m].mean())
            for m in sorted(set(months))
        }
        for kind in iv
    }
    # Winkler: V1 and C against the base (daily difference), DM-HLN
    w = {k: winkler(y, lo, hi) for k, (lo, hi) in iv.items()}
    daily = {k: pd.Series(v).groupby(day).mean() for k, v in w.items()}
    base_mean = float(daily["base"].mean())
    res["winkler"] = {"base": base_mean}
    for kind in ("C", "V1"):
        d = (daily[kind] - daily["base"]).to_numpy()
        pct, lo, hi = diff_ci(d, base_mean)
        dm = dm_test_by_day(
            w[kind],
            w["base"],
            day,
            lag=int(protocol["metric"]["dm_hac_lag_days"]),
            horizon=int(protocol["metric"]["dm_horizon"]),
        )
        res["winkler"][kind] = {"pct": pct, "lo": lo, "hi": hi, "p": float(dm.p_value)}
    # selection placebo
    y_star = selection_placebo(q50, y, hour, cap)
    star_ramp = ramp_mask(y_star, issue, hour, **kw)
    hit_star = covered(y_star, *iv["base"])
    res["placebo"] = {
        "geral": float(hit_star.mean()),
        "rampa de y*": float(hit_star[star_ramp].mean()),
        "fora da rampa de y*": float(hit_star[~star_ramp].mean()),
        "real_rampa": res["cov"]["base"]["rampa realizada (protocolo)"][0],
        "real_geral": res["cov"]["base"]["todas"][0],
    }
    # realized ramp split by predicted ramp
    hit = covered(y, *iv["base"])
    pr, rr = masks["rampa prevista (decil)"], masks["rampa realizada (protocolo)"]
    res["split"] = {
        "realizada e prevista": (
            int((rr & pr).sum()),
            float(hit[rr & pr].mean()) if (rr & pr).any() else float("nan"),
        ),
        "realizada e não prevista": (
            int((rr & ~pr).sum()),
            float(hit[rr & ~pr].mean()),
        ),
        "prevista e não realizada": (
            int((pr & ~rr).sum()),
            float(hit[pr & ~rr].mean()),
        ),
        "nenhuma": (int((~pr & ~rr).sum()), float(hit[~pr & ~rr].mean())),
    }
    res["judge"] = judge(res)
    return res


def judge(res: dict) -> dict:
    base, v1 = res["cov"]["base"], res["cov"]["V1"]
    crit = {
        1: COVER_RAMP[0] <= v1["rampa prevista (decil)"][0] <= COVER_RAMP[1],
        2: COVER_ALL[0] <= v1["todas"][0] <= COVER_ALL[1],
        3: res["width"]["V1"] <= (1 + WIDTH_X) * res["width"]["base"],
        4: v1["rampa realizada (protocolo)"][0]
        >= base["rampa realizada (protocolo)"][0] + GAIN_REALIZED,
        5: res["winkler"]["V1"]["pct"] <= 0.0,
    }
    if all(crit.values()):
        verdict = "candidata a sombra `plants_ramp`"
    elif crit[1] and crit[2] and crit[4]:
        verdict = "inconclusiva"
    else:
        verdict = "rejeitada"
    return {"crit": crit, "verdict": verdict}


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci3(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}; {t[2]:.3f}]"


def render1(res: dict) -> str:
    j = res["judge"]
    names = {
        1: "cobertura em rampa prevista em [0,75; 0,85]",
        2: "cobertura geral em [0,77; 0,83]",
        3: "largura de V1 ≤ 1,03 × base (X = 3 %)",
        4: "cobertura em rampa realizada ≥ base + 0,03",
        5: "Winkler de V1 ≤ base (pontual)",
    }
    v1, base = res["cov"]["V1"], res["cov"]["base"]
    out = [
        f"Gerado por `scripts/experiments/cacimbas_ramps.py` em {pd.Timestamp.now('UTC-03:00').date().isoformat()}. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: descritivo, não promove. {format(res['n_rows'], ',').replace(',', '.')} linhas em {res['n_days']} dias, as mesmas para os três calibradores. IC 95 %: blocos móveis de 7 dias.",
        "",
        f"### Veredito contra o pré-registro: **{j['verdict']}**",
        "",
        "| critério | valor | cumprido |",
        "|---|---|---|",
        f"| 1. {names[1]} | V1 {ci3(v1['rampa prevista (decil)'])} (base {f3(base['rampa prevista (decil)'][0])}) | {'sim' if j['crit'][1] else 'não'} |",
        f"| 2. {names[2]} | V1 {ci3(v1['todas'])} (base {f3(base['todas'][0])}) | {'sim' if j['crit'][2] else 'não'} |",
        f"| 3. {names[3]} | V1 {res['width']['V1']:.2f} MW contra {res['width']['base']:.2f} MW ({100 * (res['width']['V1'] / res['width']['base'] - 1):+.2f} %) | {'sim' if j['crit'][3] else 'não'} |",
        f"| 4. {names[4]} | V1 {ci3(v1['rampa realizada (protocolo)'])} contra base {ci3(base['rampa realizada (protocolo)'])}: ganho {v1['rampa realizada (protocolo)'][0] - base['rampa realizada (protocolo)'][0]:+.3f} | {'sim' if j['crit'][4] else 'não'} |",
        f"| 5. {names[5]} | {res['winkler']['V1']['pct']:+.2f} % [{res['winkler']['V1']['lo']:+.2f}; {res['winkler']['V1']['hi']:+.2f}], p DM-HLN {res['winkler']['V1']['p']:.4f} (m = 1) | {'sim' if j['crit'][5] else 'não'} |",
        "",
        "### Cobertura do intervalo de 80 % por máscara",
        "",
        "| máscara | linhas | base | C (janela 120, sem bloco) | V1 (bloco de rampa prevista) |",
        "|---|---|---|---|---|",
    ]
    for k in res["masks_n"]:
        out.append(
            f"| {k} | {res['masks_n'][k]} | {ci3(res['cov']['base'][k])} | {ci3(res['cov']['C'][k])} | {ci3(res['cov']['V1'][k])} |"
        )
    for k in ("2025", "2026", "rampa prevista 2025", "rampa prevista 2026"):
        out.append(
            f"| {k} | | {ci3(res['cov']['base'][k])} | {ci3(res['cov']['C'][k])} | {ci3(res['cov']['V1'][k])} |"
        )
    out += [
        "",
        "### Largura, erros por cauda e Winkler",
        "",
        "| calibrador | largura média (MW) | abaixo do intervalo | acima do intervalo | Winkler (α = 0,2) contra a base, % [IC 95 %] | p DM-HLN |",
        "|---|---|---|---|---|---|",
        f"| base | {res['width']['base']:.2f} | {f3(res['tails']['base'][0])} | {f3(res['tails']['base'][1])} | {res['winkler']['base']:.2f} MW (referência) | |",
    ]
    for kind, label in (("C", "C (controle)"), ("V1", "V1")):
        w = res["winkler"][kind]
        out.append(
            f"| {label} | {res['width'][kind]:.2f} | {f3(res['tails'][kind][0])} | {f3(res['tails'][kind][1])} | {w['pct']:+.2f} [{w['lo']:+.2f}; {w['hi']:+.2f}] | {w['p']:.4f} |"
        )
    p = res["placebo"]
    out += [
        "",
        "### Placebo de seleção (descritivo)",
        "",
        "`y*` = q50 + resíduos embaralhados entre os dias dentro de cada hora; o intervalo é o da base, sem mudança. Se a cobertura de rampa de `y*` também cai, a máscara por valor realizado é a causa e o calibrador não tem um defeito de rampa.",
        "",
        "| série | geral | horas de rampa (decil de \\|Δ\\| em 3 h da própria série) | fora da rampa |",
        "|---|---|---|---|",
        f"| `y` real | {f3(p['real_geral'])} | {f3(p['real_rampa'])} | |",
        f"| `y*` placebo | {f3(p['geral'])} | {f3(p['rampa de y*'])} | {f3(p['fora da rampa de y*'])} |",
        "",
        "### Horas de rampa realizada: quanto é rampa prevista (cobertura da base)",
        "",
        "| parte | linhas | cobertura da base |",
        "|---|---|---|",
    ]
    for k, (n, c) in res["split"].items():
        out.append(f"| {k} | {n} | {f3(c)} |")
    out += [
        "",
        "### Cobertura por mês do alvo (base / C / V1)",
        "",
        "| mês | base | C | V1 |",
        "|---|---|---|---|",
    ]
    for m in res["monthly"]["base"]:
        out.append(
            f"| {m} | {f3(res['monthly']['base'][m])} | {f3(res['monthly']['C'][m])} | {f3(res['monthly']['V1'][m])} |"
        )
    if j["verdict"].startswith("candidata"):
        out += [
            "",
            "### Sombra `plants_ramp` (descrição; nada foi implementado)",
            "",
            "Calibrador `RampMondrian` (janela 120, bloco por Δc ≥ τ, ACI por hora) na Cacimbas e na Malhadinha, ao lado da produção, gravado na sombra prospectiva com os mesmos q50 e a mesma regra de hora; mede-se o CRPS completo alinhado e a cobertura em rampa prevista, com DM-HLN e Holm na família de promoção.",
        ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Part 2
# --------------------------------------------------------------------------- #


def part2_frame() -> tuple[pd.DataFrame, float]:
    import ons_compare as oc

    spec = cacimbas_spec()
    cap = float(next(p for p in load_plants() if p.id == PLANT).capacity_mw)
    rows = load_rows(spec, load_protocol())
    prod = rows.set_index(pd.DatetimeIndex(rows["target_time"]))["q0.5"].rename("P")
    mn = pd.read_parquet(
        PROCESSED / f"operational_d1_preds_plant_{PLANT}_b_mnwp.parquet"
    )
    idx = pd.DatetimeIndex(mn["target_time"], name="timestamp")
    wind_cols = [
        c for c in mn.columns if c.startswith("nwp_") and "wind_speed_100m" in c
    ]
    pot = pd.read_parquet(PROCESSED / f"curtailment_tournament_{PLANT}_pot.parquet")[
        "q0.5"
    ]
    df = pd.DataFrame(
        {
            "y": mn["y"].to_numpy(),
            "R": mn["q0.5"].to_numpy(),
            "pers": mn["same_hour_d1"].to_numpy(),
            "wind": mn[wind_cols].mean(axis=1).to_numpy(),
            "pot": pot.reindex(mn.index).to_numpy(),
            "issue": pd.to_datetime(mn["issue_date"]).to_numpy(),
        },
        index=idx,
    )
    df["P"] = prod.reindex(idx).to_numpy()
    ons = oc._ons(PLANT, oc.FORECAST_CACHE_DIR)
    df = df.join(ons)
    df = df[df.index >= oc._brt(oc.BACKTEST_START)]  # as ons_compare: by target hour
    # ons_compare.complete_days wants the method columns 'ours', 'prev', 'prog', 'pers'
    df["ours"] = df["R"]
    df = oc.complete_days(df.dropna(subset=["P", "R"]))
    return df, cap


def skill_cell(y, pred, ref, day) -> str:
    p, lo, hi = block_bootstrap_skill(y, pred, ref, day)
    return f"{p:+.3f} ({lo:+.3f}; {hi:+.3f})"


def bias_cell(err, day) -> str:
    m, lo, hi = mean_ci(err, day)
    return f"{m:+.2f} ({lo:+.2f}; {hi:+.2f})"


def group_table(
    df: pd.DataFrame, labels: pd.Series, order: Sequence, title: str
) -> list[str]:
    out = [
        f"| {title} | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in order:
        part = df[labels == g]
        if len(part) < 48:
            continue
        day = part.index.strftime("%Y-%m-%d").to_numpy()
        y = part["y"].to_numpy()
        rm = {
            c: float(np.sqrt(((part[c] - part["y"]) ** 2).mean()))
            for c in ("prev", "R", "P")
        }
        out.append(
            f"| {g} | {len(part)} | {rm['prev']:.2f} | {rm['R']:.2f} | {rm['P']:.2f} | {skill_cell(y, part['R'], part['prev'], day)} | {skill_cell(y, part['P'], part['prev'], day)} | {bias_cell((part['prev'] - part['y']).to_numpy(), day)} | {bias_cell((part['R'] - part['y']).to_numpy(), day)} | {bias_cell((part['P'] - part['y']).to_numpy(), day)} |"
        )
    return out


def mse_split(err_model: np.ndarray, err_ons: np.ndarray) -> dict:
    bm, bo = err_model.mean(), err_ons.mean()
    mse_m, mse_o = (err_model**2).mean(), (err_ons**2).mean()
    gap = mse_m - mse_o
    return {
        "bias_m": float(bm),
        "bias_o": float(bo),
        "mse_m": float(mse_m),
        "mse_o": float(mse_o),
        "gap": float(gap),
        "bias_share": float((bm**2 - bo**2) / gap) if gap > 0 else float("nan"),
    }


def part2() -> tuple[str, dict]:
    df, cap = part2_frame()
    state = pd.Series(
        np.where(
            df["cut"].isna(),
            "sem dado",
            np.where(df["cut"] > CUT_FRAC * cap, "com corte", "sem corte"),
        ),
        index=df.index,
    )
    day_all = df.index.strftime("%Y-%m-%d").to_numpy()
    tercile = pd.qcut(
        df["wind"], 3, labels=["vento baixo", "vento médio", "vento alto"]
    )
    cuts = pd.qcut(df["wind"], 3, retbins=True)[1]
    month = pd.Series(df.index.strftime("%Y-%m"), index=df.index)
    hblock = pd.Series(
        [
            next(f"{a:02d}-{b:02d} h" for a, b in HOUR_BLOCKS if a <= h <= b)
            for h in df.index.hour
        ],
        index=df.index,
    )
    day_has_cut = (df["cut"] > CUT_FRAC * cap).groupby(day_all).transform("any")
    daytype = pd.Series(
        np.where(day_has_cut, "dia com corte em outra hora", "dia sem corte nenhum"),
        index=df.index,
    )
    res: dict = {}
    out = [
        f'Gerado por `scripts/experiments/cacimbas_ramps.py --part 2` em {pd.Timestamp.now("UTC-03:00").date().isoformat()}. Descritivo (Parte 2 do pré-registro de `cacimbas_ramps.md`). {df.index.strftime("%Y-%m-%d").nunique()} dias completos, {len(df)} horas, 2025-01-01 a 2026-10-13, o recorte do `ons_compare`. **R** = `b_mnwp` (o que `ons_compare.py` chama de "nossa" no backtest); **P** = a produção (mistura 0,2 · LightGBM + 0,8 · média(AE, N-HiTS, TFT) com viés). Skill = 1 − RMSE do modelo / RMSE do `val_previsao`; entre parênteses o IC 95 % por blocos de 7 dias. Viés = média de (previsão − realizado) em MW.',
        "",
        "### Recortes do `ons_compare` (reprodução e produção)",
        "",
    ]
    out += group_table(
        df,
        pd.Series(
            np.where(state == "sem dado", "sem dado de corte", state), index=df.index
        ),
        ["com corte", "sem corte", "sem dado de corte"],
        "recorte",
    )
    all_row = group_table(df, pd.Series("todas", index=df.index), ["todas"], "recorte")[
        2:
    ]
    out += all_row
    nc = df[state == "sem corte"]
    day_nc = nc.index.strftime("%Y-%m-%d").to_numpy()
    res["no_cut"] = {
        m: mse_split((nc[m] - nc["y"]).to_numpy(), (nc["prev"] - nc["y"]).to_numpy())
        for m in ("R", "P")
    }
    out += [
        "",
        "### Sem corte por nível de vento (tercis da média dos 3 NWP de vento a 100 m no sítio; cortes "
        + ", ".join(f"{c:.2f}" for c in cuts[1:-1])
        + " m/s)",
        "",
    ]
    out += group_table(
        nc, tercile[nc.index], ["vento baixo", "vento médio", "vento alto"], "vento"
    )
    out += ["", "### Com corte por nível de vento", ""]
    wc = df[state == "com corte"]
    out += group_table(
        wc, tercile[wc.index], ["vento baixo", "vento médio", "vento alto"], "vento"
    )
    out += ["", "### Sem corte por hora do dia", ""]
    out += group_table(
        nc, hblock[nc.index], [f"{a:02d}-{b:02d} h" for a, b in HOUR_BLOCKS], "hora"
    )
    out += ["", "### Com corte por hora do dia", ""]
    out += group_table(
        wc, hblock[wc.index], [f"{a:02d}-{b:02d} h" for a, b in HOUR_BLOCKS], "hora"
    )
    out += ["", "### Todas as horas por hora do dia", ""]
    out += group_table(
        df, hblock, [f"{a:02d}-{b:02d} h" for a, b in HOUR_BLOCKS], "hora"
    )
    out += ["", "### Sem corte: dia limpo contra dia com corte em outra hora", ""]
    out += group_table(
        nc,
        daytype[nc.index],
        ["dia sem corte nenhum", "dia com corte em outra hora"],
        "tipo de dia",
    )
    out += ["", "### Sem corte por mês", ""]
    out += group_table(nc, month[nc.index], sorted(set(month[nc.index])), "mês")
    out += ["", "### Com corte por mês", ""]
    out += group_table(wc, month[wc.index], sorted(set(month[wc.index])), "mês")
    out += [
        "",
        "### Decomposição do MSE sem corte (MSE = viés² + variância)",
        "",
        "| modelo | viés do modelo | viés do ONS | MSE do modelo | MSE do ONS | diferença de MSE | parcela do viés² (viés²_modelo − viés²_ONS) / diferença | IC do viés do modelo |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in ("R", "P"):
        s = res["no_cut"][m]
        share = (
            "n/d (o modelo ganha)"
            if s["gap"] <= 0
            else f"{100 * s['bias_share']:.0f} %"
        )
        out.append(
            f"| {m} | {s['bias_m']:+.2f} | {s['bias_o']:+.2f} | {s['mse_m']:.1f} | {s['mse_o']:.1f} | {s['gap']:+.1f} | {share} | {bias_cell((nc[m] - nc['y']).to_numpy(), day_nc)} |"
        )
    # potential-target quantification (cached H16 predictions)
    pot_ok = df["pot"].notna() & df["cut"].notna()
    d = df[pot_ok].copy()
    d["Y_pot"] = (d["y"] + d["cut"].clip(lower=0)).clip(0, cap)
    d["P_pot"] = d["P"] + (
        d["pot"] - d["R"]
    )  # indicative: lift of the potential model added to P
    ncp, wcp = d[d["cut"] <= CUT_FRAC * cap], d[d["cut"] > CUT_FRAC * cap]
    out += [
        "",
        "### Previsão de geração POTENCIAL (lê os caches da H16; sem treino novo)",
        "",
        "`A` = LightGBM multi-NWP com o alvo realizado (é o R); `pot` = o mesmo com o alvo `y + corte`; `P + (pot − A)` é uma **aproximação indicativa** da produção com o alvo potencial (soma à mistura de produção o que o alvo potencial muda no LightGBM; não foi treinada nem validada). Potencial = `y + corte` limitado à capacidade.",
        "",
        "| recorte | referência de erro | modelo | RMSE | viés | skill vs `val_previsao` (IC 95 %) |",
        "|---|---|---|---|---|---|",
    ]
    for label, part in (("sem corte", ncp), ("com corte", wcp)):
        dd = part.index.strftime("%Y-%m-%d").to_numpy()
        for name, col in (
            ("A (= R)", "R"),
            ("pot", "pot"),
            ("P", "P"),
            ("P + (pot − A)", "P_pot"),
        ):
            e = (part[col] - part["y"]).to_numpy()
            out.append(
                f"| {label} | realizado | {name} | {np.sqrt((e**2).mean()):.2f} | {bias_cell(e, dd)} | {skill_cell(part['y'], part[col], part['prev'], dd)} |"
            )
    dd = d.index.strftime("%Y-%m-%d").to_numpy()
    for name, col in (
        ("A (= R)", "R"),
        ("pot", "pot"),
        ("P", "P"),
        ("P + (pot − A)", "P_pot"),
    ):
        e = (d[col] - d["Y_pot"]).to_numpy()
        out.append(
            f"| todas | potencial | {name} | {np.sqrt((e**2).mean()):.2f} | {bias_cell(e, dd)} | {skill_cell(d['Y_pot'], d[col], d['prev'], dd)} |"
        )
    e_prev = (d["prev"] - d["Y_pot"]).to_numpy()
    out.append(
        f"| todas | potencial | `val_previsao` do ONS | {np.sqrt((e_prev**2).mean()):.2f} | {bias_cell(e_prev, dd)} | referência |"
    )
    out += [
        "",
        "Pareado, sem corte, contra o `A` (= R), skill = 1 − RMSE do modelo / RMSE de `A` (IC 95 %, blocos de 7 dias):",
        "",
        "| modelo | skill contra A, sem corte | skill contra A, com corte |",
        "|---|---|---|",
    ]
    for name, col in (("pot", "pot"), ("P", "P")):
        out.append(
            f"| {name} | {skill_cell(ncp['y'], ncp[col], ncp['R'], ncp.index.strftime('%Y-%m-%d').to_numpy())} | {skill_cell(wcp['y'], wcp[col], wcp['R'], wcp.index.strftime('%Y-%m-%d').to_numpy())} |"
        )
    res["potential_rows"] = len(d)
    return "\n".join(out) + "\n", res


# --------------------------------------------------------------------------- #
# Doc writing
# --------------------------------------------------------------------------- #


def prereg_sha(text: str) -> str:
    """sha256 of the text from the ``## Pré-registro`` line up to before ``## Resultado``."""
    keep, on = [], False
    for line in text.splitlines(keepends=True):
        if line.startswith("## Pré-registro"):
            on = True
        if line.startswith("## Resultado"):
            on = False
        if on:
            keep.append(line)
    return hashlib.sha256("".join(keep).encode()).hexdigest()


def replace_generated(text: str, body: str) -> str:
    a, b = MARK
    pattern = re.compile(re.escape(a) + r".*?" + re.escape(b), re.S)
    if not pattern.search(text):
        raise SystemExit(f"markers {MARK} not found")
    return pattern.sub(lambda _: f"{a}\n{body}\n{b}", text, count=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["1", "2", "all"], default="all")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.part in ("1", "all"):
        doc = DOC1.read_text()
        if prereg_sha(doc) != PREREG_SHA:
            raise SystemExit(
                "the frozen pre-registration text changed: refusing to run"
            )
        text = render1(part1())
        print(text)
        if not args.no_write:
            DOC1.write_text(replace_generated(doc, text))
            logger.info("wrote %s", DOC1)
    if args.part in ("2", "all"):
        text, _ = part2()
        print(text)
        if not args.no_write:
            doc = DOC2.read_text()
            DOC2.write_text(replace_generated(doc, text))
            logger.info("wrote %s", DOC2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
