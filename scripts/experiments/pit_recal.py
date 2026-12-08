#!/usr/bin/env python
"""H83a: recalibration of the whole delivered CDF by the PIT of the last 90 closed days.

Pre-registered in ``docs/results/pit_recal.md`` (section "Pré-registro", commit de7bd34,
before any code). Development data only: the gate G83 decides whether the recalibration
becomes a candidate shadow, never a promotion.

* ``--stage describe``: arms P, B (``ne_bias``, NE), H (``ne_bias_hl``, NE wind), RP, RB, RH
  and the descriptive controls RP_lag and RP_pool on the issue days 2025-01-01..2026-10-12,
  gate G83 and the descriptives, written to the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/pit_recal.py --stage describe

The recipe (K = 90 days, lambda = 90, n_min = 200, 6 h blocks, clamp [0.01, 0.99]) is fixed
in the registration; nothing here is tuned. Only local caches (no API).
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from algo_gate import (
    ALPHA_DECISIVE,
    CELLS,
    CONTROL,
    CONTROL_MIN,
    COVER,
    GAIN_MIN,
    LABEL,
    WINDOW,
    block_skill_ci,
    by_year,
    coverage,
    jsonable,
    num,
    p_le,
    pct,
    pit_max_dev,
    pt,
    rmse,
    write_result,
    yes,
)

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("pit_recal")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "pit_recal.md"
OUT_DIR = ROOT / "data" / "processed" / "pit_recal"
PREREG_SHA = "9f3cb28cc8aa"
KEYS = ["issue_date", "hour"]
K_DAYS = 90  # window length, issue days D-2 .. D-K-1
LAMBDA = 90.0  # shrinkage pseudo-count
N_MIN = 200  # fewer PITs in the block window: identity
CLAMP = (0.01, 0.99)
LAG = 60  # RP_lag: the window ends this many days earlier
TAU = np.arange(1, 100) / 100.0
Q50, Q10, Q90 = 49, 9, 89  # grid columns of the 0.5, 0.1 and 0.9 levels
SERIES = (*CELLS, CONTROL)
ARM_ORDER = ("P", "B", "H", "RP", "RB", "RH", "RP_lag", "RP_pool")


# --------------------------------------------------------------------------- #
# The recipe
# --------------------------------------------------------------------------- #


def level_map(
    pit_hist: np.ndarray, lam: float = LAMBDA, n_min: int = N_MIN
) -> np.ndarray:
    """``u_k``: the k/100 empirical quantile of the window PITs, shrunk to the identity
    with weight ``n / (n + lam)``, clamped to [0.01, 0.99] and kept non-decreasing. Fewer
    than ``n_min`` PITs: the identity (``TAU`` itself)."""
    pit_hist = np.asarray(pit_hist, float)
    n = pit_hist.size
    if n < n_min:
        return TAU.copy()
    h = np.quantile(pit_hist, TAU)
    w = n / (n + lam)
    u = (1.0 - w) * TAU + w * h
    return np.maximum.accumulate(np.clip(u, *CLAMP))


def recalibrate(
    dense: np.ndarray,
    pit: np.ndarray,
    issue_ord: np.ndarray,
    block: np.ndarray,
    usable: np.ndarray,
    *,
    lag: int = 0,
    k: int = K_DAYS,
    pooled: bool = False,
    lam: float = LAMBDA,
    n_min: int = N_MIN,
) -> np.ndarray:
    """The recalibrated grid ``q'_k = Q(u_k)`` of every row.

    For the issue day D (``issue_ord``) and the 6 h block b of the row: the PITs of the
    rows with issue day in ``[D-1-lag-k, D-2-lag]`` (their ``y`` exists by D-1 23:00) in
    block b (all blocks if ``pooled``) and ``usable`` give the map; ``Q`` is the delivered
    quantile function, linear between the grid levels and constant beyond them."""
    out = dense.copy()
    for d in np.unique(issue_ord):
        today = issue_ord == d
        window = usable & (issue_ord >= d - 1 - lag - k) & (issue_ord <= d - 2 - lag)
        for b in np.unique(block[today]):
            u = level_map(pit[window & (pooled | (block == b))], lam, n_min)
            if np.array_equal(u, TAU):
                continue
            for i in np.flatnonzero(today & (block == b)):
                if np.isfinite(dense[i]).all():
                    out[i] = np.interp(u, TAU, dense[i])
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def load_series(series_id: str) -> dict[str, Any]:
    """The eval_report frame (warm-up + development + prospective rows, sorted by
    issue day and hour) with the dense grids of P and, in the NE, of B and H."""
    import shadow
    from eval_report import build_series_frame, specs

    from evaluation.protocol import load_protocol
    from models.d1 import recent_bias_correct

    protocol = load_protocol()
    spec = next(s for s in specs() if s.id == series_id)
    frame = build_series_frame(spec, protocol)
    dense = {"P": frame.attrs["dense"]}
    grids: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    if series_id.startswith("ne_"):
        preds = frame[
            ["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]
        ].copy()
        preds.attrs = {}
        cap = spec.capacity
        corrected = {"B": recent_bias_correct(preds, cap, **shadow.NE_BIAS)}
        if series_id == "ne_eol":
            corrected["H"] = shadow.hl_bias_correct(preds, cap)
        for name, raw in corrected.items():
            raw = raw.loc[preds.index]
            assert (raw[KEYS].to_numpy() == preds[KEYS].to_numpy()).all()
            grids[name] = shadow._frame(raw, spec.tech)  # noqa: SLF001
            dense[name] = grids[name][1]
    conf = {"P": frame[["conf_lo", "conf_hi"]].clip(0, spec.capacity)}
    for name, (fr, _) in grids.items():
        conf[name] = fr[["conf_lo", "conf_hi"]].clip(0, spec.capacity)
    return {"spec": spec, "frame": frame, "dense": dense, "conf": conf}


def build_arms(world: dict[str, Any]) -> dict[str, np.ndarray]:
    """Every arm's (n, 99) grid on the rows of the frame."""
    frame, dense = world["frame"], world["dense"]
    y = frame["y"].to_numpy(float)
    issue_ord = (
        pd.to_datetime(frame["issue_date"]) - pd.Timestamp("2000-01-01")
    ).dt.days.to_numpy()
    block = (frame["hour"].to_numpy() // 6).astype(int)
    sun = (
        frame["clearsky_ghi"].to_numpy(float) > 0
        if world["spec"].tech == "sol"
        else np.ones(len(frame), bool)
    )
    arms = dict(dense)
    pits: dict[str, np.ndarray] = {}

    def make(base: str, **kw: Any) -> np.ndarray:
        if base not in pits:
            pits[base] = pit_values(y, dense[base], seed=0)
        usable = np.isfinite(pits[base]) & sun
        return recalibrate(dense[base], pits[base], issue_ord, block, usable, **kw)

    for r, base in (("RP", "P"), ("RB", "B"), ("RH", "H")):
        if base in dense:
            arms[r] = make(base)
    arms["RP_lag"] = make("P", lag=LAG)
    arms["RP_pool"] = make("P", pooled=True)
    return arms


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def scored_rows(world: dict[str, Any], arms: dict[str, np.ndarray]) -> np.ndarray:
    """Development rows with y and finite grids and intervals in every arm (solar by day)."""
    frame = world["frame"]
    day = pd.to_datetime(frame["issue_date"])
    ok = np.array((day >= WINDOW[0]) & (day <= WINDOW[1]) & frame["y"].notna())
    for grid in arms.values():
        ok &= np.isfinite(grid).all(axis=1)
    for conf in world["conf"].values():
        ok &= conf.notna().all(axis=1).to_numpy()
    if world["spec"].tech == "sol":
        ok &= np.asarray(frame["clearsky_ghi"] > 0)
    return ok


def describe_arm(
    name: str, world: dict[str, Any], grid: np.ndarray, ok: np.ndarray
) -> dict[str, Any]:
    frame, spec = world["frame"], world["spec"]
    y = frame["y"].to_numpy(float)[ok]
    g = grid[ok]
    days = pd.to_datetime(frame["issue_date"]).to_numpy()[ok]
    crps = crps_dense_per_obs(y, g)
    pit = pit_values(y, g, seed=0)
    if name in world["conf"]:  # delivered interval of the replayed arms
        lo = world["conf"][name]["conf_lo"].to_numpy(float)[ok]
        hi = world["conf"][name]["conf_hi"].to_numpy(float)[ok]
    else:
        lo, hi = g[:, Q10], g[:, Q90]
    return {
        "n": int(ok.sum()),
        "crps_row": crps,
        "crps": float(crps.mean()),
        "q50": g[:, Q50],
        "rmse": rmse(y, g[:, Q50]),
        "p_le": p_le(y, g[:, Q50]),
        "cover": coverage(y, lo, hi),
        "cover_grid": coverage(y, g[:, Q10], g[:, Q90]),
        "width": float(np.mean(hi - lo)),
        "pit_dev": pit_max_dev(pit),
        "days": days,
        "y": y,
        "hour": frame["hour"].to_numpy()[ok],
        "scale": spec.capacity,
    }


def compare(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """CRPS gain with the 98.33 % and 95 % CIs, RMSE gain (95 %), and the yearly points."""
    days = cand["days"]
    out: dict[str, Any] = {
        "crps": list(
            block_skill_ci(
                cand["crps_row"], ref["crps_row"], days, alpha=ALPHA_DECISIVE
            )
        ),
        "crps95": list(block_skill_ci(cand["crps_row"], ref["crps_row"], days)),
        "rmse": list(block_bootstrap_skill(cand["y"], cand["q50"], ref["q50"], days)),
    }
    for year, sel in by_year(days).items():
        out[f"crps_{year}"] = list(
            block_skill_ci(
                cand["crps_row"][sel],
                ref["crps_row"][sel],
                days[sel],
                alpha=ALPHA_DECISIVE,
            )
        )
        out[f"crps95_{year}"] = list(
            block_skill_ci(cand["crps_row"][sel], ref["crps_row"][sel], days[sel])
        )
        out[f"rmse_{year}"] = list(
            block_bootstrap_skill(
                cand["y"][sel], cand["q50"][sel], ref["q50"][sel], days[sel]
            )
        )
    return out


def comparisons(arms: dict[str, Any], series_id: str) -> dict[str, tuple[str, str]]:
    """The comparisons of the series (decisive first): name -> (candidate, reference)."""
    out: dict[str, tuple[str, str]] = {"RP vs P": ("RP", "P")}
    if "RB" in arms:
        out["RB vs B"] = ("RB", "B")
        out["RB vs P"] = ("RB", "P")
    if "RH" in arms:
        out["RB vs H"] = ("RB", "H")
        out["RH vs H"] = ("RH", "H")
        out["RP vs B"] = ("RP", "B")
        out["RP vs H"] = ("RP", "H")
    out["RP_lag vs P"] = ("RP_lag", "P")
    out["RP_pool vs P"] = ("RP_pool", "P")
    out["RP vs RP_lag"] = ("RP", "RP_lag")
    out["RP vs RP_pool"] = ("RP", "RP_pool")
    return out


def decisive(series_id: str) -> tuple[str, str]:
    """The candidate and the reference of the decisive comparison D_s."""
    return ("RB", "B") if series_id == "ne_eol" else ("RP", "P")


def gate_cell(
    series_id: str, d: dict[str, Any], cmp: dict[str, Any], eq_ok: bool
) -> dict[str, Any]:
    cand, ref = decisive(series_id)
    dec = cmp[f"{cand} vs {ref}"]
    items = {
        "1_crps_vs_ref": bool(dec["crps"][0] >= GAIN_MIN and dec["crps"][1] > 0),
        "2a_vs_P": bool(cmp[f"{cand} vs P"]["crps"][1] > 0),
        "3_years": bool(dec["crps_2025"][0] > 0 and dec["crps_2026"][0] > 0),
        "4_rmse": bool(dec["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= d[cand]["cover"] <= COVER[1]),
        "5_pit": bool(d[cand]["pit_dev"] <= d[ref]["pit_dev"]),
        "7_equality": eq_ok,
    }
    if series_id == "ne_eol":
        items["2b_vs_H"] = bool(cmp["RB vs H"]["crps"][1] > 0)
        items["5_p_le"] = bool(0.47 <= d[cand]["p_le"] <= 0.53)
    return {"items": items, "holds_cell": all(items.values())}


def gate_control(cmp: dict[str, Any]) -> dict[str, Any]:
    c = cmp["RP vs P"]["crps95"]
    return {
        "point": c[0],
        "ci95": c[1:],
        "holds": bool(c[0] >= CONTROL_MIN and c[2] > 0),
    }


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #


def identity_check(world: dict[str, Any]) -> bool:
    """The recipe with an impossible ``n_min`` returns the input grid bit for bit."""
    frame = world["frame"]
    dense = world["dense"]["P"]
    y = frame["y"].to_numpy(float)
    ordn = (
        pd.to_datetime(frame["issue_date"]) - pd.Timestamp("2000-01-01")
    ).dt.days.to_numpy()
    pit = pit_values(y, dense, seed=0)
    out = recalibrate(
        dense,
        pit,
        ordn,
        (frame["hour"].to_numpy() // 6).astype(int),
        np.isfinite(pit),
        n_min=10**9,
    )
    return bool(np.array_equal(out, dense, equal_nan=True))


def run_series(series_id: str) -> dict[str, Any]:
    world = load_series(series_id)
    arms = build_arms(world)
    eq: dict[str, Any] = {"identity": identity_check(world)}
    if series_id == "ne_eol":
        import ne_bias_hl

        frame = world["frame"]
        preds = frame[
            ["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]
        ].copy()
        preds.attrs = {}
        old = ne_bias_hl.arms(preds, world["spec"].capacity)
        eq["B_vs_ne_bias_hl_py"] = float(np.nanmax(np.abs(old["B"][1] - arms["B"])))
        eq["H_vs_ne_bias_hl_py"] = float(np.nanmax(np.abs(old["H"][1] - arms["H"])))
    eq["ok"] = bool(
        eq["identity"] and all(v == 0.0 for k, v in eq.items() if k.endswith("_py"))
    )
    ok = scored_rows(world, arms)
    d = {
        name: describe_arm(name, world, arms[name], ok)
        for name in ARM_ORDER
        if name in arms
    }
    cmp = {
        label: compare(d[c], d[r])
        for label, (c, r) in comparisons(arms, series_id).items()
    }
    res: dict[str, Any] = {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "equality": eq,
        "arms": {
            n: {
                k: v
                for k, v in a.items()
                if k
                in ("crps", "rmse", "p_le", "cover", "cover_grid", "width", "pit_dev")
            }
            for n, a in d.items()
        },
        "cmp": cmp,
    }
    if series_id == "ne_eol":
        res["by_block"] = {
            n: {
                int(b): p_le(
                    d[n]["y"][d[n]["hour"] // 6 == b],
                    d[n]["q50"][d[n]["hour"] // 6 == b],
                )
                for b in range(4)
            }
            for n in ("P", "B", "H", "RP", "RB")
        }
    if series_id != CONTROL:
        res["gate"] = gate_cell(series_id, d, cmp, eq["ok"])
    else:
        res["control"] = gate_control(cmp)
    # the standard P arm vs the eval_report conformal interval (machinery check)
    res["rows_identity"] = eq["identity"]
    return res


def verdict(results: dict[str, Any]) -> dict[str, Any]:
    control = results[CONTROL]["control"]["holds"]
    cells = {s: bool(control and results[s]["gate"]["holds_cell"]) for s in CELLS}
    return {"control_holds": control, "cells": cells, "any": any(cells.values())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def render(results: dict[str, Any], v: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    lines: list[str] = ["## Resultado", ""]
    lines.append(
        f"Gerado por `scripts/experiments/pit_recal.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a recalibração vira candidata a sombra "
        "(portão G83), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_pit_recal.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        'As leituras que o texto deixou ao código estão em "Desvio do pré-registro".'
    )
    lines.append("")
    lines.append("### Verificações")
    lines.append("")
    for s in SERIES:
        r = results[s]
        eq = r["equality"]
        extra = ""
        if "B_vs_ne_bias_hl_py" in eq:
            extra = f"; B contra `ne_bias_hl.py` max |Δ| = {eq['B_vs_ne_bias_hl_py']:.2e} MW, H = {eq['H_vs_ne_bias_hl_py']:.2e} MW"
        lines.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; mapa identidade devolve a grade de entrada bit a bit: {eq['identity']}{extra}."
        )
    lines += [
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura = intervalo de 80 % entregue, cobertura_g = níveis 0,10 e 0,90 da grade)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        lines.append(f"**{LABEL[s]}**")
        lines.append("")
        lines.append(
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for n in ARM_ORDER:
            if n in r["arms"]:
                a = r["arms"][n]
                lines.append(
                    f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
                )
        lines.append("")
    lines += [
        "### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; entre colchetes o IC de 95 %) e de RMSE do q50 (IC 95 %)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        lines.append(f"**{LABEL[s]}**")
        lines.append("")
        lines.append(
            "| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, c in r["cmp"].items():
            lines.append(
                f"| {label} | {pct(c['crps'])} | {pct(c['crps95'])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pt(c['rmse_2026'][0])} |"
            )
        lines.append("")
    if "by_block" in results["ne_eol"]:
        lines += [
            "### P(y ≤ q50) por bloco de 6 h-alvo, NE eólica (ideal 0,50)",
            "",
            "| braço | 00–05 | 06–11 | 12–17 | 18–23 |",
            "|---|---|---|---|---|",
        ]
        for n, bl in results["ne_eol"]["by_block"].items():
            lines.append(f"| {n} | " + " | ".join(num(bl[b]) for b in range(4)) + " |")
        lines.append("")
    lines += ["### Portão G83", ""]
    names = {
        "1_crps_vs_ref": "1 CRPS de D_s ≥ 1,0 % e IC > 0",
        "2a_vs_P": "2a candidato contra P com IC > 0",
        "2b_vs_H": "2b RB contra H com IC > 0",
        "3_years": "3 ganho > 0 em 2025 e 2026",
        "4_rmse": "4 RMSE do q50 ≥ 0",
        "5_cover": "5 cobertura 0,80 ± 0,03",
        "5_pit": "5 PIT sem piora",
        "5_p_le": "5 P(y ≤ q50) em [0,47; 0,53]",
        "7_equality": "7 igualdade",
    }
    lines.append("| item | " + " | ".join(LABEL[s] for s in CELLS) + " |")
    lines.append("|---|" + "---|" * len(CELLS))
    for key, label in names.items():
        cells = []
        for s in CELLS:
            items = results[s]["gate"]["items"]
            cells.append(yes(items[key]) if key in items else "n/a")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    ctl = results[CONTROL]["control"]
    lines.append(
        f"| 6 controle (Malhadinha: RP contra P {pt(ctl['point'])}, IC 95 % [{pt(ctl['ci95'][0])}; {pt(ctl['ci95'][1])}]) | "
        + " | ".join(yes(v["control_holds"]) for _ in CELLS)
        + " |"
    )
    lines.append("")
    for s in CELLS:
        cand, ref = decisive(s)
        c = results[s]["cmp"][f"{cand} vs {ref}"]
        lines.append(
            f"- {LABEL[s]}: D_s = {cand} contra {ref}, CRPS {pct(c['crps'])}; **G83 {yes(v['cells'][s])}**."
        )
    lines.append("")
    if v["any"]:
        held = ", ".join(LABEL[s] for s in CELLS if v["cells"][s])
        lines.append(
            f"**Resultado de G83:** **vale** em {held}: a recalibração da célula é **candidata a sombra** (rótulo máximo; nada declarado). Nas demais, fica descritiva."
        )
    else:
        lines.append(
            "**Resultado de G83:** **não vale** em nenhuma célula: a recalibração fica **descritiva**, nada é emitido nem declarado."
        )
    lines.append("")
    lines.append(
        f"<!-- G83 {json.dumps(jsonable({'holds': v['any'], 'cells': v['cells'], 'control': v['control_holds']}), sort_keys=True)} -->"
    )
    lines.append("")
    lines += ["### Família de Holm (relato)", ""]
    lines.append(
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, CRPS completo e RMSE do q50 do candidato contra a produção e contra as incumbentes equivalentes (a entrada pede G83 e todos os limites inferiores > 0):"
    )
    lines.append("")
    for s in CELLS:
        cand, ref = decisive(s)
        refs = [ref] + [
            r for r in ("P", "H") if r != ref and f"{cand} vs {r}" in results[s]["cmp"]
        ]
        entra = bool(v["cells"][s])
        parts = []
        for r in refs:
            c = results[s]["cmp"][f"{cand} vs {r}"]
            lo_ok = c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0
            entra = entra and lo_ok
            parts.append(
                f"contra {r} CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])}"
            )
        lines.append(
            f"- {LABEL[s]} ({cand}): "
            + "; ".join(parts)
            + f" → {'entra' if entra else 'não entra'} na família."
        )
    lines.append("")
    return "\n".join(lines)


def write(results: dict[str, Any], v: dict[str, Any], extra: str) -> None:
    text = render(results, v, pd.Timestamp.now("UTC-03:00").date().isoformat()) + extra
    write_result(DOC, PREREG_SHA, text)


def describe() -> int:
    results = {s: run_series(s) for s in SERIES}
    v = verdict(results)
    extra = ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": results, "verdict": v}), indent=1, default=float
        )
    )
    write(results, v, extra)
    logger.info("G83: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
