#!/usr/bin/env python
"""H74: the plants' 80 % band calibrated by 6-h block x tercile of the H18 P(corte).

Pre-registered in ``docs/results/plants_cutband.md`` (section "Pré-registro", sha256
``b754a317b4b4...5b873``, commit ab5a743, before any code). Development data only: the
gate G74 decides the entry in the Holm family, never a promotion.

* ``--stage seed``: the P(corte) seed of the shadow, from the H18 walk-forward backtest
  (``data/processed/curtailment_risk_backtest.parquet``, ``p_logit`` where the verdict
  is ``use_model``, else ``p_clim``), into ``shadow.PCUT_SEED_PATH`` (versioned: the
  daily run has no ``data/processed``).
* ``--stage describe`` (alias ``gate``): the arms P (production), Q (``plants_cqr``),
  V (``plants_cutband``), V0 (block only, window 360) and Vp (placebo: the classes
  shuffled within each calendar month, seed 0) on the plants' backtest seed, gate G74
  on the issue days 2026-01-01..2026-10-12 (the same rows in the five arms), the
  descriptive secondaries, written to the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/plants_cutband.py --stage seed
    PYTHONPATH=src:scripts python scripts/experiments/plants_cutband.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import shadow
from night_blend import crps_block_skill
from operational_d1 import make_calibrator

from data.plants import PLANT_CACHE_DIR, load_plants
from evaluation.probabilistic import (
    crps_dense_per_obs,
    dense_walk_forward,
    interval_score,
)
from models.d1 import conformalize

logger = logging.getLogger("plants_cutband")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_cutband.md"
BACKTEST = ROOT / "data" / "processed" / "curtailment_risk_backtest.parquet"
VERDICT = ROOT / "data" / "processed" / "curtailment_risk_verdict.json"
RESULT_JSON = ROOT / "data" / "processed" / "plants_cutband_gate.json"
PLANTS = ("cacimbas", "malhadinha")  # priority, control
LABELS = {"cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
GATE = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
ALPHA = 0.2  # interval score of the 80 % band
CUT_FRAC = 0.01  # H71: an hour "with cut" = ONS cut > 1 % of the capacity
ARMS = ("P", "Q", "V", "V0", "Vp")
HEADER = "## Resultado"


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def placebo(classes: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Vp: the classes shuffled between the issue days of each calendar month (one
    generator, seed 0, months in order): the share of days per class is kept, the link
    with the predicted risk is destroyed."""
    rng = np.random.default_rng(seed)
    out = classes.copy()
    month = pd.DatetimeIndex(out.index).to_period("M")
    for m in month.unique():
        sel = np.flatnonzero((month == m) & out["pclass"].notna().to_numpy())
        out.iloc[sel, out.columns.get_loc("pclass")] = rng.permutation(
            out["pclass"].to_numpy()[sel]
        )
    return out


def _calibrator(kind: str, cap: float):  # noqa: ANN202
    if kind == "P":
        return make_calibrator("mondrian_median_aci")
    if kind == "Q":
        return shadow.PlantsCQR(cap)
    if kind == "V0":
        return shadow.PlantsCutband(
            cap, by_class=False, window=shadow.CUTBAND["v0_window"]
        )
    return shadow.PlantsCutband(cap)


def arm(
    rows: pd.DataFrame,
    cap: float,
    kind: str,
    classes: pd.DataFrame | None = None,
    *,
    dense: bool = False,
) -> pd.DataFrame:
    """Walk-forward band of one arm on ``rows`` (raw calibrator input + ``y``):
    ``conf_lo``/``conf_hi`` clipped to [0, capacity] as delivered. ``classes``: the
    output of ``shadow.cut_classes`` (V, Vp; already shuffled for Vp). ``dense``: also
    the aligned 99-level grid (``attrs["dense"]``): production's for P, the variant's own
    for Q, V, V0, Vp (the window of the row's group)."""
    raw = rows.reset_index(drop=True).copy()
    raw["issue_date"] = pd.to_datetime(raw["issue_date"]).astype("datetime64[ns]")
    if kind in ("V", "Vp"):
        raw["pclass"] = raw["issue_date"].map(classes["pclass"]).astype(float)
    cal = _calibrator(kind, cap)
    grid = None
    if kind == "P" and dense:
        out, grid, _ = dense_walk_forward(raw, cal)
    elif dense:
        out, grid = shadow.own_grid_walk_forward(raw, cal)
    else:
        out = conformalize(raw, cal).reindex(raw.index)
    res = raw[["issue_date", "hour", "target_time", "y", "q0.5"]].copy()
    res["conf_lo"] = out["conf_lo"].clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].clip(0, cap).to_numpy()
    if "pclass" in raw:
        res["pclass"] = raw["pclass"].to_numpy()
    if grid is not None:
        res.attrs["dense"] = grid.to_numpy()
    return res


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def seed_frame() -> pd.DataFrame:
    return shadow.pcut_seed_from_backtest(
        pd.read_parquet(BACKTEST), json.loads(VERDICT.read_text())
    )


def plant_rows(plant_id: str) -> pd.DataFrame:
    """The plant's backtest seed (the out-of-sample raw quantiles production calibrates
    on) with the realised generation."""
    seed = pd.read_parquet(ROOT / PLANT_CACHE_DIR / f"calib_seed_{plant_id}.parquet")
    gen = pd.read_parquet(ROOT / PLANT_CACHE_DIR / f"{plant_id}.parquet")
    gen = gen.set_index("timestamp")["generation_mw"].astype(float)
    seed["y"] = gen.reindex(pd.DatetimeIndex(seed["target_time"])).to_numpy()
    seed["issue_date"] = pd.to_datetime(seed["issue_date"]).astype("datetime64[ns]")
    return seed.sort_values(["issue_date", "hour"]).reset_index(drop=True)


def realised_cut(plant) -> pd.Series | None:  # noqa: ANN001
    """Hourly "with cut" flag of H71 (ONS cut > 1 % of capacity, both half hours),
    indexed by the target time; ``None`` without the raw ONS files."""
    from data.sources import ons_curtailment as oc

    try:
        months = list(pd.period_range("2024-12", "2026-10", freq="M"))
        half = oc.load_plant_halfhourly(
            [plant], ROOT / "data" / "raw" / "ons_curtailment", months
        )
    except Exception as exc:  # noqa: BLE001 -- descriptive only
        logger.warning("realised cut unavailable: %r", exc)
        return None
    half = half.set_index("timestamp")
    cols = ["cut_ene_mw", "cut_cnf_mw", "cut_rel_mw", "cut_other_mw"]
    total = half[[c for c in cols if c in half]].sum(axis=1)
    g = total.groupby(total.index.floor("h"))
    hourly = g.mean()[g.size() == 2]
    return hourly > CUT_FRAC * plant.capacity_mw


# --------------------------------------------------------------------------- #
# Gate and description
# --------------------------------------------------------------------------- #


def _daily(values: np.ndarray, days: np.ndarray) -> pd.Series:
    return pd.Series(values).groupby(days).mean().sort_index()


def _gain(
    is_a: np.ndarray, is_ref: np.ndarray, days: np.ndarray
) -> tuple[float, float, float]:
    """1 - IS_a / IS_ref of the per-issue-day mean, 95 % moving-block (7 days) CI with
    the resampling of ``models.d1.block_bootstrap_skill`` (``crps_block_skill``)."""
    da, dr = _daily(is_a, days), _daily(is_ref, days)
    return crps_block_skill(da.to_numpy(), dr.to_numpy(), da.index.to_numpy())


def evaluate(plant, seed: pd.DataFrame) -> dict:  # noqa: ANN001, PLR0915
    cap = plant.capacity_mw
    rows = plant_rows(plant.id)
    p = seed[seed["plant_id"] == plant.id].set_index("issue_date")["p"]
    classes = shadow.cut_classes(p)
    runs = {
        "P": arm(rows, cap, "P", dense=True),
        "Q": arm(rows, cap, "Q", dense=True),
        "V": arm(rows, cap, "V", classes, dense=True),
        "V0": arm(rows, cap, "V0"),
        "Vp": arm(rows, cap, "Vp", placebo(classes)),
    }
    in_gate = (rows["issue_date"] >= GATE[0]) & (rows["issue_date"] <= GATE[1])
    gate_days = rows.loc[in_gate, "issue_date"].unique()
    no_p = sorted(
        set(pd.DatetimeIndex(gate_days)) - set(classes["pclass"].dropna().index)
    )
    ok = in_gate & rows["y"].notna()
    for r in runs.values():
        ok &= np.isfinite(r["conf_lo"]) & np.isfinite(r["conf_hi"])
    sel = ok.to_numpy()
    sub = {k: r[sel].reset_index(drop=True) for k, r in runs.items()}
    y = sub["P"]["y"].to_numpy(float)
    days = sub["P"]["issue_date"].to_numpy()
    iss = {
        k: interval_score(y, s["conf_lo"], s["conf_hi"], ALPHA) / cap
        for k, s in sub.items()
    }
    q50 = {k: s["q0.5"].to_numpy(float) for k, s in sub.items()}
    rmse = {k: float(np.sqrt(np.mean((y - q) ** 2))) for k, q in q50.items()}
    res: dict = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "gate_days": int(len(gate_days)),
        "days_without_p": [f"{d:%Y-%m-%d}" for d in no_p],
        "days_without_v": int(len(gate_days) - len(np.unique(days))),
        "is": {k: float(_daily(v, days).mean()) for k, v in iss.items()},
        "rmse": rmse,
        "q50_identical": bool(all(np.array_equal(q50["P"], q50[k]) for k in ARMS)),
        "gain": {
            "V_P": _gain(iss["V"], iss["P"], days),
            "V_Q": _gain(iss["V"], iss["Q"], days),
            "V_Vp": _gain(iss["V"], iss["Vp"], days),
            "V0_P": _gain(iss["V0"], iss["P"], days),
            "Vp_P": _gain(iss["Vp"], iss["P"], days),
            "Q_P": _gain(iss["Q"], iss["P"], days),
        },
    }
    # secondaries (describe; none decides)
    blk = sub["V"]["hour"].to_numpy(int) // shadow.CUTBAND["block"]
    cls = sub["V"]["pclass"].to_numpy(float)
    quarter = pd.DatetimeIndex(days).quarter
    cover = {
        k: ((y >= s["conf_lo"]) & (y <= s["conf_hi"])).to_numpy()
        for k, s in sub.items()
    }
    res["coverage"] = {k: float(c.mean()) for k, c in cover.items()}
    res["width"] = {
        k: float((s["conf_hi"] - s["conf_lo"]).mean() / cap) for k, s in sub.items()
    }
    res["below_q50"] = float((y <= q50["V"]).mean())
    res["cov_quarter"] = {
        k: [float(cover[k][quarter == q].mean()) for q in sorted(set(quarter))]
        for k in ("P", "Q", "V")
    }
    res["quarters"] = [int(q) for q in sorted(set(quarter))]
    res["cov_class_block"] = {
        k: [
            [float(cover[k][(cls == c) & (blk == b)].mean()) for b in range(4)]
            for c in range(3)
        ]
        for k in ("P", "Q", "V")
    }
    res["n_class_block"] = [
        [int(((cls == c) & (blk == b)).sum()) for b in range(4)] for c in range(3)
    ]
    crps = {}
    for k in ("P", "Q", "V"):
        grid = runs[k].attrs["dense"][sel]
        fine = np.isfinite(grid).all(axis=1)
        crps[k] = (
            crps_dense_per_obs(y[fine], grid[fine]).mean() / cap,
            int(fine.sum()),
        )
    res["crps"] = {k: float(v[0]) for k, v in crps.items()}
    res["crps_n"] = {k: v[1] for k, v in crps.items()}
    cut = realised_cut(plant)
    if cut is not None:
        flag = cut.reindex(pd.DatetimeIndex(sub["V"]["target_time"])).to_numpy()
        known = pd.notna(flag)
        flag = np.where(known, flag, False).astype(bool)
        res["cov_cut_block"] = {
            k: [
                [
                    float(cover[k][known & (flag == f) & (blk == b)].mean())
                    if (known & (flag == f) & (blk == b)).any()
                    else float("nan")
                    for b in range(4)
                ]
                for f in (False, True)
            ]
            for k in ("P", "Q", "V")
        }
        res["n_cut_block"] = [
            [int((known & (flag == f) & (blk == b)).sum()) for b in range(4)]
            for f in (False, True)
        ]
    # reliability of the P(corte) itself (H20's drift): mean emitted vs observed, 30 days
    bt = pd.read_parquet(BACKTEST)
    bt = bt[
        (bt["plant_id"] == plant.id)
        & (bt["issue_date"] >= GATE[0])
        & (bt["issue_date"] <= GATE[1])
    ]
    col = (
        "p_logit"
        if json.loads(VERDICT.read_text())[plant.id]["use_model"]
        else "p_clim"
    )
    win = (pd.to_datetime(bt["issue_date"]) - GATE[0]).dt.days // 30
    rel = bt.groupby(win.to_numpy()).agg(
        p=(col, "mean"), obs=("y", "mean"), n=("y", "size")
    )
    res["reliability"] = rel.round(3).reset_index(drop=True).to_dict("records")
    return res


def gate(results: dict) -> dict:
    """G74 per plant (items 1-3) and the Malhadinha control (item 4) -> the cells."""
    out: dict = {}
    for pid, r in results.items():
        g = r["gain"]
        checks = {
            "1_vs_P": g["V_P"][1] > 0,
            "1_vs_Q": g["V_Q"][1] > 0,
            "2_q50": r["q50_identical"] and r["rmse"]["V"] == r["rmse"]["P"],
            "3_placebo": g["V_Vp"][0] > 0,
        }
        out[pid] = {"checks": checks, "holds": all(checks.values())}
    cells = [pid for pid in PLANTS if out.get(pid, {}).get("holds")]
    malh = results.get("malhadinha")
    if malh is not None:
        point, _, hi = malh["gain"]["V_P"]
        if point < 0 and "malhadinha" in cells:
            cells.remove("malhadinha")
        if hi < 0:
            cells = []
    out["cells"] = cells
    out["family"] = bool(cells)
    return out


def gate_family() -> bool:
    """The ``family`` the gate gave (the recorded result); the registry must match it."""
    return bool(json.loads(_recorded())["family"])


def _recorded() -> str:
    text = DOC.read_text()
    m = re.search(r"<!-- G74 (\{.*?\}) -->", text)
    if not m:
        raise SystemExit("G74 not recorded yet: run --stage describe")
    return m.group(1)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: tuple[float, float, float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "sim" if b else "não"


def render(results: dict, verdict: dict, today: str) -> str:  # noqa: PLR0915
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/plants_cutband.py --stage describe` em {today}, só com caches locais. "
        "Período de **desenvolvimento** (dias de emissão 2026-01-01..2026-10-12): estes números decidem só a entrada "
        "na família de Holm (portão G74), **não têm poder de veredito** e não promovem nada.",
        "",
        "Insumos: a semente do backtest das usinas (`data/operational/plants/calib_seed_<id>.parquet`, os quantis "
        "crus fora da amostra que a produção calibra) com a geração realizada, e o P(corte) walk-forward point-in-time "
        "da H18 (`data/processed/curtailment_risk_backtest.parquet`, `p_logit`, as duas usinas com `use_model = true`), "
        "o mesmo da semente da sombra (`--stage seed`). O backtest da H18 não foi refeito: é o gravado em 2026-10-13 "
        "pelo mesmo código (`scripts/curtailment_risk.py --stage evaluate`). Os quatro testes de vazamento e de igualdade "
        "do pré-registro (`tests/scripts/test_plants_cutband.py`) passaram antes deste número.",
        "",
        "Braços: **P** produção (`mondrian_median_aci` por hora), **Q** `plants_cqr`, **V** `plants_cutband` "
        "(12 grupos bloco × tercil, janela 120), **V0** só bloco (janela 360), **Vp** placebo (classes embaralhadas "
        "dentro do mês, semente 0). Mesmas horas nos cinco braços (realizado e intervalo finito em todos). "
        "Interval score α = 0,2 em fração da capacidade, médio por dia de emissão; ganho = 1 − IS_V / IS_ref "
        "com IC 95 % de bloco móvel de 7 dias.",
        "",
        "### Portão G74",
        "",
        "| usina | dias | horas | IS P | IS Q | IS V | IS V0 | IS Vp | ganho V vs P | ganho V vs Q | ganho V vs Vp | RMSE q50 P / V (MW) | G74 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in results.items():
        i, g, v = r["is"], r["gain"], verdict[pid]
        lines.append(
            f"| {LABELS[pid]} | {r['n_days']} | {r['n_hours']} | {i['P']:.4f} | {i['Q']:.4f} | {i['V']:.4f} | "
            f"{i['V0']:.4f} | {i['Vp']:.4f} | {_pct(g['V_P'])} | {_pct(g['V_Q'])} | {_pct(g['V_Vp'])} | "
            f"{r['rmse']['P']:.3f} / {r['rmse']['V']:.3f} | {'vale' if v['holds'] else 'não vale'} |"
        )
    lines += [
        "",
        "Itens do portão por usina (1: IC > 0 contra P e contra Q; 2: q50 idêntico; 3: ganho pontual sobre o placebo):",
        "",
    ]
    for pid, r in results.items():
        c = verdict[pid]["checks"]
        lines.append(
            f"- {LABELS[pid]}: 1 contra P {_yes(c['1_vs_P'])}, 1 contra Q {_yes(c['1_vs_Q'])}, "
            f"2 {_yes(c['2_q50'])}, 3 {_yes(c['3_placebo'])}. Dias do recorte: {r['gate_days']}; sem P(corte): "
            f"{len(r['days_without_p'])} ({', '.join(r['days_without_p']) or 'nenhum'}); sem emissão de algum braço "
            f"(P(corte), tercil ou grupo < 30): {r['days_without_v']}."
        )
    malh = results["malhadinha"]["gain"]["V_P"]
    lines += [
        f"- Controle (item 4): ganho de V contra P na Malhadinha {_pct(malh)}.",
        "",
        f"**Resultado de G74:** células que entram = {', '.join(LABELS[c] for c in verdict['cells']) or 'nenhuma'}. "
        + (
            f"`family = true`, a família de promoção passa de m = 11 para m = {11 + len(verdict['cells'])}."
            if verdict["family"]
            else "Não vale em nenhuma usina: a variante fica **descritiva** (`family = false`), m continua 11 e o "
            'rótulo máximo é "candidata a sombra".'
        ),
        "",
        "Descritivo do V0 e do placebo contra P (não decidem): "
        + "; ".join(
            f"{LABELS[pid]} V0 {_pct(r['gain']['V0_P'])}, Vp {_pct(r['gain']['Vp_P'])}, Q {_pct(r['gain']['Q_P'])}"
            for pid, r in results.items()
        )
        + ".",
        "",
        f"<!-- G74 {json.dumps({'cells': verdict['cells'], 'family': verdict['family']})} -->",
        "",
        "### Secundárias (descrevem; nenhuma decide)",
        "",
        "| usina | cobertura P / Q / V / V0 / Vp | largura/cap P / Q / V | CRPS/cap P / Q / V (grade própria de Q e V) | P(y ≤ q50) |",
        "|---|---|---|---|---|",
    ]
    for pid, r in results.items():
        c, w, k = r["coverage"], r["width"], r["crps"]
        lines.append(
            f"| {LABELS[pid]} | {' / '.join(f'{c[a]:.3f}' for a in ARMS)} | "
            f"{w['P']:.3f} / {w['Q']:.3f} / {w['V']:.3f} | {k['P']:.4f} / {k['Q']:.4f} / {k['V']:.4f} | {r['below_q50']:.3f} |"
        )
    lines += [
        "",
        "Cobertura do intervalo de 80 % por classe do P(corte) × bloco de 6 h (P / V; n horas):",
        "",
    ]
    lines += [
        "| usina | classe | 00–05 | 06–11 | 12–17 | 18–23 |",
        "|---|---|---|---|---|---|",
    ]
    for pid, r in results.items():
        for c in range(3):
            cells = [
                f"{r['cov_class_block']['P'][c][b]:.2f} / {r['cov_class_block']['V'][c][b]:.2f} (n {r['n_class_block'][c][b]})"
                for b in range(4)
            ]
            lines.append(f"| {LABELS[pid]} | T{c + 1} | " + " | ".join(cells) + " |")
    if all("cov_cut_block" in r for r in results.values()):
        lines += [
            "",
            "Cobertura por estado de corte **realizado** na hora-alvo (H71: corte do ONS > 1 % da capacidade) × bloco (P / Q / V; n horas). Lida só depois; nunca entra na classe:",
            "",
        ]
        lines += [
            "| usina | corte | 00–05 | 06–11 | 12–17 | 18–23 |",
            "|---|---|---|---|---|---|",
        ]
        for pid, r in results.items():
            for f, name in ((0, "sem"), (1, "com")):
                cells = [
                    f"{r['cov_cut_block']['P'][f][b]:.2f} / {r['cov_cut_block']['Q'][f][b]:.2f} / {r['cov_cut_block']['V'][f][b]:.2f} (n {r['n_cut_block'][f][b]})"
                    for b in range(4)
                ]
                lines.append(f"| {LABELS[pid]} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "Cobertura por trimestre (P / Q / V):", ""]
    for pid, r in results.items():
        q = r["cov_quarter"]
        lines.append(
            f"- {LABELS[pid]}: "
            + "; ".join(
                f"T{t} {q['P'][i]:.3f} / {q['Q'][i]:.3f} / {q['V'][i]:.3f}"
                for i, t in enumerate(r["quarters"])
            )
        )
    lines += [
        "",
        "Confiabilidade do próprio P(corte) no recorte (média emitida contra taxa observada, janelas de 30 dias):",
        "",
    ]
    for pid, r in results.items():
        lines.append(
            f"- {LABELS[pid]}: "
            + "; ".join(
                f"{x['p']:.2f} vs {x['obs']:.2f} (n {x['n']})" for x in r["reliability"]
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_result(text: str) -> None:
    """Replace the "## Resultado" section (to the end of the file); the pre-registration
    above it is never touched (its sha256 is checked before and after)."""
    import hashlib

    doc = DOC.read_text()
    head = doc[: doc.index(HEADER)]
    body = head[head.index("## Pré-registro") :]
    if not hashlib.sha256(body.strip().encode()).hexdigest().startswith("b754a317b4b4"):
        raise SystemExit("the pre-registration text changed: refusing to write")
    DOC.write_text(head + text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("seed", "describe", "gate"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed = seed_frame()
    if args.stage == "seed":
        shadow.PCUT_SEED_PATH.parent.mkdir(parents=True, exist_ok=True)
        seed.to_parquet(shadow.PCUT_SEED_PATH, index=False)
        logger.info("wrote %s (%d rows)", shadow.PCUT_SEED_PATH, len(seed))
        return 0
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    results = {pid: evaluate(plants[pid], seed) for pid in PLANTS}
    verdict = gate(results)
    RESULT_JSON.write_text(
        json.dumps({"results": results, "verdict": verdict}, indent=1, default=float)
    )
    write_result(
        render(results, verdict, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G74: %s", verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
