#!/usr/bin/env python
"""H108a: the NE wind with the realised curtailment regime on top of H50's regional
points (A, ``ne_points``), against two strictly-past placebos.

Pre-registered in ``docs/results/ne_points_cut.md`` (section "Pré-registro", sha256
``e899c97fc01b...ef7d77``, commit 8e02062, before any code). Development data only.

* AC = A + ``cut_frac_last`` (day D-1) + ``cut_frac_30d`` (D-30..D-1), H107's
  ``ne_gefs_potential.cut_columns`` at lag 1 (the primary);
* AC1 / AC3 = A + the same two columns of a donor issue day one month (two if closer
  than 30 days) / three months before D: nothing newer than D - 31 days is read;
* ACl2 = AC at lag 2, AV = A + H100's 4 plan columns, ACV = A + both (descriptive).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_points_cut.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ne_gefs_potential as h107
import ne_ifs_ens as ens
import ne_points_reg as h101
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward

from data.sources import ons_curtailment as oc
from evaluation.probabilistic import crps_dense_per_obs, pit_values

logger = logging.getLogger("ne_points_cut")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_points_cut.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_points_cut"
PREREG_SHA = "e899c97fc01b"

CUT_COLS = h107.CUT_COLS
PLAN_COLS = h100.PLAN_COLS
MIN_GAP_DAYS = 30  # AC1's donor is at least this far before D
PAST_LAG = 31  # newest day a placebo may read: D - 31 (the donor's D' - 1)
WINDOW = union.WINDOW
ITEM6 = union.ITEM6
COVER = (0.78, 0.82)
Q = union.Q
ARMS = ("P", "A", "AC", "AC1", "AC3", "ACl2", "AV", "ACV")
PAIRS = (
    ("AC", "A"),
    ("AC", "AC1"),
    ("AC", "AC3"),
    ("AC1", "A"),
    ("AC3", "A"),
    ("ACl2", "AC"),
    ("AV", "A"),
    ("AC", "AV"),
    ("ACV", "AC"),
    ("ACV", "AV"),
    ("A", "P"),
    ("AC", "P"),
)
STD_METHODS = ("P", "A", "AC", "AV", "ACV")
STD_PAIRS = (("AC", "A"), ("AC", "prog"), ("ACV", "AC"), ("AV", "A"))
_gains = h101._gains


# --------------------------------------------------------------------------- #
# Donor days and the placebo columns
# --------------------------------------------------------------------------- #


def donor_1(d: pd.Timestamp) -> pd.Timestamp:
    """D - 1 month, or D - 2 months when the first is closer than 30 days."""
    d1 = d - pd.DateOffset(months=1)
    return d1 if (d - d1).days >= MIN_GAP_DAYS else d - pd.DateOffset(months=2)


def donor_3(d: pd.Timestamp) -> pd.Timestamp:
    return d - pd.DateOffset(months=3)


def past_columns(
    hourly: pd.DataFrame,
    issue_days: pd.DatetimeIndex,
    donor: Callable[[pd.Timestamp], pd.Timestamp],
) -> pd.DataFrame:
    """Per issue day D: AC's two columns as computed for the issue day ``donor(D)``;
    the newest day read (``donor(D) - 1``) is checked against D - 31 days."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(issue_days).normalize().unique()))
    src = pd.DatetimeIndex([donor(d) for d in days])
    cols = h107.cut_columns(hourly, src, lag_days=1).set_index("issue_date")
    daily = oc._daily_table(hourly)
    daily.index = daily.index.tz_localize(None)
    stamp = daily["last_ts"].reindex(src - pd.Timedelta(days=1)).to_numpy()
    oc.assert_curtailment_point_in_time(
        pd.Series(days),
        pd.DataFrame({c: stamp for c in CUT_COLS}),
        lag_days=PAST_LAG,
    )
    out = cols.reindex(src)[CUT_COLS].reset_index(drop=True)
    out.insert(0, "issue_date", days)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def frames(
    w: h100.World, hourly: pd.DataFrame, arms: Sequence[str] = ARMS
) -> dict[str, pd.DataFrame]:
    days = pd.DatetimeIndex(w.frame_a["issue_date"].unique())
    fa = w.frame_a
    out: dict[str, pd.DataFrame] = {}
    lag1 = h107.cut_columns(hourly, days, lag_days=1)
    if "AC" in arms:
        out["AC"] = h107.attach_cut(fa, lag1)
    if "AC1" in arms:
        out["AC1"] = h107.attach_cut(fa, past_columns(hourly, days, donor_1))
    if "AC3" in arms:
        out["AC3"] = h107.attach_cut(fa, past_columns(hourly, days, donor_3))
    if "ACl2" in arms:
        out["ACl2"] = h107.attach_cut(fa, h107.cut_columns(hourly, days, lag_days=2))
    if "AV" in arms or "ACV" in arms:
        fav, _ = h100.plan_frame(w)
        out["AV"] = fav
        out["ACV"] = h107.attach_cut(fav, lag1)
    return out


def feats(w: h100.World, arm: str) -> list[str]:
    extra = {
        "AV": PLAN_COLS,
        "ACV": [*PLAN_COLS, *CUT_COLS],
    }.get(arm, CUT_COLS)
    return [*w.feats_a, *extra]


def run(
    w: h100.World, hourly: pd.DataFrame, arms: Sequence[str] = ARMS
) -> dict[str, Any]:
    fr = frames(w, hourly, arms)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    for k in ARMS[2:]:
        if k in arms:
            raws[k] = walk_forward(fr[k], feats(w, k), NWP_TRAIN_START)
    return {
        "frames": fr,
        "raw": raws,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def evaluate(out: dict[str, Any], ons: Any = None) -> dict[str, Any]:
    rows = union.align(out["arms"])
    keys = rows.pop("_keys")
    days, y = keys["day"], rows["P"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
            for a, r in PAIRS
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "AC_A": _gains(y, days, q50, crps, "AC", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    res["standard"] = (
        h100.standard(rows, days, ons, methods=STD_METHODS, pairs=STD_PAIRS)
        if ons is not None
        else None
    )
    return res


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    pr = res["pairs"]
    lo, hi = COVER
    items = {
        "1_crps": pr["AC_A"]["crps"][1] > 0,
        "2_month": pr["AC_AC1"]["crps"][1] > 0,
        "3_quarter": pr["AC_AC3"]["crps"][1] > 0,
        "4_2026": res["item6"]["AC_A"]["crps"][0] >= 0,
        "5_rmse": pr["AC_A"]["rmse"][0] >= 0,
        "6_calib": lo <= res["coverage"]["AC"] <= hi
        and res["pit_dev"]["AC"] <= res["pit_dev"]["A"] + 0.01,
        "7_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["AC_A"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
        "plan": plan_reading(pr),
    }


def plan_reading(pr: dict[str, Any]) -> str:
    """The pre-registered descriptive reading of the realised cut against H100's V."""
    lower = pr["ACV_AC"]["crps"][1]
    if lower > 0:
        return "acrescenta"
    if pr["AC_AV"]["crps"][0] >= 0:
        return "redundante"
    return "inconclusivo"


def importance(w: h100.World, frame: pd.DataFrame) -> dict[str, Any]:
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    fs = feats(w, "AC")
    model = fit_month_model(frame, fs, NWP_TRAIN_START, last)
    gain = np.zeros(len(fs))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(fs, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(fs),
        "new": {c: share[c] for c in CUT_COLS},
        "rank": {c: 1 + ranked.index(c) for c in CUT_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

_pct, _pp, _yes = h107._pct, h107._pp, h107._yes

ITEMS = {
    "1_crps": "1 AC contra A com IC 95 % > 0",
    "2_month": "2 AC contra AC1 com IC 95 % > 0",
    "3_quarter": "3 AC contra AC3 com IC 95 % > 0",
    "4_2026": "4 2026 contra A pontual ≥ 0",
    "5_rmse": "5 RMSE do q50 contra A ≥ 0",
    "6_calib": "6 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01",
    "7_equality": "7 igualdade (P e A)",
}
PLAN_TEXT = {
    "redundante": "o corte realizado **torna V redundante** (ACV contra AC com IC ≤ 0 e AC ≥ AV pontual)",
    "acrescenta": "**V acrescenta** ao corte realizado (ACV contra AC com IC > 0)",
    "inconclusivo": "**inconclusivo** (ACV contra AC com IC ≤ 0, mas AV melhor que AC no pontual)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE AV | NMAE ACV | NMAE ONS prog | AC − A | AC − ONS | ACV − AC | AV − A |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = s.get(key)
        if not b:
            continue
        pt, ci = b["point"], b["ci"] or {}

        def diff(name: str, ci=ci) -> str:  # noqa: ANN001
            return _pp(ci[name]["nmae"]) if name in ci else "—"

        lines.append(
            f"| {label} | {b['n_hours']} ({b['n_days']}) | "
            + " | ".join(
                f"{100 * pt[m]['nmae_cap']:.2f} %" for m in (*STD_METHODS, "prog")
            )
            + f" | {diff('AC-A')} | {diff('AC-prog')} | {diff('ACV-AC')} | {diff('AV-A')} |"
        )
    return lines


def render(
    res: dict, verdict: dict, eq: dict, imp: dict, info: dict, today: str
) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_points_cut.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G108), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. O item 1 (AC "
        "contra A) já tinha sido visto na H107. Os testes do pré-registro (`tests/experiments/test_ne_points_cut.py`) passaram, "
        "vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e toda "
        "conexão recusada.",
        "",
        f"Insumos: o quadro de produção e o dos pontos da H50 ({info['rows_points']} linhas), o realizado até {info['y_last']}, o "
        f"corte do ONS de {info['cut_first']} a {info['cut_last']}, {info['plan_files']} arquivos do plano do ONS, a capacidade "
        f"SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: {info.get('load_start')} / "
        f"{info.get('load_end')}.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, |Δ| máx. {eq['P']['max_abs']:.2e}; A contra "
        f"`operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, |Δ| máx. {eq['A']['max_abs']:.2e} → "
        f"{'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas em todos os braços.",
        "",
        "### Braços",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ARMS:
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {res['coverage'][k]:.3f} | {res['width'][k]:.0f} | "
            f"{res['below'][k]:.3f} | {res['pit_dev'][k]:.4f} |"
        )
    lines += [
        "",
        "| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for a, r in PAIRS:
        k = f"{a}_{r}"
        lines.append(
            f"| {a} vs {r} | {_pct(pr[k]['crps'])} | {_pct(pr[k]['rmse'])} | {_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} |"
        )
    lines += [
        "",
        "### Portão G108",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G108:** "
        + (
            "**vale**: AC é **candidata a sombra** `ne_points_cut` (declarar é decisão do Tier 1, depois de medir a hora de publicação do corte do ONS em mais dias)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        ),
        "",
        f"<!-- G108 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AC contra A CRPS {_pct(i6['AC_A']['crps'])}, RMSE "
        f"{_pct(i6['AC_A']['rmse'])} → {'entraria na família' if verdict['family'] else 'não entra na família'}.",
        "",
        "### O corte realizado e o plano do ONS (leitura descritiva fixada no registro)",
        "",
        f"ACV contra AC {_pct(pr['ACV_AC']['crps'])}; AC contra AV {_pct(pr['AC_AV']['crps'])}; AV contra A "
        f"{_pct(pr['AV_A']['crps'])} → {PLAN_TEXT[verdict['plan']]}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *_std_lines(res["standard"]),
        "",
        "### Descritivas (não decidem)",
        "",
        f"Importância no último ajuste de AC (mês {imp['month']}, {imp['n']} colunas): "
        + ", ".join(
            f"`{c}` {100 * imp['new'][c]:.1f} % (posição {imp['rank'][c]})"
            for c in CUT_COLS
        )
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    gate_write_result(DOC, PREREG_SHA, text)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def describe() -> int:
    import standard_metrics as sm

    w, info = h100.real_world()  # offline guards, NEML_NWP_OFFLINE required
    info["load_start"] = [round(x, 2) for x in os.getloadavg()]
    hourly = h107.load_cut()
    info["cut_first"], info["cut_last"] = (
        str(hourly.index.min()),
        str(hourly.index.max()),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre = h101.run(w, arms=("P", "A"))
    eq = h101.equality(pre)
    logger.info("equality %s", eq)
    if not eq["ok"]:
        raise SystemExit(f"P or A does not reproduce its recording: {eq}")
    out = run(w, hourly)
    for k in ("P", "A"):
        pd.testing.assert_frame_equal(out["raw"][k], pre["raw"][k], check_exact=True)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    verdict = gate(res, eq)
    imp = importance(w, out["frames"]["AC"])
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "equality": eq,
                    "verdict": verdict,
                    "importance": imp,
                    "info": info,
                }
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(
            res,
            verdict,
            eq,
            imp,
            info,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G108: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
