#!/usr/bin/env python
"""H115a: the NE wind with the equal-weight average of the raw quantiles of the best
recipes already measured (A, AB8, AC, ACV), through the production calibrator.

Pre-registered in ``docs/results/ne_wind_vincent.md`` (section "Pré-registro", sha256
``ef23b333eb34...bcfbf3b``, commit 3186151, before any code). Development data only.

* members recomputed by their studies' code: P and A (``ne_points_reg.run``), AC and ACV
  (``ne_wind_full_v2.run``), AB8 (``ne_points_reg_bag.run``); P, A, AC, ACV checked bit
  for bit against H111's saved arms (after their SHA256SUMS), AB8 against H103's table;
* V4 = the 1/4 mean of the 4 members' raw q0.1/q0.5/q0.9, rows sorted
  (``ne_per_nwp.combine``), then ``ne_ifs_ens.deliver``; VA = ACV 1/4 + A 3/4 (the
  control); descriptive V2, V3, VB and Vd (the mean of the delivered outputs).

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/ne_wind_vincent.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import ne_gefs_potential as h107
import ne_ifs_ens as ens
import ne_points_reg as h101
import ne_points_reg_bag as h103
import ne_wind_full_v2 as h111
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_per_nwp import combine

from evaluation.probabilistic import crps_dense_per_obs, pit_values

logger = logging.getLogger("ne_wind_vincent")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_wind_vincent.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_wind_vincent"
SAVED = h111.OUT_DIR  # H111's arms, read only
PREREG_SHA = "ef23b333eb34"

Q = union.Q
WINDOW = union.WINDOW
ITEM6 = union.ITEM6
COVER = (0.78, 0.82)
PIT_SLACK = 0.01
MEMBERS = ("A", "AB8", "AC", "ACV")
AVERAGES: dict[str, dict[str, float]] = {
    "V4": dict.fromkeys(MEMBERS, 0.25),
    "VA": {"ACV": 0.25, "A": 0.75},  # = ACV with three copies of A
    "V2": {"AC": 0.5, "ACV": 0.5},
    "V3": {"AB8": 1 / 3, "AC": 1 / 3, "ACV": 1 / 3},
    "VB": {"AB8": 0.5, "ACV": 0.5},
}
SAVED_ARMS = ("P", "A", "AC", "ACV")
H103_AB8 = {  # docs/results/ne_points_reg_bag.md, arms table, printed digits
    "crps": 973.1,
    "rmse": 1862.6,
    "coverage": 0.797,
    "width": 4315.0,
    "below": 0.617,
    "pit_dev": 0.0399,
}
DIGITS = h111.DIGITS
ARMS = ("P", *MEMBERS, "V4", "VA", "V2", "V3", "VB", "Vd")
PAIRS = (
    ("V4", "ACV"),
    ("V4", "VA"),
    ("VA", "ACV"),
    ("V4", "A"),
    ("V4", "AB8"),
    ("V2", "ACV"),
    ("V3", "ACV"),
    ("VB", "ACV"),
    ("Vd", "ACV"),
    ("V4", "Vd"),
    ("ACV", "A"),
    ("A", "P"),
    ("V4", "P"),
)
STD_METHODS = ("P", "A", "ACV", "V4")
STD_PAIRS = (("V4", "ACV"), ("V4", "prog"), ("ACV", "prog"), ("V4", "A"))
_gains = h101._gains


# --------------------------------------------------------------------------- #
# Averages
# --------------------------------------------------------------------------- #


def average(
    raws: Mapping[str, pd.DataFrame], weights: Mapping[str, float]
) -> pd.DataFrame:
    """The weighted mean of the members' raw quantiles, row by row (same rows, same
    order), each row then sorted (``ne_per_nwp.combine``)."""
    names = list(weights)
    first = raws[names[0]]
    for k in names[1:]:
        if not raws[k].index.equals(first.index):
            raise ValueError(f"{k} is not on the rows of {names[0]}")
    out = first.copy()
    out[Q] = combine(
        [raws[k][Q].to_numpy(float) for k in names], list(weights.values())
    )
    return out


def delivered_mean(
    arms: Mapping[str, pd.DataFrame], names: Sequence[str]
) -> pd.DataFrame:
    """Vd: the equal mean of the delivered outputs (q columns, interval, dense grid),
    level by level, no recalibration."""
    first = arms[names[0]]
    for k in names[1:]:
        if not arms[k].index.equals(first.index):
            raise ValueError(f"{k} is not on the rows of {names[0]}")
    out = first.copy()
    cols = [*Q, "conf_lo", "conf_hi"]
    out[cols] = np.mean([arms[k][cols].to_numpy(float) for k in names], axis=0)
    out.attrs = {"dense": np.mean([arms[k].attrs["dense"] for k in names], axis=0)}
    return out


def build(
    w: h100.World, hourly: pd.DataFrame, pre: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Members by their studies' code, the averages, every arm delivered."""
    full = h111.run(w, hourly, arms=("P", "A", "AC", "ACV"), pre=pre)
    bag = h103.run(w, arms=("AB8",))
    raws = {k: full["raw"][k] for k in ("P", "A", "AC", "ACV")}
    raws["AB8"] = bag["raw"]["AB8"]
    arms = {k: full["arms"][k] for k in ("P", "A", "AC", "ACV")}
    arms["AB8"] = bag["arms"]["AB8"]
    for k, wts in AVERAGES.items():
        raws[k] = average(raws, wts)
        arms[k] = ens.deliver(raws[k], w.capacity)
    arms["Vd"] = delivered_mean(arms, MEMBERS)
    return {"raw": raws, "arms": {k: arms[k] for k in ARMS}}


# --------------------------------------------------------------------------- #
# Integrity and reproduction
# --------------------------------------------------------------------------- #


def verify_saved(folder: Path = SAVED) -> dict[str, str]:
    """Every file of H111's SHA256SUMS against its sha256; a mismatch stops."""
    sums = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        got = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if got != digest:
            raise SystemExit(f"{folder / name}: sha256 {got} != {digest}")
        sums[name] = digest
    return sums


def matches_saved(
    arms: Mapping[str, pd.DataFrame], folder: Path = SAVED
) -> dict[str, Any]:
    """P, A, AC and ACV against H111's saved delivered arms, bit for bit."""
    out: dict[str, Any] = {}
    for k in SAVED_ARMS:
        saved = pd.read_parquet(folder / f"arm_{k}.parquet")
        mine = arms[k].copy()
        mine.attrs = {}
        same_rows = saved.reset_index(drop=True).equals(mine.reset_index(drop=True))
        same_dense = np.array_equal(
            np.load(folder / f"dense_{k}.npy"), arms[k].attrs["dense"], equal_nan=True
        )
        out[k] = {"rows": bool(same_rows), "dense": bool(same_dense)}
    out["ok"] = all(v["rows"] and v["dense"] for v in out.values())
    return out


def reproduces_h103(res: dict[str, Any]) -> dict[str, Any]:
    table = {
        m: {"mine": round(res[m]["AB8"], DIGITS[m]), "h103": ref}
        for m, ref in H103_AB8.items()
    }
    return {
        "table": table,
        "ok": bool(all(v["mine"] == v["h103"] for v in table.values())),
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
        "V4_ACV": _gains(y, days, q50, crps, "V4", "ACV", s6),
        "V4_A": _gains(y, days, q50, crps, "V4", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    err = np.stack([y - q50[k] for k in MEMBERS])
    res["error_corr"] = {
        f"{a}_{b}": float(np.corrcoef(err[i], err[j])[0, 1])
        for i, a in enumerate(MEMBERS)
        for j, b in enumerate(MEMBERS)
        if i < j
    }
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
        "1_crps": pr["V4_ACV"]["crps"][1] > 0,
        "2_control": pr["V4_VA"]["crps"][1] > 0,
        "3_2026": res["item6"]["V4_ACV"]["crps"][0] >= 0,
        "4_rmse": pr["V4_ACV"]["rmse"][0] >= 0,
        "5_calib": lo <= res["coverage"]["V4"] <= hi
        and res["pit_dev"]["V4"] <= res["pit_dev"]["ACV"] + PIT_SLACK,
        "6_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["V4_A"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

_pct, _pp, _yes = h107._pct, h107._pp, h107._yes
ITEMS = {
    "1_crps": "1 V4 contra ACV com IC 95 % > 0",
    "2_control": "2 V4 contra VA (ACV + 3 × A) com IC 95 % > 0",
    "3_2026": "3 2026 contra ACV pontual ≥ 0",
    "4_rmse": "4 RMSE do q50 contra ACV ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ ACV + 0,01",
    "6_equality": "6 igualdade (P e A = produção; P, A, AC, ACV = braços da H111; AB8 = tabela da H103)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE ACV | NMAE V4 | NMAE ONS prog | V4 − ACV | V4 − ONS | ACV − ONS | V4 − A |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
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
            + f" | {diff('V4-ACV')} | {diff('V4-prog')} | {diff('ACV-prog')} | {diff('V4-A')} |"
        )
    return lines


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    rep = eq["h103"]["table"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_wind_vincent.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G115), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os membros já "
        "tinham sido medidos nesta janela (H50, H103, H108, H111). Os testes do pré-registro (`tests/experiments/test_ne_wind_vincent.py`) "
        "passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como "
        "estão e toda conexão recusada.",
        "",
        f"Insumos: o quadro de produção e o dos pontos da H50 ({info['rows_points']} linhas), o realizado até {info['y_last']}, o "
        f"corte do ONS de {info['cut_first']} a {info['cut_last']}, {info['plan_files']} arquivos do plano do ONS, a capacidade SIGA "
        f"e o calibrador de produção; os braços gravados da H111 ({len(info['saved_sums'])} arquivos conferidos contra `SHA256SUMS`). "
        f"Load médio de 1 / 5 / 15 min no início e no fim: {info.get('load_start')} / {info.get('load_end')}.",
        "",
        "### Verificações",
        "",
        f"- **Produção:** P contra o cache de produção {eq['prod']['P']['rows']} linhas, |Δ| máx. {eq['prod']['P']['max_abs']:.2e}; A contra "
        f"`operational_d1_preds_points_A.parquet` {eq['prod']['A']['rows']} linhas, |Δ| máx. {eq['prod']['A']['max_abs']:.2e} → "
        f"{'reproduzem' if eq['prod']['ok'] else '**defeito**'}.",
        "- **Braços da H111:** "
        + "; ".join(
            f"{k} {'bit a bit' if v['rows'] and v['dense'] else '**difere**'}"
            for k, v in eq["saved"].items()
            if k != "ok"
        )
        + ".",
        "- **AB8 contra a tabela da H103:** "
        + ", ".join(f"{m} {v['mine']} ({v['h103']})" for m, v in rep.items())
        + f" → {'reproduz' if eq['h103']['ok'] else '**difere**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas em todos os braços.",
        "- Correlação dos erros do q50 entre os membros: "
        + ", ".join(
            f"{k.replace('_', '–')} {v:.3f}" for k, v in res["error_corr"].items()
        )
        + ".",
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
        "### Portão G115",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G115:** "
        + (
            "**vale**: V4 é **candidata a sombra** `ne_wind_vincent` (declarar é decisão do Tier 1, com as condições de AC e ACV)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        ),
        "",
        f"<!-- G115 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): V4 contra A CRPS {_pct(i6['V4_A']['crps'])}, RMSE "
        f"{_pct(i6['V4_A']['rmse'])} → {'entraria na família' if verdict['family'] else 'não entra na família'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *_std_lines(res["standard"]),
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
    info["saved_sums"] = verify_saved()
    hourly = h107.load_cut()
    info["cut_first"], info["cut_last"] = (
        str(hourly.index.min()),
        str(hourly.index.max()),
    )
    pre = h101.run(w, arms=("P", "A"))
    prod = h101.equality(pre)
    logger.info("production equality %s", prod)
    if not prod["ok"]:
        raise SystemExit(f"P or A does not reproduce its recording: {prod}")
    out = build(w, hourly, pre=pre)
    saved = matches_saved(out["arms"])
    logger.info("H111 arms %s", saved)
    if not saved["ok"]:
        raise SystemExit(f"a member does not reproduce H111's saved arm: {saved}")
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    h103_rep = reproduces_h103(res)
    eq = {"prod": prod, "saved": saved, "h103": h103_rep}
    eq["ok"] = bool(prod["ok"] and saved["ok"] and h103_rep["ok"])
    verdict = gate(res, eq)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {"results": res, "equality": eq, "verdict": verdict, "info": info}
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G115: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
