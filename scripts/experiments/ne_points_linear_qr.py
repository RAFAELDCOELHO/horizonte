#!/usr/bin/env python
"""H122 (descriptive): H57's linear quantile regression with H50's features, against A
(``ne_points``) and P, to split H50's gain between the features and the model.

Design in ``docs/results/ne_points_linear_qr.md`` (section "Desenho", committed before
any new arm ran). No pre-registration, no verdict: nothing is promoted.

* P, A: the stored LightGBM walk-forwards (production and H50's arm A), read, not
  refit; their keys, ``y`` and A's 69 feature columns are checked against H50's frame.
* LP, LA: ``strong_baseline.qr_walk_forward`` on H50's frame with P's and A's features,
  ``alpha`` 1e-3 (H57's frozen one) and 1e-2 / 3e-2 (sensitivity).
* all four delivered by ``ne_ifs_ens.deliver`` and scored on the same rows.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_points_linear_qr.py [--workers 3] [--recompute]
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import strong_baseline as sb
from aifs_d1 import block_draws, day_sums
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from operational_d1 import NWP_TRAIN_START, WARMUP_START

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_points_linear_qr")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_points_linear_qr.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_points_linear_qr"
KEYS = ["issue_date", "hour"]
Q = union.Q
ALPHA = 1e-3  # H57's frozen primary
ALPHAS = (ALPHA, 1e-2, 3e-2)
YEARS = (2025, 2026)
N_BOOT = 1000


def lp(a: float) -> str:
    return f"LP{a:g}"


def la(a: float) -> str:
    return f"LA{a:g}"


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def check_cache(cache: pd.DataFrame, frame: pd.DataFrame, feats: Sequence[str]) -> dict:
    """The stored arm's rows, ``y`` and ``feats`` are the frame's (from the warm-up on):
    same keys in the same order, exact values, NaN equal to NaN."""
    ref = frame[frame["issue_date"] >= WARMUP_START].reset_index(drop=True)
    cache = cache.reset_index(drop=True)
    same_keys = len(cache) == len(ref) and cache[KEYS].equals(ref[KEYS])
    worst = 0.0
    if same_keys:
        for c in ["y", *feats]:
            a, b = cache[c].to_numpy(float), ref[c].to_numpy(float)
            d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
            worst = max(worst, float(np.nan_to_num(d, nan=np.inf).max(initial=0.0)))
    return {"rows": len(cache), "keys": bool(same_keys), "max_abs": worst,
            "ok": bool(same_keys and worst == 0.0)}  # fmt: skip


def frame_key(frame: pd.DataFrame, feats: Sequence[str], alpha: float) -> str:
    cols = ["issue_date", "hour", "target_time", "y", "scale", *feats]
    h = pd.util.hash_pandas_object(frame[cols], index=False).to_numpy()
    blob = json.dumps([list(feats), alpha, list(sb.TAUS)]).encode() + h.tobytes()
    return hashlib.sha256(blob).hexdigest()[:12]


def qr_raw(frame: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """The walk-forward rows (from the warm-up on) with the QR quantiles in MW."""
    base = frame.loc[frame["issue_date"] >= WARMUP_START, [*KEYS, "target_time", "y"]]
    raw = base.merge(preds[[*KEYS, *Q]], on=KEYS, how="left").reset_index(drop=True)
    if len(raw) != len(base) or raw[Q].isna().any().any():
        raise RuntimeError("the linear QR misses walk-forward rows")
    return raw


def qr_arms(
    frame: pd.DataFrame, feats: dict[str, list[str]], *, workers: int, recompute: bool
) -> dict[str, pd.DataFrame]:
    """``{LP<a>, LA<a>: raw}`` for every alpha, cached by features, alpha and frame."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {
        name(a): (
            feats[kind],
            a,
            OUT_DIR / f"{name(a)}_{frame_key(frame, feats[kind], a)}.parquet",
        )
        for a in ALPHAS
        for kind, name in (("P", lp), ("A", la))
    }
    todo = {k: j for k, j in jobs.items() if recompute or not j[2].exists()}
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {
                k: pool.submit(
                    sb.qr_walk_forward,
                    frame,
                    f,
                    a,
                    first_month=WARMUP_START,
                    train_start=NWP_TRAIN_START,
                )  # fmt: skip
                for k, (f, a, _) in todo.items()
            }
            for k, fut in futs.items():
                fut.result().to_parquet(todo[k][2])
                logger.info("%s done", k)
    return {k: qr_raw(frame, pd.read_parquet(p)) for k, (_, _, p) in jobs.items()}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def mean_ci(x: np.ndarray, days: np.ndarray) -> list[float]:
    """Mean of ``x`` with the 7-day moving-block 95 % CI (per-day sums, the draws of
    ``aifs_d1.block_draws``)."""
    s, n = day_sums(days, x.astype(float), np.ones(len(x)))
    d = block_draws(len(s), N_BOOT)
    lo, hi = np.percentile(s[d].sum(axis=1) / n[d].sum(axis=1), [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi)]


def interaction_ci(
    days: np.ndarray, a: np.ndarray, p: np.ndarray, la_: np.ndarray, lp_: np.ndarray
) -> list[float]:
    """``(1 - A/P) - (1 - LA/LP)`` of the mean losses, with the four day series drawn
    in the same 7-day blocks (95 % CI)."""
    sums = day_sums(days, a, p, la_, lp_)
    d = block_draws(len(sums[0]), N_BOOT)

    def f(sa, sp, sla, slp):  # noqa: ANN001, ANN202
        return (1 - sa / sp) - (1 - sla / slp)

    point = f(*(s.sum() for s in sums))
    draws = f(*(s[d].sum(axis=1) for s in sums))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


def pairs_for(a: float) -> list[tuple[str, str]]:
    return [
        (la(a), "A"), (la(a), "P"), ("A", "P"), (la(a), lp(a)), ("P", lp(a)), ("A", la(a)),
    ]  # fmt: skip


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "crps": list(block_skill_ci(crps[a][s], crps[ref][s], days[s])),
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
    }


def evaluate(arms: dict[str, pd.DataFrame], ons: Any) -> dict[str, Any]:
    rows = union.align(arms)
    keys = rows.pop("_keys")
    days, y = keys["day"], rows["P"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    yr = pd.DatetimeIndex(days).year.to_numpy()
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "arms": {},
        "pairs": {},
        "by_year": {},
        "interaction": {},
    }
    for k, v in rows.items():
        res["arms"][k] = {
            "crps": float(crps[k].mean()),
            "rmse": float(np.sqrt(np.mean((y - q50[k]) ** 2))),
            "coverage": mean_ci((y >= v["lo"]) & (y <= v["hi"]), days),
            "width": float((v["hi"] - v["lo"]).mean()),
            "below": mean_ci(y <= q50[k], days),
            "pit_dev": float(pit_max_dev(pit_values(y, v["dense"]))),
        }
    for a in ALPHAS:
        for x, r in pairs_for(a):
            key = f"{x}_{r}"
            res["pairs"][key] = _gains(y, days, q50, crps, x, r)
            res["by_year"][key] = {
                str(t): _gains(y, days, q50, crps, x, r, yr == t) for t in YEARS
            }
        res["interaction"][f"{a:g}"] = interaction_ci(
            days, crps["A"], crps["P"], crps[la(a)], crps[lp(a)]
        )
    res["best_alpha"] = {
        kind: min(ALPHAS, key=lambda a, n=name: res["arms"][n(a)]["crps"])
        for kind, name in (("LA", la), ("LP", lp))
    }
    best = res["best_alpha"]["LA"]
    methods = ["P", "A", lp(ALPHA), la(ALPHA), *([la(best)] if best != ALPHA else [])]
    std_pairs = [(la(ALPHA), "A"), (la(ALPHA), "P"), (la(ALPHA), "prog"), ("A", "prog")]
    if best != ALPHA:
        std_pairs += [(la(best), "A"), (la(best), "prog")]
    res["std_methods"] = methods
    res["standard"] = h100.standard(rows, days, ons, methods=methods, pairs=std_pairs)
    return res


def reading(res: dict[str, Any], a: float) -> str:
    """The reading fixed in the design, applied mechanically on the full CRPS."""
    feat = res["pairs"][f"{la(a)}_{lp(a)}"]["crps"]
    model = res["pairs"]["A_P"]["crps"]
    inter = res["interaction"][f"{a:g}"]
    if feat[1] > 0 and inter[1] <= 0 <= inter[2]:
        return "das features"
    if feat[1] > 0 and inter[1] > 0:
        return "dos dois (features e interação com o LightGBM)"
    if feat[1] <= 0 and model[1] > 0:
        return "do modelo"
    return "nenhuma das leituras fixadas"


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} pp [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _ci3(t: Sequence[float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}; {t[2]:.3f}]"


LABEL = {
    "P": "P, LightGBM, features de produção",
    "A": "A, LightGBM, features da H50 (`ne_points`)",
}
for _a in ALPHAS:
    LABEL[lp(_a)] = f"{lp(_a)}, linear, features de produção, alpha {_a:g}"
    LABEL[la(_a)] = f"{la(_a)}, linear, features da H50, alpha {_a:g}"

PAIR_TEXT = {
    "LA_A": "linear H50 contra A",
    "LA_P": "linear H50 contra P",
    "A_P": "features no LightGBM (A contra P)",
    "LA_LP": "features no linear (LA contra LP)",
    "P_LP": "modelo, features de produção (P contra LP)",
    "A_LA": "modelo, features da H50 (A contra LA)",
}


def _pair_label(x: str, r: str) -> str:
    gen = "_".join("".join(ch for ch in s if ch.isalpha()) for s in (x, r))
    return f"{PAIR_TEXT[gen]}: {x} vs {r}"


def _std_lines(s: dict | None, methods: Sequence[str]) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    # the CI dict has one key per method and one "a-b" per pair (no "-" in arm names)
    pair_keys = [k for k in (s.get("todas") or {}).get("ci") or {} if "-" in k]
    lines = [
        "| horas | n horas (dias) | "
        + " | ".join(f"NMAE {m}" for m in methods)
        + " | NMAE ONS prog | "
        + " | ".join(pair_keys)
        + " | NRMSE "
        + methods[3]
        + " | NRMSE ONS prog |",
        "|---|---|" + "---|" * (len(methods) + 1 + len(pair_keys) + 2),
    ]
    for key, label in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = s.get(key)
        if not b:
            continue
        pt, ci = b["point"], b["ci"] or {}
        lines.append(
            f"| {label} | {b['n_hours']} ({b['n_days']}) | "
            + " | ".join(f"{100 * pt[m]['nmae_cap']:.2f} %" for m in (*methods, "prog"))
            + " | "
            + " | ".join(_pp(ci[k]["nmae"]) if k in ci else "—" for k in pair_keys)
            + f" | {100 * pt[methods[3]]['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % |"
        )
    return lines


def render(res: dict, checks: dict, info: dict) -> str:
    arms = ["P", "A", *[n(a) for a in ALPHAS for n in (lp, la)]]
    ba = res["best_alpha"]
    lines = [
        sb.HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_points_linear_qr.py`. Desenvolvimento (dias de emissão {res['first_day']}..{res['last_day']}), "
        "já visto: descritivo, nada é promovido.",
        "",
        "### Verificações",
        "",
        f"- **Caches de P e A contra o quadro da H50:** P {checks['P']['rows']} linhas, chaves {'iguais' if checks['P']['keys'] else '**diferentes**'}, "
        f"|Δ| máx. de `y` e das 60 features {checks['P']['max_abs']:.1e}; A {checks['A']['rows']} linhas, chaves {'iguais' if checks['A']['keys'] else '**diferentes**'}, "
        f"|Δ| máx. de `y` e das 69 features {checks['A']['max_abs']:.1e}.",
        f"- Quadro da H50: {info['rows_points']} linhas desde 2024-03-01; {len(info['feats_p'])} features em P/LP, {len(info['feats_a'])} em A/LA. "
        f"Caches lidos: P sha256 `{info['sha_P']}`, A sha256 `{info['sha_A']}`.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias, as mesmas nos {len(arms)} braços. "
        f"Carga da máquina (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Braços",
        "",
        "| braço | CRPS completo (MW) | RMSE q50 (MW) | cobertura 80 % [IC 95 %] | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in arms:
        m = res["arms"][k]
        lines.append(
            f"| {LABEL[k]} | {m['crps']:.1f} | {m['rmse']:.1f} | {_ci3(m['coverage'])} | {m['width']:.0f} | "
            f"{_ci3(m['below'])} | {m['pit_dev']:.4f} |"
        )
    lines += [
        "",
        f"Melhor `alpha` por CRPS na própria janela (otimista para o linear): LA {ba['LA']:g}, LP {ba['LP']:g}.",
        "",
        "### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)",
        "",
        "| comparação | alpha | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|---|",
    ]
    for a in ALPHAS:
        for x, r in pairs_for(a):
            if (x, r) == ("A", "P") and a != ALPHA:
                continue
            k = f"{x}_{r}"
            p, by = res["pairs"][k], res["by_year"][k]
            lines.append(
                f"| {_pair_label(x, r)} | {'—' if (x, r) == ('A', 'P') else f'{a:g}'} | {_pct(p['crps'])} | {_pct(p['rmse'])} | "
                f"{_pct(by['2025']['crps'])} | {_pct(by['2026']['crps'])} |"
            )
    lines += [
        "",
        "### Decomposição do ganho de CRPS da H50",
        "",
        "| alpha | features no LightGBM (A vs P) | features no linear (LA vs LP) | interação (diferença) | leitura fixada |",
        "|---|---|---|---|---|",
    ]
    for a in ALPHAS:
        lines.append(
            f"| {a:g}{' (primário)' if a == ALPHA else ''}{' (melhor LA)' if a == ba['LA'] else ''} | {_pct(res['pairs']['A_P']['crps'])} | "
            f"{_pct(res['pairs'][f'{la(a)}_{lp(a)}']['crps'])} | {_pp(res['interaction'][f'{a:g}'])} | {reading(res, a)} |"
        )
    lines += [
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *_std_lines(res["standard"], res["std_methods"]),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    return {
        "head": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--", "scripts", "src")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--recompute", action="store_true", help="refit LP and LA")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    import standard_metrics as sm

    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": git_state(),
    }
    w, winfo = h100.real_world()  # offline: refuses the network and any NWP fetch
    info.update(winfo)
    frame, feats_a = w.frame_a, w.feats_a
    feats_p = [c for c in feats_a if "_idx_" not in c]
    assert len(feats_a) - len(feats_p) == 9, "H50 adds 9 index columns"
    info["feats_p"], info["feats_a"] = feats_p, feats_a
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    info["sha_P"], info["sha_A"] = sha256(ens.CACHE_P), sha256(union.POINTS_A)
    checks = {
        "P": check_cache(raw_p, frame, feats_p),
        "A": check_cache(raw_a, frame, feats_a),
    }
    logger.info("cache checks %s", checks)
    if not all(c["ok"] for c in checks.values()):
        raise SystemExit(f"the stored P / A do not match H50's frame: {checks}")
    raws = {"P": raw_p, "A": raw_a}
    raws.update(
        qr_arms(
            frame,
            {"P": feats_p, "A": feats_a},
            workers=args.workers,
            recompute=args.recompute,
        )
    )
    arms = {k: ens.deliver(r, w.capacity) for k, r in raws.items()}
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(arms, (series["prog"], cut))
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(
        json.dumps(
            jsonable({"results": res, "checks": checks, "info": info}),
            indent=1,
            default=float,
        )
    )
    text = render(res, checks, info)
    sb.write_doc(text, doc=DOC)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
