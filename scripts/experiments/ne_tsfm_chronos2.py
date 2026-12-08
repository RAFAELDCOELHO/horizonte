#!/usr/bin/env python
"""H123 (descriptive): Chronos-2, a pretrained time-series foundation model, zero-shot on
NE wind D+1, alone (C0) and with H50's NWP wind as known-future covariates (C9, C18),
against A (``ne_points``), P and H122's linear QR on the same rows and calibrator.

Design in ``docs/results/ne_tsfm_chronos2.md`` (section "Desenho", committed before any
arm ran). No pre-registration for promotion, no verdict: nothing is promoted.

    NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/ne_tsfm_chronos2.py [--recompute]
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

# torch must load before lightgbm (imported by the modules below): the other order
# segfaults on the first Chronos-2 call on macOS (two OpenMP runtimes; exit 139).
try:
    import torch  # noqa: F401
except ImportError:  # the tests use a fake predictor
    pass
# isort: split
import argparse
import hashlib
import json
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import strong_baseline as sb
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from operational_d1 import WARMUP_START

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_tsfm_chronos2")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_tsfm_chronos2.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_tsfm_chronos2"
KEYS = ["issue_date", "hour"]
Q = union.Q
LEVELS = [0.1, 0.5, 0.9]
assert Q == [f"q{q}" for q in LEVELS]
MODEL = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
CONTEXT = 8192  # the model's maximum context, hours up to D-1 23:00
HORIZON = 48  # D 00:00 .. D+1 23:00; D+1 is the last 24 steps
THREADS = 2
YEARS = (2025, 2026)
LA_ARMS = (h122.la(1e-3), h122.la(3e-2))
PAIRS = (
    ("C9", "A"), ("C9", "P"), ("C9", LA_ARMS[1]), ("C9", LA_ARMS[0]),
    ("C0", "P"), ("C9", "C0"), ("C18", "C9"), ("A", "P"),
)  # fmt: skip


def arm_covariates(feats_a: Sequence[str]) -> dict[str, list[str]]:
    """C0: none; C9: H50's 9 regional 100 m indices; C18: those + the 9 point 100 m."""
    idx = [c for c in feats_a if "_idx_" in c]
    points = [c for c in feats_a if "wind_speed_100m" in c and "_idx_" not in c]
    assert len(idx) == 9 and len(points) == 9, (idx, points)
    return {"C0": [], "C9": idx, "C18": [*idx, *points]}


# --------------------------------------------------------------------------- #
# Inputs (the leak-sensitive part, tested)
# --------------------------------------------------------------------------- #


def covariate_series(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """c(t) = the frame row whose ``target_time`` is t: the feature of the issue day
    before t, known at that issue's 13:00. Indexed by ``target_time``."""
    cov = frame.set_index(pd.DatetimeIndex(frame["target_time"]))[list(cols)]
    assert cov.index.is_unique, "one frame row per target hour"
    return cov.sort_index()


def day_input(
    y: pd.Series, cov: pd.DataFrame, issue: pd.Timestamp, cols: Sequence[str]
) -> dict[str, Any]:
    """Chronos-2 input of issue day D: the last ``CONTEXT`` hours of y up to D-1 23:00,
    the covariates over that context (past) and over D 00:00 .. D+1 23:00 (future)."""
    start_d = pd.Timestamp(issue).tz_localize(y.index.tz)
    end = start_d - pd.Timedelta(hours=1)
    hist = pd.date_range(end=end, periods=CONTEXT, freq="h")
    fut = pd.date_range(start_d, periods=HORIZON, freq="h")
    target = y.reindex(hist).to_numpy(float)
    if not np.isfinite(target).all():
        raise RuntimeError(f"generation gap in the context of {issue.date()}")
    out: dict[str, Any] = {"target": target}
    if cols:
        out["past_covariates"] = {c: cov[c].reindex(hist).to_numpy(float) for c in cols}
        out["future_covariates"] = {
            c: cov[c].reindex(fut).to_numpy(float) for c in cols
        }
    return out


Predict = Callable[[dict[str, Any]], np.ndarray]  # input -> (3, HORIZON) in MW


def walk_day(
    predict: Predict,
    y: pd.Series,
    cov: pd.DataFrame,
    d: pd.Timestamp,
    cols: Sequence[str],
) -> pd.DataFrame:
    """The walk's rows of issue day ``d``: its D+1 steps, sorted quantiles, in MW."""
    q = np.sort(np.asarray(predict(day_input(y, cov, d, cols))), axis=0)
    assert q.shape == (len(LEVELS), HORIZON), q.shape
    part = pd.DataFrame(q[:, HORIZON - 24 :].T, columns=Q)
    part.insert(0, "hour", np.arange(24))
    part.insert(0, "issue_date", d)
    return part


def chronos_walk(
    frame: pd.DataFrame, y: pd.Series, cols: Sequence[str], predict: Predict
) -> pd.DataFrame:
    """One zero-shot call per issue day from the warm-up on; the D+1 steps become the
    ``(issue_date, hour)`` rows with sorted ``q0.1/q0.5/q0.9`` in MW."""
    cov = covariate_series(frame, cols)
    days = sorted(frame.loc[frame["issue_date"] >= WARMUP_START, "issue_date"].unique())
    parts = []
    for i, d in enumerate(days):
        parts.append(walk_day(predict, y, cov, pd.Timestamp(d), cols))
        if i % 100 == 0:
            logger.info("day %d/%d %s", i + 1, len(days), pd.Timestamp(d).date())
    return pd.concat(parts, ignore_index=True)


def chronos_predictor() -> tuple[Predict, dict[str, Any]]:
    import chronos
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(THREADS)
    pipe = Chronos2Pipeline.from_pretrained(MODEL, revision=REVISION, device_map="cpu")

    def predict(inp: dict[str, Any]) -> np.ndarray:
        q, _ = pipe.predict_quantiles(
            [inp], prediction_length=HORIZON, quantile_levels=LEVELS
        )
        return q[0][0].numpy().T  # (HORIZON, 3) -> (3, HORIZON)

    meta = {
        "model": MODEL,
        "revision": REVISION,
        "chronos": chronos.__version__,
        "torch": torch.__version__,
        "threads": THREADS,
        "context": CONTEXT,
        "horizon": HORIZON,
    }
    return predict, meta


PROBE_DAYS = ("2025-03-10", "2025-07-15", "2025-11-20", "2026-04-05", "2026-09-01")


def leak_probe(
    frame: pd.DataFrame, y: pd.Series, cols: Sequence[str], predict: Predict
) -> dict[str, dict[str, float]]:
    """Post-hoc (outside the design): noise in everything that only exists after D 13:00
    (y from D 00:00 on, the frame rows of issue days > D) must leave D's forecast
    unchanged; noise in the rows of issue D itself (the positive control) must not."""
    rng = np.random.default_rng(0)
    out = {}
    for d in PROBE_DAYS:
        day = pd.Timestamp(d)
        base = predict(day_input(y, covariate_series(frame, cols), day, cols))
        y2 = y.copy()
        after = y2.index >= day.tz_localize(y.index.tz)
        y2[after] = rng.uniform(0.0, 3e4, int(after.sum()))
        res = {}
        for name, sel in (
            ("after", frame["issue_date"] > day),
            ("control", frame["issue_date"] == day),
        ):
            f2 = frame.copy()
            f2.loc[sel, list(cols)] = rng.normal(0.0, 5.0, (int(sel.sum()), len(cols)))
            yy = y2 if name == "after" else y
            alt = predict(day_input(yy, covariate_series(f2, cols), day, cols))
            res[name] = float(np.abs(np.asarray(alt) - np.asarray(base)).max())
        out[d] = res
    return out


def cache_key(frame: pd.DataFrame, y: pd.Series, cols: Sequence[str]) -> str:
    h = pd.util.hash_pandas_object(
        frame[["issue_date", "hour", "target_time", "y", *cols]], index=False
    ).to_numpy()
    hy = pd.util.hash_pandas_object(y, index=True).to_numpy()
    blob = json.dumps(
        [list(cols), REVISION, CONTEXT, HORIZON, LEVELS, THREADS]
    ).encode()
    return hashlib.sha256(blob + h.tobytes() + hy.tobytes()).hexdigest()[:12]


def c_arms(
    frame: pd.DataFrame, y: pd.Series, covs: dict[str, list[str]], *, recompute: bool
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        k: OUT_DIR / f"{k}_{cache_key(frame, y, c)}.parquet" for k, c in covs.items()
    }
    meta: dict[str, Any] = {"cache": {k: p.name for k, p in paths.items()}}
    todo = [k for k, p in paths.items() if recompute or not p.exists()]
    if todo:
        predict, m = chronos_predictor()
        meta.update(m)
        for k in todo:
            logger.info("%s (%d covariates)", k, len(covs[k]))
            chronos_walk(frame, y, covs[k], predict).to_parquet(paths[k])
            prov = {**m, "git": h122.git_state(), "load": list(os.getloadavg())}
            paths[k].with_suffix(".json").write_text(json.dumps(prov, indent=1))
    # provenance of each cache = the run that wrote it, not the run that reads it
    meta["prov"] = {
        k: json.loads(j.read_text()) if (j := p.with_suffix(".json")).exists() else None
        for k, p in paths.items()
    }
    return {k: h122.qr_raw(frame, pd.read_parquet(p)) for k, p in paths.items()}, meta


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "crps": list(block_skill_ci(crps[a][s], crps[ref][s], days[s])),
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
    }


def raw_coverage(raw: pd.DataFrame, days: np.ndarray, hours: np.ndarray) -> list[float]:
    """Coverage of the raw q0.1..q0.9 (before the calibrator) on the scored rows."""
    r = raw.set_index(KEYS).reindex(pd.MultiIndex.from_arrays([days, hours]))
    assert r[["y", "q0.1", "q0.9"]].notna().all().all(), "scored rows missing in raw"
    inside = (r["y"] >= r["q0.1"]) & (r["y"] <= r["q0.9"])
    return h122.mean_ci(inside.to_numpy(float), days)


def evaluate(
    arms: dict[str, pd.DataFrame], raws: dict[str, pd.DataFrame], ons: Any
) -> dict[str, Any]:
    rows = union.align(arms)
    keys = rows.pop("_keys")
    days, hours, y = keys["day"], keys["hour"], rows["P"]["y"]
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
    }
    for k, v in rows.items():
        res["arms"][k] = {
            "crps": float(crps[k].mean()),
            "rmse": float(np.sqrt(np.mean((y - q50[k]) ** 2))),
            "coverage": h122.mean_ci((y >= v["lo"]) & (y <= v["hi"]), days),
            "raw_coverage": raw_coverage(raws[k], days, hours),
            "width": float((v["hi"] - v["lo"]).mean()),
            "below": h122.mean_ci(y <= q50[k], days),
            "pit_dev": float(pit_max_dev(pit_values(y, v["dense"]))),
        }
    for x, r in PAIRS:
        key = f"{x}_{r}"
        res["pairs"][key] = _gains(y, days, q50, crps, x, r)
        res["by_year"][key] = {
            str(t): _gains(y, days, q50, crps, x, r, yr == t) for t in YEARS
        }
    res["std_methods"] = ["P", "A", "C0", "C9"]
    res["standard"] = h100.standard(
        rows,
        days,
        ons,
        methods=res["std_methods"],
        pairs=[("C9", "A"), ("C9", "prog"), ("A", "prog"), ("C0", "prog")],
    )
    return res


def reading(res: dict[str, Any]) -> tuple[str, str]:
    """The readings fixed in the design, applied mechanically on the full CRPS."""
    lo, hi = res["pairs"]["C9_A"]["crps"][1:]
    vs_a = (
        "ganha da `ne_points`" if lo > 0 else "perde da `ne_points`" if hi < 0
        else "empata com a `ne_points`"
    )  # fmt: skip
    cov = (
        "as covariáveis de NWP rendem" if res["pairs"]["C9_C0"]["crps"][1] > 0
        else "o modelo não usa as covariáveis"
    )  # fmt: skip
    return vs_a, cov


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

LABEL = {
    "P": "P, LightGBM, features de produção",
    "A": "A, LightGBM, features da H50 (`ne_points`)",
    LA_ARMS[0]: "LA0.001, linear da H122, features da H50, alpha 1e-3",
    LA_ARMS[1]: "LA0.03, linear da H122, features da H50, alpha 3e-2",
    "C0": "C0, Chronos-2 zero-shot, só o histórico",
    "C9": "C9, Chronos-2 zero-shot + 9 índices de NWP",
    "C18": "C18, Chronos-2 zero-shot + 9 índices + 9 pontos de NWP",
}
PAIR_TEXT = {
    "C9_A": "fundação com NWP contra a `ne_points`",
    "C9_P": "fundação com NWP contra a produção antiga",
    f"C9_{LA_ARMS[1]}": "fundação com NWP contra o linear da H122 (3e-2)",
    f"C9_{LA_ARMS[0]}": "fundação com NWP contra o linear da H122 (1e-3)",
    "C0_P": "fundação zero-shot puro contra a produção antiga",
    "C9_C0": "o que as covariáveis rendem na fundação",
    "C18_C9": "os 9 pontos sobre os 9 índices",
    "A_P": "referência fora do desenho: A contra P (H50)",
}


def _std_lines(s: dict | None, methods: Sequence[str]) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    pair_keys = [k for k in (s.get("todas") or {}).get("ci") or {} if "-" in k]
    lines = [
        "| horas | n horas (dias) | "
        + " | ".join(f"NMAE {m}" for m in methods)
        + " | NMAE ONS prog | "
        + " | ".join(pair_keys)
        + " | "
        + " | ".join(f"NRMSE {m}" for m in (*methods, "ONS prog"))
        + " |",
        "|---|---|" + "---|" * (2 * (len(methods) + 1) + len(pair_keys)),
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
            + " | ".join(h122._pp(ci[k]["nmae"]) if k in ci else "—" for k in pair_keys)
            + " | "
            + " | ".join(
                f"{100 * pt[m]['nrmse_cap']:.2f} %" for m in (*methods, "prog")
            )
            + " |"
        )
    return lines


def _prov_lines(meta: dict) -> list[str]:
    out = []
    for k, p in meta["prov"].items():
        head = f"- Cache {k} `{meta['cache'][k]}`: "
        if not p:
            out.append(head + "**sem registro de proveniência**.")
            continue
        dirty = " (árvore suja)" if p["git"]["dirty"] else ""
        load = [round(x, 1) for x in p["load"]]
        out.append(
            head
            + f"gerado no commit `{p['git']['head'][:12]}`{dirty}, chronos-forecasting "
            f"{p['chronos']}, torch {p['torch']}; carga ao gravar {load}."
            + (f" {p['note']}" if p.get("note") else "")
        )
    return out


def render(res: dict, checks: dict, info: dict) -> str:
    pct, ci3 = h122._pct, h122._ci3
    vs_a, cov = reading(res)
    m = info.get("chronos_meta", {})
    lines = [
        sb.HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_tsfm_chronos2.py`. Desenvolvimento (dias de emissão {res['first_day']}..{res['last_day']}), "
        "já visto: descritivo, nada é promovido.",
        "",
        "### Verificações",
        "",
        f"- **Caches de P e A contra o quadro da H50:** P {checks['P']['rows']} linhas, |Δ| máx. {checks['P']['max_abs']:.1e}; "
        f"A {checks['A']['rows']} linhas, |Δ| máx. {checks['A']['max_abs']:.1e} (chaves iguais nos dois).",
        f"- Modelo `{MODEL}` revisão `{REVISION}`, contexto {CONTEXT} h, horizonte {HORIZON} h, {THREADS} threads"
        + ".",
        *_prov_lines(m),
        "- **Sonda de vazamento (depois do resultado, fora do desenho), C9 em "
        f"{len(info['leak_probe'])} dias:** ruído em tudo que só existe depois de D 13:00 (y desde D 00:00 e as linhas "
        f"das emissões > D) muda a previsão de D em no máximo {max(v['after'] for v in info['leak_probe'].values()):.1e} MW; "
        "ruído nas linhas da própria emissão D (controle positivo) muda em no mínimo "
        f"{min(v['control'] for v in info['leak_probe'].values()):.0f} MW.",
        f"- Relatório gerado no commit `{info['git']['head'][:12]}`{' (árvore suja em scripts/src)' if info['git']['dirty'] else ''}. "
        f"Horas pontuadas: {res['n_hours']} em {res['n_days']} dias, as mesmas nos {len(res['arms'])} braços. "
        f"Carga da máquina (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Braços",
        "",
        "| braço | CRPS completo (MW) | RMSE q50 (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 [IC 95 %] | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, a in res["arms"].items():
        lines.append(
            f"| {LABEL[k]} | {a['crps']:.1f} | {a['rmse']:.1f} | {ci3(a['coverage'])} | {ci3(a['raw_coverage'])} | "
            f"{a['width']:.0f} | {ci3(a['below'])} | {a['pit_dev']:.4f} |"
        )
    lines += [
        "",
        "### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)",
        "",
        "| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for x, r in PAIRS:
        k = f"{x}_{r}"
        p, by = res["pairs"][k], res["by_year"][k]
        lines.append(
            f"| {PAIR_TEXT[k]}: {x} vs {r} | {pct(p['crps'])} | {pct(p['rmse'])} | "
            f"{pct(by['2025']['crps'])} | {pct(by['2026']['crps'])} |"
        )
    lines += [
        "",
        f"**Leitura fixada no desenho (CRPS completo):** C9 contra A, o modelo de fundação com NWP {vs_a}; C9 contra C0, {cov}.",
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the Chronos arms")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("run with HF_HUB_OFFLINE=1 (local Chronos-2 weights only)")
    import standard_metrics as sm
    from operational_d1 import load_generation

    from data.config import Settings

    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
    }
    w, winfo = h100.real_world()  # offline: refuses the network and any NWP fetch
    info.update(winfo)
    frame, feats_a = w.frame_a, w.feats_a
    feats_p = [c for c in feats_a if "_idx_" not in c]
    y = load_generation(Settings(), "eol")
    joined = y.reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy(float)
    if not np.array_equal(joined, frame["y"].to_numpy(float), equal_nan=True):
        raise SystemExit("the ONS series and the frame's y disagree")
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    checks = {
        "P": h122.check_cache(raw_p, frame, feats_p),
        "A": h122.check_cache(raw_a, frame, feats_a),
    }
    if not all(c["ok"] for c in checks.values()):
        raise SystemExit(f"the stored P / A do not match H50's frame: {checks}")
    lin_paths = [  # H122's cached linear arms; refuse to refit them here
        h122.OUT_DIR / f"{h122.la(a)}_{h122.frame_key(frame, feats_a, a)}.parquet"
        for a in (1e-3, 3e-2)
    ]
    missing = [p.name for p in lin_paths if not p.exists()]
    if missing:
        raise SystemExit(f"H122's linear caches are missing: {missing}")
    raws = {"P": raw_p, "A": raw_a}
    raws.update(
        {
            k: h122.qr_raw(frame, pd.read_parquet(p))
            for k, p in zip(LA_ARMS, lin_paths, strict=True)
        }
    )
    c_raw, meta = c_arms(frame, y, arm_covariates(feats_a), recompute=args.recompute)
    raws.update(c_raw)
    info["chronos_meta"], info["c_cache"] = meta, meta["cache"]
    predict, _ = chronos_predictor()
    info["leak_probe"] = leak_probe(frame, y, arm_covariates(feats_a)["C9"], predict)
    logger.info("leak probe %s", info["leak_probe"])
    arms = {k: ens.deliver(r, w.capacity) for k, r in raws.items()}
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(arms, raws, (series["prog"], cut))
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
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
