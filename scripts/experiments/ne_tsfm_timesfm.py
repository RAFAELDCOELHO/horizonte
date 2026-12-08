#!/usr/bin/env python
"""H130: TimesFM 2.5, a second pretrained time-series foundation model, zero-shot on NE
wind D+1, alone (T0) and with H50's 9 NWP indices through in-context XReg (T9), on
H123's frame, rows and calibrator, against A, P and H123's Chronos-2 arms (C0, C9).

Pre-registration in ``docs/results/ne_tsfm_timesfm.md`` (section "Desenho", committed
before any number of the TimesFM arms). Gate G130 on the 2026 issue days.

    NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 <experiment venv>/bin/python scripts/experiments/ne_tsfm_timesfm.py
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

# torch before lightgbm (two OpenMP runtimes segfault on macOS; see H123)
try:
    import torch  # noqa: F401
except ImportError:  # the tests use a fake model
    pass
# isort: split
import argparse
import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_tsfm_chronos2 as h123
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import strong_baseline as sb
from algo_gate import jsonable, pit_max_dev

from evaluation.probabilistic import crps_dense_per_obs, pit_values

logger = logging.getLogger("ne_tsfm_timesfm")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_tsfm_timesfm.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_tsfm_timesfm"
MODEL = "google/timesfm-2.5-200m-pytorch"
REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
FILES = {
    "model.safetensors": "2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8",
    "config.json": "cd3315b760d5cc7e278d7afdf41b897031ced888fc6c115bd9b3ac0ea2c47408",
}
CONTEXT, HORIZON, THREADS = h123.CONTEXT, h123.HORIZON, h123.THREADS
MIN_CONTEXT = 2048  # T9's context after the leading-NaN cut, or the script fails
DECILES = (1, 5, 9)  # TimesFM 2.5 returns [mean, q0.1 .. q0.9]
CONFIG = {
    "max_context": CONTEXT,
    "max_horizon": HORIZON,
    "normalize_inputs": True,
    "use_continuous_quantile_head": True,
    "force_flip_invariance": True,
    "infer_is_positive": True,
    "fix_quantile_crossing": True,
    "return_backcast": True,
}
XREG = {
    "xreg_mode": "xreg + timesfm",
    "normalize_xreg_target_per_input": True,
    "ridge": 0.0,
    "max_rows_per_col": 0,
    "force_on_cpu": True,
}
H123_CACHE = {  # H123's Chronos-2 arms, read, never recomputed
    "C0": (
        "C0_39004ae83ff7.parquet",
        "8135acd26aea995f2ab0228e087eb7c6bd8dc1f2fa2846b04d58c3d899cdb39e",
    ),
    "C9": (
        "C9_8920ba36bed4.parquet",
        "cf0742105ea222ebb16473239a1a65a4e22032addc6a509920e2ba072f7ff10a",
    ),
}
# 2: T0 asks for the compiled max horizon (v1 sliced the backcast; see the doc)
CACHE_VERSION = 2
GATE_YEAR = 2026
COVERAGE_BAND = (0.78, 0.82)
PROBE_AFTER_MAX, PROBE_CONTROL_MIN = 1e-6, 100.0
PAIRS = (
    ("T9", "A"), ("T9", "C9"), ("T9", "P"), ("T9", "T0"), ("T0", "C0"), ("T0", "P"),
)  # fmt: skip
YEARS = (2025, 2026)


# --------------------------------------------------------------------------- #
# Inputs (the leak-sensitive part, tested)
# --------------------------------------------------------------------------- #


def tfm_input(inp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, int]:
    """TimesFM input from H123's ``day_input``: (target, covariates or None, number of
    interpolated covariate hours). With covariates, the context starts at the first
    hour where all are finite; inner NaN are interpolated linearly in time between
    finite neighbours (all from issues <= D), and after the last finite value it holds."""
    target = np.asarray(inp["target"], float)
    if "past_covariates" not in inp:
        return target, None, 0
    names = list(inp["past_covariates"])
    full = np.stack(
        [
            np.concatenate([inp["past_covariates"][c], inp["future_covariates"][c]])
            for c in names
        ]
    ).astype(float)
    ok = np.isfinite(full[:, : len(target)]).all(axis=0)
    if not ok.any():
        raise RuntimeError("no context hour with all covariates finite")
    start = int(np.argmax(ok))
    if len(target) - start < MIN_CONTEXT:
        raise RuntimeError(f"context of {len(target) - start} h after the NaN cut")
    full = full[:, start:]
    n_interp = int((~np.isfinite(full)).any(axis=0).sum())
    t = np.arange(full.shape[1])
    for row in full:
        bad = ~np.isfinite(row)
        if bad.any():
            row[bad] = np.interp(t[bad], t[~bad], row[~bad])
    return target[start:], full, n_interp


def pick(quantiles: np.ndarray, max_horizon: int) -> np.ndarray:
    """(3, HORIZON) q0.1/q0.5/q0.9 from one series' TimesFM output (steps x 10), which
    may carry the backcast first: the last ``max_horizon`` steps, then the first
    ``HORIZON`` of them (the library's own slicing in ``forecast_with_covariates``)."""
    q = np.asarray(quantiles, float)[-max_horizon:][:HORIZON]
    assert q.shape == (HORIZON, 10), q.shape
    return q[:, list(DECILES)].T


def model_predict(
    model: Any, mh: int, inp: dict[str, Any], interp: list[int]
) -> np.ndarray:
    """One series through a compiled TimesFM 2.5 -> (3, HORIZON) MW. Both arms ask the
    model for ``mh`` (the compiled max horizon) steps, as ``forecast_with_covariates``
    does inside: with ``return_backcast`` the output is backcast + ``horizon`` forecast
    steps, so only then are the last ``mh`` steps the forecast that ``pick`` slices."""
    target, cov, n = tfm_input(inp)
    if cov is None:
        _, q = model.forecast(horizon=mh, inputs=[target])
        return pick(q[0], mh)
    interp.append(n)
    _, q = model.forecast_with_covariates(
        inputs=[target],
        dynamic_numerical_covariates={f"c{i}": [row] for i, row in enumerate(cov)},
        **XREG,
    )
    return pick(np.asarray(q[0]), mh)


def verified_weights(folder: Path) -> Path:
    for name, want in FILES.items():
        path = folder / name
        if not path.exists():
            raise SystemExit(f"{path} absent: download revision {REVISION} once")
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name} sha256 {got} differs from the pre-registered")
    return folder


def weights_dir() -> Path:
    hub = (
        os.environ.get("HF_HUB_CACHE")
        or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
        / "hub"
    )
    return Path(hub) / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION


def tfm_predictor(interp: list[int]) -> tuple[h123.Predict, dict[str, Any]]:
    """predict(H123 day input) -> (3, HORIZON) MW; appends T9's interpolated hours."""
    import timesfm
    import torch

    torch.set_num_threads(THREADS)
    folder = verified_weights(weights_dir())
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        str(folder), torch_compile=False
    )
    model.compile(timesfm.ForecastConfig(**CONFIG))
    mh = model.forecast_config.max_horizon

    def predict(inp: dict[str, Any]) -> np.ndarray:
        return model_predict(model, mh, inp, interp)

    import jax

    meta = {
        "model": MODEL,
        "revision": REVISION,
        "sha256": FILES,
        "timesfm": _version("timesfm"),
        "torch": torch.__version__,
        "jax": jax.__version__,
        "threads": THREADS,
        "config": CONFIG,
        "compiled_max_horizon": mh,
        "xreg": XREG,
    }
    return predict, meta


def _version(dist: str) -> str:
    from importlib.metadata import version

    return version(dist)


def cache_key(frame: pd.DataFrame, y: pd.Series, cols: Sequence[str]) -> str:
    h = pd.util.hash_pandas_object(
        frame[["issue_date", "hour", "target_time", "y", *cols]], index=False
    ).to_numpy()
    hy = pd.util.hash_pandas_object(y, index=True).to_numpy()
    blob = json.dumps(
        [list(cols), REVISION, CONFIG, XREG, MIN_CONTEXT, THREADS, CACHE_VERSION]
    ).encode()
    return hashlib.sha256(blob + h.tobytes() + hy.tobytes()).hexdigest()[:12]


def t_arms(
    frame: pd.DataFrame, y: pd.Series, covs: dict[str, list[str]], *, recompute: bool
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        k: OUT_DIR / f"{k}_{cache_key(frame, y, c)}.parquet" for k, c in covs.items()
    }
    meta: dict[str, Any] = {"cache": {k: p.name for k, p in paths.items()}}
    todo = [k for k, p in paths.items() if recompute or not p.exists()]
    if todo:
        interp: list[int] = []
        predict, m = tfm_predictor(interp)
        for k in todo:
            logger.info("%s (%d covariates)", k, len(covs[k]))
            interp.clear()
            h123.chronos_walk(frame, y, covs[k], predict).to_parquet(paths[k])
            prov = {
                **m,
                "git": h122.git_state(),
                "load": list(os.getloadavg()),
                "interp_hours": {
                    "days": len(interp),
                    "sum": int(sum(interp)),
                    "max": max(interp, default=0),
                },
            }
            paths[k].with_suffix(".json").write_text(json.dumps(prov, indent=1))
    meta["prov"] = {
        k: json.loads(j.read_text()) if (j := p.with_suffix(".json")).exists() else None
        for k, p in paths.items()
    }
    return {k: h122.qr_raw(frame, pd.read_parquet(p)) for k, p in paths.items()}, meta


def h123_arms(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for k, (name, sha) in H123_CACHE.items():
        path = h123.OUT_DIR / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{path} absent or not H123's cache (sha256)")
        out[k] = h122.qr_raw(frame, pd.read_parquet(path))
    return out


# --------------------------------------------------------------------------- #
# Scoring and gate
# --------------------------------------------------------------------------- #


def gate(res: dict[str, Any], probe: dict[str, dict[str, float]]) -> dict[str, Any]:
    """G130 on the 2026 issue days: all four items, or it does not pass."""
    g = res["gate_slice"]
    after = max(v["after"] for v in probe.values())
    control = min(v["control"] for v in probe.values())
    items = {
        "vs_A_crps": g["T9_A"]["crps"][1] > 0,
        "vs_C9_crps_rmse": g["T9_C9"]["crps"][1] > 0 and g["T9_C9"]["rmse"][1] > 0,
        "coverage": COVERAGE_BAND[0] <= g["coverage_T9"][0] <= COVERAGE_BAND[1],
        "leak_probe": after <= PROBE_AFTER_MAX and control >= PROBE_CONTROL_MIN,
    }
    return {
        "items": items,
        "passes": all(items.values()),
        "probe_after": after,
        "probe_control": control,
    }


def evaluate(
    arms: dict[str, pd.DataFrame], raws: dict[str, pd.DataFrame], ons: Any
) -> dict[str, Any]:
    rows = union.align(arms)
    keys = rows.pop("_keys")
    days, hours, y = keys["day"], keys["hour"], rows["P"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    yr = pd.DatetimeIndex(days).year.to_numpy()
    g = yr == GATE_YEAR
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "n_gate_days": int(len(np.unique(days[g]))),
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
            "raw_coverage": h123.raw_coverage(raws[k], days, hours),
            "width": float((v["hi"] - v["lo"]).mean()),
            "below": h122.mean_ci(y <= q50[k], days),
            "pit_dev": float(pit_max_dev(pit_values(y, v["dense"]))),
        }
    for x, r in PAIRS:
        key = f"{x}_{r}"
        res["pairs"][key] = h123._gains(y, days, q50, crps, x, r)
        res["by_year"][key] = {
            str(t): h123._gains(y, days, q50, crps, x, r, yr == t) for t in YEARS
        }
    t9 = rows["T9"]
    res["gate_slice"] = {
        "T9_A": res["by_year"]["T9_A"][str(GATE_YEAR)],
        "T9_C9": res["by_year"]["T9_C9"][str(GATE_YEAR)],
        "coverage_T9": h122.mean_ci(((y >= t9["lo"]) & (y <= t9["hi"]))[g], days[g]),
    }
    res["std_methods"] = ["P", "A", "C9", "T0", "T9"]
    res["standard"] = h100.standard(
        rows, days, ons, methods=res["std_methods"],
        pairs=[("T9", "A"), ("T9", "C9"), ("T9", "prog"), ("C9", "prog")],
    )  # fmt: skip
    return res


def reading(res: dict[str, Any]) -> dict[str, str]:
    """The readings fixed in the design, mechanically, on the full-window CRPS."""

    def word(key: str) -> str:
        lo, hi = res["pairs"][key]["crps"][1:]
        return "ganha" if lo > 0 else "perde" if hi < 0 else "empata"

    return {k: word(k) for k in ("T9_C9", "T9_A", "T9_T0", "T0_C0")}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

LABEL = {
    "P": "P, LightGBM, features de produção",
    "A": "A, LightGBM, features da H50 (`ne_points`)",
    "C0": "C0, Chronos-2 zero-shot, só o histórico (H123)",
    "C9": "C9, Chronos-2 zero-shot + 9 índices (H123)",
    "T0": "T0, TimesFM 2.5 zero-shot, só o histórico",
    "T9": "T9, TimesFM 2.5 zero-shot + XReg com os 9 índices",
}
PAIR_TEXT = {
    "T9_A": "TimesFM com NWP contra a `ne_points`",
    "T9_C9": "TimesFM com NWP contra o Chronos-2 com NWP",
    "T9_P": "TimesFM com NWP contra a produção antiga",
    "T9_T0": "o que as covariáveis rendem no TimesFM",
    "T0_C0": "zero-shot puro: TimesFM contra Chronos-2",
    "T0_P": "TimesFM zero-shot puro contra a produção antiga",
}
ITEM_TEXT = {
    "vs_A_crps": "1. T9 contra A, CRPS completo, IC > 0",
    "vs_C9_crps_rmse": "2. T9 contra C9, CRPS completo e RMSE do q50, IC > 0",
    "coverage": f"3. cobertura entregue de T9 em [{COVERAGE_BAND[0]}; {COVERAGE_BAND[1]}]",
    "leak_probe": f"4. sonda: depois ≤ {PROBE_AFTER_MAX:g} MW, controle ≥ {PROBE_CONTROL_MIN:.0f} MW",
}


def _prov_lines(meta: dict) -> list[str]:
    out = []
    for k, p in meta["prov"].items():
        head = f"- Cache {k} `{meta['cache'][k]}`: "
        if not p:
            out.append(head + "**sem registro de proveniência**.")
            continue
        dirty = " (árvore suja)" if p["git"]["dirty"] else ""
        ih = p.get("interp_hours", {})
        out.append(
            head
            + f"gerado no commit `{p['git']['head'][:12]}`{dirty}, timesfm {p['timesfm']}, torch {p['torch']}, "
            f"jax {p['jax']}; carga ao gravar {[round(x, 1) for x in p['load']]}"
            + (
                f"; horas de covariável interpoladas: {ih['sum']} em {ih['days']} dias (máx. {ih['max']} num dia)"
                if ih.get("days")
                else ""
            )
            + "."
        )
    return out


def render(res: dict, checks: dict, info: dict) -> str:
    pct, ci3 = h122._pct, h122._ci3
    gt, rd, g = info["gate"], reading(res), res["gate_slice"]
    lines = [
        sb.HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_tsfm_timesfm.py`. Desenvolvimento (dias de emissão {res['first_day']}..{res['last_day']}), "
        f"já visto; o portão G130 usa os {res['n_gate_days']} dias de emissão de {GATE_YEAR}.",
        "",
        "### Verificações",
        "",
        f"- **Caches de P e A contra o quadro da H50:** P {checks['P']['rows']} linhas, |Δ| máx. {checks['P']['max_abs']:.1e}; "
        f"A {checks['A']['rows']} linhas, |Δ| máx. {checks['A']['max_abs']:.1e}. C0 e C9 lidos dos caches da H123, conferidos pelo sha256.",
        f"- Modelo `{MODEL}` revisão `{REVISION}`, sha256 dos pesos conferido antes de carregar; contexto {CONTEXT} h, horizonte {HORIZON} h, {THREADS} threads.",
        *_prov_lines(info["t_meta"]),
        f"- **Sonda de vazamento, T9 em {len(info['leak_probe'])} dias:** ruído em tudo que só existe depois de D 13:00 muda a previsão de D "
        f"em no máximo {gt['probe_after']:.1e} MW; ruído nas linhas da própria emissão D (controle positivo) muda em no mínimo {gt['probe_control']:.0f} MW.",
        f"- Relatório gerado no commit `{info['git']['head'][:12]}`{' (árvore suja em scripts/src)' if info['git']['dirty'] else ''}. "
        f"Horas pontuadas: {res['n_hours']} em {res['n_days']} dias, as mesmas nos {len(res['arms'])} braços. "
        f"Carga da máquina (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        f"### Portão G130 ({GATE_YEAR}-01-01..{res['last_day']})",
        "",
        "| item | valor | vale |",
        "|---|---|---|",
        f"| {ITEM_TEXT['vs_A_crps']} | {pct(g['T9_A']['crps'])} | {'sim' if gt['items']['vs_A_crps'] else 'não'} |",
        f"| {ITEM_TEXT['vs_C9_crps_rmse']} | CRPS {pct(g['T9_C9']['crps'])}; RMSE {pct(g['T9_C9']['rmse'])} | {'sim' if gt['items']['vs_C9_crps_rmse'] else 'não'} |",
        f"| {ITEM_TEXT['coverage']} | {ci3(g['coverage_T9'])} | {'sim' if gt['items']['coverage'] else 'não'} |",
        f"| {ITEM_TEXT['leak_probe']} | {gt['probe_after']:.1e} / {gt['probe_control']:.0f} MW | {'sim' if gt['items']['leak_probe'] else 'não'} |",
        "",
        f"**G130 {'vale' if gt['passes'] else 'não vale'}.**",
        "",
        "### Braços (janela inteira)",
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
        "| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 | RMSE 2026 |",
        "|---|---|---|---|---|---|",
    ]
    for x, r in PAIRS:
        k = f"{x}_{r}"
        p, by = res["pairs"][k], res["by_year"][k]
        lines.append(
            f"| {PAIR_TEXT[k]}: {x} vs {r} | {pct(p['crps'])} | {pct(p['rmse'])} | "
            f"{pct(by['2025']['crps'])} | {pct(by['2026']['crps'])} | {pct(by['2026']['rmse'])} |"
        )
    lines += [
        "",
        f"**Leitura fixada (janela inteira, CRPS completo):** T9 contra C9, o TimesFM com NWP {rd['T9_C9']} do Chronos-2 com NWP; "
        f"T9 contra A, {rd['T9_A']} da `ne_points`; T9 contra T0, as covariáveis {'rendem' if rd['T9_T0'] == 'ganha' else 'não rendem'} no TimesFM; "
        f"T0 contra C0, o TimesFM zero-shot puro {rd['T0_C0']} do Chronos-2 zero-shot puro.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *h123._std_lines(res["standard"], res["std_methods"]),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the TimesFM arms")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("run with HF_HUB_OFFLINE=1 (local TimesFM weights only)")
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
    idx = h123.arm_covariates(feats_a)["C9"]
    raws: dict[str, pd.DataFrame] = {"P": raw_p, "A": raw_a, **h123_arms(frame)}
    t_raw, meta = t_arms(frame, y, {"T0": [], "T9": idx}, recompute=args.recompute)
    raws.update(t_raw)
    info["t_meta"] = meta
    interp: list[int] = []
    predict, _ = tfm_predictor(interp)
    info["leak_probe"] = h123.leak_probe(frame, y, idx, predict)
    logger.info("leak probe %s", info["leak_probe"])
    arms = {k: ens.deliver(r, w.capacity) for k, r in raws.items()}
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(arms, raws, (series["prog"], cut))
    info["gate"] = gate(res, info["leak_probe"])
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
