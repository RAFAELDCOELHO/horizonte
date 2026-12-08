#!/usr/bin/env python
"""H146: full fine-tune of the Chronos-2 C9 on NE wind (docs/results/ne_c9_finetune.md).

    HF_HUB_OFFLINE=1 NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_c9_finetune.py

The pre-registration (a734a68, text only; ``algo_gate.prereg_sha`` checked at start)
fixes everything here: one item per issue day D <= 2024-12-30 (H123's walk window, y and
the 9 H50 indices over 8192 + 48 h, the indices known-future), 150 steps, batch 20 rows,
lr 1e-5, seed 0; the checkpoint with the smallest 2025 eval_loss among steps 25..150;
the divergence stop; the placebo Fp (y shifted 364 d against c(t)); then H123's walk,
H129's delivery and gate G146 on 2026 against the zero-shot C9. Each stage caches on
disk (checkpoint + selection, walk), so a rerun scores without retraining.
"""

# ruff: noqa: E501
from __future__ import annotations

# torch must load before lightgbm (algo_gate and the H129 modules import it): the other
# order segfaults in fit()'s first weight copy on macOS (two OpenMP runtimes; exit 139).
try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    pass
# isort: split
import argparse
import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import algo_gate
import ne_c9_a_blend as h129
import ne_c9_a_blend_widen as h137
import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_tsfm_chronos2 as h123
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable

from evaluation.probabilistic import crps_dense_per_obs

logger = logging.getLogger("ne_c9_finetune")

ROOT = h123.ROOT
DOC = ROOT / "docs" / "results" / "ne_c9_finetune.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_c9_finetune"
PREREG_SHA = "797f28d42a7c5e6652df56cacd1a42903fdfc927e339d636e6d9408ddf65b8cf"

CONTEXT, HORIZON = h123.CONTEXT, h123.HORIZON
WIDTH = CONTEXT + HORIZON
LAST_TRAIN_ISSUE = pd.Timestamp("2024-12-30")  # its D+1 23:00 is the last trained hour
TRAIN_END = pd.Timestamp("2024-12-31 23:00")
LEAK_FROM = pd.Timestamp("2025-01-01")
VAL_DAYS = tuple(
    pd.Timestamp("2025-01-01") + pd.Timedelta(days=7 * k) for k in range(53)
)
STEPS, BATCH, LR, EVAL_EVERY, SEED = 150, 20, 1e-5, 25, 0
LOG_EVERY = 5
TRAIN_THREADS = 4
DIVERGE = 2.0  # stop when an eval_loss exceeds this multiple of step 0's
SHIFT = pd.Timedelta(days=364)  # the placebo's y(t - 52 weeks)
DEADLINE = "01:30"  # BRT: F's fine-tune unfinished by then -> killed, unscored
STOP_AT = "02:40"  # BRT: the slot ends (quiet window 02:45); resume after 04:30 with --stop-at 06:00
STD_METHODS = ["A", "C9", "M", "F", "Fp", "MF"]  # _std_lines: NRMSE of [3] = F
PUBLISHED_2026 = {"A": 942.8, "C9": 914.8, "M": 843.2}  # H129, rounded to 0.1 MW
TOL = 0.05
COVERAGE = (0.78, 0.82)


# --------------------------------------------------------------------------- #
# Training items (the leak-sensitive part, tested)
# --------------------------------------------------------------------------- #


def item(
    y: pd.Series, cov: pd.DataFrame, issue: pd.Timestamp, cols: Sequence[str]
) -> dict[str, Any] | None:
    """Item of issue day D: y and c(t) over the 8192 h up to D-1 23:00 followed by
    D 00:00..D+1 23:00 (the window of ``h123.day_input``), the covariates marked
    known-future (``None``). ``None`` if y or the 48 future covariates are not finite."""
    start_d = pd.Timestamp(issue).tz_localize(y.index.tz)
    idx = pd.date_range(
        end=start_d + pd.Timedelta(hours=HORIZON - 1), periods=WIDTH, freq="h"
    )
    target = y.reindex(idx).to_numpy(float)
    past = {c: cov[c].reindex(idx).to_numpy(float) for c in cols}
    if not np.isfinite(target).all():
        return None
    if not all(np.isfinite(v[-HORIZON:]).all() for v in past.values()):
        return None
    return {
        "target": target,
        "past_covariates": past,
        "future_covariates": {c: None for c in cols},
    }


def train_days(
    y: pd.Series, frame: pd.DataFrame, cols: Sequence[str]
) -> list[pd.Timestamp]:
    """Every issue day D <= 2024-12-30 whose item exists (finite y, finite future c)."""
    cov = h123.covariate_series(frame, cols)
    days = sorted(pd.Timestamp(d) for d in frame["issue_date"].unique())
    return [
        d for d in days if d <= LAST_TRAIN_ISSUE and item(y, cov, d, cols) is not None
    ]


def items_for(
    y: pd.Series, frame: pd.DataFrame, cols: Sequence[str], days: Sequence[pd.Timestamp]
) -> list[dict[str, Any]]:
    """The items of exactly ``days``; a day without one fails loud."""
    cov = h123.covariate_series(frame, cols)
    out = []
    for d in days:
        it = item(y, cov, d, cols)
        if it is None:
            raise RuntimeError(f"no finite item for {pd.Timestamp(d).date()}")
        out.append(it)
    return out


def shifted(y: pd.Series, lag: pd.Timedelta = SHIFT) -> pd.Series:
    """The placebo's target y'(t) = y(t - lag)."""
    s = y.copy()
    s.index = s.index + lag
    return s


def items_sha(items: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(np.ascontiguousarray(it["target"]).tobytes())
        for c in sorted(it["past_covariates"]):
            h.update(c.encode())
            h.update(np.ascontiguousarray(it["past_covariates"][c]).tobytes())
    return h.hexdigest()


def last_instant(y: pd.Series, days: Sequence[pd.Timestamp]) -> pd.Timestamp:
    """The latest hour any item of ``days`` holds (naive, local)."""
    return (pd.Timestamp(max(days)) + pd.Timedelta(days=1, hours=23)).tz_localize(None)


def training_leak_check(
    y: pd.Series, frame: pd.DataFrame, cols: Sequence[str], days: Sequence[pd.Timestamp]
) -> dict[str, Any]:
    """Noise in all y from 2025-01-01 on and in every frame row with target_time on or
    after it leaves F's and Fp's training items byte-identical."""
    rng = np.random.default_rng(0)
    y2 = y.copy()
    late = y2.index >= LEAK_FROM.tz_localize(y.index.tz)
    y2[late] = rng.uniform(0.0, 3e4, int(late.sum()))
    f2 = frame.copy()
    tt = pd.DatetimeIndex(f2["target_time"])
    sel = tt >= LEAK_FROM.tz_localize(tt.tz)
    f2.loc[sel, list(cols)] = rng.normal(0.0, 5.0, (int(sel.sum()), len(cols)))
    out: dict[str, Any] = {}
    for arm, (a, b) in {"F": (y, y2), "Fp": (shifted(y), shifted(y2))}.items():
        out[arm] = items_sha(items_for(a, frame, cols, days)) == items_sha(
            items_for(b, f2, cols, days)
        )
    out["last_instant"] = str(last_instant(y, days))
    out["ok"] = bool(out["F"] and out["Fp"] and last_instant(y, days) <= TRAIN_END)
    return out


# --------------------------------------------------------------------------- #
# Fine-tune, checkpoint selection, stop rule
# --------------------------------------------------------------------------- #


class StopRule:
    """The divergence stop: a non-finite training loss, or an eval_loss above
    ``DIVERGE`` times step 0's, ends training (the reason is kept)."""

    def __init__(self, factor: float = DIVERGE) -> None:
        self.factor = factor
        self.step0: float | None = None
        self.reason: str | None = None

    def on_loss(self, step: int, loss: float) -> bool:
        if not np.isfinite(loss):
            self.reason = f"perda de treino não finita no passo {step}"
        return self.reason is not None

    def on_eval(self, step: int, eval_loss: float) -> bool:
        if step == 0:
            if not np.isfinite(eval_loss):  # no baseline: the 2x rule could never fire
                raise RuntimeError(f"step-0 eval_loss is not finite ({eval_loss})")
            self.step0 = eval_loss
            return False
        if not np.isfinite(eval_loss):
            self.reason = f"eval_loss não finita no passo {step}"
        elif self.step0 is not None and eval_loss > self.factor * self.step0:
            self.reason = f"eval_loss {eval_loss:.4f} > {self.factor} × passo 0 ({self.step0:.4f}) no passo {step}"
        return self.reason is not None


def select_step(evals: dict[int, float], saved: set[int]) -> int:
    """The smallest eval_loss among the saved steps > 0 (a tie goes to the earlier)."""
    cands = [s for s in sorted(evals) if s > 0 and s in saved and np.isfinite(evals[s])]
    if not cands:
        raise RuntimeError("no saved, evaluated checkpoint to select")
    return min(cands, key=lambda s: (evals[s], s))


def deadline_ts(hhmm: str, now: datetime | None = None) -> float:
    """The next local ``hh:mm`` after ``now`` (epoch seconds)."""
    now = now or datetime.now()
    h, m = (int(x) for x in hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return (t if t > now else t + timedelta(days=1)).timestamp()


def deadlines(
    deadline: str, stop_at: str, now: datetime | None = None
) -> dict[str, float]:
    """F's fine-tune stops at ``deadline`` and never past the slot end ``stop_at``
    (a resume can start after 01:30, when the next 01:30 is a day away)."""
    dl, stop = deadline_ts(deadline, now), deadline_ts(stop_at, now)
    return {"F": min(dl, stop), "Fp": stop}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finetune(
    items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    steps: int = STEPS,
    eval_every: int = EVAL_EVERY,
    deadline: float | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """The pre-registered recipe; returns the selection (step, checkpoint, sha256, the
    eval_loss curve with step 0, the logged losses, the stop reason, wall time)."""
    import chronos
    import torch
    import transformers
    from chronos import Chronos2Pipeline
    from transformers import TrainerCallback

    torch.set_num_threads(TRAIN_THREADS)
    rule = StopRule()
    evals: dict[int, float] = {}
    losses: dict[int, float] = {}

    class Guard(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):  # noqa: ANN001, ANN201
            if logs and "loss" in logs:
                losses.setdefault(state.global_step, float(logs["loss"]))
                if rule.on_loss(state.global_step, float(logs["loss"])):
                    control.should_training_stop = True

        def on_evaluate(self, args, state, control, metrics=None, **kw):  # noqa: ANN001, ANN201
            if metrics and "eval_loss" in metrics and state.global_step not in evals:
                evals[state.global_step] = float(metrics["eval_loss"])
                if rule.on_eval(state.global_step, evals[state.global_step]):
                    control.should_training_stop = True

        def on_step_end(self, args, state, control, **kw):  # noqa: ANN001, ANN201
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(
                    "the fine-tune passed its deadline: killed, unscored"
                )

    shutil.rmtree(out_dir, ignore_errors=True)  # a killed run is redone from scratch
    t0, load0 = time.time(), [round(x, 2) for x in os.getloadavg()]
    pipe = Chronos2Pipeline.from_pretrained(
        h123.MODEL, revision=h123.REVISION, device_map="cpu"
    )
    pipe.fit(
        list(items),
        prediction_length=HORIZON,
        validation_inputs=list(val_items),
        finetune_mode="full",
        context_length=CONTEXT,
        learning_rate=LR,
        num_steps=steps,
        batch_size=BATCH,
        output_dir=out_dir,
        min_past=CONTEXT,
        callbacks=[Guard()],
        seed=seed,
        eval_steps=eval_every,
        save_steps=eval_every,
        logging_steps=LOG_EVERY,
        eval_on_start=True,
        load_best_model_at_end=False,
        save_total_limit=None,
    )
    saved = {
        int(p.name.split("-")[1]): p for p in out_dir.glob("checkpoint-*") if p.is_dir()
    }
    step = select_step(evals, set(saved))
    ckpt = saved[step]
    for s, p in saved.items():  # keep only the selected checkpoint (456 MB each)
        if s != step:
            shutil.rmtree(p)
    shutil.rmtree(out_dir / "finetuned-ckpt", ignore_errors=True)
    weights = sorted(ckpt.glob("*.safetensors"))
    sel = {
        "step": step,
        "checkpoint": str(ckpt.relative_to(ROOT))
        if ckpt.is_relative_to(ROOT)
        else str(ckpt),
        "sha256": {p.name: file_sha(p) for p in weights},
        "eval_loss": {str(k): v for k, v in sorted(evals.items())},
        "train_loss": {str(k): v for k, v in sorted(losses.items())},
        "stop": rule.reason,
        "n_items": len(items),
        "n_val": len(val_items),
        "items_sha": items_sha(items),
        "wall_s": round(time.time() - t0, 1),
        "load_start": load0,
        "load_end": [round(x, 2) for x in os.getloadavg()],
        "recipe": {
            "steps": steps,
            "batch": BATCH,
            "lr": LR,
            "eval_every": eval_every,
            "seed": seed,
            "threads": TRAIN_THREADS,
            "context": CONTEXT,
            "horizon": HORIZON,
            "min_past": CONTEXT,
        },
        "versions": {
            "chronos": chronos.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model": h123.MODEL,
            "revision": h123.REVISION,
        },
    }
    (out_dir / "selection.json").write_text(json.dumps(sel, indent=1))
    return sel


def predictor(path: Path) -> h123.Predict:
    """H123's predictor on a local checkpoint (one series per call, 2 threads)."""
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(h123.THREADS)
    pipe = Chronos2Pipeline.from_pretrained(str(path), device_map="cpu")

    def predict(inp: dict[str, Any]) -> np.ndarray:
        q, _ = pipe.predict_quantiles(
            [inp], prediction_length=HORIZON, quantile_levels=h123.LEVELS
        )
        return q[0][0].numpy().T

    return predict


# --------------------------------------------------------------------------- #
# Scoring (gate G146)
# --------------------------------------------------------------------------- #


def gate(g: dict[str, Any]) -> dict[str, Any]:
    items = {
        "1_crps": g["F_C9"][1] > 0,
        "2_median": abs(g["below"]["F"][0] - 0.5) < abs(g["below"]["C9"][0] - 0.5),
        "3_coverage": COVERAGE[0] <= g["coverage"]["F"][0] <= COVERAGE[1],
        "4_no_month_worse": all(m[2] >= 0 for m in g["months"].values()),
        "5_placebo": g["F_Fp"][1] > 0,
        "6_widening": g["F_S"][1] > 0,
    }
    items = {k: bool(v) for k, v in items.items()}
    if all(items.values()):
        label = "o ajuste fino melhora o C9"
    elif g["F_C9"][2] < 0:
        label = "o ajuste fino piora o C9"
    else:
        label = (
            "inconclusivo (falha: "
            + ", ".join(k for k, v in items.items() if not v)
            + ")"
        )
    return {"items": items, "passes": all(items.values()), "label": label}


def evaluate(
    rows: dict[str, dict],
    days: np.ndarray,
    cap: np.ndarray,
    published: dict[str, float] | None = PUBLISHED_2026,
) -> dict[str, Any]:
    """``rows``: aligned delivered arms A, C9, M, F, Fp, MF; ``cap``: the SIGA capacity
    of each row's issue day. Integrity first, s* from 2025 before any 2026 S_s."""
    y = rows["A"]["y"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= h129.DEV[0]) & (dd <= h129.DEV[1])
    gt = (dd >= h129.GATE[0]) & (dd <= h129.GATE[1])
    crps = {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in ("A", "C9", "M")}
    integrity = {
        f"{k}_matches_H129": abs(crps[k][gt].mean() - v) < TOL
        for k, v in (published or {}).items()
    }
    if not all(integrity.values()):
        raise SystemExit(f"integrity fails before any F number: {integrity}")
    grid_2025 = {
        s: float(
            crps_dense_per_obs(
                y[dev], h137.widen(rows["C9"]["dense"][dev], s, cap[dev])
            ).mean()
        )
        for s in h137.S_GRID
    }
    s_star = h137.pick_s(grid_2025)
    dense = {k: rows[k]["dense"] for k in ("A", "C9", "M", "F", "Fp", "MF")}
    dense["S"] = h137.widen(rows["C9"]["dense"], s_star, cap)
    crps.update({k: crps_dense_per_obs(y, dense[k]) for k in ("F", "Fp", "MF", "S")})

    def period(sel: np.ndarray) -> dict[str, Any]:
        def skill(a: str, r: str, s: np.ndarray = sel) -> list[float]:
            return list(block_skill_ci(crps[a][s], crps[r][s], days[s]))

        out: dict[str, Any] = {
            "days": int(len(np.unique(days[sel]))),
            "crps": {k: float(v[sel].mean()) for k, v in crps.items()},
            "F_C9": skill("F", "C9"),
            "F_Fp": skill("F", "Fp"),
            "F_S": skill("F", "S"),
            "Fp_C9": skill("Fp", "C9"),
            "S_C9": skill("S", "C9"),
            "MF_M": skill("MF", "M"),
            "F_A": skill("F", "A"),
            "below": {
                k: h122.mean_ci(y[sel] <= rows[k]["q50"][sel], days[sel])
                for k in ("C9", "F", "Fp", "M", "MF")
            },
            "coverage": {
                k: h122.mean_ci(
                    (y[sel] >= rows[k]["lo"][sel]) & (y[sel] <= rows[k]["hi"][sel]),
                    days[sel],
                )
                for k in ("C9", "F", "Fp", "M", "MF")
            },
        }
        if out["days"] >= 7:
            out["ks"] = {
                k: h137.ks(y[sel], dense[k][sel], days[sel])
                for k in ("C9", "F", "Fp", "S", "M", "MF")
            }
        return out

    g = period(gt)
    months = sorted(set(dd[gt].to_period("M")))
    g["months"] = {
        str(p): list(block_skill_ci(crps["F"][s], crps["C9"][s], days[s]))
        for p in months
        if (s := gt & (dd.to_period("M") == p)).any()
    }
    g["median_by_month"] = {
        str(p): {
            k: float(np.mean(y[s] <= rows[k]["q50"][s])) for k in ("C9", "F", "Fp")
        }
        for p in months
        if (s := gt & (dd.to_period("M") == p)).any()
    }
    g["ks_by_month"] = {  # the pre-reg's "KS do PIT ... por mês"
        str(p): {
            k: h137.ks(y[s], rows[k]["dense"][s], days[s]) for k in ("C9", "F", "Fp")
        }
        for p in months
        if (s := gt & (dd.to_period("M") == p)).any()
    }
    return {
        "n_hours": int(len(y)),
        "integrity": integrity,
        "grid_2025": {str(s): v for s, v in grid_2025.items()},
        "s_star": s_star,
        "decision": gate(g),
        "gate": g,
        "dev": period(dev),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(x: Sequence[float]) -> str:
    return f"{100 * x[0]:+.2f} % [{100 * x[1]:+.2f}; {100 * x[2]:+.2f}]"


def _ci(x: Sequence[float]) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}; {x[2]:.3f}]"


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    g, d, dec = res["gate"], res["dev"], res["decision"]
    yes = {True: "vale", False: "não vale"}
    it = dec["items"]
    sel_lines = []
    for arm in ("F", "Fp"):
        s = info["selection"][arm]
        curve = "; ".join(f"{k}: {v:.4f}" for k, v in s["eval_loss"].items())
        sel_lines.append(
            f"- **{arm}:** {s['n_items']} itens de treino, {s['n_val']} de validação; passo escolhido "
            f"**{s['step']}**; `eval_loss` por passo {curve}; parada: {s['stop'] or 'nenhuma'}; "
            f"{s['wall_s'] / 60:.1f} min de parede, carga {s['load_start']} → {s['load_end']}; "
            f"sha256 {', '.join(f'`{n}` `{h}`' for n, h in s['sha256'].items())}."
        )
    probe = info["leak_probe"]
    lines = [
        "## Resultado",
        "",
        f"sha256 do pré-registro (`algo_gate.prereg_sha`): `{PREREG_SHA}`.",
        "",
        f"Gerado por `scripts/experiments/ne_c9_finetune.py` no HEAD `{info['git']['head'][:12]}` "
        f"(scripts/src sujos: {info['git']['dirty']}), com `NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1` e niceness {info['nice']} (medida). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}. "
        f"Horas pontuadas {res['n_hours']} ({d['days']} dias de 2025, {g['days']} no portão).",
        "",
        "### Treino e escolha do checkpoint",
        "",
        f"- Dias de treino: {info['train']['first']} a {info['train']['last']} ({info['train']['n']}); "
        f"último instante de treino {info['leak_train']['last_instant']}.",
        "- Versões: "
        + ", ".join(f"{k} `{v}`" for k, v in info["selection"]["F"]["versions"].items())
        + ".",
        *sel_lines,
        "",
        "### Integridade",
        "",
        "- " + "; ".join(f"{k}: {yes[v]}" for k, v in res["integrity"].items()) + ".",
        f"- Vazamento no treino (ruído a partir de 2025-01-01): itens de F idênticos {info['leak_train']['F']}, de Fp {info['leak_train']['Fp']}.",
        "- Sonda de vazamento na previsão de F: "
        + "; ".join(
            f"{k}: depois {v['after']:.1f} MW, controle {v['control']:.1f} MW"
            for k, v in probe.items()
        )
        + ".",
        "",
        "### O controle de alargamento (2025)",
        "",
        "| s | CRPS completo de S_s(C9) em 2025 (MW) |",
        "|---|---|",
        *[f"| {k} | {v:.1f} |" for k, v in res["grid_2025"].items()],
        "",
        f"**s* = {res['s_star']}**.",
        "",
        "### Portão G146 (2026-01-01..2026-10-11)",
        "",
        "| item | número | vale? |",
        "|---|---|---|",
        f"| 1. CRPS completo, F contra C9, IC > 0 | {_pct(g['F_C9'])} | {yes[it['1_crps']]} |",
        f"| 2. mediana mais perto de 0,5 que C9 | F {_ci(g['below']['F'])}; C9 {_ci(g['below']['C9'])} | {yes[it['2_median']]} |",
        f"| 3. cobertura de 80 % de F em [0,78; 0,82] | {_ci(g['coverage']['F'])} | {yes[it['3_coverage']]} |",
        "| 4. nenhum mês com F contra C9 inteiro < 0 | "
        + "; ".join(f"{k}: {_pct(v)}" for k, v in g["months"].items())
        + f" | {yes[it['4_no_month_worse']]} |",
        f"| 5. F contra o placebo Fp, IC > 0 | {_pct(g['F_Fp'])} | {yes[it['5_placebo']]} |",
        f"| 6. F contra S_s*(C9), IC > 0 | {_pct(g['F_S'])} | {yes[it['6_widening']]} |",
        "",
        f"**G146 {'vale' if dec['passes'] else 'não vale'}: {dec['label']}.**",
        "",
        "### Descritivo (fora do portão)",
        "",
        "| braço | CRPS 2025 (MW, ano da escolha) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 | KS do PIT 2026 |",
        "|---|---|---|---|---|---|",
        *[
            f"| {k} | {d['crps'][k]:.1f} | {g['crps'][k]:.1f} | "
            f"{_ci(g['below'][k]) if k in g['below'] else '—'} | "
            f"{_ci(g['coverage'][k]) if k in g['coverage'] else '—'} | "
            f"{g['ks'][k]:.3f} |"
            if "ks" in g and k in g["ks"]
            else f"| {k} | {d['crps'][k]:.1f} | {g['crps'][k]:.1f} | — | — | — |"
            for k in ("A", "C9", "S", "F", "Fp", "M", "MF")
        ],
        "",
        f"- Fp contra C9 em 2026: {_pct(g['Fp_C9'])}; S_s* contra C9: {_pct(g['S_C9'])}; F contra A: {_pct(g['F_A'])}.",
        f"- **M_F (0,5 · F + 0,5 · A) contra M:** 2026 {_pct(g['MF_M'])}; 2025 {_pct(d['MF_M'])}. Mudar a sombra `ne_c9_a_blend` exigiria outro registro e o OK do autor.",
        f"- F contra C9 em 2025 (ano usado na escolha do checkpoint): {_pct(d['F_C9'])}.",
        "",
        "| mês | P(y ≤ q50) C9 | F | Fp | KS do PIT C9 | F | Fp |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {m} | {v['C9']:.3f} | {v['F']:.3f} | {v['Fp']:.3f} | "
            + " | ".join(f"{g['ks_by_month'][m][k]:.3f}" for k in ("C9", "F", "Fp"))
            + " |"
            for m, v in g["median_by_month"].items()
        ],
        "",
        "NMAE e NRMSE do q50 contra o `val_programado` do ONS (% da capacidade SIGA):",
        "",
        *h122._std_lines(res.get("standard"), STD_METHODS),
        "",
        f"- O resto dos números: `{(OUT_DIR / 'results.json').relative_to(ROOT)}` (fora do git).",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _selection(  # noqa: ANN001
    arm: str,
    items,
    val,
    deadline: float | None,
    *,
    seed: int = SEED,
    out: Path | None = None,
) -> dict[str, Any]:
    path = (out or OUT_DIR) / arm / "selection.json"
    if path.exists():
        sel = json.loads(path.read_text())
        if sel["items_sha"] != items_sha(items):
            raise SystemExit(f"{arm}: the cached checkpoint was trained on other items")
        if sel["recipe"]["seed"] != seed:
            raise SystemExit(f"{arm}: the cached checkpoint has another seed")
        return sel
    logger.info("fine-tune %s (%d items, seed %d)", arm, len(items), seed)
    return finetune(items, val, (out or OUT_DIR) / arm, deadline=deadline, seed=seed)


def until(fn: Any, at: float) -> Any:
    """``fn`` that refuses to start a call after ``at`` (the walk caches nothing half-way,
    so the same command resumes it)."""

    def call(*a: Any, **kw: Any) -> Any:
        if time.time() > at:
            raise TimeoutError("past --stop-at: rerun after 04:30 with --stop-at 06:00")
        return fn(*a, **kw)

    return call


def _walk(  # noqa: ANN001
    arm: str,
    sel: dict[str, Any],
    frame,
    y,
    cols,
    at: float,
    *,
    out: Path | None = None,
) -> pd.DataFrame:
    sha = next(iter(sel["sha256"].values()))
    path = (out or OUT_DIR) / f"{arm}_walk_{sha[:12]}.parquet"
    if not path.exists():
        logger.info("walk %s", arm)
        h123.chronos_walk(
            frame, y, cols, until(predictor(ROOT / sel["checkpoint"]), at)
        ).to_parquet(path)
    return h122.qr_raw(frame, pd.read_parquet(path))


def preflight(doc: Path, prereg_sha: str) -> dict[str, Any]:
    """Offline env, the pre-registration's sha, niceness >= 15 and a clean tree; the
    start of the run's provenance."""
    for var in ("NEML_NWP_OFFLINE", "HF_HUB_OFFLINE"):
        if os.environ.get(var) != "1":
            raise SystemExit(f"run with {var}=1")
    if algo_gate.prereg_sha(doc.read_text()) != prereg_sha:
        raise SystemExit("the pre-registration text changed")
    if os.nice(0) < 15:
        raise SystemExit(f"run under nice -n 15 (niceness {os.nice(0)})")
    info: dict[str, Any] = {
        "nice": os.nice(0),
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
    }
    if info["git"]["dirty"]:
        raise SystemExit("scripts/ or src/ is dirty: commit or wait for a clean tree")
    return info


def load(info: dict[str, Any]) -> tuple[Any, ...]:
    """H50's world, y, C9's covariates, the training days (leak-checked) and the 2025
    validation items."""
    from operational_d1 import load_generation

    from data.config import Settings

    world, winfo = h100.real_world()  # offline: refuses the network
    info.update(winfo)
    frame, feats_a = world.frame_a, world.feats_a
    y = load_generation(Settings(), "eol")
    joined = y.reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy(float)
    if not np.array_equal(joined, frame["y"].to_numpy(float), equal_nan=True):
        raise SystemExit("the ONS series and the frame's y disagree")
    cols = h123.arm_covariates(feats_a)["C9"]
    days = train_days(y, frame, cols)
    info["train"] = {
        "n": len(days),
        "first": str(days[0].date()),
        "last": str(days[-1].date()),
    }
    info["leak_train"] = training_leak_check(y, frame, cols, days)
    if not info["leak_train"]["ok"]:
        raise SystemExit(f"training-side leak check fails: {info['leak_train']}")
    val = items_for(y, frame, cols, VAL_DAYS)
    return world, frame, feats_a, y, cols, days, val


def base_raws(frame: pd.DataFrame, feats_a: Sequence[str]) -> tuple[dict, pd.DataFrame]:
    """H129's stored rows P, A, C9, M, Mp (caches checked against H50's frame) and A
    in C9's columns, for the blends."""
    feats_p = [c for c in feats_a if "_idx_" not in c]
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    for name, raw, feats in (("P", raw_p, feats_p), ("A", raw_a, feats_a)):
        check = h122.check_cache(raw, frame, feats)
        if not check["ok"]:
            raise SystemExit(f"the stored {name} does not match H50's frame: {check}")
    c9 = h122.qr_raw(frame, pd.read_parquet(h129.C9_CACHE))
    a = raw_a[c9.columns.intersection(raw_a.columns)][list(c9.columns)]
    c9_past = h129.lagged(c9)
    keep = c9_past[h129.LEVELS].notna().all(axis=1).to_numpy()
    raws = {
        "P": raw_p,
        "A": raw_a,
        "C9": c9,
        "M": h129.blend(a, c9, 0.5),
        "Mp": h129.blend(a[keep], c9_past[keep], 0.5),
    }
    return raws, a


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument(
        "--deadline", default=DEADLINE, help="local hh:mm for F's fine-tune"
    )
    ap.add_argument(
        "--stop-at", default=STOP_AT, help="local hh:mm: Fp and the walks stop"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    info = preflight(DOC, PREREG_SHA)
    world, frame, feats_a, y, cols, days, val = load(info)
    items = {
        "F": items_for(y, frame, cols, days),
        "Fp": items_for(shifted(y), frame, cols, days),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dls = deadlines(args.deadline, args.stop_at)
    stop = dls["Fp"]
    # both checkpoints fixed (and sha256'd) before any 2026 forecast of F or Fp
    sel = {arm: _selection(arm, items[arm], val, dls[arm]) for arm in items}
    info["selection"] = sel
    raw_f = {arm: _walk(arm, sel[arm], frame, y, cols, stop) for arm in sel}
    info["leak_probe"] = h123.leak_probe(
        frame, y, cols, until(predictor(ROOT / sel["F"]["checkpoint"]), stop)
    )
    if not all(
        v["after"] == 0.0 and v["control"] > 0.0 for v in info["leak_probe"].values()
    ):
        raise SystemExit(f"leak probe on F fails: {info['leak_probe']}")
    raws, a = base_raws(frame, feats_a)
    raws |= {  # H129's rows (P, A, C9, M, Mp) plus F, Fp and M_F
        "F": raw_f["F"],
        "Fp": raw_f["Fp"],
        "MF": h129.blend(a, raw_f["F"], 0.5),
    }
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    rows = union.align(arms)
    rdays = rows.pop("_keys")["day"]
    cap = pd.Series(rdays).map(world.capacity).to_numpy(float)
    res = evaluate(rows, rdays, cap)
    import standard_metrics as sm

    series, cut, _ = sm.ne_ons("eol")  # local files only
    res["standard"] = h100.standard(
        rows,
        rdays,
        (series["prog"], cut),
        methods=STD_METHODS,
        pairs=[("F", "C9"), ("F", "prog"), ("C9", "prog"), ("MF", "M")],
    )
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    (OUT_DIR / "results.json").write_text(
        json.dumps(jsonable({"results": res, "info": info}), indent=1, default=float)
    )
    text = render(res, info)
    algo_gate.write_result(DOC, PREREG_SHA[:8], text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
