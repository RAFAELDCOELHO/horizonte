#!/usr/bin/env python
"""H131 (gate G131): Chronos-2 zero-shot on the NE solar D+1 with H53's 27 regional
GHI / cloud indices as known-future covariates (C27), against the served recipe (P) and
``sol_points`` (A), all through H53's delivery, scored on daylight hours.

Pre-registered in ``docs/results/ne_solar_chronos.md`` (commit b8dc359, text only,
before any Chronos number on the solar). Offline: local caches and local weights.

    NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_solar_chronos.py [--recompute]
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

# torch must load before lightgbm (imported by the modules below): the other order
# segfaults on the first Chronos-2 call on macOS (two OpenMP runtimes; H123).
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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import ne_points_linear_qr as h122
import ne_solar_points as h53
import numpy as np
import pandas as pd
import shadow_chronos as sc
import strong_baseline as sb
from aifs_d1 import gain_draws
from algo_gate import pit_max_dev
from ne_nwp_points import arm_metrics, dense_of, gain_vs, scored
from operational_d1 import WARMUP_START

from evaluation.probabilistic import pit_values

logger = logging.getLogger("ne_solar_chronos")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_chronos.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_chronos"
PRED = ROOT / "data" / "processed"
CACHES = {
    k: PRED / f"operational_d1_preds_solpts_h53_{k}.parquet"
    for k in ("P", "A", "placebo")
}
KEYS = ["issue_date", "hour"]
Q = ["q0.1", "q0.5", "q0.9"]
LEVELS = [0.1, 0.5, 0.9]
THREADS = 2
HORIZON = sc.HORIZON
# H53's table (ne_solar_points.md), the reproduction check of the pre-registration
H53_TABLE = {"P": (495.017, 937.616), "A": (480.449, 932.194)}  # (CRPS, RMSE) daytime
COVER_BAND = (0.77, 0.83)
PROBE_DAYS = ("2025-03-10", "2025-07-15", "2025-11-20", "2026-04-05", "2026-09-01")
DET_DAY = "2025-07-15"
LEAK_MAX, CONTROL_MIN = 1e-6, 1.0
YEARS = ("2025", "2026")
PAIRS = (("C27", "A"), ("C27", "P"), ("C27", "C0"), ("C0", "P"), ("A", "P"))

Predict = Callable[[dict[str, np.ndarray]], np.ndarray]  # context_input -> (3, HORIZON)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def chronos_walk(
    days: Sequence[pd.Timestamp],
    y: pd.Series,
    cov: pd.DataFrame,
    names: Sequence[str],
    predict: Predict,
) -> pd.DataFrame:
    """One zero-shot call per issue day, through the shadow's own input builder; the
    D+1 steps become ``(issue_date, hour)`` rows with sorted ``q0.1/q0.5/q0.9``."""
    parts = []
    for i, d in enumerate(days):
        inp = sc.context_input(y, cov, pd.Timestamp(d), list(names))
        q = np.sort(np.asarray(predict(inp), float), axis=0)
        assert q.shape == (len(LEVELS), HORIZON), q.shape
        part = pd.DataFrame(q[:, HORIZON - 24 :].T, columns=Q)
        part.insert(0, "hour", np.arange(24))
        part.insert(0, "issue_date", pd.Timestamp(d))
        parts.append(part)
        if i % 100 == 0:
            logger.info("day %d/%d %s", i + 1, len(days), pd.Timestamp(d).date())
    return pd.concat(parts, ignore_index=True)


def c_raw(base: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """P's raw walk-forward rows with only the three quantiles swapped for the
    model's; refuses a row the model did not forecast."""
    raw = base.drop(columns=Q).merge(preds[[*KEYS, *Q]], on=KEYS, how="left")
    if len(raw) != len(base) or not np.isfinite(raw[Q].to_numpy(float)).all():
        raise RuntimeError("the Chronos arm misses walk-forward rows")
    return raw[base.columns]


def leak_probe(
    frame: pd.DataFrame, y: pd.Series, names: Sequence[str], predict: Predict
) -> dict[str, dict[str, float]]:
    """Noise in everything that only exists after D 13:00 (y from D 00:00 on, the rows
    of issue days > D) must leave D's forecast unchanged; noise in the rows of issue D
    itself (H123's positive control) must move it."""
    rng = np.random.default_rng(0)
    names = list(names)
    out = {}
    for d in PROBE_DAYS:
        day = pd.Timestamp(d)
        base = predict(sc.context_input(y, sc.cov_series(frame, names), day, names))
        y2 = y.copy()
        after = y2.index >= day.tz_localize(y.index.tz)
        y2[after] = rng.uniform(0.0, 1e4, int(after.sum()))
        res = {}
        for name, sel in (
            ("after", frame["issue_date"] > day),
            ("control", frame["issue_date"] == day),
        ):
            f2 = frame.copy()
            f2.loc[sel, names] = rng.uniform(0.0, 1e3, (int(sel.sum()), len(names)))
            yy = y2 if name == "after" else y
            alt = predict(sc.context_input(yy, sc.cov_series(f2, names), day, names))
            res[name] = float(np.abs(np.asarray(alt) - np.asarray(base)).max())
        out[d] = res
    return out


def chronos_predictor() -> tuple[Predict, dict[str, Any]]:
    """In-process twin of ``scripts/chronos_infer.py`` on the sha256-checked weights."""
    import chronos
    from chronos import Chronos2Pipeline

    folder = sc.verified_weights()
    torch.set_num_threads(THREADS)
    pipe = Chronos2Pipeline.from_pretrained(str(folder), device_map="cpu")

    def predict(inp: dict[str, np.ndarray]) -> np.ndarray:
        names = [str(n) for n in inp["names"]]
        x: dict[str, Any] = {"target": inp["target"]}
        if names:
            x["past_covariates"] = dict(zip(names, inp["past"], strict=True))
            x["future_covariates"] = dict(zip(names, inp["future"], strict=True))
        q, _ = pipe.predict_quantiles(
            [x], prediction_length=HORIZON, quantile_levels=LEVELS
        )
        return q[0][0].numpy().T

    meta = {
        "model": sc.MODEL, "revision": sc.REVISION, "sha256": dict(sc.FILES),
        "chronos": chronos.__version__, "torch": torch.__version__,
        "threads": THREADS, "context": sc.CONTEXT, "horizon": HORIZON,
    }  # fmt: skip
    return predict, meta


def cache_key(frame: pd.DataFrame, y: pd.Series, names: Sequence[str]) -> str:
    h = pd.util.hash_pandas_object(
        frame[["issue_date", "hour", "target_time", "y", *names]], index=False
    ).to_numpy()
    hy = pd.util.hash_pandas_object(y, index=True).to_numpy()
    blob = json.dumps([list(names), sc.REVISION, sc.CONTEXT, HORIZON, LEVELS, THREADS])
    return hashlib.sha256(blob.encode() + h.tobytes() + hy.tobytes()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Gate and scoring
# --------------------------------------------------------------------------- #


def year_crps(
    rows: Mapping[str, pd.DataFrame], arm: str, ref: str
) -> dict[str, list[float]]:
    """CRPS gain of ``arm`` over ``ref`` per year, 7-day blocks (``gain_vs``'s draws)."""
    from evaluation.probabilistic import crps_dense_per_obs

    a, r = rows[arm], rows[ref]
    y = a["y"].to_numpy()
    days = a.index.get_level_values(0).to_numpy()
    ca, cr = crps_dense_per_obs(y, dense_of(a)), crps_dense_per_obs(y, dense_of(r))
    year = pd.DatetimeIndex(days).year.astype(str).to_numpy()
    out = {}
    for t in YEARS:
        m = year == t
        draws = gain_draws(days[m], ca[m], cr[m], root=False, n_boot=1000)
        out[t] = [
            float(1 - ca[m].mean() / cr[m].mean()),
            *map(float, np.percentile(draws, [2.5, 97.5])),
        ]
    return out


def gate(res: Mapping[str, Any]) -> dict[str, Any]:
    """G131 as pre-registered: all five items; the first failing one names the reading."""
    p = res["pairs"]
    cover = res["arms"]["C27"]["cover_ci"][0]
    items = {
        "1_crps_vs_A": p["C27_A"]["crps_ci"][0] > 0,
        "2_crps_vs_P": p["C27_P"]["crps_ci"][0] > 0,
        "3_rmse_vs_A_not_worse": not p["C27_A"]["ci"][1] < 0,
        "4_coverage": COVER_BAND[0] <= cover <= COVER_BAND[1],
        "5_each_year": all(res["year_crps"]["C27_A"][t][0] > 0 for t in YEARS),
    }
    failed = [k for k, ok in items.items() if not ok]
    return {
        "items": items,
        "passed": not failed,
        "first_failed": failed[0] if failed else None,
    }


def validity(checks: Mapping[str, Any]) -> list[str]:
    """The pre-registered conditions that failed (empty = the gate may be read)."""
    bad = [f"cache {k}" for k in ("P", "A") if not checks["cache"][k]["ok"]]
    bad += [f"H53 {k}" for k in H53_TABLE if not checks["h53"][k]["ok"]]
    probe = checks["leak_probe"]
    if max(v["after"] for v in probe.values()) > LEAK_MAX:
        bad.append("leak probe: noise after D 13:00 moved the forecast")
    if min(v["control"] for v in probe.values()) < CONTROL_MIN:
        bad.append("leak probe: the positive control did not move the forecast")
    if checks["determinism"] != 0.0:
        bad.append("determinism")
    return bad


def arm_summary(a: pd.DataFrame) -> dict[str, Any]:
    y = a["y"].to_numpy()
    days = a.index.get_level_values(0).to_numpy()
    inside = (y >= a["conf_lo"].to_numpy()) & (y <= a["conf_hi"].to_numpy())
    return {
        **arm_metrics(a),
        "cover_ci": h122.mean_ci(inside, days),
        "below": h122.mean_ci(y <= a["q0.5"].to_numpy(), days),
        "pit_dev": pit_max_dev(pit_values(y, dense_of(a))),
    }


def evaluate(
    finished: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[str, Any]:
    rows = h53.daytime(scored(finished))
    days = rows["P"].index.get_level_values(0)
    res: dict[str, Any] = {
        "n_hours": int(len(rows["P"])), "n_days": int(days.nunique()),
        "first_day": str(days.min().date()), "last_day": str(days.max().date()),
        "arms": {k: arm_summary(v) for k, v in rows.items()},
        "pairs": {f"{x}_{r}": gain_vs(rows, x, r) for x, r in PAIRS},
        "year_crps": {f"{x}_{r}": year_crps(rows, x, r) for x, r in PAIRS},
    }  # fmt: skip
    res["gate"] = gate(res)
    return res


def reproduce_h53(finished: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]]) -> dict:
    rows = h53.daytime(scored(finished))
    out = {"n_hours": int(len(rows["P"]))}
    for k, (crps, rmse) in H53_TABLE.items():
        m = arm_metrics(rows[k])
        got = (round(m["crps_full"], 3), round(m["rmse"], 3))
        out[k] = {"got": got, "want": (crps, rmse), "ok": got == (crps, rmse)}
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

LABEL = {
    "P": "P, LightGBM, receita servida da solar",
    "A": "A, LightGBM `sol_points` (P + 27 índices)",
    "C27": "C27, Chronos-2 zero-shot + 27 índices",
    "C0": "C0, Chronos-2 zero-shot, só o histórico",
}
ITEM_TEXT = {
    "1_crps_vs_A": "1. CRPS completo de dia, C27 contra A, IC > 0",
    "2_crps_vs_P": "2. CRPS completo de dia, C27 contra P, IC > 0",
    "3_rmse_vs_A_not_worse": "3. RMSE do q50 de dia, C27 não significativamente pior que A",
    "4_coverage": "4. cobertura 80 % de C27 em [0,77; 0,83]",
    "5_each_year": "5. ganho pontual de CRPS sobre A > 0 em 2025 e em 2026",
}


def _pct(point: float, ci: Sequence[float]) -> str:
    return h122._pct([point, *ci])


def _prov_lines(info: dict) -> list[str]:
    """Provenance of each cache = the run that wrote it (its ``.json``), not this one."""
    out = []
    for k, name in info["c_cache"].items():
        p = info["c_prov"].get(k)
        head = f"- Cache {k} `{name}`: "
        if not p:
            out.append(head + "**sem registro de proveniência**.")
            continue
        dirty = " (árvore suja em scripts/src)" if p["git"]["dirty"] else ""
        out.append(
            head
            + f"gerado no commit `{p['git']['head'][:12]}`{dirty}, chronos-forecasting "
            f"{p['chronos']}, torch {p['torch']}; carga ao gravar {[round(x, 1) for x in p['load']]}."
        )
    return out


def render(res: dict, checks: dict, info: dict, bad: list[str]) -> str:
    ci3 = h122._ci3
    probe = checks["leak_probe"]
    lines = [
        sb.HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_solar_chronos.py` no commit `{info['git']['head'][:12]}`"
        f"{' (árvore suja em scripts/src)' if info['git']['dirty'] else ''}. Desenvolvimento (dias de emissão "
        f"{res['first_day']}..{res['last_day']}), já visto. Horas de dia pontuadas: {res['n_hours']} em {res['n_days']} dias, "
        f"as mesmas nos {len(res['arms'])} braços. Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Condições de validade",
        "",
        f"- **Caches de P e A contra o quadro da H53:** P {checks['cache']['P']['rows']} linhas, |Δ| máx. {checks['cache']['P']['max_abs']:.1e}, "
        f"`features_sha` {'igual' if checks['cache']['P']['sha_ok'] else 'DIFERENTE'}; A {checks['cache']['A']['rows']} linhas, "
        f"|Δ| máx. {checks['cache']['A']['max_abs']:.1e}, `features_sha` {'igual' if checks['cache']['A']['sha_ok'] else 'DIFERENTE'}.",
        f"- **Reprodução da H53** ({checks['h53']['n_hours']} horas de dia, P, A e placebo): "
        + "; ".join(
            f"{k} CRPS e RMSE {v['got']} contra {v['want']}"
            for k, v in checks["h53"].items()
            if k != "n_hours"
        )
        + ".",
        f"- **Sonda de vazamento, C27, {len(probe)} dias:** ruído depois de D 13:00 muda a previsão de D em no máximo "
        f"{max(v['after'] for v in probe.values()):.1e} MW; o controle positivo (ruído nas linhas da emissão D) muda em no mínimo "
        f"{min(v['control'] for v in probe.values()):.0f} MW e no máximo {max(v['control'] for v in probe.values()):.0f} MW.",
        f"- **Determinismo:** duas chamadas do C27 em {DET_DAY}, diferença máxima {checks['determinism']:.1e} MW. "
        f"Contra a execução que gravou o cache (fora do desenho): a chamada de agora contra as linhas de {DET_DAY} do cache C27, "
        f"diferença máxima {checks['vs_cache']:.1e} MW.",
        *_prov_lines(info),
        f"- Modelo `{sc.MODEL}` revisão `{sc.REVISION}`, `model.safetensors` sha256 `{sc.FILES['model.safetensors'][:12]}…`, "
        f"contexto {sc.CONTEXT} h, {THREADS} threads, chronos-forecasting {info['chronos'].get('chronos', '?')}, torch {info['chronos'].get('torch', '?')}.",
        "",
        (
            "**Todas as condições passaram.**"
            if not bad
            else "**BLOCKED:** " + "; ".join(bad) + ". O portão não é lido."
        ),
        "",
        "### Braços (horas de dia)",
        "",
        "| braço | CRPS completo (MW) | RMSE q50 (MW) | CRPS 3 pontos (MW) | cobertura 80 % entregue [IC 95 %] | cobertura crua q0,1–q0,9 | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, a in res["arms"].items():
        lines.append(
            f"| {LABEL[k]} | {a['crps_full']:.3f} | {a['rmse']:.3f} | {a['crps3']:.3f} | {ci3(a['cover_ci'])} | "
            f"{a['cover_raw']:.3f} | {a['width']:.0f} | {ci3(a['below'])} | {a['pit_dev']:.4f} |"
        )
    lines += [
        "",
        "### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)",
        "",
        "| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 | RMSE 2025 | RMSE 2026 |",
        "|---|---|---|---|---|---|---|",
    ]
    for x, r in PAIRS:
        k = f"{x}_{r}"
        p, yc = res["pairs"][k], res["year_crps"][k]
        halves = p["halves"]
        lines.append(
            f"| {x} contra {r} | {_pct(p['crps_gain'], p['crps_ci'])} | {_pct(p['gain'], p['ci'])} | "
            f"{h122._pct(yc['2025'])} | {h122._pct(yc['2026'])} | "
            f"{h122._pct(halves['2025']) if '2025' in halves else '—'} | {h122._pct(halves['2026']) if '2026' in halves else '—'} |"
        )
    g = res["gate"]
    if bad:
        return "\n".join([*lines, "", "**Veredito: não lido (BLOCKED).**", ""])
    lines += [
        "",
        "### Portão G131",
        "",
        "| item | passou |",
        "|---|---|",
        *[
            f"| {ITEM_TEXT[k]} | {'sim' if ok else 'não'} |"
            for k, ok in g["items"].items()
        ],
        "",
    ]
    if g["passed"]:
        lines.append(
            "**Veredito: passou.** O modelo de fundação com NWP ganha da `sol_points` na solar."
        )
    else:
        lines.append(
            f"**Veredito: não passou** (primeiro item que falhou: {ITEM_TEXT[g['first_failed']]})."
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def check_cache(cache: pd.DataFrame, frame: pd.DataFrame, feats: Sequence[str]) -> dict:
    """H122's check (keys, y and features from the warm-up on) plus the stored sha."""
    sha = hashlib.sha256(json.dumps(list(feats)).encode()).hexdigest()[:16]
    out = h122.check_cache(cache, frame, feats)
    out["sha_ok"] = cache.attrs.get("features_sha") == sha
    out["ok"] = bool(out["ok"] and out["sha_ok"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun the Chronos arms")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if (
        os.environ.get("HF_HUB_OFFLINE") != "1"
        or os.environ.get("NEML_NWP_OFFLINE") != "1"
    ):
        raise SystemExit(
            "run with HF_HUB_OFFLINE=1 NEML_NWP_OFFLINE=1 (local data only)"
        )
    from multi_nwp_extend import read_cache
    from ne_nwp_points import EXTRA_MODELS
    from operational_d1 import NWP_TRAIN_START, drop_nwp_gaps, load_generation

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import NWP_MODEL

    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
    }
    settings = Settings()
    caches = {k: pd.read_parquet(p) for k, p in CACHES.items()}
    last = max(c["issue_date"].max() for c in caches.values())
    gen = load_generation(settings, "sol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    names = h53.index_features()
    frame, feats_p, feats_a = h53.build_frame(
        gen, nwp, extra, h53.index_specs(h53.read_index()), names
    )
    window, _ = drop_nwp_gaps(frame, feats_a, label="ne_sol_h131")
    window = window[
        (window["issue_date"] >= NWP_TRAIN_START) & (window["issue_date"] <= last)
    ]
    window = window.reset_index(drop=True)
    checks: dict[str, Any] = {
        "cache": {
            "P": check_cache(caches["P"], window, feats_p),
            "A": check_cache(caches["A"], window, feats_a),
        }
    }
    if not all(c["ok"] for c in checks["cache"].values()):
        raise SystemExit(
            f"the stored P / A do not match H53's frame: {checks['cache']}"
        )
    finished = {k: h53.finish(caches[k]) for k in ("P", "A", "placebo")}
    checks["h53"] = reproduce_h53(finished)
    logger.info("H53 reproduction %s", checks["h53"])

    y = gen[gen.index < (last.tz_localize(gen.index.tz))]  # context of the last day
    cov = sc.cov_series(window, names)
    days = sorted(
        caches["P"]
        .loc[caches["P"]["issue_date"] >= WARMUP_START, "issue_date"]
        .unique()
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arms = {"C27": names, "C0": []}
    paths = {
        k: OUT_DIR / f"{k}_{cache_key(window, y, c)}.parquet" for k, c in arms.items()
    }
    info["c_cache"] = {k: p.name for k, p in paths.items()}
    predict, meta = chronos_predictor()
    info["chronos"] = meta
    for k, c in arms.items():
        if args.recompute or not paths[k].exists():
            logger.info("%s (%d covariates)", k, len(c))
            chronos_walk(days, y, cov, c, predict).to_parquet(paths[k])
            prov = {**meta, "git": h122.git_state(), "load": list(os.getloadavg())}
            paths[k].with_suffix(".json").write_text(json.dumps(prov, indent=1))
    info["c_prov"] = {
        k: json.loads(j.read_text()) if (j := p.with_suffix(".json")).exists() else None
        for k, p in paths.items()
    }
    inp = sc.context_input(y, cov, pd.Timestamp(DET_DAY), names)
    first = np.sort(np.asarray(predict(inp), float), axis=0)
    again = np.sort(np.asarray(predict(inp), float), axis=0)
    checks["determinism"] = float(np.abs(first - again).max())
    stored = pd.read_parquet(paths["C27"])
    stored = stored[stored["issue_date"] == pd.Timestamp(DET_DAY)].sort_values("hour")
    checks["vs_cache"] = float(
        np.abs(first[:, HORIZON - 24 :].T - stored[Q].to_numpy(float)).max()
    )
    checks["leak_probe"] = leak_probe(window, y, names, predict)
    logger.info("leak probe %s", checks["leak_probe"])
    for k, p in paths.items():
        finished[k] = h53.finish(c_raw(caches["P"], pd.read_parquet(p)))
    del finished["placebo"]
    res = evaluate(finished)
    bad = validity(checks)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    (OUT_DIR / "results.json").write_text(
        json.dumps(
            {"results": res, "checks": checks, "info": info, "blocked": bad},
            indent=1,
            default=float,
        )
    )
    text = render(res, checks, info, bad)
    sb.write_doc(text, doc=DOC)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
