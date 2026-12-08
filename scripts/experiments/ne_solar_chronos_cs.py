#!/usr/bin/env python
"""H138 (gate G138): H131's Chronos-2 zero-shot on the NE solar D+1 with
``clearsky_ghi`` and ``scale`` added to H53's 27 indices as known-future covariates
(C29), against the served recipe (P) and ``sol_points`` (A), through H53's delivery.
C27 and C0 are read back from H131's caches; C2 (the two new columns only) is
descriptive.

Pre-registered in ``docs/results/ne_solar_chronos_cs.md`` (commit 1e62518, text only,
before any code or number). Offline: local caches and local weights.

    NEML_NWP_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_solar_chronos_cs.py [--recompute]
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

# torch before lightgbm (H123): ne_solar_chronos imports it first
import ne_solar_chronos as h131  # isort: skip

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import ne_points_linear_qr as h122
import ne_solar_points as h53
import numpy as np
import pandas as pd
import shadow_chronos as sc
import strong_baseline as sb
from ne_nwp_points import gain_vs, scored

logger = logging.getLogger("ne_solar_chronos_cs")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_chronos_cs.md"
OUT_DIR = h131.OUT_DIR  # the arms' caches live next to H131's, by their own key
RESULTS = OUT_DIR / "results_h138.json"  # H131's results.json stays untouched
NEW = ["clearsky_ghi", "scale"]
H131_CACHE = {"C27": "C27_c29a26f92d2d.parquet", "C0": "C0_936e465c7015.parquet"}
# H131's results.json, % of the daytime full-CRPS gain, compared at 2 decimals
H131_GAINS = {"C27_A": -12.53, "C27_P": -9.21}
H131_HOURS = 7738  # H131's scored daytime hours (646 days)
PAIRS = (
    ("C29", "A"), ("C29", "P"), ("C29", "C27"), ("C2", "C0"),
    ("C27", "A"), ("C27", "P"), ("A", "P"),
)  # fmt: skip
GATED = "C29"


def arm_covariates(names: Sequence[str]) -> dict[str, list[str]]:
    """The pre-registered order: H53's 27 in its order, then clearsky_ghi, then scale."""
    return {"C29": [*names, *NEW], "C2": list(NEW)}


def gate(res: Mapping[str, Any]) -> dict[str, Any]:
    """G138 as pre-registered: G131's five items with C29 in place of C27."""
    p = res["pairs"]
    cover = res["arms"][GATED]["cover_ci"][0]
    items = {
        "1_crps_vs_A": p[f"{GATED}_A"]["crps_ci"][0] > 0,
        "2_crps_vs_P": p[f"{GATED}_P"]["crps_ci"][0] > 0,
        "3_rmse_vs_A_not_worse": not p[f"{GATED}_A"]["ci"][1] < 0,
        "4_coverage": h131.COVER_BAND[0] <= cover <= h131.COVER_BAND[1],
        "5_each_year": all(
            res["year_crps"][f"{GATED}_A"][t][0] > 0 for t in h131.YEARS
        ),
    }
    failed = [k for k, ok in items.items() if not ok]
    return {
        "items": items,
        "passed": not failed,
        "first_failed": failed[0] if failed else None,
    }


def evaluate(
    finished: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[str, Any]:
    rows = h53.daytime(scored(finished))
    days = rows["P"].index.get_level_values(0)
    res: dict[str, Any] = {
        "n_hours": int(len(rows["P"])), "n_days": int(days.nunique()),
        "first_day": str(days.min().date()), "last_day": str(days.max().date()),
        "arms": {k: h131.arm_summary(v) for k, v in rows.items()},
        "pairs": {f"{x}_{r}": gain_vs(rows, x, r) for x, r in PAIRS},
        "year_crps": {f"{x}_{r}": h131.year_crps(rows, x, r) for x, r in PAIRS},
    }  # fmt: skip
    res["gate"] = gate(res)
    return res


def reproduce_h131(res: Mapping[str, Any], keys: Mapping[str, str]) -> dict:
    """C27 and C0 are H131's cached arms (their key on today's frame names the file)
    and C27's gains over A and P come out as H131's, at 2 decimals of the percent."""
    out: dict[str, Any] = {
        "keys": {
            k: {"got": keys[k], "want": v, "ok": keys[k] == v}
            for k, v in H131_CACHE.items()
        },
        "n_hours": {"got": res["n_hours"], "h131": H131_HOURS},  # published, not gated
    }
    for k, want in H131_GAINS.items():
        got = round(100 * res["pairs"][k]["crps_gain"], 2)
        out[k] = {"got": got, "want": want, "ok": got == want}
    return out


def validity(checks: Mapping[str, Any]) -> list[str]:
    """H131's conditions on C29, plus the H131 reproduction; empty = gate readable."""
    bad = h131.validity(checks)
    h = checks["h131"]
    bad += [f"H131 cache key {k}" for k, v in h["keys"].items() if not v["ok"]]
    bad += [f"H131 gain {k}" for k in H131_GAINS if not h[k]["ok"]]
    if checks["vs_cache"] != 0.0:
        bad.append("determinism against the run that wrote the cache")
    return bad


LABEL = {
    **h131.LABEL,
    "C29": "C29, Chronos-2 zero-shot + 27 índices + céu claro + escala",
    "C2": "C2, Chronos-2 zero-shot + céu claro + escala",
}
ITEM_TEXT = {k: v.replace("C27", GATED) for k, v in h131.ITEM_TEXT.items()}


def render(res: dict, checks: dict, info: dict, bad: list[str]) -> str:
    ci3 = h122._ci3
    probe, h = checks["leak_probe"], checks["h131"]
    lines = [
        sb.HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_solar_chronos_cs.py` no commit `{info['git']['head'][:12]}`"
        f"{' (árvore suja em scripts/src)' if info['git']['dirty'] else ''}. Desenvolvimento (dias de emissão "
        f"{res['first_day']}..{res['last_day']}), já visto. Horas de dia pontuadas: {res['n_hours']} em {res['n_days']} dias, "
        f"as mesmas nos {len(res['arms'])} braços. Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Condições de validade",
        "",
        f"- **Caches de P e A contra o quadro da H53:** P |Δ| máx. {checks['cache']['P']['max_abs']:.1e}, "
        f"A |Δ| máx. {checks['cache']['A']['max_abs']:.1e}; `features_sha` "
        f"{'iguais' if checks['cache']['P']['sha_ok'] and checks['cache']['A']['sha_ok'] else 'DIFERENTES'}.",
        "- **Reprodução da H53:** "
        + "; ".join(
            f"{k} {v['got']} contra {v['want']}"
            for k, v in checks["h53"].items()
            if k != "n_hours"
        )
        + ".",
        "- **Reprodução da H131:** chaves de cache "
        + ", ".join(
            f"{k} `{v['got']}`{'' if v['ok'] else ' (DIFERENTE)'}"
            for k, v in h["keys"].items()
        )
        + "; ganho de CRPS de "
        + "; ".join(
            f"{k.replace('_', ' contra ')} {h[k]['got']:+.2f} % contra {h[k]['want']:+.2f} %"
            for k in H131_GAINS
        )
        + f"; horas pontuadas {h['n_hours']['got']} contra {h['n_hours']['h131']} da H131.",
        f"- **Sonda de vazamento, C29, {len(probe)} dias:** depois de D 13:00 no máximo "
        f"{max(v['after'] for v in probe.values()):.1e} MW; controle positivo entre "
        f"{min(v['control'] for v in probe.values()):.0f} e {max(v['control'] for v in probe.values()):.0f} MW.",
        f"- **Determinismo do C29** em {h131.DET_DAY}: {checks['determinism']:.1e} MW entre duas chamadas, "
        f"{checks['vs_cache']:.1e} MW contra o cache.",
        *h131._prov_lines(info),
        "",
        "**Todas as condições passaram.**"
        if not bad
        else "**BLOCKED:** " + "; ".join(bad) + ". O portão não é lido.",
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
        "| comparação | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for x, r in PAIRS:
        p, yc = res["pairs"][f"{x}_{r}"], res["year_crps"][f"{x}_{r}"]
        lines.append(
            f"| {x} contra {r} | {h131._pct(p['crps_gain'], p['crps_ci'])} | {h131._pct(p['gain'], p['ci'])} | "
            f"{h122._pct(yc['2025'])} | {h122._pct(yc['2026'])} |"
        )
    if bad:
        return "\n".join([*lines, "", "**Veredito: não lido (BLOCKED).**", ""])
    g = res["gate"]
    lines += [
        "",
        "### Portão G138",
        "",
        "| item | passou |",
        "|---|---|",
        *[
            f"| {ITEM_TEXT[k]} | {'sim' if ok else 'não'} |"
            for k, ok in g["items"].items()
        ],
        "",
        "**Veredito: passou.** O modelo de fundação com céu claro e escala ganha da `sol_points` na solar."
        if g["passed"]
        else f"**Veredito: não passou** (primeiro item que falhou: {ITEM_TEXT[g['first_failed']]}).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--recompute", action="store_true", help="rerun C29 and C2")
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
    from operational_d1 import (
        NWP_TRAIN_START,
        WARMUP_START,
        drop_nwp_gaps,
        load_generation,
    )

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import NWP_MODEL

    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
    }
    settings = Settings()
    caches = {k: pd.read_parquet(p) for k, p in h131.CACHES.items()}
    last = max(c["issue_date"].max() for c in caches.values())
    gen = load_generation(settings, "sol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    names = h53.index_features()
    frame, feats_p, feats_a = h53.build_frame(
        gen, nwp, extra, h53.index_specs(h53.read_index()), names
    )
    window, _ = drop_nwp_gaps(frame, feats_a, label="ne_sol_h138")
    window = window[
        (window["issue_date"] >= NWP_TRAIN_START) & (window["issue_date"] <= last)
    ].reset_index(drop=True)
    checks: dict[str, Any] = {
        "cache": {
            "P": h131.check_cache(caches["P"], window, feats_p),
            "A": h131.check_cache(caches["A"], window, feats_a),
        }
    }
    if not all(c["ok"] for c in checks["cache"].values()):
        raise SystemExit(
            f"the stored P / A do not match H53's frame: {checks['cache']}"
        )
    finished = {k: h53.finish(caches[k]) for k in ("P", "A", "placebo")}
    checks["h53"] = h131.reproduce_h53(finished)
    del finished["placebo"]

    y = gen[gen.index < (last.tz_localize(gen.index.tz))]
    covs = arm_covariates(names)
    cov = sc.cov_series(window, covs["C29"])
    days = sorted(
        caches["P"]
        .loc[caches["P"]["issue_date"] >= WARMUP_START, "issue_date"]
        .unique()
    )
    old = {"C27": names, "C0": []}
    keys = {k: f"{k}_{h131.cache_key(window, y, c)}.parquet" for k, c in old.items()}
    paths = {
        k: OUT_DIR / f"{k}_{h131.cache_key(window, y, c)}.parquet"
        for k, c in covs.items()
    }
    info["c_cache"] = {k: p.name for k, p in paths.items()}
    predict, meta = h131.chronos_predictor()
    info["chronos"] = meta
    for k, c in covs.items():
        if args.recompute or not paths[k].exists():
            logger.info("%s (%d covariates)", k, len(c))
            # the git state of the code that runs, read before the walk: read after it,
            # the H138 caches recorded a HEAD other sessions moved during the 2 h run
            git = h122.git_state()
            h131.chronos_walk(days, y, cov, c, predict).to_parquet(paths[k])
            prov = {**meta, "git": git, "load": list(os.getloadavg())}
            paths[k].with_suffix(".json").write_text(json.dumps(prov, indent=1))
    info["c_prov"] = {
        k: json.loads(j.read_text()) if (j := p.with_suffix(".json")).exists() else None
        for k, p in paths.items()
    }
    inp = sc.context_input(y, cov, pd.Timestamp(h131.DET_DAY), covs["C29"])
    first = np.sort(np.asarray(predict(inp), float), axis=0)
    again = np.sort(np.asarray(predict(inp), float), axis=0)
    checks["determinism"] = float(np.abs(first - again).max())
    stored = pd.read_parquet(paths["C29"])
    stored = stored[stored["issue_date"] == pd.Timestamp(h131.DET_DAY)].sort_values(
        "hour"
    )
    checks["vs_cache"] = float(
        np.abs(first[:, h131.HORIZON - 24 :].T - stored[h131.Q].to_numpy(float)).max()
    )
    checks["leak_probe"] = h131.leak_probe(window, y, covs["C29"], predict)
    for k in ("C29", "C2"):
        finished[k] = h53.finish(h131.c_raw(caches["P"], pd.read_parquet(paths[k])))
    for k in ("C27", "C0"):  # H131's arms, read back; a missing file fails here
        finished[k] = h53.finish(
            h131.c_raw(caches["P"], pd.read_parquet(OUT_DIR / H131_CACHE[k]))
        )
    res = evaluate(finished)
    checks["h131"] = reproduce_h131(res, keys)
    bad = validity(checks)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    RESULTS.write_text(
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
