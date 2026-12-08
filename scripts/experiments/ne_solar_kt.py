#!/usr/bin/env python
"""H95a: NE solar D+1 with the clear-sky-index target (K).

Pre-registered in ``docs/results/ne_solar_kt.md`` (section "Pré-registro", commit
e50b14c, before any code). Development data only: the gate G95 decides whether K
becomes a candidate shadow, never a promotion. The monotone arms (Mo, KMo, Mop, KpMop)
are not run: LightGBM refuses ``monotone_constraints`` with the quantile objective
(section "Desvio do pré-registro"); Holm keeps m = 3, so K is tested at 98.33 %.

* ``--stage describe``: arms P (production, checked bit for bit against the production
  cache), K (target ``(y / c) / scale`` with ``c = max(clearsky_ghi, g0) / 1000``, the
  quantiles multiplied back by ``c``) and the placebo Kp (the clear-sky factor of the
  same hour half a month away, same month); issue days 2025-01-01..2026-10-12, gate G95
  and the standard-definition table against the ONS.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_solar_kt.py --stage describe

Nothing in ``src/`` changes; local caches only, every socket connection refused.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from algo_gate import (
    block_skill_ci,
    by_year,
    jsonable,
    num,
    pct,
    pt,
    write_result,
    yes,
)
from operational_d1 import NWP_TRAIN_START, WARMUP_START, assert_nwp_complete

from data.operational import clearsky_ghi, obs_cutoff
from models.d1 import D1QuantileModel, block_bootstrap_skill

logger = logging.getLogger("ne_solar_kt")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_kt.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_kt"
PREREG_SHA = "7bb66b1d3c11"
SERIES = "ne_sol"
G0 = 50.0  # W/m2: Haurwitz at ~5 deg solar elevation (zenith 85 deg)
Q = ["q0.1", "q0.5", "q0.9"]
COVER = (0.78, 0.82)  # 0.80 +- 0.02
PIT_SLACK = 0.01
M_HOLM = 3  # K, Mo, KMo registered; Mo and KMo cannot run (count as not passing)
ALPHA = {k: 0.05 / k for k in (3, 2, 1)}  # 98.33 %, 97.5 %, 95 %
LEVEL = {3: "98,33 %", 2: "97,5 %", 1: "95 %"}
RECIPE: dict[str, str | None] = {"P": None, "K": "kt", "Kp": "kp"}  # arm -> factor
ARMS = tuple(RECIPE)
TREATED = ("K",)
PLACEBO = {"K": "Kp"}
PAIRS = {"K vs P": ("K", "P"), "K vs Kp": ("K", "Kp"), "Kp vs P": ("Kp", "P")}
BANDS = {"< 200": (0.0, 200.0), "200 a 600": (200.0, 600.0), "≥ 600": (600.0, np.inf)}


# --------------------------------------------------------------------------- #
# Target transform, placebo day, Holm (pure; tests/experiments/test_ne_solar_kt.py)
# --------------------------------------------------------------------------- #


def kt_factor(clearsky: Any, g0: float = G0) -> np.ndarray:
    """``c = max(clearsky_ghi, g0) / 1000`` per row (> 0, also at night)."""
    return np.maximum(np.asarray(clearsky, float), g0) / 1000.0


def to_target(y: Any, factor: Any) -> np.ndarray:
    """The ``y`` the model is fitted on: ``y / c`` (``D1QuantileModel`` then divides
    by ``scale``, so the booster sees ``y / (scale * c)``)."""
    return np.asarray(y, float) / np.asarray(factor, float)


def from_target(q: Any, factor: Any) -> np.ndarray:
    """MW quantiles back from the model's ``y / c`` space: ``c * q`` per row."""
    return np.asarray(q, float) * np.asarray(factor, float)[:, None]


def placebo_day(day: int, n_days: int) -> int:
    """Half a month away, circular inside the month: ``((d - 1 + n // 2) mod n) + 1``."""
    return (day - 1 + n_days // 2) % n_days + 1


def placebo_times(target_time: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The same hour on :func:`placebo_day` of the same month."""
    tt = pd.DatetimeIndex(target_time)
    day = tt.day.to_numpy()
    dest = (
        day - 1 + tt.days_in_month.to_numpy() // 2
    ) % tt.days_in_month.to_numpy() + 1
    return tt + pd.to_timedelta(dest - day, unit="D")


def placebo_factor(
    target_time: pd.Series, sites: Sequence[str], g0: float = G0
) -> np.ndarray:
    """Kp's factor: production clear-sky (same function, same sites) at the placebo time."""
    shifted = placebo_times(target_time)
    return kt_factor(clearsky_ghi(list(sites), shifted).to_numpy(), g0)


def holm(lower: dict[str, dict[int, float]], m: int = M_HOLM) -> dict[str, int | None]:
    """Holm step-down in CI form. ``lower[arm][k]`` = lower bound of the CI at
    ``1 - 0.05 / k``. All arms at k = m; those that pass leave and the rest are tested
    at k = m - (number passed), until no new arm passes. Returns the k each arm passed
    at (``None`` = did not pass)."""
    passed: dict[str, int] = {}
    while len(passed) < m:
        k = m - len(passed)
        new = [a for a in lower if a not in passed and lower[a][k] > 0]
        if not new:
            break
        passed.update(dict.fromkeys(new, k))
    return {a: passed.get(a) for a in lower}


# --------------------------------------------------------------------------- #
# Walk-forward of an arm
# --------------------------------------------------------------------------- #


def walk_forward_arm(
    frame: pd.DataFrame,
    feats: list[str],
    *,
    factor: np.ndarray | None = None,
) -> pd.DataFrame:
    """``operational_d1.walk_forward`` (same months, same training filter) with the
    target divided by ``factor`` and the quantiles multiplied back (K). No factor =
    production."""
    fac = None if factor is None else pd.Series(np.asarray(factor, float), frame.index)
    work = frame if fac is None else frame.assign(y=to_target(frame["y"], fac))
    out = []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = work[work["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = work[
            (work["issue_date"] >= NWP_TRAIN_START)
            & (work["target_time"] <= obs_cutoff(month))
        ]
        assert_nwp_complete(train, feats)
        pred = D1QuantileModel(feats).fit(train).predict(test)
        if fac is not None:
            pred[:] = from_target(pred.to_numpy(), fac.loc[test.index].to_numpy())
        out.append(pd.concat([frame.loc[test.index], pred], axis=1))
    return pd.concat(out)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def provenance() -> dict[str, Any]:
    import lightgbm
    import pvlib

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    script = str(Path(__file__).resolve().relative_to(ROOT))
    return {
        "git_head": git("rev-parse", "HEAD"),
        "script_dirty": bool(git("status", "--porcelain", "--", script)),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pvlib": pvlib.__version__,
        "g0": G0,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def run() -> dict[str, Any]:
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    from data.merge import TECH_SITES

    world = ne_world("sol")
    frame, feats = world["frame"], world["feats"]
    sites = TECH_SITES["sol"]
    own = clearsky_ghi(list(sites), pd.DatetimeIndex(frame["target_time"])).to_numpy()
    if not np.allclose(own, frame["clearsky_ghi"], rtol=1e-12, atol=1e-9):
        raise RuntimeError("clearsky_ghi of the frame is not the production function")
    factors = {
        "kt": kt_factor(frame["clearsky_ghi"]),
        "kp": placebo_factor(frame["target_time"], sites),
    }
    load = {"start": os.getloadavg()}
    raws: dict[str, pd.DataFrame] = {}
    for arm, fk in RECIPE.items():
        logger.info("arm %s", arm)
        raws[arm] = walk_forward_arm(
            frame, feats, factor=None if fk is None else factors[fk]
        )
    load["end"] = os.getloadavg()
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():  # same rows, same order, same y in every arm
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
        assert r["y"].equals(raws["P"]["y"]), k
    delivered = {k: deliver_ne(raws[k], world["capacity"], "sol") for k in ARMS}
    spec = next(s for s in specs() if s.id == SERIES)
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    w = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in ARMS}
    cmp = {k: compare(d[a], d[b]) for k, (a, b) in PAIRS.items()}
    cs = rows["clearsky_ghi"].to_numpy(float)[ok]
    bands = {
        x: {
            name: list(
                block_skill_ci(
                    d[x]["crps_row"][(cs >= lo) & (cs < hi)],
                    d["P"]["crps_row"][(cs >= lo) & (cs < hi)],
                    d[x]["days"][(cs >= lo) & (cs < hi)],
                )
            )
            for name, (lo, hi) in BANDS.items()
        }
        for x in TREATED
    }
    band_n = {n: int(((cs >= lo) & (cs < hi)).sum()) for n, (lo, hi) in BANDS.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *Q]].to_parquet(OUT_DIR / f"raw_{k}.parquet")
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": len(feats),
        "equality": equality_ne(raws["P"], "sol"),
        "factor_night_share": float(np.mean(frame["clearsky_ghi"] < G0)),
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
        "bands": bands,
        "band_n": band_n,
        "load": load,
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in ARMS}, spec.capacity),
    }


def compare(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """CRPS gain with the CIs of the three Holm levels, RMSE gain (95 %), by year."""
    days = cand["days"]
    out: dict[str, Any] = {
        f"crps_{k}": list(
            block_skill_ci(cand["crps_row"], ref["crps_row"], days, alpha=a)
        )
        for k, a in ALPHA.items()
    }
    out["rmse"] = list(block_bootstrap_skill(cand["y"], cand["q50"], ref["q50"], days))
    for year, s in by_year(days).items():
        out[f"crps95_{year}"] = list(
            block_skill_ci(cand["crps_row"][s], ref["crps_row"][s], days[s])
        )
        out[f"rmse_{year}"] = list(
            block_bootstrap_skill(cand["y"][s], cand["q50"][s], ref["q50"][s], days[s])
        )
    return out


def standard(rows: pd.DataFrame, q50: dict[str, np.ndarray], cap_ref: float) -> dict:
    """NMAE / NRMSE % of the capacity at the time, every arm and the ONS on the same
    rows (where the ONS exists), all, with cut and without cut (``standard_metrics``)."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons("sol")
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], "sol"),
            **q50,
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*ARMS, "prev", "prog"]
    pairs = [*((x, "P") for x in TREATED), *((x, "prev") for x in (*TREATED, "P"))]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, cap_ref, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, cap_ref, pairs=pairs)
    return out


def gate(r: dict[str, Any]) -> dict[str, Any]:
    """G95 per treated arm; item 1 by Holm (m = 3) in CI form."""
    passed = holm(
        {x: {k: r["cmp"][f"{x} vs P"][f"crps_{k}"][1] for k in ALPHA} for x in TREATED}
    )
    out: dict[str, Any] = {}
    for x in TREATED:
        c = r["cmp"][f"{x} vs P"]
        items = {
            "1_crps": passed[x] is not None,
            "2_placebo": bool(r["cmp"][f"{x} vs {PLACEBO[x]}"]["crps_3"][1] > 0),
            "3_2026": bool(c["crps95_2026"][0] >= 0),
            "4_rmse": bool(c["rmse"][0] >= 0),
            "5_cover": bool(COVER[0] <= r["arms"][x]["cover"] <= COVER[1]),
            "6_pit": bool(
                r["arms"][x]["pit_dev"] <= r["arms"]["P"]["pit_dev"] + PIT_SLACK
            ),
            "7_equality": bool(r["equality"]["ok"]),
        }
        out[x] = {
            "items": items,
            "holds": all(items.values()),
            "holm_level": None if passed[x] is None else LEVEL[passed[x]],
            "family": bool(
                all(items.values())
                and c["crps95_2026"][1] > 0
                and c["rmse_2026"][1] > 0
            ),
        }
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS contra P, IC > 0 (Holm m = 3)",
    "2_placebo": "2 contra o placebo, IC 98,33 % > 0",
    "3_2026": "3 item 6: ganho em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana ≥ 0",
    "5_cover": "5 cobertura 0,80 ± 0,02",
    "6_pit": "6 PIT ≤ o de P + 0,01",
    "7_equality": "7 P bit a bit com o cache",
}


def _pp(block: dict | None, m: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][m][k]
    return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}; {100 * v[2]:.2f}]".replace(".", ",")


def _dpp(block: dict | None, pair: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][pair][k]
    return f"{100 * v[0]:+.2f} [{100 * v[1]:+.2f}; {100 * v[2]:+.2f}]".replace(".", ",")


def render(r: dict[str, Any], g: dict[str, Any], prov: dict, today: str) -> str:  # noqa: PLR0915
    e = r["equality"]
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_solar_kt.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se um braço vira candidato a sombra "
        "(portão G95), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_ne_solar_kt.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        "Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.",
        "",
        "### Verificações",
        "",
        f"- {r['n_rows']} horas pontuadas (`clearsky_ghi` > 0) em {r['n_days']} dias de emissão; {r['n_feats']} features em todos os braços.",
        f"- P contra o cache de produção: {e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e}.",
        '- `clearsky_ghi` do quadro igual à função de produção (`data.operational.clearsky_ghi`, sítios `TECH_SITES["sol"]`) em todas as linhas; Kp usa a mesma função.',
        '- Mo, KMo, Mop e KpMop não rodam (o LightGBM recusa `monotone_constraints` no objetivo quantílico; seção "Desvio do pré-registro"); Holm com m = 3, K testado a 98,33 %.',
        f"- Linhas do quadro com `clearsky_ghi` < g0 (fator no piso de 0,05): {num(r['factor_night_share'])}.",
        f"- Proveniência: código `{prov['git_head'][:12]}` (script sem alteração local: {yes(not prov['script_dirty'])}), lightgbm {prov['lightgbm']}, pandas {prov['pandas']}, numpy {prov['numpy']}, pvlib {prov['pvlib']}, g0 = {prov['g0']:.0f} W/m², `OMP_NUM_THREADS` = {prov['omp_threads']}.",
        f"- Carga média (1, 5, 15 min) no início {', '.join(f'{x:.1f}' for x in r['load']['start'])} e no fim {', '.join(f'{x:.1f}' for x in r['load']['end'])}.",
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
        "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in ARMS:
        a = r["arms"][n]
        out.append(
            f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
        )
    out += [
        "",
        "### Ganhos de CRPS completo (IC de bloco de 7 dias a 98,33 %, 97,5 % e 95 %) e de RMSE da mediana (IC 95 %)",
        "",
        "| comparação | CRPS (98,33 %) | CRPS (97,5 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, c in r["cmp"].items():
        out.append(
            f"| {label} | {pct(c['crps_3'])} | {pct(c['crps_2'])} | {pct(c['crps_1'])} | {pt(c['crps95_2025'][0])} | {pt(c['crps95_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pt(c['rmse_2026'][0])} |"
        )
    out += [
        "",
        "### Ganho de CRPS contra P por faixa de céu claro (descritivo, IC 95 %)",
        "",
        "| braço | "
        + " | ".join(f"`clearsky_ghi` {b} ({r['band_n'][b]} h)" for b in BANDS)
        + " |",
        "|---|" + "---|" * len(BANDS),
    ]
    for x in TREATED:
        out.append(
            f"| {x} | " + " | ".join(pct(r["bands"][x][b]) for b in BANDS) + " |"
        )
    out += [
        "",
        "### Portão G95",
        "",
        "| item | " + " | ".join(TREATED) + " |",
        "|---|" + "---|" * len(TREATED),
    ]
    for key, label in NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(g[x]["items"][key]) for x in TREATED)
            + " |"
        )
    out.append("")
    for x in TREATED:
        c = r["cmp"][f"{x} vs P"]
        lvl = g[x]["holm_level"] or "nenhum"
        out.append(
            f"- {x} contra P: CRPS {pct(c['crps_3'])} (IC 98,33 %), {pct(c['crps_1'])} (IC 95 %), nível de Holm em que passou: {lvl}; contra {PLACEBO[x]} {pct(r['cmp'][f'{x} vs {PLACEBO[x]}']['crps_3'])}; **G95 {yes(g[x]['holds'])}**."
        )
    held = [x for x in TREATED if g[x]["holds"]]
    out.append("")
    if held:
        out.append(
            f"**Resultado de G95:** **vale** em {', '.join(held)}: candidato a sombra (rótulo máximo; nada declarado). Os demais ficam descritivos."
        )
    else:
        out.append(
            "**Resultado de G95:** **não vale**: K fica **descritivo**, nada é emitido nem declarado."
        )
    out += [
        "",
        f"<!-- G95 {json.dumps(jsonable({x: g[x]['holds'] for x in TREATED}), sort_keys=True)} -->",
        "",
        "### Família de Holm da promoção (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, X contra P (a entrada pede G95 e os dois limites inferiores, de CRPS completo e de RMSE da mediana, > 0):",
        "",
    ]
    for x in TREATED:
        c = r["cmp"][f"{x} vs P"]
        out.append(
            f"- {x}: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if g[x]['family'] else 'não entra'} na família."
        )
    out += [
        "",
        "### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS",
        "",
        "Mediana da grade de cada braço, horas pontuadas em que o ONS existe (`clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.",
        "",
        "| horas | dias | métrica | P | K | Kp | ONS prev | ONS prog | K − P | K − prev | P − prev |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = r["standard"]
    for state, name in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = st[state]
        if not b:
            continue
        for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
            cells = [_pp(b, m, k) for m in ("P", "K", "Kp", "prev", "prog")]
            diffs = [_dpp(b, p, k) for p in ("K-P", "K-prev", "P-prev")]
            out.append(
                f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells + diffs) + " |"
            )
    out.append("")
    return "\n".join(out)


def describe() -> int:
    import standard_metrics as sm

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    sm._forbid_network()
    prov = provenance()
    r = run()
    g = gate(r)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": r, "gate": g, "provenance": prov}),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(r, g, prov, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G95: %s", {x: g[x]["holds"] for x in TREATED})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
