"""H147 (docs/results/ne_c9_finetune_seeds.md): H146's C9 full fine-tune with seeds 1
and 2. The same recipe, items, validation, checkpoint and stop rules as H146; only
``TrainingArguments.seed`` changes. F0 is H146's F, from its stored walk. Gate G147,
per seed against C9 in 2026: full-CRPS gain CI > 0, 80 % coverage in [0.78; 0.82], no
month with its whole CI < 0. Before any 2026 number: the seed took effect (distinct
weights and step-5 losses) and F0's walk path is reproduced on H123's probe days."""

# ruff: noqa: E501

from __future__ import annotations

try:  # torch before lightgbm (via algo_gate): two libomp copies segfault on macOS
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    pass

# isort: split

import argparse
import itertools
import json
import logging
import os
from pathlib import Path
from typing import Any

import algo_gate
import ne_c9_a_blend as h129
import ne_c9_a_blend_widen as h137
import ne_c9_finetune as h146
import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_tsfm_chronos2 as h123
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable

from evaluation.probabilistic import crps_dense_per_obs

logger = logging.getLogger("ne_c9_finetune_seeds")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_c9_finetune_seeds.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_c9_finetune_seeds"
PREREG_SHA = "e688f008ee72e8389b993d87056cd55898015d96f3d92aab36b12d28fa694a40"
SEEDS = {"F1": 1, "F2": 2}
NEW = tuple(SEEDS)
FS = ("F0", *NEW)
TOL_F0 = 0.001  # MW: F0 against H146's unrounded 2026 CRPS
TOL_PATH = 0.001  # MW: F0 re-predicted against its stored walk
FIRST_LOSS = "5"  # the first logged training step (LOG_EVERY = 5)
STD_METHODS = ["A", "C9", "M", "Fbar", "F0", "F1", "F2", "MFbar"]  # NRMSE of [3]


def f0_reference(out: Path | None = None) -> dict[str, Any]:
    """H146's F: its selection, stored walk (with sha256) and unrounded 2026 CRPS."""
    out = out or h146.OUT_DIR
    sel = json.loads((out / "F" / "selection.json").read_text())
    sha = next(iter(sel["sha256"].values()))
    walk = out / f"F_walk_{sha[:12]}.parquet"
    res = json.loads((out / "results.json").read_text())["results"]
    return {
        "selection": sel,
        "walk": str(walk),
        "walk_sha256": h146.file_sha(walk),
        "crps_2026": float(res["gate"]["crps"]["F"]),
    }


def path_check(
    predict: h123.Predict,
    frame: pd.DataFrame,
    y: pd.Series,
    cols: list[str],
    stored: pd.DataFrame,
    days: tuple[str, ...] = h123.PROBE_DAYS,
) -> dict[str, Any]:
    """F0 re-predicted through the walk's own per-day function on ``days``, against
    the rows of its stored walk: the largest |Δ| in MW per day."""
    cov = h123.covariate_series(frame, cols)
    out: dict[str, Any] = {}
    for d in days:
        new = h123.walk_day(predict, y, cov, pd.Timestamp(d), cols)
        old = stored[stored["issue_date"] == pd.Timestamp(d)].sort_values("hour")
        if len(old) != len(new):
            raise SystemExit(f"F0's stored walk has no rows for {d}")
        out[d] = float(np.abs(new[h123.Q].to_numpy() - old[h123.Q].to_numpy()).max())
    out["ok"] = all(v < TOL_PATH for k, v in out.items())
    return out


def seed_check(sels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The seed took effect: the weights' sha256 and the first logged training loss
    differ between every pair of F0, F1, F2 (equal arms would pass G147 for free)."""
    sha = {k: next(iter(s["sha256"].values())) for k, s in sels.items()}
    loss = {k: s["train_loss"].get(FIRST_LOSS) for k, s in sels.items()}
    pairs = list(itertools.combinations(sorted(sels), 2))
    ok = all(
        sha[a] != sha[b] and loss[a] is not None and loss[a] != loss[b]
        for a, b in pairs
    )
    seeds = {k: s["recipe"]["seed"] for k, s in sels.items()}
    return {"sha256": sha, "loss_step5": loss, "seeds": seeds, "ok": ok}


def mean_arm(raws: list[pd.DataFrame]) -> pd.DataFrame:
    """F̄: the per-level mean of the raw quantiles of F0, F1, F2 (H129's ``blend``)."""
    f0, f1, f2 = raws
    return h129.blend(h129.blend(f0, f1, 0.5), f2, 1.0 / 3.0)


def gate(g: dict[str, Any]) -> dict[str, Any]:
    items = {}
    for s in NEW:
        items[f"{s}_1_crps"] = g["skill"][f"{s}_C9"][1] > 0
        items[f"{s}_2_coverage"] = (
            h146.COVERAGE[0] <= g["coverage"][s][0] <= h146.COVERAGE[1]
        )
        items[f"{s}_3_no_month_worse"] = all(m[2] >= 0 for m in g["months"][s].values())
    items = {k: bool(v) for k, v in items.items()}
    if all(items.values()):
        label = "o ganho do ajuste fino se repete nas sementes 1 e 2"
    elif any(g["skill"][f"{s}_C9"][2] < 0 for s in NEW):
        label = "o ganho do ajuste fino não se repete"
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
    f0_crps: float | None,
    published: dict[str, float] | None = h146.PUBLISHED_2026,
) -> dict[str, Any]:
    """``rows``: aligned delivered arms A, C9, M, F0, F1, F2, Fbar, MFbar. Integrity
    (H129's published A/C9/M, H146's unrounded F0) before any F1/F2 number."""
    y = rows["A"]["y"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= h129.DEV[0]) & (dd <= h129.DEV[1])
    gt = (dd >= h129.GATE[0]) & (dd <= h129.GATE[1])
    crps = {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in ("A", "C9", "M", "F0")}
    integrity = {
        f"{k}_matches_H129": abs(crps[k][gt].mean() - v) < h146.TOL
        for k, v in (published or {}).items()
    }
    if f0_crps is not None:
        integrity["F0_matches_H146"] = abs(crps["F0"][gt].mean() - f0_crps) < TOL_F0
    if not all(integrity.values()):
        raise SystemExit(f"integrity fails before any F1/F2 number: {integrity}")
    crps.update(
        {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in (*NEW, "Fbar", "MFbar")}
    )
    arms = ("C9", *FS, "Fbar", "M", "MFbar")

    def period(sel: np.ndarray) -> dict[str, Any]:
        def skill(a: str, r: str) -> list[float]:
            return list(block_skill_ci(crps[a][sel], crps[r][sel], days[sel]))

        c = {k: float(v[sel].mean()) for k, v in crps.items()}
        out: dict[str, Any] = {
            "days": int(len(np.unique(days[sel]))),
            "crps": c,
            "spread": max(c[k] for k in FS) - min(c[k] for k in FS),
            "skill": {
                **{f"{s}_C9": skill(s, "C9") for s in FS},
                "Fbar_C9": skill("Fbar", "C9"),
                "Fbar_F0": skill("Fbar", "F0"),
                "MFbar_M": skill("MFbar", "M"),
            },
            "below": {
                k: h122.mean_ci(y[sel] <= rows[k]["q50"][sel], days[sel]) for k in arms
            },
            "coverage": {
                k: h122.mean_ci(
                    (y[sel] >= rows[k]["lo"][sel]) & (y[sel] <= rows[k]["hi"][sel]),
                    days[sel],
                )
                for k in arms
            },
        }
        if out["days"] >= 7:
            out["ks"] = {
                k: h137.ks(y[sel], rows[k]["dense"][sel], days[sel]) for k in arms
            }
        return out

    g = period(gt)
    months = sorted(set(dd[gt].to_period("M")))
    by_month = {str(p): s for p in months if (s := gt & (dd.to_period("M") == p)).any()}
    g["months"] = {
        k: {
            m: list(block_skill_ci(crps[k][s], crps["C9"][s], days[s]))
            for m, s in by_month.items()
        }
        for k in FS
    }
    g["by_month"] = {
        m: {
            k: {
                "below": float(np.mean(y[s] <= rows[k]["q50"][s])),
                "ks": h137.ks(y[s], rows[k]["dense"][s], days[s]),
            }
            for k in ("C9", *FS)
        }
        for m, s in by_month.items()
    }
    return {
        "n_hours": int(len(y)),
        "integrity": integrity,
        "decision": gate(g),
        "gate": g,
        "dev": period(dev),
    }


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    g, d, dec = res["gate"], res["dev"], res["decision"]
    yes = {True: "vale", False: "não vale"}
    sel_lines = []
    for arm in NEW:
        s = info["selection"][arm]
        curve = "; ".join(f"{k}: {v:.4f}" for k, v in s["eval_loss"].items())
        sel_lines.append(
            f"- **{arm}** (semente {s['recipe']['seed']}): passo escolhido **{s['step']}**; "
            f"`eval_loss` por passo {curve}; parada: {s['stop'] or 'nenhuma'}; "
            f"{s['wall_s'] / 60:.1f} min de parede, carga {s['load_start']} → {s['load_end']}; "
            f"sha256 {', '.join(f'`{n}` `{h}`' for n, h in s['sha256'].items())}."
        )
    f0 = info["f0"]
    sc, pc = info["seed_check"], info["path_check"]
    month_rows = [
        f"| {m} | "
        + " | ".join(h146._pct(g["months"][k][m]) for k in FS)
        + " | "
        + " | ".join(f"{g['by_month'][m][k]['below']:.3f}" for k in ("C9", *FS))
        + " | "
        + " | ".join(f"{g['by_month'][m][k]['ks']:.3f}" for k in ("C9", *FS))
        + " |"
        for m in g["by_month"]
    ]
    arms = ("C9", *FS, "Fbar", "M", "MFbar")
    lines = [
        "## Resultado",
        "",
        f"sha256 do pré-registro (`algo_gate.prereg_sha`): `{PREREG_SHA}`.",
        "",
        f"Gerado por `scripts/experiments/ne_c9_finetune_seeds.py` no HEAD `{info['git']['head'][:12]}` "
        f"(scripts/src sujos: {info['git']['dirty']}), com `NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1` e niceness {info['nice']} (medida). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}. "
        f"Horas pontuadas {res['n_hours']} ({d['days']} dias de 2025, {g['days']} no portão).",
        "",
        "### Treino e escolha do checkpoint",
        "",
        f"- Dias de treino: {info['train']['first']} a {info['train']['last']} ({info['train']['n']}); "
        f"`items_sha` `{info['items_sha']}`, igual ao de F0: {info['items_sha'] == f0['selection']['items_sha']}.",
        f"- **F0** (H146, semente 0, sem retreino): passo {f0['selection']['step']}; "
        f"caminhada `{Path(f0['walk']).name}`, sha256 `{f0['walk_sha256']}`.",
        *sel_lines,
        "",
        "### Integridade",
        "",
        "- " + "; ".join(f"{k}: {yes[v]}" for k, v in res["integrity"].items()) + ".",
        f"- **A semente mudou alguma coisa:** {yes[sc['ok']]}. Sementes {sc['seeds']}; "
        # "sha256" before every prefix: tests/docs/test_results_hashes.py reads a hex
        # token without "sha"/"hash" in the 40 chars before it as a commit id
        + ", ".join(f"sha256 {k} `{v[:12]}`" for k, v in sc["sha256"].items())
        + "; perda de treino do passo 5: "
        + ", ".join(f"{k} {v:.6f}" for k, v in sc["loss_step5"].items())
        + ".",
        "- **O caminho da caminhada é o mesmo (F0 de novo nos dias de sonda):** "
        + "; ".join(f"{k}: |Δ| {v:.6f} MW" for k, v in pc.items() if k != "ok")
        + f"; {yes[pc['ok']]}.",
        *[
            f"- Sonda de vazamento na previsão de {arm}: "
            + "; ".join(
                f"{day}: depois {v['after']:.1f} MW, controle {v['control']:.1f} MW"
                for day, v in info["leak_probe"][arm].items()
            )
            + "."
            for arm in NEW
        ],
        "",
        "### Portão G147 (2026-01-01..2026-10-11)",
        "",
        "| semente | 1. CRPS contra C9, IC > 0 | 2. cobertura de 80 % em [0,78; 0,82] | 3. nenhum mês com IC inteiro < 0 |",
        "|---|---|---|---|",
        *[
            f"| {s} | {h146._pct(g['skill'][f'{s}_C9'])} ({yes[dec['items'][f'{s}_1_crps']]}) | "
            f"{h146._ci(g['coverage'][s])} ({yes[dec['items'][f'{s}_2_coverage']]}) | "
            f"{yes[dec['items'][f'{s}_3_no_month_worse']]} |"
            for s in NEW
        ],
        "",
        f"**G147 {yes[dec['passes']]}: {dec['label']}.**",
        "",
        "### Descritivo (fora do portão)",
        "",
        "| braço | CRPS 2025 (MW, ano da escolha) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 | KS do PIT 2026 |",
        "|---|---|---|---|---|---|",
        *[
            f"| {k} | {d['crps'][k]:.1f} | {g['crps'][k]:.1f} | {h146._ci(g['below'][k])} | "
            f"{h146._ci(g['coverage'][k])} | {g['ks'][k]:.3f} |"
            for k in arms
        ],
        "",
        f"- **Amplitude entre as sementes** (máx − mín do CRPS de F0, F1, F2): 2026 {g['spread']:.1f} MW; 2025 {d['spread']:.1f} MW.",
        f"- F0 contra C9 em 2026: {h146._pct(g['skill']['F0_C9'])}.",
        f"- **F̄ (média das três sementes)** contra C9: 2026 {h146._pct(g['skill']['Fbar_C9'])}; 2025 {h146._pct(d['skill']['Fbar_C9'])}. "
        f"Contra F0: 2026 {h146._pct(g['skill']['Fbar_F0'])}.",
        f"- **M_F̄ (0,5 · F̄ + 0,5 · A) contra M:** 2026 {h146._pct(g['skill']['MFbar_M'])}; 2025 {h146._pct(d['skill']['MFbar_M'])}. "
        "Uma sombra pediria outro registro e o OK do autor.",
        *[
            f"- {s} contra C9 em 2025 (ano usado na escolha do checkpoint): {h146._pct(d['skill'][f'{s}_C9'])}."
            for s in FS
        ],
        "",
        "| mês | CRPS F0 contra C9 | F1 | F2 | P(y ≤ q50) C9 | F0 | F1 | F2 | KS do PIT C9 | F0 | F1 | F2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *month_rows,
        "",
        "NMAE e NRMSE do q50 contra o `val_programado` do ONS (% da capacidade SIGA):",
        "",
        *h122._std_lines(res.get("standard"), STD_METHODS),
        "",
        f"- O resto dos números: `{(OUT_DIR / 'results.json').relative_to(ROOT)}` (fora do git).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument(
        "--deadline", default=h146.DEADLINE, help="hh:mm for F1's fine-tune"
    )
    ap.add_argument("--stop-at", default=h146.STOP_AT, help="hh:mm: F2 and walks stop")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    info = h146.preflight(DOC, PREREG_SHA)
    world, frame, feats_a, y, cols, days, val = h146.load(info)
    items = h146.items_for(y, frame, cols, days)
    info["items_sha"] = h146.items_sha(items)
    f0 = f0_reference()
    info["f0"] = f0
    if f0["selection"]["items_sha"] != info["items_sha"]:
        raise SystemExit("F0 was trained on other items than F1/F2 would be")
    dls = h146.deadlines(args.deadline, args.stop_at)
    stop = dls["Fp"]
    info["path_check"] = path_check(
        h146.until(h146.predictor(ROOT / f0["selection"]["checkpoint"]), stop),
        frame,
        y,
        list(cols),
        pd.read_parquet(f0["walk"]),
    )
    if not info["path_check"]["ok"]:
        raise SystemExit(f"F0's walk path is not reproduced: {info['path_check']}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # both checkpoints fixed (and sha256'd) before any 2026 forecast of F1 or F2
    sel = {
        arm: h146._selection(
            arm, items, val, dls["F" if arm == "F1" else "Fp"], seed=s, out=OUT_DIR
        )
        for arm, s in SEEDS.items()
    }
    info["selection"] = sel
    info["seed_check"] = seed_check({"F0": f0["selection"], **sel})
    if not info["seed_check"]["ok"]:
        raise SystemExit(f"the seed did not take effect: {info['seed_check']}")
    raw = {
        arm: h146._walk(arm, sel[arm], frame, y, cols, stop, out=OUT_DIR) for arm in NEW
    }
    info["leak_probe"] = {
        arm: h123.leak_probe(
            frame,
            y,
            cols,
            h146.until(h146.predictor(ROOT / sel[arm]["checkpoint"]), stop),
        )
        for arm in NEW
    }
    if not all(
        v["after"] == 0.0 and v["control"] > 0.0
        for probe in info["leak_probe"].values()
        for v in probe.values()
    ):
        raise SystemExit(f"leak probe fails: {info['leak_probe']}")
    raws, a = h146.base_raws(frame, feats_a)
    raw["F0"] = h122.qr_raw(frame, pd.read_parquet(f0["walk"]))
    fbar = mean_arm([raw[k] for k in FS])
    raws |= {
        **{k: raw[k] for k in FS},
        "Fbar": fbar,
        "MFbar": h129.blend(a, fbar, 0.5),
    }
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    rows = union.align(arms)
    rdays = rows.pop("_keys")["day"]
    res = evaluate(rows, rdays, f0["crps_2026"])
    import standard_metrics as sm

    series, cut, _ = sm.ne_ons("eol")  # local files only
    res["standard"] = h100.standard(
        rows,
        rdays,
        (series["prog"], cut),
        methods=STD_METHODS,
        pairs=[("F1", "C9"), ("F2", "C9"), ("Fbar", "C9"), ("Fbar", "prog")],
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
