#!/usr/bin/env python
"""H109a: the NE solar with the realised photovoltaic curtailment regime on top of
production, against two strictly-past placebos.

Pre-registered in ``docs/results/ne_solar_cut.md`` (section "Pré-registro", sha256
``90fb391c8693...b15f63``, commit c3424c3, before any code). Development data only.

* SC = P + ``cut_frac_last`` (day D-1) + ``cut_frac_30d`` (D-30..D-1) of the
  ``RESTRICAO_COFF_FOTOVOLTAICA`` files, H107's ``ne_gefs_potential.cut_columns`` at
  lag 1 (the primary);
* SC1 / SC3 = P + the same two columns of H108's donor issue day (one month back, two if
  closer than 30 days / three months back): nothing newer than D - 31 days is read;
* SCl2 = SC at lag 2, SCV = SC + H81's 4 plan columns of D (descriptive).

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_solar_cut.py --stage describe

Nothing in ``src/`` changes.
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
from pathlib import Path
from typing import Any

import ne_gefs_potential as h107
import ne_points_cut as h108
import ne_solar_kt as kt
import numpy as np
import pandas as pd
import plan_cut_state as plan
from algo_gate import WINDOW, jsonable, num, pct, pt, write_result, yes
from ne_solar_obs import _dpp, _pp

from data.contracts import FORTALEZA_TZ
from data.sources import ons_curtailment as oc

logger = logging.getLogger("ne_solar_cut")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_cut.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_cut"
CUT_ROOT = ROOT / "data" / "raw" / "ons_curtailment"
PREREG_SHA = "90fb391c8693"
SERIES = "ne_sol"

CUT_COLS = h107.CUT_COLS
PLAN_COLS = list(plan.COLS)
ARMS = ("P", "SC", "SC1", "SC3", "SCl2", "SCV")
PAIRS = {
    "SC vs P": ("SC", "P"),
    "SC vs SC1": ("SC", "SC1"),
    "SC vs SC3": ("SC", "SC3"),
    "SC1 vs P": ("SC1", "P"),
    "SC3 vs P": ("SC3", "P"),
    "SCl2 vs SC": ("SCl2", "SC"),
    "SCV vs SC": ("SCV", "SC"),
    "SCV vs P": ("SCV", "P"),
}
STD_METHODS = ("P", "SC", "SC1", "SC3", "SCV")
STD_PAIRS = [("SC", "P"), ("SC", "prog"), ("P", "prog"), ("SCV", "SC")]
COVER = (0.78, 0.82)  # 0.80 +- 0.02
PIT_SLACK = 0.01


# --------------------------------------------------------------------------- #
# Arms (pure; tested)
# --------------------------------------------------------------------------- #


def check_no_cut(feats: Sequence[str]) -> None:
    """Production's solar features must not already carry a curtailment column."""
    cut = [f for f in feats if "cut" in f]
    if cut:
        raise SystemExit(f"production already has cut columns: {cut}")


def frames(
    frame: pd.DataFrame,
    hourly: pd.DataFrame,
    arms: Sequence[str] = ARMS,
    plan_cols: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Each arm's frame: production's rows, order and index with the extra columns."""
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    lag1 = h107.cut_columns(hourly, days, lag_days=1)
    out: dict[str, pd.DataFrame] = {}
    if "SC" in arms:
        out["SC"] = h107.attach_cut(frame, lag1)
    if "SC1" in arms:
        out["SC1"] = h107.attach_cut(
            frame, h108.past_columns(hourly, days, h108.donor_1)
        )
    if "SC3" in arms:
        out["SC3"] = h107.attach_cut(
            frame, h108.past_columns(hourly, days, h108.donor_3)
        )
    if "SCl2" in arms:
        out["SCl2"] = h107.attach_cut(frame, h107.cut_columns(hourly, days, lag_days=2))
    if "SCV" in arms:
        if plan_cols is None:
            raise ValueError("SCV needs the plan columns")
        out["SCV"] = plan.attach(h107.attach_cut(frame, lag1), plan_cols)
    for k, f in out.items():
        if len(f) != len(frame) or not f.index.equals(frame.index):
            raise ValueError(f"{k}: the join changed the rows of the production frame")
    return out


def feats(base: Sequence[str], arm: str) -> list[str]:
    if arm == "P":
        return list(base)
    return [*base, *CUT_COLS, *(PLAN_COLS if arm == "SCV" else [])]


def run_arms(
    frame: pd.DataFrame,
    base: Sequence[str],
    hourly: pd.DataFrame,
    arms: Sequence[str] = ARMS,
    plan_cols: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Raw walk-forward of every arm (``ne_solar_kt.walk_forward_arm`` without a factor,
    which is ``operational_d1.walk_forward`` bit for bit)."""
    fr = frames(frame, hourly, [a for a in arms if a != "P"], plan_cols)
    raws: dict[str, pd.DataFrame] = {}
    for k in arms:
        logger.info("arm %s", k)
        raws[k] = kt.walk_forward_arm(frame if k == "P" else fr[k], feats(base, k))
    return {"frames": fr, "raw": raws}


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def gate(r: dict[str, Any]) -> dict[str, Any]:
    """G109, one cell; ``family``: it holds and SC beats P in the 2026 cut with CI > 0
    in CRPS and RMSE."""
    c, a = r["cmp"]["SC vs P"], r["arms"]
    items = {
        "1_vs_P": c["crps_1"][1] > 0,
        "2_month": r["cmp"]["SC vs SC1"]["crps_1"][1] > 0,
        "3_quarter": r["cmp"]["SC vs SC3"]["crps_1"][1] > 0,
        "4_2026": c["crps95_2026"][0] >= 0,
        "5_rmse": c["rmse"][0] >= 0,
        "6_calib": COVER[0] <= a["SC"]["cover"] <= COVER[1]
        and a["SC"]["pit_dev"] <= a["P"]["pit_dev"] + PIT_SLACK,
        "7_equality": bool(r["equality"]["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0),
        "label": "candidata" if holds else "descritiva",
    }


def standard(rows: pd.DataFrame, q50: dict[str, np.ndarray]) -> dict:
    """NMAE / NRMSE % of the SIGA capacity at the time, the arms and the ONS on the
    scored sun hours (``standard_metrics``), all, with cut and without cut."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons("sol")
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], "sol"),
            **{k: q50[k] for k in STD_METHODS},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*STD_METHODS, "prev", "prog"]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, np.nan, pairs=STD_PAIRS)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=STD_PAIRS)
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(frame: pd.DataFrame, fs: list[str]) -> dict[str, Any]:
    """Gain share of the two columns in SC's last monthly fit (``fit_month_model``)."""
    from operational_d1 import NWP_TRAIN_START, fit_month_model

    last = frame["issue_date"].max().to_period("M").to_timestamp()
    model = fit_month_model(frame, fs, NWP_TRAIN_START, last)
    gain = np.zeros(len(fs))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(fs, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(fs),
        "share": {c: share[c] for c in CUT_COLS},
        "rank": {c: 1 + ranked.index(c) for c in CUT_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def nan_shares(fr: dict[str, pd.DataFrame], train_month: pd.Timestamp) -> dict:
    """NaN share of each arm's extra columns in the last fit's training rows and in the
    scored window's issue days."""
    from operational_d1 import NWP_TRAIN_START

    from data.operational import obs_cutoff

    out = {}
    for k, f in fr.items():
        cols = [*CUT_COLS, *(PLAN_COLS if k == "SCV" else [])]
        tr = f[
            (f["issue_date"] >= NWP_TRAIN_START)
            & (f["target_time"] <= obs_cutoff(train_month))
        ]
        win = f[(f["issue_date"] >= WINDOW[0]) & (f["issue_date"] <= WINDOW[1])]
        out[k] = {
            "train_rows": int(len(tr)),
            "train": {c: float(tr[c].isna().mean()) for c in cols},
            "window": {c: float(win[c].isna().mean()) for c in cols},
        }
    return out


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def guard() -> None:
    """No connection at all, before any data is read."""
    import standard_metrics as sm
    from ne_solar_ens import offline

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    offline()
    sm._forbid_network()


def cut_months() -> list[pd.Period]:
    return list(pd.period_range(oc.FIRST_MONTH["sol"], "2026-10", freq="M"))


def load_cut(root: Path = CUT_ROOT) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The NE photovoltaic hourly curtailment and the sha256 of every file read (every
    month must be on disk: no download, no silent gap)."""
    files = {}
    for m in cut_months():
        path = oc.month_path(root, "sol", m)
        if not path.exists():
            raise SystemExit(f"missing curtailment file {path}")
        files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    hourly = oc.load_hourly("sol", root, cut_months())
    return hourly, files


def provenance() -> dict[str, Any]:
    import lightgbm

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
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def run() -> dict[str, Any]:
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    load = {"start": os.getloadavg()}
    world = ne_world("sol")
    frame, base = world["frame"], world["feats"]
    check_no_cut(base)
    snapshot = frame.copy()
    hourly, files = load_cut()
    days = list(pd.DatetimeIndex(sorted(frame["issue_date"].unique())))
    scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    serie = plan.Serie(SERIES, plan.ne_codes("sol"), scale)
    pcols, has_plan = plan.plan_columns(days, {SERIES: serie})
    out = run_arms(frame, base, hourly, ("P",))
    eq = equality_ne(out["raw"]["P"], "sol")
    logger.info("equality %s", eq)
    if not eq["ok"]:
        raise SystemExit(f"P does not reproduce the production cache: {eq}")
    rest = run_arms(frame, base, hourly, ARMS[1:], pcols[SERIES])
    raws = {**out["raw"], **rest["raw"]}
    load["end"] = os.getloadavg()
    if not frame.equals(snapshot):
        raise RuntimeError("the production frame changed during the study")
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():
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
    cmp = {k: kt.compare(d[a], d[b]) for k, (a, b) in PAIRS.items()}
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *kt.Q]].to_parquet(OUT_DIR / f"raw_{k}.parquet")
        np.save(OUT_DIR / f"dense_{k}.npy", grids[k])
    (OUT_DIR / "files.json").write_text(json.dumps(files, indent=1, sort_keys=True))
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": len(base),
        "equality": eq,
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
        "importance": importance(rest["frames"]["SC"], feats(base, "SC")),
        "nan": nan_shares(rest["frames"], last),
        "cut": {
            "first": str(hourly.index.min()),
            "last": str(hourly.index.max()),
            "hours": int(len(hourly)),
            "files": len(files),
            "manifest_sha256": hashlib.sha256(
                json.dumps(files, sort_keys=True).encode()
            ).hexdigest(),
        },
        "plan_days": int(has_plan.sum()),
        "load": load,
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in ARMS}),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_vs_P": "1 SC contra P com IC 95 % > 0",
    "2_month": "2 SC contra SC1 (mês anterior) com IC 95 % > 0",
    "3_quarter": "3 SC contra SC3 (trimestre anterior) com IC 95 % > 0",
    "4_2026": "4 item 6: ganho de SC contra P em 2026 ≥ 0",
    "5_rmse": "5 RMSE do q50 de SC contra P ≥ 0",
    "6_calib": "6 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01",
    "7_equality": "7 P bit a bit com o cache",
}


def render(r: dict[str, Any], g: dict[str, Any], prov: dict, today: str) -> str:
    e, imp, cut = r["equality"], r["importance"], r["cut"]
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_solar_cut.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se SC vira candidata a sombra (portão G109), "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro "
        "(`tests/experiments/test_ne_solar_cut.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de "
        "qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.",
        "",
        "### Insumos e verificações",
        "",
        f"- Corte fotovoltaico do NE: {cut['files']} arquivos mensais (sha256 de cada um em `data/processed/ne_solar_cut/files.json`, sha256 do manifesto `{cut['manifest_sha256'][:12]}…`), {cut['hours']} horas de {cut['first']} a {cut['last']}; nenhum download.",
        f"- Plano do ONS: {r['plan_days']} dias de emissão com arquivo válido.",
        f"- P contra o cache de produção: {e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e} → {'reproduz' if e['ok'] else 'NÃO reproduz'}. Nenhuma feature de P tem `cut` no nome.",
        f"- {r['n_rows']} horas pontuadas (`clearsky_ghi` > 0) em {r['n_days']} dias de emissão; {r['n_feats']} features em P, {r['n_feats'] + 2} em SC, SC1, SC3 e SCl2, {r['n_feats'] + 6} em SCV.",
        "- Fração NaN das colunas novas no treino do último ajuste / na janela: "
        + "; ".join(
            f"{k} ({v['train_rows']} linhas) "
            + ", ".join(
                f"`{c}` {100 * v['train'][c]:.1f} % / {100 * v['window'][c]:.2f} %"
                for c in v["train"]
            )
            for k, v in r["nan"].items()
        )
        + ".",
        f"- Proveniência: código `{prov['git_head'][:12]}` (script sem alteração local: {yes(not prov['script_dirty'])}), lightgbm {prov['lightgbm']}, pandas {prov['pandas']}, numpy {prov['numpy']}, `OMP_NUM_THREADS` = {prov['omp_threads']}.",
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
        "| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 (IC 95 %) | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |",
        "|---|---|---|---|---|---|",
    ]
    for label, c in r["cmp"].items():
        out.append(
            f"| {label} | {pct(c['crps_1'])} | {pct(c['rmse'])} | {pct(c['crps95_2025'])} | {pct(c['crps95_2026'])} | {pct(c['rmse_2026'])} |"
        )
    out += ["", "### Portão G109", ""]
    out += [f"- {label}: {yes(g['items'][k])}" for k, label in NAMES.items()]
    out += [
        "",
        f"**Resultado de G109:** **{yes(g['holds'])}** → {'candidata a sombra `sol_cut` (rótulo máximo; declarar é decisão do Tier 1, depois de medir a pontualidade do arquivo do ONS)' if g['holds'] else 'descritiva'}. Nada é declarado por este estudo.",
        "",
        f"<!-- G109 {json.dumps(jsonable(g), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a produção, P)",
        "",
        f"Recorte 2026-01-01..2026-10-12: SC contra P CRPS {pct(r['cmp']['SC vs P']['crps95_2026'])}, RMSE {pct(r['cmp']['SC vs P']['rmse_2026'])}. Entraria na família: {'sim' if g['family'] else 'não'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.",
        "",
        "| horas | dias | métrica | P | SC | SC1 | SC3 | SCV | ONS prev | ONS prog | SC − P | SC − prog | P − prog | SCV − SC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = r["standard"]
    for state, name in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = st[state]
        if not b:
            continue
        for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
            cells = [_pp(b, m, k) for m in (*STD_METHODS, "prev", "prog")]
            diffs = [_dpp(b, f"{a}-{c}", k) for a, c in STD_PAIRS]
            out.append(
                f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells + diffs) + " |"
            )
    hs = st["horas"]
    top = ", ".join(f"`{c}` {100 * s:.1f} %" for c, s in imp["top"])
    cols = ", ".join(
        f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
        for c in CUT_COLS
    )
    out += [
        "",
        f"Horas por estado de corte: com {hs['com']}, sem {hs['sem']}, sem dado {hs['desconhecido']}.",
        "",
        "### Descritivas (não decidem)",
        "",
        f"Importância (ganho, três quantis) no último ajuste de SC (mês {imp['month']}, {imp['n']} colunas): {cols}; as oito maiores: {top}.",
        "",
        f"Ganho pontual de SC contra P por ano: 2025 {pt(r['cmp']['SC vs P']['crps95_2025'][0])}, 2026 {pt(r['cmp']['SC vs P']['crps95_2026'][0])}.",
        "",
    ]
    return "\n".join(out)


def describe() -> int:
    guard()
    prov = provenance()
    r = run()
    g = gate(r)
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
        render(r, g, prov, pd.Timestamp.now(FORTALEZA_TZ).date().isoformat()),
    )
    logger.info("G109: %s", g)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
