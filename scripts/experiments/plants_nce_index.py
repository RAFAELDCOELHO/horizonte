#!/usr/bin/env python
"""H116a: the plants (Cacimbas; Malhadinha the control) with a north-Ceara regional
100 m wind index from the ECMWF IFS ENS member mean at 12 grid points in the LightGBM.

Pre-registered in ``docs/results/plants_nce_index.md`` (section "Pré-registro", sha256
``92c8cf667475...91a39ed``, commit b253936, before any code). Development data only: the
gate G116 decides whether the variant becomes a shadow candidate, never a promotion.

* ``--stage fetch``: every 00 UTC run 2024-04-01..2026-10-12 of the dynamical.org dataset
  at the 12 fixed grid points (Ibiapaba S1..S6, Camocim-Acarau coast L1..L6) into
  ``data/raw/ifs_ens_nce/runs/`` (the H76 reader, ``ne_ifs_ens.fetch``, pointed at the
  points; resumable), then a sha256 manifest of the run files;
* the columns: m_k = mean of the 51 member speeds at point k (H76's ``member_speeds`` /
  ``ens_features``: 00 UTC run of D, leads 27..51 h, interpolated member by member);
  ``nce_mean`` / ``nce_sd`` (ddof 0) over the 12 m_k and ``nce_grad`` = coast - serra;
* dilution (H86/H99/H106/H110), decided before: the columns go only into the LightGBM,
  the production mixture is unchanged (w = 0.8), the delivered output is the primary,
  the LightGBM alone descriptive;
* arms: P = production, R = P + the 3 columns, Rp = R with the columns of another issue
  day of the same month (``placebo_days``), E (descriptive) = P + H86's 4 columns at the
  plant's point; all from production's training start (2024-03-01; March 2024 NaN).

    PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/plants_nce_index.py --stage fetch
    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/plants_nce_index.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import ne_ifs_ens as ne
import numpy as np
import pandas as pd
import plants_d1
import plants_ens_mos as h99
import plants_ifs_ens as h86
import plants_obs_wind as pw
import plants_points as h106
from algo_gate import jsonable, write_result
from sol_twostage import placebo_days

logger = logging.getLogger("plants_nce_index")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_nce_index.md"
RAW_DIR = ROOT / "data" / "raw" / "ifs_ens_nce"
RUNS_DIR = RAW_DIR / "runs"
MANIFEST = RAW_DIR / "manifest.json"
OUT_DIR = ROOT / "data" / "processed" / "plants_nce_index"
PREREG_SHA = "92c8cf667475"

POINTS: dict[str, tuple[float, float]] = {
    "S1": (-3.50, -41.00),
    "S2": (-3.50, -40.75),
    "S3": (-3.75, -41.00),
    "S4": (-3.75, -40.75),
    "S5": (-4.00, -41.00),
    "S6": (-4.00, -40.75),
    "L1": (-2.75, -40.75),
    "L2": (-2.75, -40.50),
    "L3": (-2.75, -40.25),
    "L4": (-3.00, -40.75),
    "L5": (-3.00, -40.50),
    "L6": (-3.00, -40.25),
}
SERRA = [k for k in POINTS if k.startswith("S")]
COAST = [k for k in POINTS if k.startswith("L")]
COLS = ["nce_mean", "nce_sd", "nce_grad"]

PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = "cacimbas", "malhadinha"
WINDOW = pw.WINDOW
W_PROD = h99.W_PROD
COVER = (0.77, 0.83)
CONTROL_LO = -0.005
NAN_MAX = 0.03
COMPARISONS = {
    "R vs P": ("R", "P"),
    "R vs Rp": ("R", "Rp"),
    "Rp vs P": ("Rp", "P"),
    "R vs E": ("R", "E"),
    "E vs P": ("E", "P"),
    "R_L vs P_L": ("R_L", "P_L"),
    "R_L vs Rp_L": ("R_L", "Rp_L"),
    "R_L vs E_L": ("R_L", "E_L"),
}
STD_METHODS = ("P", "R", "Rp", "prev", "prog")
STD_PAIRS = [("R", "P"), ("R", "prev"), ("R", "prog"), ("P", "prog")]


# --------------------------------------------------------------------------- #
# Fetch: the H76 reader at the 12 fixed grid points
# --------------------------------------------------------------------------- #


def grid_points(lat: np.ndarray, lon: np.ndarray) -> dict[str, dict[str, Any]]:
    """The dataset indices of the 12 points; a point not exactly on the grid stops."""
    out: dict[str, dict[str, Any]] = {}
    for sid, (la, lo) in POINTS.items():
        i, j = np.flatnonzero(lat == la), np.flatnonzero(lon == lo)
        if len(i) != 1 or len(j) != 1:
            raise SystemExit(f"point {sid} ({la}, {lo}) is not on the dataset grid")
        out[sid] = {
            "i": int(i[0]),
            "j": int(j[0]),
            "grid_lat": float(lat[i[0]]),
            "grid_lon": float(lon[j[0]]),
            "km": 0.0,
        }
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest() -> dict[str, str]:
    files = {f.name: _sha(f) for f in sorted(RUNS_DIR.glob("*.parquet"))}
    MANIFEST.write_text(json.dumps(files, indent=1))
    return files


def fetch(workers: int = 3) -> None:
    with (
        mock.patch.object(ne, "RAW_DIR", RAW_DIR),
        mock.patch.object(ne, "RUNS_DIR", RUNS_DIR),
        mock.patch.object(ne, "nearest_points", grid_points),
    ):
        ne.fetch(workers=workers, until=WINDOW[1])
    logger.info("manifest: %d files", len(write_manifest()))


def check_inputs() -> dict[str, Any]:
    """Item 7 on the download: the listed points are exactly the 12 of the registry and
    every run file matches the manifest's sha256 (fail loud otherwise)."""
    listing = json.loads((RAW_DIR / "listing.json").read_text())
    got = {k: (v["grid_lat"], v["grid_lon"]) for k, v in listing["points"].items()}
    if got != POINTS:
        raise SystemExit(f"the downloaded points are not the registry's: {got}")
    files = {f.name: _sha(f) for f in sorted(RUNS_DIR.glob("*.parquet"))}
    if files != json.loads(MANIFEST.read_text()):
        raise SystemExit("the run files differ from the manifest")
    return {"manifest_sha256": _sha(MANIFEST), "points_ok": True}


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #


@contextmanager
def _grid() -> Iterator[list[str]]:
    """H76's feature code with its sites swapped for the 12 points."""
    cols = [f"ens_{st}_{s}" for s in POINTS for st in ne.STATS]
    with (
        mock.patch.object(ne, "SITES", dict.fromkeys(POINTS)),
        mock.patch.object(ne, "ENS_COLS", cols),
    ):
        yield cols


def point_means(raw: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """``(issue_date, hour, S1..L6)``: m_k, the member mean of the interpolated speeds
    at each point (``ne_ifs_ens.ens_features``; an absent run or member leaves NaN)."""
    with _grid():
        f = ne.ens_features(ne.member_speeds(raw), keys)
    out = f[["issue_date", "hour"]].copy()
    for s in POINTS:
        out[s] = f[f"ens_mean_{s}"].to_numpy(float)
    return out


def index_columns(m: pd.DataFrame) -> pd.DataFrame:
    """``(issue_date, hour, nce_mean, nce_sd, nce_grad)`` from the 12 m_k; one NaN m_k
    makes the hour's 3 columns NaN (numpy propagates it)."""
    v = m[list(POINTS)].to_numpy(float)
    out = m[["issue_date", "hour"]].copy()
    out["nce_mean"] = v.mean(axis=1)
    out["nce_sd"] = v.std(axis=1, ddof=0)
    out["nce_grad"] = m[COAST].to_numpy(float).mean(axis=1) - m[SERRA].to_numpy(
        float
    ).mean(axis=1)
    return out.reset_index(drop=True)


def nce_features(raw: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    return index_columns(point_means(raw, keys))


def attach(frame: pd.DataFrame, idx: pd.DataFrame) -> pd.DataFrame:
    """The production frame (its rows, unchanged) with the 3 columns of the same
    (issue day, hour); a missing row stays NaN."""
    got = frame[["issue_date", "hour"]].merge(
        idx, on=["issue_date", "hour"], how="left", validate="one_to_one"
    )
    out = frame.copy()
    out[COLS] = got[COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def raw_arms(
    frame: pd.DataFrame,
    feats: list[str],
    plant: Any,
    idx: pd.DataFrame,
    ens86: pd.DataFrame | None = None,
    arms: Sequence[str] = ("P", "R", "Rp", "E"),
) -> dict[str, pd.DataFrame]:
    """LightGBM walk-forward of each arm (before bias and mixture): the production plant
    walk-forward (``plants_obs_wind.walk_forward``, training from 2024-03-01), whose
    NWP-gap check covers only ``nwp_*`` columns, so the study columns may be NaN."""
    fr = attach(frame, idx)
    out: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        out["P"] = pw.walk_forward(frame, feats, plant)
    if "R" in arms:
        out["R"] = pw.walk_forward(fr, [*feats, *COLS], plant)
    if "Rp" in arms:
        out["Rp"] = pw.walk_forward(placebo_days(fr, COLS), [*feats, *COLS], plant)
    if "E" in arms:
        if ens86 is None:
            raise ValueError("arm E needs H86's columns")
        out["E"] = pw.walk_forward(h86.attach(frame, ens86), [*feats, *h86.COLS], plant)
    return out


def deliver_all(
    raws: dict[str, pd.DataFrame], plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every arm delivered by ``plants_ens_mos.deliver``: with the production mixture
    (w = 0.8) and, ``_L``, the LightGBM alone (no members)."""
    out = {k: h99.deliver(r, plant, members, W_PROD) for k, r in raws.items()}
    out.update({f"{k}_L": h99.deliver(r, plant, {}, W_PROD) for k, r in raws.items()})
    return out


# --------------------------------------------------------------------------- #
# Scoring, standard metrics, gate
# --------------------------------------------------------------------------- #


def score(delivered: dict[str, pd.DataFrame], spec: Any) -> dict[str, Any]:
    """``plants_ens_mos.score`` with this study's comparisons."""
    with mock.patch.object(h99, "COMPARISONS", COMPARISONS):
        return h99.score(delivered, spec)


def nan_share(fr: pd.DataFrame, rows: pd.Index) -> dict[str, float]:
    return {c: float(fr.loc[rows, c].isna().mean()) for c in COLS}


def no_run_days(idx: pd.DataFrame) -> dict[str, int]:
    """Issue days whose 3 columns are NaN in every hour: in the window and in the
    training span 2024-04-01..2024-12-31."""
    day = idx.groupby("issue_date")[COLS].apply(lambda g: bool(g.isna().all().all()))
    d = pd.DatetimeIndex(day.index)
    return {
        "window": int(day[(d >= WINDOW[0]) & (d <= WINDOW[1])].sum()),
        "train": int(day[(d >= h86.ENS_START) & (d < WINDOW[0])].sum()),
    }


def standard(
    delivered: dict[str, pd.DataFrame], ok: np.ndarray, plant: Any
) -> dict[str, Any]:
    """``plants_points.standard`` (NMAE / NRMSE in % of the capacity of P, R, Rp and the
    ONS ``prev``/``prog``; all hours, with and without cut), which names R and Rp Q and
    Qp; the names are put back here."""
    renamed = {"P": delivered["P"], "Q": delivered["R"], "Qp": delivered["Rp"]}
    return _rename_std(h106.standard(renamed, ok, plant))


def _rename_std(out: dict[str, Any]) -> dict[str, Any]:
    ren = {"Q": "R", "Qp": "Rp"}

    def fix(k: str) -> str:
        return "-".join(ren.get(p, p) for p in k.split("-"))

    def walk(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        return {fix(k) if isinstance(k, str) else k: walk(v) for k, v in block.items()}

    return {k: (v if k == "info" else walk(v)) for k, v in out.items()}


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G116 items 1-7: the Cacimbas cell, the Malhadinha control, equality and input."""
    c = results[CELL]
    rp, rrp = c["cmp"]["R vs P"], c["cmp"]["R vs Rp"]
    m = results[CONTROL]["cmp"]["R vs P"]
    items = {
        "1_crps": bool(rp["crps95"][1] > 0),
        "2_placebo": bool(rrp["crps95"][1] > 0),
        "3_2026": bool(rp["crps95_2026"][0] >= 0),
        "4_rmse": bool(rp["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= c["arms"]["R"]["cover"] <= COVER[1]),
        "6_control": bool(m["crps95"][1] >= CONTROL_LO and m["rmse"][1] >= CONTROL_LO),
        "7_equality": bool(
            all(v["ok"] for v in equality.values())
            and all(max(r["nan"].values()) <= NAN_MAX for r in results.values())
        ),
    }
    holds = all(items.values())
    holm = bool(rp["crps95_2026"][1] > 0 and rp["rmse_2026"][1] > 0)
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


def importance(model: Any) -> dict[str, Any]:
    with mock.patch.object(h106, "IDX", COLS):
        return h106.importance(model)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


_pct, _yes = h106._pct, h106._yes

ITEMS = {
    "1_crps": "1 CRPS de R contra P com IC > 0 (Cacimbas)",
    "2_placebo": "2 R contra Rp com IC > 0",
    "3_2026": "3 item 6: R contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana de R contra P ≥ 0",
    "5_cover": "5 cobertura de R 0,80 ± 0,03",
    "6_control": "6 controle Malhadinha (R contra P: limite inferior ≥ −0,5 %, CRPS e RMSE)",
    "7_equality": "7 igualdade e insumo (P = caches de produção, os 12 pontos do registro, NaN ≤ 3 %)",
}
ARM_ORDER = ("P", "R", "Rp", "E", "P_L", "R_L", "Rp_L", "E_L")
STD_LABEL = {"todas": "todas as horas", "com": "com corte", "sem": "sem corte"}


def _std_table(block: dict | None) -> list[str]:
    with (
        mock.patch.object(h106, "STD_METHODS", STD_METHODS),
        mock.patch.object(h106, "STD_PAIRS", STD_PAIRS),
    ):
        return h106._std_table(block)


def render(results: dict, equality: dict, verdict: dict, meta: dict, today: str) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plants_nce_index.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G116), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_plants_nce_index.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        f"Insumos: o IFS ENS da dynamical.org (`{ne.DATASET}`, snapshot(s) {', '.join(meta['snapshots'])}, lido em "
        f"{', '.join(meta['read_dates'])}; {meta['files']} corridas 00 UTC de {meta['first']} a {meta['last']}, 51 membros) nos 12 "
        f"pontos do registro, em `data/raw/ifs_ens_nce/` (manifesto sha256 `{meta['manifest_sha256']}`); para o braço E, as "
        f"corridas da H86 em `data/raw/ifs_ens_plants/` ({meta['h86_files']} corridas, snapshot(s) {', '.join(meta['h86_snapshots'])}); "
        "o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção "
        "(`plants_obs_wind.cached_members`), o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas "
        "padrão). Rede recusada (`NEML_NWP_OFFLINE=1`, `plants_ifs_ens.offline`). Versões: "
        + ", ".join(f"{k} {v}" for k, v in results[CELL]["versions"].items())
        + f". Load médio no início e no fim: {meta['load']}.",
        "",
        "### Verificações",
        "",
    ]
    for pid in PLANTS:
        r, eq = results[pid], equality[pid]
        nr = r["no_run_days"]
        lines.append(
            f"- {pid.capitalize()}: {r['n_rows']} horas pontuadas em {r['n_days']} dias, as mesmas em todos os braços; P contra os "
            f"caches de produção → {'reproduz' if eq['caches']['ok'] else '**defeito**'} "
            f"({json.dumps({k: v for k, v in eq['caches'].items() if k != 'ok'}, default=float)}); os 12 pontos baixados são os do "
            f"registro; dias sem corrida: {nr['window']} na janela, {nr['train']} no treino desde 2024-04-01; NaN das colunas nas "
            f"linhas pontuadas: {json.dumps({k: round(100 * v, 2) for k, v in r['nan'].items()})} %."
        )
    for pid in PLANTS:
        r = results[pid]
        lines += [
            "",
            f"**{pid.capitalize()}** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in ARM_ORDER:
            a = r["arms"][k]
            lines.append(
                f"| {k} | {a['crps']:.3f} | {a['rmse']:.3f} | {a['p_le']:.3f} | {a['cover']:.3f} | {a['width']:.1f} | {a['pit_dev']:.4f} |"
            )
        lines += [
            "",
            "| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |",
            "|---|---|---|---|---|---|",
        ]
        for name, c in r["cmp"].items():
            lines.append(
                f"| {name} | {_pct(c['crps95'])} | {_pct(c['crps95_2025'])} | {_pct(c['crps95_2026'])} | {_pct(c['rmse'])} | {_pct(c['rmse_2026'])} |"
            )
        imp = r["importance"]
        lines += [
            "",
            f"Importância (ganho) no último ajuste de R ({imp['n']} colunas): "
            + ", ".join(
                f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
                for c in COLS
            )
            + ".",
            "",
            f"Métricas padrão, {pid.capitalize()} (q50 = mediana da grade entregue; capacidade {r['capacity']:.1f} MW; IC de bloco de 7 dias):",
        ]
        for state in ("todas", "com", "sem"):
            lines += [
                "",
                f"*{STD_LABEL[state]}*",
                "",
                *_std_table(r["standard"][state]),
            ]
    lines += ["", "### Portão G116", "", "| item | vale? |", "|---|---|"]
    lines += [f"| {ITEMS[k]} | {_yes(v)} |" for k, v in verdict["items"].items()]
    c26 = results[CELL]["cmp"]["R vs P"]
    lines += [
        "",
        "**Resultado de G116:** "
        + (
            "**vale**: a variante R é **candidata a sombra** na Cacimbas (nada é declarado por este estudo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G116 {json.dumps(verdict, sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte 2026, Cacimbas, R contra P: CRPS {_pct(c26['crps95_2026'])}, RMSE {_pct(c26['rmse_2026'])} → "
        + ("entraria na família." if verdict["family"] else "não entra na família."),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def run_plant(
    plant: Any,
    raw: pd.DataFrame,
    raw86: pd.DataFrame,
    settings: Any,
    oni: Any,
    reuse: bool = False,
) -> tuple[dict, dict]:
    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    # item 7 first: P against the production caches; stop before any arm with columns
    p_raw = pw.walk_forward(frame, feats, plant)
    eq = {
        "caches": pw.reproduces_caches(
            plant, h99.deliver(p_raw, plant, members, W_PROD)
        )
    }
    eq["ok"] = bool(eq["caches"]["ok"])
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(f"{plant.id}: P does not reproduce production: {eq}")
    idx = nce_features(raw, frame)
    ens86 = h86.plant_features(raw86, frame, plant.id)
    fr = attach(frame, idx)
    saved = OUT_DIR / f"{plant.id}_raws.pkl"  # the walk-forwards, for a re-render
    if reuse and saved.exists():
        raws = pd.read_pickle(saved)
        pd.testing.assert_frame_equal(raws["P"], p_raw)
    else:
        raws = {
            "P": p_raw,
            **raw_arms(frame, feats, plant, idx, ens86, ("R", "Rp", "E")),
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(raws, saved)
    delivered = deliver_all(raws, plant, members)
    spec = next(s for s in specs() if s.id == plant.id)
    res = score(delivered, spec)
    ok = h106.scored_mask(delivered, spec)
    res["nan"] = nan_share(fr, delivered["P"].index[ok])
    if max(res["nan"].values()) > NAN_MAX:
        raise SystemExit(f"{plant.id}: a column is NaN in > 3 % of rows: {res['nan']}")
    res["no_run_days"] = no_run_days(idx)
    res["importance"] = importance(raws["R"].attrs["model"])
    res["standard"] = standard(delivered, ok, plant)
    res["capacity"] = float(plant.capacity_mw)
    res["versions"] = h106.versions()
    return res, eq


def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    meta = check_inputs()
    raw, m = ne.load_raw(RUNS_DIR)
    raw86, m86 = ne.load_raw(h86.RUNS_DIR)
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    meta.update(
        m,
        first=str(inits[0].date()),
        last=str(inits[-1].date()),
        h86_files=m86["files"],
        h86_snapshots=m86["snapshots"],
    )
    return raw, raw86, meta


def describe(reuse: bool = False) -> int:
    from operational_d1 import ONI_CACHE

    h86.offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    load0 = [round(x, 2) for x in os.getloadavg()]
    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    raw, raw86, meta = load_runs()
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(
            plants[pid], raw, raw86, settings, oni, reuse
        )
        logger.info("%s done", pid)
    meta["load"] = [load0, [round(x, 2) for x in os.getloadavg()]]
    v = gate(results, equality)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {"results": results, "equality": equality, "verdict": v, "meta": meta}
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(
            results, equality, v, meta, pd.Timestamp.now("UTC-03:00").date().isoformat()
        ),
    )
    logger.info("G116: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "describe"), required=True)
    ap.add_argument(
        "--reuse", action="store_true", help="re-render from the saved walk-forwards"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "fetch":
        fetch()
        return 0
    return describe(args.reuse)


if __name__ == "__main__":
    raise SystemExit(main())
