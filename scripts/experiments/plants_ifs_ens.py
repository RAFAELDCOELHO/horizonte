#!/usr/bin/env python
"""H86a: the ECMWF IFS ENS 100 m wind distribution at the plant's grid point as LightGBM
features of the wind plants (Cacimbas decisive, Malhadinha control).

Pre-registered in ``docs/results/plants_ifs_ens.md`` (section "Pré-registro", sha256
``fea466103258...808fb``, committed alone before any code). Development data only: the
gate G86 decides whether the variant becomes a candidate shadow, never a promotion.

* ``--stage fetch``: every 00 UTC run 2024-04-01..2026-10-12 of the dynamical.org
  dataset at the nearest 0.25 deg grid point of each plant, into
  ``data/raw/ifs_ens_plants/runs/`` (the H76 reader, ``ne_ifs_ens.fetch``, pointed at
  the plants' points; resumable).
* ``--stage describe``: arms P (production, checked against the production caches),
  P4 (production trained from 2024-04-01), E = P4 + the 4 columns and Ep (the columns
  shuffled between issue days within each calendar month, seed 0), delivered as
  production delivers them (LightGBM -> 14-day bias -> 0.2/0.8 mixture with the
  unchanged cached members -> ``mondrian_median_aci``) and, descriptively, without the
  mixture; gate G86 written to the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/plants_ifs_ens.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/plants_ifs_ens.py --stage describe

The H76 feature code (``ne_ifs_ens.member_speeds`` / ``ens_features``, the readings of
its deviation section 1-3) and the production plant walk-forward
(``plants_obs_wind.walk_forward``) are reused as they are, with their module globals
(sites, columns, training start) swapped for the plant inside a context manager.
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import ne_ifs_ens as ne
import numpy as np
import pandas as pd
import plants_obs_wind as pw
from algo_gate import COVER, GAIN_MIN, jsonable, pct, write_result, yes
from operational_d1 import NWP_TRAIN_START
from pit_recal import compare, describe_arm, scored_rows
from recency_weights import deliver_plant
from sol_twostage import placebo_days

logger = logging.getLogger("plants_ifs_ens")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_ifs_ens.md"
RAW_DIR = ROOT / "data" / "raw" / "ifs_ens_plants"
RUNS_DIR = RAW_DIR / "runs"
OUT_DIR = ROOT / "data" / "processed" / "plants_ifs_ens"
PREREG_SHA = "fea466103258"
WINDOW = pw.WINDOW
PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = PLANTS
LABEL = {"cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
ENS_START = pd.Timestamp(
    "2024-04-01"
)  # first run of the dataset = training start of P4/E/Ep
COLS = [f"ens_{st}" for st in ne.STATS]  # ens_mean, ens_p10, ens_p90, ens_sd
ARMS = ("P", "P4", "E", "Ep")
LGBM_ARMS = ("P4_L", "E_L", "Ep_L")  # descriptive: no mixture
CONTROL_LO = -0.005  # Malhadinha: lower 95 % CI bound of the gain >= -0.5 %
PIT_SLACK = 0.01
_NEAREST = ne.nearest_points  # the H76 function (fetch patches the module name)


# --------------------------------------------------------------------------- #
# Fetch: the H76 reader at the plants' grid points
# --------------------------------------------------------------------------- #


def plant_points(
    lat: np.ndarray, lon: np.ndarray, coords: dict[str, tuple[float, float]]
) -> dict[str, dict[str, Any]]:
    """``ne_ifs_ens.nearest_points`` for the plant coordinates (lat and lon nearest
    separately, haversine km)."""
    sites = {
        pid: SimpleNamespace(latitude=la, longitude=lo)
        for pid, (la, lo) in coords.items()
    }
    with mock.patch.object(ne, "SITES", sites):
        return _NEAREST(lat, lon)


def plant_coords() -> dict[str, tuple[float, float]]:
    from data.plants import load_plants

    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    return {pid: (plants[pid].lat, plants[pid].lon) for pid in PLANTS}


def fetch(workers: int = 4) -> None:
    coords = plant_coords()
    with (
        mock.patch.object(ne, "RAW_DIR", RAW_DIR),
        mock.patch.object(ne, "RUNS_DIR", RUNS_DIR),
        mock.patch.object(
            ne, "nearest_points", lambda la, lo: plant_points(la, lo, coords)
        ),
    ):
        ne.fetch(workers=workers, until=WINDOW[1])


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #


@contextmanager
def _one_site(site: str) -> Iterator[None]:
    with (
        mock.patch.object(ne, "SITES", {site: None}),
        mock.patch.object(ne, "ENS_COLS", COLS),
    ):
        yield


def plant_features(raw: pd.DataFrame, keys: pd.DataFrame, site: str) -> pd.DataFrame:
    """The 4 columns of ``site`` for every (issue_date, hour) of ``keys``: H76's
    ``member_speeds`` + ``ens_features`` (00 UTC run of D, leads 27..51 h, speed per
    member, then time interpolation member by member, then the statistics)."""
    with _one_site(site):
        return ne.ens_features(ne.member_speeds(raw), keys)


def attach(frame: pd.DataFrame, ens: pd.DataFrame) -> pd.DataFrame:
    got = frame[["issue_date", "hour"]].merge(
        ens, on=["issue_date", "hour"], how="left"
    )
    out = frame.copy()
    out[COLS] = got[COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def walk_forward(
    frame: pd.DataFrame, feats: list[str], plant: Any, start: pd.Timestamp
) -> pd.DataFrame:
    """The production plant walk-forward (``plants_obs_wind.walk_forward``: monthly
    refit, ``WIND_PARAMS``, early stopping, no target after the month's cut) with the
    training start ``start``; the 4 columns may be NaN (no NWP-gap check on them)."""
    with (
        mock.patch.object(pw, "NWP_TRAIN_START", start),
        mock.patch.object(pw, "OBS_COLS", COLS),
    ):
        return pw.walk_forward(frame, feats, plant)


def raw_arms(
    frame: pd.DataFrame,
    feats: list[str],
    plant: Any,
    ens: pd.DataFrame,
    arms: Sequence[str] = ARMS,
) -> dict[str, pd.DataFrame]:
    """LightGBM walk-forward of each arm (before bias and mixture)."""
    fe = attach(frame, ens)
    out: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        out["P"] = walk_forward(frame, feats, plant, NWP_TRAIN_START)
    if "P4" in arms:
        out["P4"] = walk_forward(frame, feats, plant, ENS_START)
    if "E" in arms:
        out["E"] = walk_forward(fe, [*feats, *COLS], plant, ENS_START)
    if "Ep" in arms:
        out["Ep"] = walk_forward(
            placebo_days(fe, COLS), [*feats, *COLS], plant, ENS_START
        )
    return out


def deliver_all(
    raws: dict[str, pd.DataFrame], plant: Any, members: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Each arm as production delivers it (with the mixture) and, for P4/E/Ep, the
    LightGBM alone (``mix_with_members`` with no member = the LightGBM row)."""
    out = {k: deliver_plant(r, plant, members) for k, r in raws.items()}
    for k in ("P4", "E", "Ep"):
        if k in raws:
            out[f"{k}_L"] = deliver_plant(raws[k], plant, {})
    return out


# --------------------------------------------------------------------------- #
# Scoring and gate
# --------------------------------------------------------------------------- #

COMPARISONS = {
    "E vs P4": ("E", "P4"),
    "E vs Ep": ("E", "Ep"),
    "E vs P": ("E", "P"),
    "P4 vs P": ("P4", "P"),
    "Ep vs P4": ("Ep", "P4"),
    "E_L vs P4_L": ("E_L", "P4_L"),
    "E_L vs Ep_L": ("E_L", "Ep_L"),
}


def score(
    plant_id: str,
    spec: Any,
    delivered: dict[str, pd.DataFrame],
    ens: pd.DataFrame,
    model: Any,
) -> dict[str, Any]:
    rows = delivered["P"][["issue_date", "hour", "target_time", "y"]].assign(
        clearsky_ghi=np.nan
    )
    for v in delivered.values():  # same rows, same order in every arm
        assert v.index.equals(rows.index)
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in delivered}
    cmp = {n: compare(d[a], d[b]) for n, (a, b) in COMPARISONS.items()}
    res: dict[str, Any] = {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "arms": {
            n: {
                k: a[k]
                for k in (
                    "crps",
                    "rmse",
                    "p_le",
                    "cover",
                    "cover_grid",
                    "width",
                    "pit_dev",
                )
            }
            for n, a in d.items()
        },
        "cmp": cmp,
    }
    # coverage and P(y <= q50) per 6-h target block (delivered interval)
    blk = d["P"]["hour"] // 6
    res["blocks"] = {}
    for k in ("P", "P4", "E", "Ep"):
        lo = world["conf"][k]["conf_lo"].to_numpy(float)[ok]
        hi = world["conf"][k]["conf_hi"].to_numpy(float)[ok]
        y, q = d[k]["y"], d[k]["q50"]
        res["blocks"][k] = {
            "cover": [
                float(((y >= lo) & (y <= hi))[blk == b].mean()) for b in range(4)
            ],
            "p_le": [float((y <= q)[blk == b].mean()) for b in range(4)],
        }
    # gain of E over P4 by tercile of the forecast spread (daily mean ens_sd)
    sd = ens.groupby("issue_date")["ens_sd"].mean()
    day_sd = pd.Series(d["P"]["days"]).map(sd).to_numpy(float)
    scored_days = pd.DatetimeIndex(np.unique(d["P"]["days"]))
    cuts = np.nanquantile(sd.reindex(scored_days).to_numpy(float), [1 / 3, 2 / 3])
    res["spread_cuts"] = [float(c) for c in cuts]
    res["by_spread"] = {}
    for name, sel in (
        ("baixa", day_sd <= cuts[0]),
        ("média", (day_sd > cuts[0]) & (day_sd <= cuts[1])),
        ("alta", day_sd > cuts[1]),
    ):
        sub = {
            k: {
                kk: (vv[sel] if isinstance(vv, np.ndarray) else vv)
                for kk, vv in d[k].items()
            }
            for k in ("E", "P4")
        }
        c = compare(sub["E"], sub["P4"])
        res["by_spread"][name] = {
            "days": int(len(np.unique(sub["E"]["days"]))),
            "crps": c["crps95"],
            "rmse": c["rmse"],
        }
    # days without a run (all 4 columns NaN) in the window and in E's training
    day_nan = ens.groupby("issue_date")[COLS].apply(
        lambda g: bool(g.isna().all().all())
    )
    win = (day_nan.index >= WINDOW[0]) & (day_nan.index <= WINDOW[1])
    res["no_run_days"] = {
        "window": int(day_nan[win].sum()),
        "train": int(
            day_nan[(day_nan.index >= ENS_START) & (day_nan.index < WINDOW[0])].sum()
        ),
        "partial_rows": int(
            (ens[COLS].isna().any(axis=1) & ~ens[COLS].isna().all(axis=1)).sum()
        ),
    }
    # importance (gain, summed over the three quantile boosters) in E's last fit
    gain: dict[str, float] = {}
    for m in model._models.values():
        b = m.booster_
        for f, g in zip(b.feature_name(), b.feature_importance("gain"), strict=True):
            gain[f] = gain.get(f, 0.0) + float(g)
    total = sum(gain.values())
    rank = sorted(gain, key=gain.get, reverse=True)
    res["importance"] = {c: gain.get(c, 0.0) / total for c in COLS}
    res["importance_rank"] = {c: rank.index(c) + 1 for c in COLS}
    res["n_features"] = len(gain)
    res["vs_R"] = vs_strong_reference(plant_id, delivered, d, ok)
    return res


def vs_strong_reference(
    plant_id: str, delivered: dict[str, pd.DataFrame], d: dict[str, Any], ok: np.ndarray
) -> dict[str, Any] | None:
    """Skill of P and E against H57's R (``plants_obs_wind.strong_reference``), if cached."""
    from algo_gate import block_skill_ci
    from operational_d1 import CALIBRATOR, make_calibrator

    from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward
    from models.d1 import block_bootstrap_skill

    ref = pw.strong_reference(SimpleNamespace(id=plant_id))
    if ref is None:
        return None
    p = delivered["P"]
    keyed = p[["issue_date", "hour", "target_time", "y"]].merge(
        ref[["issue_date", "hour", "q0.1", "q0.5", "q0.9"]],
        on=["issue_date", "hour"],
        how="left",
    )
    keyed.index = p.index
    if not keyed[["q0.1", "q0.5", "q0.9"]].notna().all(axis=1)[ok].all():
        return None
    _, grid, _ = dense_walk_forward(keyed, make_calibrator(CALIBRATOR["eol"]))
    g = grid.reindex(p.index).to_numpy()[ok]
    if not np.isfinite(g).all():
        return None
    y, days = d["P"]["y"], d["P"]["days"]
    cr = crps_dense_per_obs(y, g)
    rq = keyed["q0.5"].to_numpy(float)[ok]
    return {
        k: {
            "crps": list(block_skill_ci(d[k]["crps_row"], cr, days)),
            "rmse": list(block_bootstrap_skill(y, d[k]["q50"], rq, days)),
        }
        for k in ("P", "E")
    }


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G86 items 1-8: Cacimbas cell, Malhadinha control, equality."""
    c = results[CELL]
    e4, ep, eprod = (c["cmp"][k] for k in ("E vs P4", "E vs Ep", "E vs P"))
    arm_e, arm_p4 = c["arms"]["E"], c["arms"]["P4"]
    m = results[CONTROL]["cmp"]["E vs P"]
    items = {
        "1_crps": bool(e4["crps95"][0] >= GAIN_MIN and e4["crps95"][1] > 0),
        "2_placebo": bool(ep["crps95"][1] > 0),
        "3_years": bool(e4["crps95_2025"][0] > 0 and e4["crps95_2026"][0] > 0),
        "4_rmse": bool(e4["rmse"][0] >= 0),
        "5_vs_prod": bool(eprod["crps95"][0] >= 0),
        "6_cover": bool(COVER[0] <= arm_e["cover"] <= COVER[1]),
        "6_pit": bool(arm_e["pit_dev"] <= arm_p4["pit_dev"] + PIT_SLACK),
        "7_control": bool(m["crps95"][1] >= CONTROL_LO and m["rmse"][1] >= CONTROL_LO),
        "8_equality": bool(all(v["ok"] for v in equality.values())),
    }
    holm = bool(eprod["crps95_2026"][1] > 0 and eprod["rmse_2026"][1] > 0)
    holds = all(items.values())
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS de E contra P4 ≥ 1,0 % e IC > 0",
    "2_placebo": "2 E contra Ep com IC > 0",
    "3_years": "3 ganho > 0 em 2025 e em 2026",
    "4_rmse": "4 RMSE do q50 de E contra P4 ≥ 0",
    "5_vs_prod": "5 CRPS de E contra P ≥ 0",
    "6_cover": "6 cobertura 0,80 ± 0,03",
    "6_pit": "6 PIT não pior que P4 + 0,01",
    "7_control": "7 controle (Malhadinha, E contra P, limite inferior ≥ −0,5 %)",
    "8_equality": "8 igualdade (P = caches de produção)",
}


def _f(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def render(
    results: dict[str, Any],
    equality: dict[str, Any],
    v: dict[str, Any],
    meta: dict[str, Any],
    today: str,
) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/plants_ifs_ens.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G86), "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro "
        "(`tests/experiments/test_plants_ifs_ens.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        'As leituras que o texto deixou ao código estão em "Desvio do pré-registro".'
    )
    pts = "; ".join(
        f"{LABEL[s]} ({p['grid_lat']:.2f}, {p['grid_lon']:.2f}; {p['km']:.1f} km)"
        for s, p in meta["points"].items()
    )
    out += [
        "",
        f"Insumos: o IFS ENS da dynamical.org (`{ne.DATASET}`, snapshot(s) {', '.join(meta['snapshots'])}, lido em {', '.join(meta['read_dates'])}; "
        f"{meta['files']} corridas 00 UTC de {meta['first']} a {meta['last']}, 51 membros), pontos de grade {pts}; "
        "o quadro de produção das usinas (`plants_obs_wind.production_frame`, série do vintage `04d5e55`), os membros do cache de produção "
        "(`plants_obs_wind.cached_members`) e o calibrador `mondrian_median_aci` (aquecimento desde 2024-10-01, não pontuado). "
        f"Versões que geraram estes números: pandas {meta['versions']['pandas']}, numpy {meta['versions']['numpy']}, lightgbm {meta['versions']['lightgbm']}.",
        "",
        "### Verificações",
        "",
    ]
    for s in PLANTS:
        e, r = equality[s], results[s]
        nr = r["no_run_days"]
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão, as mesmas em todos os braços; "
            f"P contra o cache de produção: LightGBM |Δq50| máx. {e['lgbm']['max_abs']:.2e} ({e['lgbm']['missing']} faltantes), "
            f"semente {e['seed']['max_abs']:.2e} ({e['seed']['missing']} faltantes) → {'reproduz' if e['ok'] else 'NÃO reproduz'}; "
            f"dias sem corrida: {nr['window']} na janela, {nr['train']} no treino desde 2024-04-01; linhas com parte das colunas NaN: {nr['partial_rows']}."
        )
    out += [
        "",
        "### Braços (saída entregue; CRPS completo e RMSE da mediana da grade em MW)",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_ref (99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). "
        "Os braços `_L` são o LightGBM sozinho (viés de 14 dias e calibrador, sem a mistura), descritivos.",
        "",
    ]
    for s in PLANTS:
        out += [
            f"**{LABEL[s]}**",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, a in results[s]["arms"].items():
            out.append(
                f"| {k} | {a['crps']:.3f} | {a['rmse']:.3f} | {_f(a['p_le'])} | {_f(a['cover'])} | {_f(a['cover_grid'])} | {a['width']:.1f} | {_f(a['pit_dev'], 4)} |"
            )
        out += [
            "",
            "| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|",
        ]
        for n, c in results[s]["cmp"].items():
            out.append(
                f"| {n} | {pct(c['crps95'])} | {pct(c['crps95_2025'])} | {pct(c['crps95_2026'])} | {pct(c['rmse'])} | {pct(c['rmse_2025'])} | {pct(c['rmse_2026'])} |"
            )
        out.append("")
    c, m = results[CELL], results[CONTROL]
    out += [
        "### Portão G86",
        "",
        "| item | vale? |",
        "|---|---|",
        *[f"| {NAMES[k]} | {yes(b)} |" for k, b in v["items"].items()],
        "",
        f"- Cacimbas: E contra P4, CRPS completo {pct(c['cmp']['E vs P4']['crps95'])}; E contra Ep {pct(c['cmp']['E vs Ep']['crps95'])}; "
        f"E contra P {pct(c['cmp']['E vs P']['crps95'])}; RMSE do q50 de E contra P4 {pct(c['cmp']['E vs P4']['rmse'])}.",
        f"- Malhadinha (controle): E contra P, CRPS {pct(m['cmp']['E vs P']['crps95'])}, RMSE do q50 {pct(m['cmp']['E vs P']['rmse'])}.",
        "",
        f"**Resultado de G86:** **{'vale' if v['holds'] else 'não vale'}**"
        + (
            ": a variante é candidata a sombra na Cacimbas (nada é declarado por este estudo)."
            if v["holds"]
            else ": a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G86 {json.dumps(jsonable({'holds': v['holds'], 'items': v['items'], 'family': v['family']}), sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, Cacimbas, E contra P (a entrada pede G86 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0): "
        f"CRPS {pct(c['cmp']['E vs P']['crps95_2026'])}, RMSE {pct(c['cmp']['E vs P']['rmse_2026'])} → {'entraria' if v['family'] else 'não entra'} na família; m continua 11 até uma declaração do Tier 1.",
        "",
        "### Descritivas (não decidem)",
        "",
        "Cobertura do intervalo de 80 % entregue e P(y ≤ q50) por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):",
        "",
        "| usina | braço | cobertura | P(y ≤ q50) |",
        "|---|---|---|---|",
    ]
    for s in PLANTS:
        for k, b in results[s]["blocks"].items():
            out.append(
                f"| {LABEL[s]} | {k} | {' / '.join(_f(x) for x in b['cover'])} | {' / '.join(_f(x) for x in b['p_le'])} |"
            )
    out.append("")
    for s in PLANTS:
        r = results[s]
        cuts = ", ".join(_f(x, 2) for x in r["spread_cuts"])
        out.append(
            f"Ganho de E contra P4 por tercil da dispersão prevista, {LABEL[s]} (`ens_sd` médio do dia; cortes {cuts} m/s): "
            + "; ".join(
                f"{n} ({b['days']} dias) CRPS {pct(b['crps'])}, RMSE {pct(b['rmse'])}"
                for n, b in r["by_spread"].items()
            )
            + "."
        )
        out.append("")
        imp = ", ".join(
            f"`{k}` {100 * x:.1f} % (posição {r['importance_rank'][k]})"
            for k, x in r["importance"].items()
        )
        out.append(
            f"Importância (ganho somado nos três quantis) no último ajuste de E, {LABEL[s]} ({r['n_features']} colunas): {imp}."
        )
        out.append("")
        if r["vs_R"] is None:
            out.append(
                f"Contra a referência forte R da H57, {LABEL[s]}: sem R em cache para estas linhas."
            )
        else:
            out.append(
                f"Contra a referência forte R da H57, {LABEL[s]}: "
                + "; ".join(
                    f"{k} CRPS {pct(x['crps'])}, RMSE {pct(x['rmse'])}"
                    for k, x in r["vs_R"].items()
                )
                + "."
            )
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def load_runs() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw, meta = ne.load_raw(RUNS_DIR)
    listing = json.loads((RAW_DIR / "listing.json").read_text())
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    import lightgbm

    meta.update(
        points=listing["points"],
        first=str(inits[0].date()),
        last=str(inits[-1].date()),
        versions={
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "lightgbm": lightgbm.__version__,
        },
    )
    logger.info("versions %s", meta["versions"])
    return raw, meta


def run_plant(
    plant: Any, raw: pd.DataFrame, settings: Any, oni: Any
) -> tuple[dict, dict]:
    import plants_d1
    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    # item 8 first: P against the production caches; stop before any arm with the columns
    p_raw = walk_forward(frame, feats, plant, NWP_TRAIN_START)
    p = deliver_plant(p_raw, plant, members)
    eq = pw.reproduces_caches(plant, p)
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(
            f"{plant.id}: P does not reproduce the production caches: {eq}"
        )
    ens = plant_features(raw, frame, plant.id)
    raws = {"P": p_raw, **raw_arms(frame, feats, plant, ens, ("P4", "E", "Ep"))}
    delivered = deliver_all(raws, plant, members)
    spec = next(s for s in specs() if s.id == plant.id)
    return score(plant.id, spec, delivered, ens, raws["E"].attrs["model"]), eq


def offline() -> None:
    """Describe reads only local caches: the NWP loader refetches the current year from
    Open-Meteo otherwise (forbidden from this machine), so it is made cache-only, and
    every socket connect is refused (fail loud)."""
    import socket

    from data.sources import open_meteo as om

    def cache_only(location: Any, year: int, *, root: Path, **_: Any) -> pd.DataFrame:
        path = Path(root) / location.location_id / f"{year}.parquet"
        if not path.exists():
            raise SystemExit(f"no local NWP cache {path}: refusing to fetch")
        return om.read_parquet(path)

    om.load_or_fetch_year = cache_only

    def refuse(self: socket.socket, address: Any) -> None:
        raise SystemExit(f"network access refused (offline study): {address}")

    socket.socket.connect = refuse  # type: ignore[method-assign]


def describe() -> int:
    from operational_d1 import ONI_CACHE

    offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    raw, meta = load_runs()
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(plants[pid], raw, settings, oni)
        logger.info("%s done", pid)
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
    logger.info("G86: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("fetch", "describe"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "fetch":
        fetch()
        return 0
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
