#!/usr/bin/env python
"""H99a: the plants (Cacimbas; Malhadinha the control) with the IFS ENS member-by-member
power curve at the plant point and the mixture weight chosen before 2025.

Pre-registered in ``docs/results/plants_ens_mos.md`` (section "Pré-registro", sha256
``ee728403e4c8...c5288cb``, commit e8dcb5d, before any code). Development data only: the
gate G99 decides whether the variant becomes a shadow candidate, never a promotion.

Nothing of the sources is rewritten: H86's 4 moments (``plants_ifs_ens.plant_features``)
and H90's curve (``ne_ens_members.month_columns`` with one site, label y / capacity
clipped to [0, 1]); the production plant recipe (``plants_d1``) around them.

* the dilution of H86 (LightGBM alone +1.14 %, delivered +0.25 %) is met by the weight of
  the members ``w`` chosen on a fixed grid with the out-of-sample forecasts of issue
  days 2024-10-01..2024-12-31 only (mean pinball of q0.1/q0.5/q0.9 of the bias-corrected
  mixture), per plant and per arm, the same rule for the reference, the variant and the
  placebo;
* arms: P = production (w 0.8), P4w = no columns, trained from 2024-04-01, own w; EGw =
  P4w + 4 moments + 5 ``mos_*`` (the primary), EGwp = EGw with the 5 ``mos_*`` shuffled
  between issue days within the month, own w; descriptive P4 / EG (w 0.8) and P4_L /
  EG_L (the LightGBM alone).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 \\
        python scripts/experiments/plants_ens_mos.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import ne_ens_members as mos
import ne_ifs_ens as ne
import numpy as np
import pandas as pd
import plants_d1
import plants_ifs_ens as h86
import plants_obs_wind as pw
from algo_gate import jsonable, write_result
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    WARMUP_START,
    assert_nwp_complete,
    make_calibrator,
)
from pit_recal import compare, describe_arm, scored_rows
from sol_twostage import placebo_days

from data.operational import obs_cutoff
from evaluation.probabilistic import dense_walk_forward, pinball_by_level
from models import d1_ensemble as de
from models.d1 import D1QuantileModel

logger = logging.getLogger("plants_ens_mos")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_ens_mos.md"
OUT_DIR = ROOT / "data" / "processed" / "plants_ens_mos"
PREREG_SHA = "ee728403e4c8"

PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = "cacimbas", "malhadinha"
WINDOW = pw.WINDOW
ENS_START = h86.ENS_START
SELECT = (pd.Timestamp("2024-10-01"), pd.Timestamp("2024-12-31"))
W_GRID = tuple(round(0.1 * k, 1) for k in range(11))
W_PROD = de.BLEND_W
ENS_COLS = list(h86.COLS)
MOS_COLS = list(mos.MOS_COLS)
ALL_COLS = [*ENS_COLS, *MOS_COLS]
Q3 = de.Q3
TAUS = de.TAUS
GAIN_MIN = 0.01
COVER = (0.77, 0.83)
CONTROL_LO = -0.005
PIT_SLACK = 0.01
CURVE_MONOTONE = [1, 0]  # non-decreasing in the member's wind, free in the target hour
COMPARISONS = {
    "EGw vs P4w": ("EGw", "P4w"),
    "EGw vs EGwp": ("EGw", "EGwp"),
    "EGw vs P": ("EGw", "P"),
    "P4w vs P": ("P4w", "P"),
    "EG vs P4": ("EG", "P4"),
    "EGwp vs P4w": ("EGwp", "P4w"),
    "EG_L vs P4_L": ("EG_L", "P4_L"),
}


# --------------------------------------------------------------------------- #
# The 5 curve columns at the plant (H90's code, one site)
# --------------------------------------------------------------------------- #


@contextmanager
def one_site(site: str) -> Iterator[None]:
    """H76's reader and H90's curve with the plant point as the only site and the
    one-wind monotone constraint; the module globals are restored on exit."""
    params = {**mos.CURVE_PARAMS, "monotone_constraints": CURVE_MONOTONE}
    with (
        mock.patch.object(ne, "SITES", {site: None}),
        mock.patch.object(mos, "SITES", {site: None}),
        mock.patch.object(mos, "CURVE_PARAMS", params),
    ):
        yield


def plant_winds(raw: pd.DataFrame, frame: pd.DataFrame, site: str) -> np.ndarray:
    """``[row, 1, member]`` winds at the plant point (run of D, member by member)."""
    with one_site(site):
        return mos.member_winds(ne.member_speeds(raw), frame)


def curve_frame(frame: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """What the curve reads: ``y`` clipped to [0, capacity] and ``scale`` = capacity, so
    the label is y / capacity in [0, 1]."""
    out = frame[["issue_date", "hour", "target_time", "y"]].copy()
    out["y"] = out["y"].clip(0.0, capacity)
    out["scale"] = float(capacity)
    return out


def month_columns(
    frame: pd.DataFrame, wind: np.ndarray, month: pd.Timestamp, site: str, cap: float
) -> tuple[np.ndarray, dict[str, Any]]:
    with one_site(site):
        return mos.month_columns(curve_frame(frame, cap), wind, month)


# --------------------------------------------------------------------------- #
# LightGBM arms
# --------------------------------------------------------------------------- #


def mos_walk_forward(
    fe: pd.DataFrame,
    feats: list[str],
    plant: Any,
    wind: np.ndarray,
    arms: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[dict[str, Any]]]:
    """``plants_obs_wind.walk_forward`` (monthly refit, the plant recipe, early stopping,
    no target after the month's cut, training from 2024-04-01) for the arms with the
    month-specific ``mos_*`` (EGp: shuffled by ``placebo_days``)."""
    rec = plants_d1.recipe(plant)
    full = [*feats, *ALL_COLS]
    out: dict[str, list[pd.DataFrame]] = {a: [] for a in arms}
    models: dict[str, Any] = {}
    scored = pd.DataFrame(np.nan, index=fe.index, columns=MOS_COLS)
    diags = []
    last = fe["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last, freq="MS"):
        is_test = fe["issue_date"].dt.to_period("M") == month.to_period("M")
        if not is_test.any():
            continue
        cols, diag = month_columns(fe, wind, month, plant.id, plant.capacity_mw)
        diags.append(diag)
        fm = fe.copy()
        fm[MOS_COLS] = cols
        scored.loc[is_test] = cols[is_test.to_numpy()]
        for a in arms:
            data = placebo_days(fm, MOS_COLS) if a == "EGp" else fm
            train = data[
                (data["issue_date"] >= ENS_START)
                & (data["target_time"] <= obs_cutoff(month))
            ]
            assert_nwp_complete(train, feats)
            model = D1QuantileModel(full, params=rec["params"]).fit(
                train, early_stopping=rec["early_stopping"]
            )
            test = data[is_test]
            out[a].append(pd.concat([test, model.predict(test)], axis=1))
            models[a] = model
    res = {a: pd.concat(v) for a, v in out.items()}
    for a in res:
        res[a].attrs["model"] = models[a]
    return res, scored, diags


def raw_arms(
    frame: pd.DataFrame,
    feats: list[str],
    plant: Any,
    raw: pd.DataFrame,
    arms: Sequence[str] = ("P", "P4", "EG", "EGp"),
) -> dict[str, Any]:
    """The LightGBM walk-forward of each arm (before bias and mixture), the frame with
    the 9 columns (``mos_*`` of each row's scored month) and the curve diagnostics."""
    ens = h86.plant_features(raw, frame, plant.id)
    fe = h86.attach(frame, ens)
    out: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        out["P"] = h86.walk_forward(frame, feats, plant, NWP_TRAIN_START)
    if "P4" in arms:
        out["P4"] = h86.walk_forward(frame, feats, plant, ENS_START)
    wanted = [a for a in ("EG", "EGp") if a in arms]
    scored = pd.DataFrame(np.nan, index=fe.index, columns=MOS_COLS)
    diags: list[dict[str, Any]] = []
    if wanted:
        wind = plant_winds(raw, frame, plant.id)
        got, scored, diags = mos_walk_forward(fe, feats, plant, wind, wanted)
        out.update(got)
    return {
        "raw": out,
        "fe": pd.concat([fe, scored], axis=1),
        "ens": ens,
        "diags": diags,
    }


# --------------------------------------------------------------------------- #
# Mixture with the members' weight w, the choice of w, delivery
# --------------------------------------------------------------------------- #


def mix(
    plant: Any,
    final: pd.DataFrame,
    members: Mapping[str, pd.DataFrame],
    bias: dict | None,
    w: float,
) -> pd.DataFrame:
    """``plants_d1.mix_with_members`` (each member bias-corrected like the LightGBM, rows
    mixed with the members they have) with the weight of the members' mean ``w``."""
    meta = final[["issue_date", "hour", "target_time", "y"]]
    corrected = {
        n: plants_d1.apply_bias(
            plant, pd.concat([meta, r.reindex(final.index)], axis=1), bias
        ).reindex(final.index)
        for n, r in members.items()
    }
    out = final.copy()
    out[Q3] = de.mix_rows(
        final[Q3].to_numpy(float),
        {n: c[Q3].to_numpy(float) for n, c in corrected.items()},
        w,
    )
    return out


def choose_w(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    """The registered rule: the w of ``W_GRID`` with the lowest mean pinball of q0.1 /
    q0.5 / q0.9 of the bias-corrected mixture over the hours with y of the issue days in
    ``SELECT``; ties -> closest to the production 0.8, then the smaller."""
    bias = plants_d1.recipe(plant)["bias"]
    final = plants_d1.apply_bias(plant, raw, bias)
    day = final["issue_date"]
    sel = ((day >= SELECT[0]) & (day <= SELECT[1]) & final["y"].notna()).to_numpy()
    loss = {}
    for w in W_GRID:
        q = mix(plant, final, members, bias, w)[Q3].to_numpy(float)[sel]
        y = final["y"].to_numpy(float)[sel]
        fin = np.isfinite(q).all(axis=1)
        loss[w] = float(np.mean(pinball_by_level(y[fin], q[fin], TAUS)))
    best = min(loss.values())
    ties = [w for w, v in loss.items() if v == best]
    chosen = sorted(ties, key=lambda w: (round(abs(w - W_PROD), 6), w))[0]
    return {"w": chosen, "loss": loss, "hours": int(sel.sum())}


def deliver(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame], w: float
) -> pd.DataFrame:
    """LightGBM -> 14-day bias -> mixture with weight w -> production calibrator ->
    [0, capacity] (``recency_weights.deliver_plant`` with the weight as a parameter)."""
    bias = plants_d1.recipe(plant)["bias"]
    final = mix(plant, plants_d1.apply_bias(plant, raw, bias), members, bias, w)
    out, grid, _ = dense_walk_forward(final, make_calibrator(CALIBRATOR[plant.tech]))
    cap = plant.capacity_mw
    res = final[["issue_date", "hour", "target_time", "y", *Q3]].copy()
    res["clearsky_ghi"] = np.nan
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {"dense": grid.reindex(res.index).to_numpy(), "raw": raw}
    return res


def deliver_all(
    raws: dict[str, pd.DataFrame], plant: Any, members: Mapping[str, pd.DataFrame]
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Every delivered arm and the weight chosen for P4w, EGw and EGwp."""
    source = {"P4w": "P4", "EGw": "EG", "EGwp": "EGp"}
    chosen = {
        k: choose_w(raws[r], plant, members) for k, r in source.items() if r in raws
    }
    plan = {k: (k, W_PROD) for k in ("P", "P4", "EG") if k in raws}
    plan.update({k: (source[k], c["w"]) for k, c in chosen.items()})
    out = {k: deliver(raws[r], plant, members, w) for k, (r, w) in plan.items()}
    for k in ("P4", "EG"):
        if k in raws:
            out[f"{k}_L"] = deliver(raws[k], plant, {}, W_PROD)
    return out, chosen


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def score(delivered: dict[str, pd.DataFrame], spec: Any) -> dict[str, Any]:
    rows = delivered["P"][["issue_date", "hour", "target_time", "y"]].assign(
        clearsky_ghi=np.nan
    )
    for v in delivered.values():
        assert v.index.equals(rows.index)
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in delivered}
    return {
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
        "cmp": {
            n: compare(d[a], d[b])
            for n, (a, b) in COMPARISONS.items()
            if a in d and b in d
        },
    }


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G99 items 1-8: the Cacimbas cell, the Malhadinha control, equality."""
    c = results[CELL]
    e4, ep, eprod = (c["cmp"][k] for k in ("EGw vs P4w", "EGw vs EGwp", "EGw vs P"))
    m = results[CONTROL]["cmp"]["EGw vs P"]
    arm = c["arms"]["EGw"]
    items = {
        "1_crps": bool(e4["crps95"][0] >= GAIN_MIN and e4["crps95"][1] > 0),
        "2_placebo": bool(ep["crps95"][1] > 0),
        "3_vs_prod": bool(eprod["crps95"][1] > 0),
        "4_years": bool(e4["crps95_2025"][0] > 0 and e4["crps95_2026"][0] >= 0),
        "5_rmse": bool(e4["rmse"][0] >= 0 and eprod["rmse"][0] >= 0),
        "6_calib": bool(
            COVER[0] <= arm["cover"] <= COVER[1]
            and arm["pit_dev"] <= c["arms"]["P"]["pit_dev"] + PIT_SLACK
        ),
        "7_control": bool(
            m["crps95"][0] >= 0
            and m["rmse"][0] >= 0
            and m["crps95"][1] >= CONTROL_LO
            and m["rmse"][1] >= CONTROL_LO
        ),
        "8_equality": bool(all(v["ok"] for v in equality.values())),
    }
    holds = all(items.values())
    holm = bool(eprod["crps95_2026"][1] > 0 and eprod["rmse_2026"][1] > 0)
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


def importance(model: Any) -> dict[str, Any]:
    gain: dict[str, float] = {}
    for m in model._models.values():
        b = m.booster_
        for f, g in zip(b.feature_name(), b.feature_importance("gain"), strict=True):
            gain[f] = gain.get(f, 0.0) + float(g)
    total = sum(gain.values()) or 1.0
    rank = sorted(gain, key=gain.get, reverse=True)
    return {
        "share": {c: gain.get(c, 0.0) / total for c in ALL_COLS},
        "rank": {c: rank.index(c) + 1 if c in rank else None for c in ALL_COLS},
        "n": len(gain),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


ITEMS = {
    "1_crps": "1 CRPS de EGw contra P4w ≥ 1,0 % e IC > 0 (Cacimbas)",
    "2_placebo": "2 EGw contra EGwp com IC > 0",
    "3_vs_prod": "3 EGw contra P com IC > 0",
    "4_years": "4 contra P4w > 0 em 2025 e ≥ 0 em 2026",
    "5_rmse": "5 RMSE do q50 contra P4w e contra P ≥ 0",
    "6_calib": "6 cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01",
    "7_control": "7 controle Malhadinha (EGw contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE)",
    "8_equality": "8 igualdade (P = caches de produção)",
}
ARM_ORDER = ("P", "P4w", "EGw", "EGwp", "P4", "EG", "P4_L", "EG_L")


def render(results: dict, equality: dict, verdict: dict, meta: dict, today: str) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plants_ens_mos.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G99), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_plants_ens_mos.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        f"Insumos: o IFS ENS de `data/raw/ifs_ens_plants/runs/` (H86; snapshot(s) {', '.join(meta['snapshots'])}, {meta['files']} "
        f"corridas 00 UTC de {meta['first']} a {meta['last']}), o quadro de produção das usinas (`plants_obs_wind.production_frame`), "
        "os membros do cache de produção (`plants_obs_wind.cached_members`) e o calibrador `mondrian_median_aci`. Versões: "
        + ", ".join(f"{k} {v}" for k, v in meta["versions"].items())
        + ".",
        "",
        "### Verificações e pesos escolhidos",
        "",
    ]
    for pid in PLANTS:
        r, eq = results[pid], equality[pid]
        lines.append(
            f"- {pid.capitalize()}: {r['n_rows']} horas pontuadas em {r['n_days']} dias, as mesmas em todos os braços; P contra os "
            f"caches de produção → {'reproduz' if eq['ok'] else '**defeito**'} ({json.dumps({k: v for k, v in eq.items() if k != 'ok'}, default=float)}). "
            "Pesos dos membros escolhidos em 2024-10..12 ("
            + "; ".join(
                f"{k} w = {c['w']:.1f} ({c['hours']} horas; pinball em w = 0,8: {c['loss'][W_PROD]:.4f}, no escolhido: {c['loss'][c['w']]:.4f})"
                for k, c in r["w"].items()
            )
            + ")."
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
        imp, cl = r["importance"], r["curve_last"]
        lines += [
            "",
            f"Importância no último ajuste de EGw ({imp['n']} colunas): "
            + ", ".join(
                f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
                for c in ALL_COLS
            )
            + f". Curva do último mês ({cl.get('month', '—')}): RMSE de `mos_mean` contra y/capacidade dentro da amostra "
            f"{cl.get('rmse_in', float('nan')):.4f}, fora da dobra {cl.get('rmse_oof', float('nan')):.4f}.",
        ]
    lines += ["", "### Portão G99", "", "| item | vale? |", "|---|---|"]
    lines += [f"| {ITEMS[k]} | {_yes(v)} |" for k, v in verdict["items"].items()]
    lines += [
        "",
        "**Resultado de G99:** "
        + (
            "**vale**: a variante EGw é **candidata a sombra** na Cacimbas (nada é declarado por este estudo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G99 {json.dumps(verdict, sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte 2026, Cacimbas, EGw contra P: CRPS {_pct(results[CELL]['cmp']['EGw vs P']['crps95_2026'])}, RMSE "
        f"{_pct(results[CELL]['cmp']['EGw vs P']['rmse_2026'])} → "
        + ("entraria na família." if verdict["family"] else "não entra na família."),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def run_plant(
    plant: Any, raw: pd.DataFrame, settings: Any, oni: Any
) -> tuple[dict, dict]:
    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    p_raw = h86.walk_forward(frame, feats, plant, NWP_TRAIN_START)
    eq = pw.reproduces_caches(plant, deliver(p_raw, plant, members, W_PROD))
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(
            f"{plant.id}: P does not reproduce the production caches: {eq}"
        )
    arms = raw_arms(frame, feats, plant, raw, ("P4", "EG", "EGp"))
    raws = {"P": p_raw, **arms["raw"]}
    delivered, chosen = deliver_all(raws, plant, members)
    spec = next(s for s in specs() if s.id == plant.id)
    res = score(delivered, spec)
    res["w"] = chosen
    res["importance"] = importance(raws["EG"].attrs["model"])
    res["curve_last"] = arms["diags"][-1] if arms["diags"] else {}
    return res, eq


def describe() -> int:
    from operational_d1 import ONI_CACHE

    h86.offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    raw, meta = h86.load_runs()
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(plants[pid], raw, settings, oni)
        logger.info("%s done: %s", pid, results[pid]["w"])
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
    logger.info("G99: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
