#!/usr/bin/env python
"""H88a: the leaf-weight conditional CDF (Meinshausen 2006 QRF on the trees of the
production q0.5 LightGBM) as the shape of the 99 delivered levels.

Pre-registered in ``docs/results/leaf_cdf.md`` (section "Pré-registro", committed alone
before any code). Development data only: the gate G88 decides whether the leaf shape
becomes a candidate shadow, never a promotion.

    PYTHONPATH=src:scripts nice -n 15 python scripts/experiments/leaf_cdf.py --stage describe

For a row x and the month's model, ``w_i(x) = (1/T) sum_t 1{leaf_t(i) = leaf_t(x)} /
#leaf_t(x)`` over the model's own training rows (``target_time <= obs_cutoff``), and
``Q_tau(x) = scale(x) * min{Z_(k) : cumsum w >= tau - 1e-9}`` with ``Z = y / scale``.
Nothing in ``src/`` changes; no model is trained beyond production's. Only local caches:
the NWP loader is patched to read its cache and every socket connect is refused.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from algo_gate import (
    CELLS,
    CONTROL,
    CONTROL_MIN,
    COVER,
    GAIN_MIN,
    LABEL,
    WINDOW,
    jsonable,
    num,
    pct,
    pt,
    write_result,
    yes,
)
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    WARMUP_START,
    assert_nwp_complete,
    make_calibrator,
)
from pit_recal import compare, describe_arm, scored_rows
from recency_weights import equality_ne, month_seed

from data.operational import obs_cutoff
from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    dense_walk_forward,
)
from models.d1 import D1QuantileModel, _design

logger = logging.getLogger("leaf_cdf")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "leaf_cdf.md"
OUT_DIR = ROOT / "data" / "processed" / "leaf_cdf"
PREREG_SHA = "c68b50b4f1c5"
SERIES = (*CELLS, CONTROL)
TOL = 1e-9  # recipe item 4: absorbs the floating-point error of the cumulative weight
Q10, Q50, Q90 = 9, 49, 89  # grid columns of the 0.1, 0.5 and 0.9 levels
Q = ["q0.1", "q0.5", "q0.9"]
NE_ARMS = ("P", "L", "Lp", "La", "Lm", "L0")
PLANT_ARMS = ("P", "L", "Lp", "Pc")
TIME_MAX = 60.0  # gate item 8, seconds per issue (with the training part)
CHUNK = 256  # test rows per weight block (memory: CHUNK x n_train floats)


# --------------------------------------------------------------------------- #
# The leaf weights and the weighted quantiles (recipe items 3 and 4)
# --------------------------------------------------------------------------- #


def leaf_index(train_leaves: np.ndarray) -> Any:
    """The training side of the weights, built once per model: returns
    ``weights(test_leaves) -> (m, n)``, the Meinshausen weights (per tree, 1 / number
    of training rows in the test row's leaf on those rows, averaged over the trees
    whose leaf holds any training row; rows sum to 1)."""
    from scipy import sparse

    train = np.asarray(train_leaves, np.int64)
    n, n_trees = train.shape
    width = train.max(axis=0) + 1
    offset = np.concatenate([[0], np.cumsum(width)[:-1]])
    g_train = train + offset
    total = int(width.sum())
    counts = np.bincount(g_train.ravel(), minlength=total)
    b_t = sparse.csr_matrix(
        (np.ones(n * n_trees), (g_train.ravel(), np.repeat(np.arange(n), n_trees))),
        shape=(total, n),
    )

    def weights(test_leaves: np.ndarray) -> np.ndarray:
        test = np.asarray(test_leaves, np.int64)
        known = test < width  # a leaf index the training rows never reach
        g_test = np.where(known, test + offset, 0)
        c = np.where(known, counts[g_test], 0)
        valid = c > 0
        n_valid = valid.sum(axis=1)
        if (n_valid == 0).any():
            raise ValueError("a test row shares no leaf with the training rows")
        value = 1.0 / c[valid] / np.broadcast_to(n_valid[:, None], c.shape)[valid]
        a = sparse.csr_matrix(
            (value, (np.nonzero(valid)[0], g_test[valid])),
            shape=(test.shape[0], total),
        )
        return np.asarray((a @ b_t).toarray())

    return weights


def leaf_weights(train_leaves: np.ndarray, test_leaves: np.ndarray) -> np.ndarray:
    """``(m, n)`` Meinshausen weights (``leaf_index`` in one call)."""
    return leaf_index(train_leaves)(test_leaves)


def weighted_quantiles(
    z: np.ndarray, weights: np.ndarray, levels: np.ndarray = DENSE_LEVELS
) -> np.ndarray:
    """``Q_tau = min{Z_(k) : sum_{j<=k} w_(j) >= tau - TOL}`` per row (step function,
    no interpolation), ``(m, len(levels))``."""
    z = np.asarray(z, float)
    order = np.argsort(z, kind="stable")
    zs = z[order]
    cum = np.cumsum(np.asarray(weights, float)[:, order], axis=1)
    target = np.asarray(levels, float) - TOL
    idx = np.vstack([np.searchsorted(row, target, side="left") for row in cum])
    return zs[np.minimum(idx, len(zs) - 1)]


def usable_rows(train: pd.DataFrame) -> pd.DataFrame:
    """The rows ``D1QuantileModel.fit`` fits on (y observed, scale > 0)."""
    return train[train["y"].notna() & (train["scale"] > 0)]


def leaf_quantiles(
    model: D1QuantileModel, train: pd.DataFrame, test: pd.DataFrame
) -> np.ndarray:
    """The leaf CDF of every ``test`` row in MW, ``(m, 99)``: the q0.5 booster's
    leaves over the model's training rows, ``Z = y / scale``, times the row's scale,
    floored at 0."""
    booster = model._models[0.5]
    usable = usable_rows(train)
    z = (usable["y"] / usable["scale"]).to_numpy(float)
    lt = booster.predict(_design(usable, model.features), pred_leaf=True)
    le = booster.predict(_design(test, model.features), pred_leaf=True)
    weights = leaf_index(lt)
    out = np.vstack(
        [
            weighted_quantiles(z, weights(le[i : i + CHUNK]))
            for i in range(0, len(test), CHUNK)
        ]
    )
    return np.maximum(out * test["scale"].to_numpy(float)[:, None], 0.0)


def derangement(issue_date: pd.Series, hour: pd.Series) -> np.ndarray:
    """Positions of the placebo's donor rows: within each (month, hour) group the
    positions shuffled with the month's seed and each sent to the next one (a cycle,
    no fixed point in a group of 2 or more rows)."""
    month = pd.DatetimeIndex(issue_date).to_period("M")
    hours = np.asarray(hour, int)
    donor = np.arange(len(hours))
    for period in np.unique(month):
        rng = np.random.default_rng(month_seed(period.to_timestamp()))
        in_month = month == period
        for h in np.unique(hours[in_month]):
            pos = np.flatnonzero(in_month & (hours == h))
            perm = rng.permutation(pos)
            donor[perm] = np.roll(perm, -1)
    return donor


# --------------------------------------------------------------------------- #
# Walk-forward: production's models, plus the leaf CDF of the test rows
# --------------------------------------------------------------------------- #


def walk_forward(
    frame: pd.DataFrame,
    feats: list[str],
    *,
    params: dict | None = None,
    early_stopping: dict[str, int] | None = None,
    checked: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """``operational_d1.walk_forward`` (NE) / ``plants_obs_wind.walk_forward`` (plants,
    with ``params``, ``early_stopping`` and the NWP-gap check on ``checked``): the raw
    test rows bit for bit, and the leaf CDF of the same rows, in the same order."""
    out, leaves = [], []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        assert_nwp_complete(train, checked or feats)
        model = D1QuantileModel(feats, params=params).fit(
            train, early_stopping=early_stopping
        )
        out.append(pd.concat([test, model.predict(test)], axis=1))
        leaves.append(leaf_quantiles(model, train, test))
        logger.info("  %s: %d rows", month.date(), len(test))
    return pd.concat(out), np.vstack(leaves)


# --------------------------------------------------------------------------- #
# Delivery of the arms
# --------------------------------------------------------------------------- #


def with_leaf_anchors(raw: pd.DataFrame, leaf: np.ndarray) -> pd.DataFrame:
    """The raw frame with the leaf CDF's 0.1 / 0.5 / 0.9 levels as q0.1/q0.5/q0.9."""
    out = raw.copy()
    for col, j in zip(Q, (Q10, Q50, Q90), strict=True):
        out[col] = leaf[:, j]
    return out


def deliver_ne(
    raw: pd.DataFrame, leaf: np.ndarray, capacity: pd.Series, tech: str
) -> dict[str, dict[str, Any]]:
    """Every NE arm: ``{arm: {"grid": (n, 99), "conf": DataFrame | None}}``, the
    production order (calibrator on the arm's own residuals, aligned grid from the
    unclipped interval, then grid, median and interval clipped to [0, SIGA capacity])."""
    cap = raw["issue_date"].map(capacity).to_numpy(float)
    calib = lambda: make_calibrator(CALIBRATOR[tech])  # noqa: E731
    conf_p, grid_p, _ = dense_walk_forward(raw, calib())
    raw_l = with_leaf_anchors(raw, leaf)
    conf_l, grid_lm, _ = dense_walk_forward(raw_l, calib())
    med_p, med_l = raw["q0.5"].to_numpy(float), raw_l["q0.5"].to_numpy(float)
    lo_p, hi_p = conf_p["conf_lo"].to_numpy(float), conf_p["conf_hi"].to_numpy(float)
    lo_l, hi_l = conf_l["conf_lo"].to_numpy(float), conf_l["conf_hi"].to_numpy(float)
    donor = derangement(raw["issue_date"], raw["hour"])
    grids = {
        "P": grid_p.to_numpy(float),
        "L": aligned_quantiles(med_l, leaf, lo_l, hi_l),
        "Lp": aligned_quantiles(med_l, leaf[donor], lo_l, hi_l),
        "La": aligned_quantiles(med_p, leaf, lo_p, hi_p),
        "Lm": grid_lm.to_numpy(float),
        "L0": leaf,
    }

    def clip_conf(lo: np.ndarray, hi: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {"conf_lo": np.clip(lo, 0.0, cap), "conf_hi": np.clip(hi, 0.0, cap)},
            index=raw.index,
        )

    confs = {"P": clip_conf(lo_p, hi_p), "La": clip_conf(lo_p, hi_p)}
    for k in ("L", "Lp", "Lm"):
        confs[k] = clip_conf(lo_l, hi_l)
    return {
        k: {"grid": np.clip(g, 0.0, cap[:, None]), "conf": confs.get(k)}
        for k, g in grids.items()
    }


def deliver_plant(
    raw: pd.DataFrame, leaf: np.ndarray, plant: Any, members: dict[str, pd.DataFrame]
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """P as production delivers it (``recency_weights.deliver_plant``: 14-day bias,
    mixture with the cached members, production calibrator), and L / Lp = the leaf
    shape aligned to P's own grid anchors (median, 0.1 and 0.9 levels), clipped to
    [0, capacity]; Pc = P's grid clipped to [0, capacity] (descriptive)."""
    import recency_weights as rw

    p = rw.deliver_plant(raw, plant, members)
    grid_p = p.attrs["dense"]
    leaf_r = pd.DataFrame(leaf, index=raw.index).reindex(p.index).to_numpy(float)
    donor = derangement(p["issue_date"], p["hour"])
    anchors = (grid_p[:, Q50], grid_p[:, Q10], grid_p[:, Q90])
    cap = plant.capacity_mw
    conf = p[["conf_lo", "conf_hi"]]
    arms = {
        "P": {"grid": grid_p, "conf": conf},
        "L": {
            "grid": np.clip(
                aligned_quantiles(anchors[0], leaf_r, *anchors[1:]), 0, cap
            ),
            "conf": conf,
        },
        "Lp": {
            "grid": np.clip(
                aligned_quantiles(anchors[0], leaf_r[donor], *anchors[1:]), 0, cap
            ),
            "conf": conf,
        },
        "Pc": {"grid": np.clip(grid_p, 0, cap), "conf": conf},
    }
    return arms, p


# --------------------------------------------------------------------------- #
# Offline guard
# --------------------------------------------------------------------------- #


def offline() -> None:
    """Read the NWP caches as they are (the loader refetches the current year from
    Open-Meteo otherwise) and refuse every network connection: fail loud."""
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


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def emission_time(
    frame: pd.DataFrame,
    feats: list[str],
    *,
    params: dict | None = None,
    early_stopping: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Item 8: wall time of one issue's leaf CDF with the last month's model (pred_leaf
    on the training rows + on the 24 rows + weights + 99 quantiles), median over the 5
    last issue days of the window; also without the training part, and the mean
    effective sample size ``1 / sum w^2`` of those rows."""
    day_max = min(frame["issue_date"].max(), WINDOW[1])
    month = day_max.to_period("M").to_timestamp()
    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    model = D1QuantileModel(feats, params=params).fit(
        train, early_stopping=early_stopping
    )
    booster = model._models[0.5]
    usable = usable_rows(train)
    z = (usable["y"] / usable["scale"]).to_numpy(float)
    days = sorted(frame.loc[frame["issue_date"] <= day_max, "issue_date"].unique())[-5:]
    full, test_only, ess = [], [], []
    for day in days:
        rows = frame[frame["issue_date"] == day]
        t0 = time.perf_counter()
        lt = booster.predict(_design(usable, feats), pred_leaf=True)
        t1 = time.perf_counter()
        le = booster.predict(_design(rows, feats), pred_leaf=True)
        w = leaf_index(lt)(le)
        weighted_quantiles(z, w)
        t2 = time.perf_counter()
        full.append(t2 - t0)
        test_only.append(t2 - t1)
        ess.append(float(np.mean(1.0 / (w**2).sum(axis=1))))
    return {
        "seconds": float(np.median(full)),
        "seconds_test_only": float(np.median(test_only)),
        "n_train": int(len(usable)),
        "n_trees": int(booster.booster_.num_trees()),
        "ess": float(np.mean(ess)),
        "loadavg": [round(v, 2) for v in os.getloadavg()],
    }


def run_ne(series_id: str) -> dict[str, Any]:
    from eval_report import specs
    from recency_weights import ne_world

    tech = "sol" if series_id == "ne_sol" else "eol"
    world = ne_world(tech)
    cache = pd.read_parquet(
        ROOT / "data" / "processed" / f"operational_d1_preds_{tech}_b_mnwp.parquet"
    )
    # the production cache ends at its own last issue day: cut there (the month's
    # models and the earlier intervals never see the later rows)
    frame = world["frame"]
    frame = frame[frame["issue_date"] <= cache["issue_date"].max()]
    feats = world["feats"]
    raw, leaf = walk_forward(frame, feats)
    arms = deliver_ne(raw, leaf, world["capacity"], tech)
    eq = {"P_vs_cache": equality_ne(raw, tech)}
    eq["ok"] = eq["P_vs_cache"]["ok"]
    spec = next(s for s in specs() if s.id == series_id)
    timing = emission_time(frame, feats)
    return finish(series_id, spec, raw, arms, eq, timing, NE_ARMS)


def run_plant(plant_id: str) -> dict[str, Any]:
    import plants_d1
    import plants_obs_wind as pw
    from eval_report import specs
    from operational_d1 import ONI_CACHE

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    plant = plants[plant_id]
    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    oni = fetch_oni(cache_path=ONI_CACHE)
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    rec = plants_d1.recipe(plant)
    checked = [f for f in feats if f not in pw.OBS_COLS]
    raw, leaf = walk_forward(
        frame,
        feats,
        params=rec["params"],
        early_stopping=rec["early_stopping"],
        checked=checked,
    )
    arms, p = deliver_plant(raw, leaf, plant, members)
    eq = {"P_vs_cache": pw.reproduces_caches(plant, p)}
    eq["ok"] = bool(eq["P_vs_cache"]["ok"])
    spec = next(s for s in specs() if s.id == plant_id)
    timing = emission_time(
        frame, feats, params=rec["params"], early_stopping=rec["early_stopping"]
    )
    rows = p[["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    return finish(plant_id, spec, rows, arms, eq, timing, PLANT_ARMS)


def finish(
    series_id: str,
    spec: Any,
    rows: pd.DataFrame,
    arms: dict[str, dict[str, Any]],
    eq: dict[str, Any],
    timing: dict[str, Any],
    names: tuple[str, ...],
) -> dict[str, Any]:
    rows = rows[["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: arms[k]["grid"] for k in names}
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: arms[k]["conf"] for k in names if arms[k]["conf"] is not None},
    }
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in names}
    pairs = [("L", "P"), ("L", "Lp"), ("Lp", "P")]
    if "La" in names:
        pairs += [("La", "P"), ("Lm", "P"), ("L0", "P"), ("L", "La"), ("L", "Lm")]
    else:
        pairs += [("L", "Pc"), ("Pc", "P")]
    cmp = {f"{a} vs {b}": compare(d[a], d[b]) for a, b in pairs}
    res: dict[str, Any] = {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "equality": eq,
        "timing": timing,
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
    }
    if series_id == CONTROL:
        c = cmp["L vs P"]["crps95"]
        res["control"] = {
            "point": c[0],
            "ci95": c[1:],
            "holds": bool(c[0] >= CONTROL_MIN and c[2] > 0),
        }
    else:
        res["gate"] = gate_cell(d, cmp, bool(eq["ok"]), timing["seconds"])
    return res


def gate_cell(
    d: dict[str, Any], cmp: dict[str, Any], eq_ok: bool, seconds: float
) -> dict[str, Any]:
    c = cmp["L vs P"]
    items = {
        "1_crps": bool(c["crps"][0] >= GAIN_MIN and c["crps"][1] > 0),
        "2_placebo": bool(cmp["L vs Lp"]["crps"][1] > 0),
        "3_years": bool(c["crps_2025"][0] > 0 and c["crps_2026"][0] > 0),
        "4_rmse": bool(c["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= d["L"]["cover"] <= COVER[1]),
        "5_pit": bool(d["L"]["pit_dev"] <= d["P"]["pit_dev"] + 0.01),
        "7_equality": eq_ok,
        "8_cost": bool(seconds <= TIME_MAX),
    }
    return {"items": items, "holds_cell": all(items.values())}


def verdict(results: dict[str, Any]) -> dict[str, Any]:
    control = results[CONTROL]["control"]["holds"]
    cells = {s: bool(control and results[s]["gate"]["holds_cell"]) for s in CELLS}
    return {"control_holds": control, "cells": cells, "any": any(cells.values())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS de L contra P ≥ 1,0 % e IC > 0",
    "2_placebo": "2 L contra Lp com IC > 0",
    "3_years": "3 ganho > 0 em 2025 e 2026",
    "4_rmse": "4 RMSE do q50 ≥ 0",
    "5_cover": "5 cobertura 0,80 ± 0,03",
    "5_pit": "5 PIT não pior que P + 0,01",
    "7_equality": "7 P reproduz os caches",
    "8_cost": "8 tempo por emissão ≤ 60 s",
}


def _equality_text(e: dict[str, Any]) -> str:
    pc = e["P_vs_cache"]
    if "rows" in pc:
        return f"{pc['rows']} linhas, {pc['missing']} faltantes, max |Δ| = {pc['max_abs']:.2e}"
    return ", ".join(
        f"{k}: {x['max_abs']:.2e} (faltantes {x['missing']})"
        for k, x in pc.items()
        if isinstance(x, dict)
    )


def render(results: dict[str, Any], v: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/leaf_cdf.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a forma por folhas vira candidata a sombra "
        "(portão G88), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_leaf_cdf.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        'As leituras que o texto deixou ao código estão em "Desvio do pré-registro".'
    )
    out += ["", "### Verificações e custo", ""]
    for s in SERIES:
        r = results[s]
        t = r["timing"]
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; P contra o cache de produção: {_equality_text(r['equality'])}. "
            f"Tempo por emissão (modelo de 2026-10, {t['n_train']} linhas de treino, {t['n_trees']} árvores): {t['seconds']:.2f} s com o `pred_leaf` do treino, "
            f"{t['seconds_test_only']:.3f} s só com as 24 linhas (folhas do treino guardadas); amostra efetiva média {t['ess']:.0f} linhas; load average {t['loadavg']}."
        )
    out += [
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n, a in r["arms"].items():
            crps = f"{a['crps']:.1f}" if a["crps"] >= 10 else f"{a['crps']:.3f}"
            rmse_ = f"{a['rmse']:.1f}" if a["rmse"] >= 10 else f"{a['rmse']:.3f}"
            out.append(
                f"| {n} | {crps} | {rmse_} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.1f} | {num(a['pit_dev'], 4)} |"
            )
        out.append("")
    out += [
        "### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE do q50 (IC 95 %)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for label, c in r["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps'])} | {pct(c['crps95'])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pt(c['rmse_2026'][0])} |"
            )
        out.append("")
    out += [
        "### Portão G88",
        "",
        "| item | " + " | ".join(LABEL[s] for s in CELLS) + " |",
        "|---|" + "---|" * len(CELLS),
    ]
    for key, label in NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(results[s]["gate"]["items"][key]) for s in CELLS)
            + " |"
        )
    ctl = results[CONTROL]["control"]
    out.append(
        f"| 6 controle (Malhadinha: L contra P {pt(ctl['point'])}, IC 95 % [{pt(ctl['ci95'][0])}; {pt(ctl['ci95'][1])}]) | "
        + " | ".join(yes(v["control_holds"]) for _ in CELLS)
        + " |"
    )
    out.append("")
    for s in CELLS:
        c = results[s]["cmp"]["L vs P"]
        out.append(
            f"- {LABEL[s]}: L contra P, CRPS {pct(c['crps'])}; **G88 {yes(v['cells'][s])}**."
        )
    out.append("")
    if v["any"]:
        held = ", ".join(LABEL[s] for s in CELLS if v["cells"][s])
        out.append(
            f"**Resultado de G88:** **vale** em {held}: a forma por folhas da célula é **candidata a sombra** (rótulo máximo; nada declarado). Nas demais, fica descritiva."
        )
    else:
        out.append(
            "**Resultado de G88:** **não vale** em nenhuma célula: a forma por folhas fica **descritiva**, nada é emitido nem declarado."
        )
    out += [
        "",
        f"<!-- G88 {json.dumps(jsonable({'holds': v['any'], 'cells': v['cells'], 'control': v['control_holds']}), sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, L contra P (a entrada pede G88, o limite inferior do CRPS completo > 0 e o RMSE do q50 ≥ 0):",
        "",
    ]
    for s in CELLS:
        c = results[s]["cmp"]["L vs P"]
        entra = bool(
            v["cells"][s] and c["crps95_2026"][1] > 0 and c["rmse_2026"][0] >= 0
        )
        out.append(
            f"- {LABEL[s]}: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out.append("")
    return "\n".join(out)


def describe() -> int:
    offline()
    results = {}
    for s in SERIES:
        results[s] = run_ne(s) if s.startswith("ne_") else run_plant(s)
        logger.info("%s done", s)
    v = verdict(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": results, "verdict": v}), indent=1, default=float
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(results, v, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G88: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
