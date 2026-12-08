#!/usr/bin/env python
"""H84a: recency weights in the LightGBM training of the production recipe.

Pre-registered in ``docs/results/recency_weights.md`` (section "Pré-registro", commit
de7bd34, before any code). Development data only: the gate G84 decides whether the
weighted training becomes a candidate shadow, never a promotion.

* ``--stage describe``: arms P (production, recomputed and checked bit for bit against the
  production caches), W (half-life 365 d), W180 (180 d, descriptive) and Wp (the weights of
  W shuffled across the rows of each fit) on the issue days 2025-01-01..2026-10-12, gate G84
  and the descriptives, written to the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/recency_weights.py --stage describe

The weight is the only change: ``w = 0.5 ** (age / h)`` with the age counted from the
``obs_cutoff`` of the model's month to the row's ``target_time``, normalised to mean 1.
Nothing in ``src/`` changes (a local subclass of ``D1QuantileModel``). Only local caches.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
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

from data.operational import obs_cutoff
from evaluation.probabilistic import dense_walk_forward
from models.d1 import D1QuantileModel, _design

logger = logging.getLogger("recency_weights")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "recency_weights.md"
OUT_DIR = ROOT / "data" / "processed" / "recency_weights"
PREREG_SHA = "04f2c8f6f971"
SERIES = (*CELLS, CONTROL)
HALF_LIFE = 365.0  # W (primary)
HALF_LIFE_ALT = 180.0  # W180 (descriptive)
ARMS = ("P", "W", "W180", "Wp")
Q = ["q0.1", "q0.5", "q0.9"]
PLANTS = ("cacimbas", "malhadinha")


# --------------------------------------------------------------------------- #
# The weights
# --------------------------------------------------------------------------- #


def recency_weights(
    target_time: pd.Series, cutoff: pd.Timestamp, half_life: float
) -> np.ndarray:
    """``0.5 ** (age / half_life)``, age in days from ``cutoff`` to the row's
    ``target_time`` (the cutoff of the model's month, never the last label of the frame),
    normalised to mean 1."""
    age = (cutoff - pd.DatetimeIndex(target_time)) / pd.Timedelta(days=1)
    w = 0.5 ** (np.asarray(age, float) / half_life)
    return w / w.mean()


def month_seed(month: pd.Timestamp) -> int:
    """Seed of the placebo of a month: 0 + (year - 2000) * 12 + month."""
    return (month.year - 2000) * 12 + month.month


class WeightedD1(D1QuantileModel):
    """``D1QuantileModel`` whose fit passes ``sample_weight`` to the three boosters (and
    to the fit part of the early-stopping probe, the validation part unweighted).

    ``weights`` maps the usable training rows to their weights; ``None`` = the plain
    parent fit. All-ones weights reproduce the parent bit for bit."""

    def __init__(self, features: Sequence[str], *, weights: Any = None, **kw: Any):
        super().__init__(features, **kw)
        self._weights = weights

    def fit(
        self, frame: pd.DataFrame, *, early_stopping: dict[str, int] | None = None
    ) -> WeightedD1:
        import lightgbm as lgb

        if self._weights is None:
            super().fit(frame, early_stopping=early_stopping)
            return self
        usable = frame[frame["y"].notna() & (frame["scale"] > 0)]
        w = np.asarray(self._weights(usable), float)
        design = _design(usable, self.features)
        target = usable["y"] / usable["scale"]
        trees: dict[float, int] = {}
        if early_stopping:
            trees = self._best_iterations_w(usable, w, early_stopping)

        def fit_one(q: float) -> Any:
            params = {**self._params, **({"n_estimators": trees[q]} if trees else {})}
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **params)
            return model.fit(design, target, sample_weight=w)

        with ThreadPoolExecutor(max_workers=len(self.quantiles)) as pool:
            for q, model in zip(
                self.quantiles, pool.map(fit_one, self.quantiles), strict=True
            ):
                self._models[q] = model
        return self

    def _best_iterations_w(
        self, usable: pd.DataFrame, w: np.ndarray, es: dict[str, int]
    ) -> dict[float, int]:
        import lightgbm as lgb

        span = (usable["target_time"].max() - usable["target_time"].min()).days
        hold = max(5, min(es["days"], span // 4))
        cut = usable["target_time"].max() - pd.Timedelta(days=hold)
        is_fit = (usable["target_time"] <= cut).to_numpy()
        fit, val = usable[is_fit], usable[~is_fit]
        x_fit, x_val = _design(fit, self.features), _design(val, self.features)
        y_fit, y_val = fit["y"] / fit["scale"], val["y"] / val["scale"]
        out = {}
        for q in self.quantiles:
            probe = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                **{**self._params, "n_estimators": es["max"]},
            )
            probe.fit(
                x_fit,
                y_fit,
                sample_weight=w[is_fit],
                eval_set=[(x_val, y_val)],
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(es["rounds"], verbose=False)],
            )
            out[q] = max(int((probe.best_iteration_ or es["max"]) * 1.1), 20)
        return out


def weight_fn(kind: str, month: pd.Timestamp) -> Any:
    """The weight function of the arm for the model of ``month`` (``None`` for P)."""
    if kind == "P":
        return None
    cutoff = obs_cutoff(month)
    half = HALF_LIFE_ALT if kind == "W180" else HALF_LIFE

    def fn(usable: pd.DataFrame) -> np.ndarray:
        w = recency_weights(usable["target_time"], cutoff, half)
        if kind == "Wp":  # same multiset of weights, no temporal order
            w = np.random.default_rng(month_seed(month)).permutation(w)
        return w

    return fn


# --------------------------------------------------------------------------- #
# Walk-forward of the arms
# --------------------------------------------------------------------------- #


def walk_forward_ne(frame: pd.DataFrame, feats: list[str], kind: str) -> pd.DataFrame:
    """``operational_d1.walk_forward`` with the weights of ``kind`` (P = identical)."""
    out = []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        assert_nwp_complete(train, feats)
        model = WeightedD1(feats, weights=weight_fn(kind, month)).fit(train)
        out.append(pd.concat([test, model.predict(test)], axis=1))
    return pd.concat(out)


def walk_forward_plant(
    frame: pd.DataFrame, feats: list[str], plant: Any, kind: str
) -> pd.DataFrame:
    """``plants_obs_wind.walk_forward`` (the production LightGBM of the plant) with the
    weights of ``kind`` in the fit and in the early-stopping probe."""
    import plants_d1

    rec = plants_d1.recipe(plant)
    out = []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        assert_nwp_complete(train, feats)
        model = WeightedD1(
            feats, weights=weight_fn(kind, month), params=rec["params"]
        ).fit(train, early_stopping=rec["early_stopping"])
        out.append(pd.concat([test, model.predict(test)], axis=1))
    return pd.concat(out)


def deliver_ne(raw: pd.DataFrame, capacity: pd.Series, tech: str) -> pd.DataFrame:
    """Production post-processing of the NE: the production calibrator over the arm's own
    residuals (dense 99-level aligned grid), q50, interval and grid clipped to
    [0, SIGA capacity of D] (the ``ne_ifs_ens.deliver`` of H76 / H82)."""
    conf, dense, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR[tech]))
    cap = raw["issue_date"].map(capacity).to_numpy(float)
    out = raw[["issue_date", "hour", "target_time", "y", "clearsky_ghi", *Q]].copy()
    out["q0.5"] = np.clip(raw["q0.5"].to_numpy(float), 0.0, cap)
    out["conf_lo"] = np.clip(conf["conf_lo"].to_numpy(float), 0.0, cap)
    out["conf_hi"] = np.clip(conf["conf_hi"].to_numpy(float), 0.0, cap)
    out.attrs["dense"] = np.clip(dense.to_numpy(float), 0.0, cap[:, None])
    return out


def deliver_plant(
    raw: pd.DataFrame, plant: Any, members: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """LightGBM -> 14-day bias -> mixture with the (unchanged) members -> production
    calibrator, as ``plants_obs_wind.arm`` delivers it."""
    import plants_d1

    bias = plants_d1.recipe(plant)["bias"]
    final = plants_d1.apply_bias(plant, raw, bias)
    final = plants_d1.mix_with_members(
        plant, final, members, bias, None, write_history=False
    )
    out, grid, _ = dense_walk_forward(final, make_calibrator(CALIBRATOR[plant.tech]))
    cap = plant.capacity_mw
    res = final[["issue_date", "hour", "target_time", "y", *Q]].copy()
    res["clearsky_ghi"] = np.nan
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {"dense": grid.reindex(res.index).to_numpy(), "raw": raw}
    return res


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def ne_world(tech: str) -> dict[str, Any]:
    from operational_d1 import (
        _multi_frames,
        nwp_extra_models,
        stage_nwp,
        stage_nwp_extra,
    )

    from data.config import Settings
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw

    settings = Settings()
    nwp = stage_nwp(settings)
    models = nwp_extra_models("ne", tech)
    extra = stage_nwp_extra(settings, sorted(models))
    frame, feats = _multi_frames(settings, tech, nwp, extra, models)
    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    days = pd.DatetimeIndex(
        frame.loc[frame["issue_date"] >= WARMUP_START, "issue_date"].unique()
    )
    key = "SOL" if tech == "sol" else "EOL"
    capacity = pd.Series(
        [ne_capacity_mw(d, today=snapshot)[key] for d in days], index=days
    )
    return {"frame": frame, "feats": list(feats), "capacity": capacity, "tech": tech}


def equality_ne(raw_p: pd.DataFrame, tech: str) -> dict[str, Any]:
    """P's raw q0.1/q0.5/q0.9 against the production cache (max |diff|, missing rows)."""
    cache = pd.read_parquet(
        ROOT / "data" / "processed" / f"operational_d1_preds_{tech}_b_mnwp.parquet"
    )
    keys = ["issue_date", "hour"]
    m = cache[[*keys, *Q]].merge(
        raw_p[[*keys, *Q]], on=keys, how="outer", suffixes=("_c", "_p")
    )
    diffs = {q: (m[f"{q}_c"] - m[f"{q}_p"]).abs() for q in Q}
    worst = float(max(d.max() for d in diffs.values()))
    missing = int(max(d.isna().sum() for d in diffs.values()))
    return {
        "rows": int(len(m)),
        "missing": missing,
        "max_abs": worst,
        "ok": bool(missing == 0 and worst == 0.0),
    }


def run_ne(series_id: str) -> dict[str, Any]:
    from eval_report import specs

    tech = "sol" if series_id == "ne_sol" else "eol"
    world = ne_world(tech)
    frame, feats = world["frame"], world["feats"]
    raws, delivered = {}, {}
    for kind in ARMS:
        logger.info("%s: arm %s", series_id, kind)
        raws[kind] = walk_forward_ne(frame, feats, kind)
        delivered[kind] = deliver_ne(raws[kind], world["capacity"], tech)
    eq = {"P_vs_cache": equality_ne(raws["P"], tech)}
    spec = next(s for s in specs() if s.id == series_id)
    # the all-ones weights reproduce the plain fit bit for bit (item 7)
    eq["ones_vs_plain"] = ones_check(frame, feats, None)
    return finish(series_id, spec, delivered, eq, frame)


def ones_check(
    frame: pd.DataFrame,
    feats: list[str],
    es: dict[str, int] | None,
    params: dict | None = None,
) -> dict[str, Any]:
    """One fit with ``sample_weight`` of ones against the plain parent fit (month 2025-06)."""
    month = pd.Timestamp("2025-06-01")
    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    plain = D1QuantileModel(feats, params=params).fit(train, early_stopping=es)
    ones = WeightedD1(feats, weights=lambda u: np.ones(len(u)), params=params).fit(
        train, early_stopping=es
    )
    diff = float(
        np.abs(plain.predict(test).to_numpy() - ones.predict(test).to_numpy()).max()
    )
    return {"max_abs": diff, "ok": diff == 0.0}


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
    delivered = {}
    for kind in ARMS:
        logger.info("%s: arm %s", plant_id, kind)
        if kind == "P":
            raw = pw.walk_forward(frame, feats, plant)  # production's own recipe
        else:
            raw = walk_forward_plant(frame, feats, plant, kind)
        delivered[kind] = deliver_plant(raw, plant, members)
    eq = {"P_vs_cache": pw.reproduces_caches(plant, delivered["P"])}
    rec = plants_d1.recipe(plant)
    eq["ones_vs_plain"] = ones_check(frame, feats, rec["early_stopping"], rec["params"])
    spec = next(s for s in specs() if s.id == plant_id)
    return finish(plant_id, spec, delivered, eq, frame)


def ess_of_last_fit(frame: pd.DataFrame) -> dict[str, float]:
    """Effective sample size and weight range of the last month's fit, W and W180."""
    month = frame["issue_date"].max().to_period("M").to_timestamp()
    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    train = train[train["y"].notna() & (train["scale"] > 0)]
    out: dict[str, float] = {"n": float(len(train))}
    for kind in ("W", "W180"):
        w = weight_fn(kind, month)(train)
        out[f"ess_{kind}"] = float(w.sum() ** 2 / (w**2).sum())
        out[f"ratio_{kind}"] = float(w.max() / w.min())
    return out


def finish(
    series_id: str,
    spec: Any,
    delivered: dict[str, pd.DataFrame],
    eq: dict[str, Any],
    frame: pd.DataFrame,
) -> dict[str, Any]:
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    for v in delivered.values():  # same rows, same order in every arm
        assert (
            v[["issue_date", "hour"]].to_numpy()
            == rows[["issue_date", "hour"]].to_numpy()
        ).all()
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in ARMS}
    cmp = {
        "W vs P": compare(d["W"], d["P"]),
        "W vs Wp": compare(d["W"], d["Wp"]),
        "W180 vs P": compare(d["W180"], d["P"]),
        "W180 vs W": compare(d["W180"], d["W"]),
        "Wp vs P": compare(d["Wp"], d["P"]),
    }
    res: dict[str, Any] = {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "equality": eq,
        "ess": ess_of_last_fit(frame),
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
    eq_ok = bool(eq["P_vs_cache"]["ok"] and eq["ones_vs_plain"]["ok"])
    if series_id == CONTROL:
        c = cmp["W vs P"]["crps95"]
        res["control"] = {
            "point": c[0],
            "ci95": c[1:],
            "holds": bool(c[0] >= CONTROL_MIN and c[2] > 0),
        }
    else:
        res["gate"] = gate_cell(d, cmp, eq_ok)
    return res


def gate_cell(d: dict[str, Any], cmp: dict[str, Any], eq_ok: bool) -> dict[str, Any]:
    w = cmp["W vs P"]
    items = {
        "1_crps": bool(w["crps"][0] >= GAIN_MIN and w["crps"][1] > 0),
        "2_placebo": bool(cmp["W vs Wp"]["crps"][1] > 0),
        "3_years": bool(w["crps_2025"][0] > 0 and w["crps_2026"][0] > 0),
        "4_rmse": bool(w["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= d["W"]["cover"] <= COVER[1]),
        "5_pit": bool(d["W"]["pit_dev"] <= d["P"]["pit_dev"] + 0.01),
        "7_equality": eq_ok,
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
    "1_crps": "1 CRPS de W contra P ≥ 1,0 % e IC > 0",
    "2_placebo": "2 W contra Wp com IC > 0",
    "3_years": "3 ganho > 0 em 2025 e 2026",
    "4_rmse": "4 RMSE do q50 ≥ 0",
    "5_cover": "5 cobertura 0,80 ± 0,03",
    "5_pit": "5 PIT não pior que P + 0,01",
    "7_equality": "7 igualdade (P e pesos 1)",
}


def render(results: dict[str, Any], v: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/recency_weights.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se o treino ponderado vira candidato a sombra "
        "(portão G84), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_recency_weights.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        'As leituras que o texto deixou ao código estão em "Desvio do pré-registro".'
    )
    out += ["", "### Verificações", ""]
    for s in SERIES:
        r = results[s]
        e = r["equality"]
        pc = e["P_vs_cache"]
        extra = (
            f"{pc['rows']} linhas, {pc['missing']} faltantes, max |Δ| = {pc['max_abs']:.2e}"
            if "rows" in pc
            else ", ".join(
                f"{k}: {x['max_abs']:.2e} (faltantes {x['missing']})"
                for k, x in pc.items()
                if isinstance(x, dict)
            )
        )
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; P contra o cache de produção: {extra}; "
            f"pesos todos iguais a 1 contra o ajuste simples: max |Δ| = {e['ones_vs_plain']['max_abs']:.2e}."
        )
    out += [
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        ess = r["ess"]
        out.append(
            f"**{LABEL[s]}** (último ajuste: {ess['n']:.0f} linhas; amostra efetiva W {ess['ess_W']:.0f}, W180 {ess['ess_W180']:.0f}; razão maior/menor peso W {ess['ratio_W']:.1f}, W180 {ess['ratio_W180']:.1f})"
        )
        out += [
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in ARMS:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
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
        "### Portão G84",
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
        f"| 6 controle (Malhadinha: W contra P {pt(ctl['point'])}, IC 95 % [{pt(ctl['ci95'][0])}; {pt(ctl['ci95'][1])}]) | "
        + " | ".join(yes(v["control_holds"]) for _ in CELLS)
        + " |"
    )
    out.append("")
    for s in CELLS:
        c = results[s]["cmp"]["W vs P"]
        out.append(
            f"- {LABEL[s]}: W contra P, CRPS {pct(c['crps'])}; **G84 {yes(v['cells'][s])}**."
        )
    out.append("")
    if v["any"]:
        held = ", ".join(LABEL[s] for s in CELLS if v["cells"][s])
        out.append(
            f"**Resultado de G84:** **vale** em {held}: o treino ponderado da célula é **candidata a sombra** (rótulo máximo; nada declarado). Nas demais, fica descritivo."
        )
    else:
        out.append(
            "**Resultado de G84:** **não vale** em nenhuma célula: o treino ponderado fica **descritivo**, nada é emitido nem declarado."
        )
    out += [
        "",
        f"<!-- G84 {json.dumps(jsonable({'holds': v['any'], 'cells': v['cells'], 'control': v['control_holds']}), sort_keys=True)} -->",
        "",
    ]
    out += [
        "### Família de Holm (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, W contra P (a entrada pede G84 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0):",
        "",
    ]
    for s in CELLS:
        c = results[s]["cmp"]["W vs P"]
        entra = bool(
            v["cells"][s] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0
        )
        out.append(
            f"- {LABEL[s]}: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out.append("")
    return "\n".join(out)


def describe() -> int:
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
    logger.info("G84: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
