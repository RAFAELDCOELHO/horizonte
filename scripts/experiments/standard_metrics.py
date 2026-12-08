#!/usr/bin/env python
"""Standard metrics of the D+1 forecasts, in the units operators and papers publish (H89).

Descriptive only: no hypothesis, no verdict, not a promotion comparison (the ledger
gets one descriptive line, like the H70-H73 diagnostics). It re-expresses the
production D+1 (13:00 issue, hourly) of NE wind, NE solar, Cacimbas and Malhadinha
in the conventions external references use, so the project's numbers can be put
next to them:

* NMAE / NRMSE in % of the installed capacity AT THE TIME (NE: ANEEL SIGA curve
  ``data/operational/aneel_siga_ne.parquet``, step function by commercial-operation
  date; plants: ``capacity_mw`` of ``config/plants.toml``), and in % of the mean
  realized generation; MAE / RMSE in MW; mean bias (forecast - realized).
* Solar: daytime hours (``clearsky_ghi > 0``, the protocol mask) and all 24 hours.
* Mean pinball loss over the 9 levels 0.1..0.9 and over the 99 levels 0.01..0.99
  (the GEFCom2014 grid), and the full CRPS, all over the capacity at the time; the
  full CRPS over the fixed reference capacity too (reproduces FACTS.md §4.2).
* By year, by month and by curtailment state of the target hour (ONS cut > 1 % of
  the capacity at the time vs <= 1 %; hours with no cut data are kept apart).
* ONS ``val_previsao`` / ``val_programado`` on the same rows, and the baselines
  (48 h persistence, hour x month climatology, raw NWP through the expanding
  isotonic curve).
* 95 % CI by a moving-block bootstrap of 7-day blocks (1000 draws, seed 0) for
  NMAE / NRMSE and for the differences against the ONS.

Reused as it is: ``eval_report.build_series_frame`` / ``eligible`` (the delivered
rows, the 99-level aligned grid, the baselines and the prospective locked files),
``ons_compare_ne`` (NE ONS series by the frozen PDP mapping), the plant ONS cache of
``ons_compare`` (``load_forecast_cache``) and ``evaluation.probabilistic`` (pinball,
CRPS). Local caches only: the network is refused (``_forbid_network``) and the
Open-Meteo loader runs cache-only (``NEML_NWP_OFFLINE=1``).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \
        python scripts/experiments/standard_metrics.py
"""

# ruff: noqa: E501
# (long markdown rows)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("standard_metrics")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "standard_metrics.md"
SUMMARY = ROOT / "docs" / "results" / "standard_metrics.json"  # versioned; the site reads it
OUT_DIR = ROOT / "data" / "processed" / "standard_metrics"
SIGA = ROOT / "data" / "operational" / "aneel_siga_ne.parquet"
CUT_ROOT = ROOT / "data" / "raw" / "ons_curtailment"
SERIES = ("ne_eol", "ne_sol", "cacimbas", "malhadinha")
CUT_FRAC = 0.01  # same threshold as scripts/ons_compare.py (> 1 % of the capacity)
BLOCK, N_BOOT, SEED = 7, 1000, 0
MIN_CI_DAYS = 30  # no CI below this (as ons_compare.MIN_DAYS)
TAUS9 = np.arange(1, 10) / 10.0
POINT = {
    "ours": "nossa q50",
    "prev": "ONS val_previsao",
    "prog": "ONS val_programado",
    "pers": "persistência 48 h",
    "clim": "climatologia hora×mês",
    "nwp": "NWP cru (isotônica)",
}
BASELINES = ("pers", "clim", "nwp")
ONS = ("prev", "prog")


# --------------------------------------------------------------------------- #
# Metrics (pure; oracle-tested in tests/experiments/test_standard_metrics.py)
# --------------------------------------------------------------------------- #


def point_metrics(y, f, cap) -> dict[str, float]:
    """Deterministic scores of a point forecast ``f`` of ``y`` (MW).

    ``cap`` is the capacity of each row (MW). NMAE = mean(|e| / cap), NRMSE =
    sqrt(mean((e / cap)^2)); the ``_mean`` versions divide MAE / RMSE by the mean of
    ``y`` on the same rows. Bias is mean(f - y).
    """
    y, f, cap = (np.asarray(a, float) for a in (y, f, cap))
    e = f - y
    mae, rmse, mean_y = np.mean(np.abs(e)), np.sqrt(np.mean(e**2)), np.mean(y)
    return {
        "mean_y_mw": float(mean_y),
        "mae_mw": float(mae),
        "rmse_mw": float(rmse),
        "bias_mw": float(np.mean(e)),
        "nmae_cap": float(np.mean(np.abs(e) / cap)),
        "nrmse_cap": float(np.sqrt(np.mean((e / cap) ** 2))),
        "nmae_mean": float(mae / mean_y),
        "nrmse_mean": float(rmse / mean_y),
    }


def pinball_cap(y, q, cap, levels) -> float:
    """Mean pinball loss over rows and ``levels`` of ``q`` (n, m), / capacity per row."""
    from evaluation.probabilistic import pinball_by_level

    y, q, cap = np.asarray(y, float), np.asarray(q, float), np.asarray(cap, float)
    return float(np.mean(pinball_by_level(y / cap, q / cap[:, None], levels)))


def prob_metrics(y, dense, cap, cap_ref: float) -> dict[str, float]:
    """Pinball (9 and 99 levels) and full CRPS of the 99-level grid ``dense``."""
    from evaluation.probabilistic import DENSE_LEVELS, crps_dense_per_obs

    y, dense, cap = (
        np.asarray(y, float),
        np.asarray(dense, float),
        np.asarray(cap, float),
    )
    i9 = [int(np.flatnonzero(np.isclose(DENSE_LEVELS, t))[0]) for t in TAUS9]
    return {
        "pinball9_cap": pinball_cap(y, dense[:, i9], cap, TAUS9),
        "pinball99_cap": pinball_cap(y, dense, cap, DENSE_LEVELS),
        "crps_cap": float(np.mean(crps_dense_per_obs(y / cap, dense / cap[:, None]))),
        "crps_cap_ref": float(np.mean(crps_dense_per_obs(y, dense)) / cap_ref),
    }


def block_index(
    n_days: int, *, block: int = BLOCK, n_boot: int = N_BOOT, seed: int = SEED
) -> np.ndarray:
    """``(n_boot, n_days)`` day indices of moving 7-day blocks, the scheme of
    ``evaluation.significance.block_bootstrap_skill`` (deterministic in ``seed``)."""
    if n_days < block:
        raise ValueError(f"need at least block={block} days, got {n_days}")
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, n_days - block + 1, size=(n_boot, int(np.ceil(n_days / block)))
    )
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_days]


def level_ci(days, err_cap: dict[str, np.ndarray], pairs=()) -> dict:
    """Point and 95 % block-bootstrap CI of NMAE and NRMSE (fractions of capacity).

    ``err_cap[m]`` = (forecast - y) / capacity per row, every method on the same rows;
    ``days`` = the issue day of each row. Days are resampled whole (paired across
    methods); each draw pools the hours of its days. ``pairs`` = (a, b) gives the
    difference a - b of both scores.
    """
    codes, uniq = pd.factorize(np.asarray(days), sort=True)
    idx = block_index(len(uniq))
    n = np.bincount(codes)[idx].sum(axis=1)
    draws, out = {}, {}
    for m, e in err_cap.items():
        e = np.asarray(e, float)
        a = np.bincount(codes, weights=np.abs(e))[idx].sum(axis=1) / n
        s = np.sqrt(np.bincount(codes, weights=e**2)[idx].sum(axis=1) / n)
        draws[m] = {"nmae": a, "nrmse": s}
        point = {
            "nmae": float(np.mean(np.abs(e))),
            "nrmse": float(np.sqrt(np.mean(e**2))),
        }
        out[m] = {
            k: [point[k], *np.percentile(draws[m][k], [2.5, 97.5]).tolist()]
            for k in point
        }
    for a, b in pairs:
        out[f"{a}-{b}"] = {
            k: [
                out[a][k][0] - out[b][k][0],
                *np.percentile(draws[a][k] - draws[b][k], [2.5, 97.5]).tolist(),
            ]
            for k in ("nmae", "nrmse")
        }
    return out


def cut_state(cut_mw, cap) -> np.ndarray:
    """'com' (cut > CUT_FRAC x capacity), 'sem' (<=) or 'desconhecido' (no cut data)."""
    cut, cap = np.asarray(cut_mw, float), np.asarray(cap, float)
    return np.where(
        np.isnan(cut), "desconhecido", np.where(cut > CUT_FRAC * cap, "com", "sem")
    )


def score(
    rows: pd.DataFrame, dense: np.ndarray, methods, cap_ref: float, *, pairs=(), ci=True
) -> dict | None:
    """Every metric of ``methods`` on the rows where y, the capacity and all of them exist."""
    ok = rows[["y", "cap", *methods]].notna().all(axis=1).to_numpy()
    if not ok.any():
        return None
    sub = rows[ok]
    y, cap = sub["y"].to_numpy(float), sub["cap"].to_numpy(float)
    n_days = int(sub["day"].nunique())
    out = {
        "n_days": n_days,
        "n_hours": int(ok.sum()),
        "first_day": str(pd.Timestamp(sub["day"].min()).date()),
        "last_day": str(pd.Timestamp(sub["day"].max()).date()),
        "point": {m: point_metrics(y, sub[m], cap) for m in methods},
        "prob": prob_metrics(y, dense[ok], cap, cap_ref) if "ours" in methods else None,
        "ci": None,
    }
    if ci and n_days >= MIN_CI_DAYS:
        err = {m: (sub[m].to_numpy(float) - y) / cap for m in methods}
        out["ci"] = level_ci(sub["day"].to_numpy(), err, pairs)
    return out


# --------------------------------------------------------------------------- #
# Loading (local caches only)
# --------------------------------------------------------------------------- #


def _forbid_network() -> None:
    """Every socket connection raises: this study must never touch the network."""

    def refuse(*_a, **_k):
        raise RuntimeError(
            "standard_metrics: network access is forbidden (local caches only)"
        )

    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.socket.connect_ex = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]


def siga_capacity(target_time: pd.Series, tech: str) -> np.ndarray:
    """ANEEL SIGA NE capacity (MW) in operation on the target's local date."""
    curve = pd.read_parquet(SIGA)
    step = pd.Series(
        curve[tech.upper()].to_numpy(float), index=pd.DatetimeIndex(curve["date"])
    )
    day = pd.DatetimeIndex(target_time).tz_localize(None).normalize()
    return step.sort_index().reindex(day, method="ffill").to_numpy(float)


def ne_ons(tech: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    """NE ``prev``/``prog`` (H61 frozen PDP mapping), hourly cut MW and the coverage."""
    import ons_compare_ne as onc

    from data.sources import ons_curtailment as oc

    mapping = pd.read_csv(ROOT / onc.OUT_DIR / "mapping.csv", dtype=str)
    cover = json.loads((ROOT / onc.OUT_DIR / "coverage.json").read_text())
    days = onc.read_days(onc.FIRST_XPREV, date(2026, 12, 31))
    series = onc.ne_series(days, mapping, tech)
    cut = oc.load_hourly(
        tech, CUT_ROOT, pd.period_range("2024-02", "2026-10", freq="M")
    )["cut_mw"]
    info = {
        "cobertura_mw_minima": min(
            c[tech]["cobertura"] for c in cover["capacidade"].values()
        ),
        "ultimo_dia_xprev": max(days).isoformat(),
        "dias_xprev": len(days),
    }
    return series, cut, info


def plant_ons(pid: str) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Plant ``prev``/``prog``/``cut`` of the ``ons_compare`` cache."""
    from data.sources.ons import FORECAST_CACHE_DIR, load_forecast_cache

    cache = load_forecast_cache(pid, ROOT / FORECAST_CACHE_DIR)
    series = cache[["prev_mw", "prog_mw"]].rename(
        columns={"prev_mw": "prev", "prog_mw": "prog"}
    )
    return series, cache["cut_mw"], {"ultimo_dia_ons": str(cache.index.max().date())}


def series_rows(spec, protocol) -> tuple[pd.DataFrame, np.ndarray, dict, pd.DataFrame]:
    """The production frame of ``eval_report`` plus capacity, ONS and cut columns."""
    from eval_report import build_series_frame

    frame = build_series_frame(spec, protocol)
    ne = spec.id.startswith("ne_")
    ons, cut, info = ne_ons(spec.tech) if ne else plant_ons(spec.id)
    tt = pd.DatetimeIndex(frame["target_time"])
    cap = (
        siga_capacity(frame["target_time"], spec.tech)
        if ne
        else np.full(len(frame), spec.capacity)
    )
    rows = pd.DataFrame(
        {
            "phase": frame["phase"].to_numpy(),
            "day": frame["issue_date"].to_numpy(),
            "month": tt.strftime("%Y-%m"),
            "year": tt.year,
            "y": frame["y"].to_numpy(float),
            "cap": cap,
            "ours": frame["q0.5"].to_numpy(float),
            "pers": frame["persistence"].to_numpy(float),
            "clim": frame["clim"].to_numpy(float),
            "nwp": frame["nwp_iso"].to_numpy(float),
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    rows["cut_state"] = cut_state(rows["cut"], rows["cap"])
    info["capacidade"] = (
        "ANEEL SIGA (curva em degrau)" if ne else "capacity_mw de config/plants.toml"
    )
    return rows, frame.attrs["dense"], info, frame


def masks(frame: pd.DataFrame, spec, phase: str) -> dict[str, np.ndarray]:
    """Hour sets: solar 'sol' (protocol mask) and 'todas'; wind 'todas'."""
    from dataclasses import replace

    from eval_report import eligible

    every = eligible(
        frame, phase, replace(spec, tech="eol")
    ).to_numpy()  # no daytime mask
    if spec.tech == "sol":
        return {"sol": eligible(frame, phase, spec).to_numpy(), "todas": every}
    return {"todas": every}


def evaluate_series(spec, protocol) -> dict:
    rows, dense, info, frame = series_rows(spec, protocol)
    cap_ref = float(spec.capacity)
    res: dict = {"info": info, "cap_ref_mw": cap_ref, "phases": {}}
    pairs = [("ours", r) for r in ONS]
    for phase in ("dev", "prospective"):
        ci = phase == "dev"
        out = {}
        for hset, m in masks(frame, spec, phase).items():
            r, d = rows[m], dense[m]
            if r.empty:
                continue
            base = [b for b in BASELINES if r[b].notna().any()]
            blk: dict = {
                "cap_mean_mw": float(r["cap"].mean()),
                "geral": score(r, d, ["ours", *base], cap_ref, ci=ci),
                "ons": score(r, d, ["ours", *ONS], cap_ref, pairs=pairs, ci=ci),
                "corte": {},
                "horas_corte": {
                    k: int((r["cut_state"] == k).sum())
                    for k in ("com", "sem", "desconhecido")
                },
            }
            for state in ("com", "sem"):
                sel = (r["cut_state"] == state).to_numpy()
                blk["corte"][state] = score(
                    r[sel], d[sel], ["ours", *ONS], cap_ref, pairs=pairs, ci=ci
                )
            if ci:
                for key in ("year", "month"):
                    blk[f"por_{key}"] = {
                        str(k): score(
                            r[sel],
                            d[sel],
                            ["ours", *ONS],
                            cap_ref,
                            pairs=pairs,
                            ci=key == "year",
                        )
                        for k in sorted(r[key].unique())
                        for sel in [(r[key] == k).to_numpy()]
                    }
            out[hset] = blk
        res["phases"][phase] = out
    return res


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

LABEL = {
    "ne_eol": "NE eólica",
    "ne_sol": "NE solar",
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
}
HSET = {"sol": "horas de sol", "todas": "todas as horas"}


def _pc(x: float | None, nd: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def _ci(block: dict | None, m: str, k: str) -> str:
    """'v [lo; hi]' in % of capacity, or 'v' without CI."""
    if block is None:
        return "—"
    point = block["point"][m][f"{k}_cap"]
    if block["ci"] is None:
        return _pc(point)
    v, lo, hi = block["ci"][m][k]
    return f"{_pc(v)} [{_pc(lo)}; {_pc(hi)}]"


def _diff(block: dict | None, ref: str, k: str) -> str:
    if block is None:
        return "—"
    if block["ci"] is None:
        p = block["point"]
        return f"{100 * (p['ours'][f'{k}_cap'] - p[ref][f'{k}_cap']):+.2f}"
    v, lo, hi = block["ci"][f"ours-{ref}"][k]
    return f"{100 * v:+.2f} [{100 * lo:+.2f}; {100 * hi:+.2f}]"


def _point_table(block: dict | None, methods) -> list[str]:
    if block is None:
        return ["(sem linhas)", ""]
    lines = [
        f"{block['n_days']} dias, {block['n_hours']} horas.",
        "",
        "| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        if m not in block["point"]:
            continue
        p = block["point"][m]
        lines.append(
            f"| {POINT[m]} | {_ci(block, m, 'nmae')} | {_ci(block, m, 'nrmse')} | {_pc(p['nmae_mean'])} | "
            f"{_pc(p['nrmse_mean'])} | {p['mae_mw']:.2f} | {p['rmse_mw']:.2f} | {p['bias_mw']:+.2f} |"
        )
    return [*lines, ""]


def _prob_line(block: dict | None) -> str:
    if block is None or block["prob"] is None:
        return "—"
    q = block["prob"]
    return f"{_pc(q['pinball9_cap'], 3)} | {_pc(q['pinball99_cap'], 3)} | {_pc(q['crps_cap'], 3)} | {_pc(q['crps_cap_ref'], 3)}"


def _group_table(groups: dict[str, dict | None], label: str) -> list[str]:
    lines = [
        f"| {label} | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g, b in groups.items():
        if b is None:
            lines.append(f"| {g} | 0 | — | — | — | — | — | — | — | — | — | — |")
            continue
        p = b["point"]
        lines.append(
            f"| {g} | {b['n_days']} | {_ci(b, 'ours', 'nmae')} | {_pc(p['prev']['nmae_cap'])} | {_pc(p['prog']['nmae_cap'])} | "
            f"{_ci(b, 'ours', 'nrmse')} | {_pc(p['prev']['nrmse_cap'])} | {_pc(p['prog']['nrmse_cap'])} | "
            f"{_diff(b, 'prev', 'nmae')} | {_diff(b, 'prev', 'nrmse')} | {_pc(b['prob']['pinball9_cap'], 3)} | {_pc(b['prob']['crps_cap'], 3)} |"
        )
    return [*lines, ""]


def _summary(results: dict, phase: str) -> list[str]:
    lines = [
        "| série | horas | recorte | dias | NMAE % cap nossa | NRMSE % cap nossa | pinball 9 / cap (%) | CRPS / cap (%) | NMAE ONS prev. | NMAE ONS prog. | NRMSE ONS prev. | NRMSE ONS prog. | nossa − prev. NRMSE (pp) | nossa − prog. NRMSE (pp) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, res in results.items():
        for hset, blk in res["phases"][phase].items():
            for name, b in (
                ("todas", blk["ons"]),
                ("com corte", blk["corte"]["com"]),
                ("sem corte", blk["corte"]["sem"]),
            ):
                if b is None:
                    lines.append(
                        f"| {LABEL[s]} | {HSET[hset]} | {name} | 0 | — | — | — | — | — | — | — | — | — | — |"
                    )
                    continue
                p = b["point"]
                lines.append(
                    f"| {LABEL[s]} | {HSET[hset]} | {name} | {b['n_days']} | {_ci(b, 'ours', 'nmae')} | {_ci(b, 'ours', 'nrmse')} | "
                    f"{_pc(b['prob']['pinball9_cap'], 3)} | {_pc(b['prob']['crps_cap'], 3)} | {_pc(p['prev']['nmae_cap'])} | "
                    f"{_pc(p['prog']['nmae_cap'])} | {_pc(p['prev']['nrmse_cap'])} | {_pc(p['prog']['nrmse_cap'])} | "
                    f"{_diff(b, 'prev', 'nrmse')} | {_diff(b, 'prog', 'nrmse')} |"
                )
    return [*lines, ""]


def _series_section(s: str, res: dict, phase: str) -> list[str]:
    lines = [f"### {LABEL[s]}", ""]
    info = res["info"]
    lines += [
        f"Capacidade no momento: {info['capacidade']}; referência fixa {res['cap_ref_mw']:g} MW. "
        + "; ".join(f"{k}: {v}" for k, v in info.items() if k != "capacidade"),
        "",
    ]
    for hset, blk in res["phases"][phase].items():
        lines += [
            f"#### {HSET[hset]} (capacidade média {blk['cap_mean_mw']:.1f} MW; horas com corte {blk['horas_corte']['com']}, sem corte {blk['horas_corte']['sem']}, sem dado de corte {blk['horas_corte']['desconhecido']})",
            "",
            "Nossa previsão e as referências simples, nas mesmas linhas:",
            "",
            *_point_table(blk["geral"], ["ours", *BASELINES]),
            "| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |",
            "|---|---|---|---|",
            f"| {_prob_line(blk['geral'])} |",
            "",
            "Nossa previsão e o ONS, nas linhas em que o ONS existe:",
            "",
            *_point_table(blk["ons"], ["ours", *ONS]),
            "| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, b in (
            ("todas", blk["ons"]),
            ("com corte", blk["corte"]["com"]),
            ("sem corte", blk["corte"]["sem"]),
        ):
            lines.append(
                f"| {name} ({b['n_days'] if b else 0} dias) | {_diff(b, 'prev', 'nmae')} | {_diff(b, 'prev', 'nrmse')} | "
                f"{_diff(b, 'prog', 'nmae')} | {_diff(b, 'prog', 'nrmse')} | {_prob_line(b)} |"
            )
        lines.append("")
        for state, label in (("com", "Com corte"), ("sem", "Sem corte")):
            lines += [
                f"{label}:",
                "",
                *_point_table(blk["corte"][state], ["ours", *ONS]),
            ]
        if "por_year" in blk:
            lines += ["Por ano (IC 95 %):", "", *_group_table(blk["por_year"], "ano")]
            lines += ["Por mês (sem IC):", "", *_group_table(blk["por_month"], "mês")]
    return lines


def _cell(b: dict, key: str, k: str) -> dict:
    """{'v'} or {'v', 'lo', 'hi'} in % (2 decimals, the doc's rounding); ``key`` is a
    method ('ours') or a difference ('ours-prev', in pp)."""
    if b["ci"] is not None:
        return dict(zip(("v", "lo", "hi"), (round(100 * x, 2) for x in b["ci"][key][k]), strict=True))
    a, _, ref = key.partition("-")
    p = b["point"]
    v = p[a][f"{k}_cap"] - (p[ref][f"{k}_cap"] if ref else 0.0)
    return {"v": round(100 * v, 2)}


def _block_summary(b: dict | None) -> dict | None:
    if b is None:
        return None
    keys = ["ours", *ONS, *(f"ours-{r}" for r in ONS)]
    return {
        "n_days": b["n_days"],
        "n_hours": b["n_hours"],
        "first_day": b["first_day"],
        "last_day": b["last_day"],
        "ci": b["ci"] is not None,
        **{key: {k: _cell(b, key, k) for k in ("nmae", "nrmse")} for key in keys},
    }


def summary(results: dict, today: str, protocol_sha: str) -> dict:
    """The versioned digest of ``results`` the site reads (docs/results/standard_metrics.json).

    Only the comparison against the ONS, on the rows where the ONS exists (the three
    forecasts on the same hours): NMAE / NRMSE in % of the capacity at the time and the
    differences in pp, per series, period, hour set and cut state. ``ours_all_rows`` is
    our NMAE / NRMSE on every row (the ONS absent too), the doc's first table of each
    section; its CI differs from the ONS-rows one because the rows differ.
    """
    series = {}
    for s, res in results.items():
        phases = {}
        for phase, hsets in res["phases"].items():
            phases[phase] = {
                hset: {
                    "todas": _block_summary(blk["ons"]),
                    "com_corte": _block_summary(blk["corte"]["com"]),
                    "sem_corte": _block_summary(blk["corte"]["sem"]),
                    "ours_all_rows": None
                    if blk["geral"] is None
                    else {
                        "n_days": blk["geral"]["n_days"],
                        **{k: _cell(blk["geral"], "ours", k) for k in ("nmae", "nrmse")},
                    },
                }
                for hset, blk in hsets.items()
            }
        series[s] = {"label": LABEL[s], "capacity": res["info"]["capacidade"], "phases": phases}
    return {
        "source": "scripts/experiments/standard_metrics.py",
        "doc": "docs/results/standard_metrics.md",
        "generated": today,
        "descriptive": True,
        "unit": "% da capacidade no momento; diferenças em pontos percentuais (nossa − ONS)",
        "rows": "linhas em que o ONS existe: as três previsões nas mesmas horas",
        "ci": f"IC 95 %: bootstrap de blocos móveis de {BLOCK} dias, {N_BOOT} réplicas, semente {SEED}; só com >= {MIN_CI_DAYS} dias",
        "cut": f"com corte = corte do ONS > {CUT_FRAC:.0%} da capacidade no momento",
        "protocol_sha256": protocol_sha,
        "periods": {
            "dev": "emissões 2025-01-01 a 2026-10-12, já visto",
            "prospective": "arquivos travados desde 2026-10-13; só descritivo, sem IC",
        },
        "hours": HSET,
        "series": series,
    }


def capacity_check() -> list[str]:
    """SIGA curve against the ONS ``fator_capacidade_2_di`` capacity of the two cached months."""
    import ons_compare_ne as onc

    curve = pd.read_parquet(SIGA).set_index("date").sort_index()
    lines = [
        "| mês | SIGA solar (MW) | ONS solar (MW) | SIGA eólica (MW) | ONS eólica (MW) |",
        "|---|---|---|---|---|",
    ]
    for m in onc.FC_MONTHS:
        cap = (
            onc.read_capacity(ROOT / onc.CACHE / f"FC_{m}.csv")
            .groupby("tip")["cap"]
            .sum()
        )
        end = pd.Period(m.replace("_", "-"), freq="M").end_time.normalize()
        siga = curve.loc[:end].iloc[-1]
        lines.append(
            f"| {m.replace('_', '-')} | {siga['SOL']:.0f} | {cap['sol']:.0f} | {siga['EOL']:.0f} | {cap['eol']:.0f} |"
        )
    return [*lines, ""]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def provenance(protocol_sha: str) -> list[str]:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts", "src"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    proc = ROOT / "data" / "processed"
    files = [
        Path(__file__).resolve(),
        SIGA,
        ROOT / "data" / "operational" / "ons_hourly.parquet",
        proc / "operational_d1_preds_mnx_ne_eol_multi.parquet",
        proc / "operational_d1_preds_mnx_ne_sol_multi.parquet",
        proc / "operational_d1_preds_mnwp_cacimbas_b.parquet",
        proc / "operational_d1_preds_mnwp_malhadinha_b.parquet",
        proc / "ons_compare_ne" / "mapping.csv",
        ROOT / "data" / "operational" / "plants" / "calib_seed_cacimbas.parquet",
        ROOT / "data" / "operational" / "plants" / "calib_seed_malhadinha.parquet",
        ROOT / "data" / "operational" / "plants" / "cacimbas.parquet",
        ROOT / "data" / "operational" / "plants" / "malhadinha.parquet",
        ROOT / "data" / "operational" / "ons_forecast" / "cacimbas.parquet",
        ROOT / "data" / "operational" / "ons_forecast" / "malhadinha.parquet",
    ]
    lines = [
        f"- HEAD do repositório na execução: `{head}`"
        + (
            " (com alterações não commitadas em scripts/ ou src/; o sha256 do script abaixo identifica o código)"
            if dirty
            else ""
        ),
        f"- Protocolo `config/eval_protocol.toml` sha256 `{protocol_sha}`",
        f"- Parâmetros: corte > {CUT_FRAC:.0%} da capacidade no momento; bootstrap de blocos móveis de {BLOCK} dias, {N_BOOT} réplicas, semente {SEED}; IC só com >= {MIN_CI_DAYS} dias; níveis do pinball 0,1..0,9 e 0,01..0,99; `NEML_NWP_OFFLINE={os.environ.get('NEML_NWP_OFFLINE', '')}`, rede recusada.",
        "- Entradas (sha256, 16 primeiros caracteres):",
    ]
    lines += [f"  - `{p.relative_to(ROOT)}` `{_sha(p)}`" for p in files if p.exists()]
    lines += [f"  - `{p.relative_to(ROOT)}` ausente" for p in files if not p.exists()]
    return [*lines, ""]


INTRO = """# Métricas padrão (H89): NMAE, NRMSE, pinball e CRPS nas convenções de fora

Gerado em {today} por `scripts/experiments/standard_metrics.py`. **Descritivo.** Não é
hipótese, não tem veredito e não entra no ledger como comparação de promoção (a linha
H89 do ledger é descritiva, como os diagnósticos H70 a H73). Serve para pôr os números
do serviço ao lado das referências externas, que usam outras convenções.

**O que é medido.** A previsão D+1 de produção (emissão das 13:00, horária) da eólica e
da solar do NE e das usinas Cacimbas e Malhadinha: as mesmas linhas, a mesma mediana
entregue e a mesma grade de 99 níveis alinhada ao intervalo entregue que
`scripts/eval_report.py` usa para a seção 4 do `paper/horizonte/FACTS.md`
(`build_series_frame` e `eligible`). Dois períodos: **desenvolvimento** (emissões
2025-01-01 a 2026-10-12, já visto por dezenas de estudos) e **prospectivo** (arquivos
travados desde 2026-10-13, n pequeno, só descritivo, sem IC).

**Definições.** Erro e = previsão − realizado (MW). Capacidade no momento: NE = curva da
ANEEL SIGA (`data/operational/aneel_siga_ne.parquet`, potência fiscalizada em operação
comercial até a data local da hora-alvo, snapshot de {snapshot}; datas depois do
snapshot ficam com o último valor); usinas = `capacity_mw` de `config/plants.toml`
(constante). NMAE = média(|e| / cap), NRMSE = √média((e / cap)²); "% média" divide o
MAE e o RMSE pela média do realizado nas mesmas linhas. Pinball médio = média da perda
quantílica ρ_τ sobre as linhas e os níveis, com y e os quantis divididos pela
capacidade da linha: 9 níveis (0,1 a 0,9, pedido aqui) e 99 níveis (0,01 a 0,99, a grade
da GEFCom2014). CRPS completo = 2∫ρ_τ dτ sobre a grade de 99 níveis
(`crps_dense_per_obs`), dividido pela capacidade no momento e, à parte, pela capacidade
de referência fixa do backtest (NE solar 8000 MW, NE eólica 30000 MW; reproduz o FACTS
§4.2). Corte: hora com corte do ONS > 1 % da capacidade no momento (NE: corte do NE
de `restricao_coff`, `data/raw/ons_curtailment`; usinas: `cut_mw` do cache do ONS de
`scripts/ons_compare.py`); hora sem dado de corte fica fora dos dois recortes. Solar:
"horas de sol" = `clearsky_ghi > 0` (máscara do protocolo); "todas as horas" inclui a
noite, em que todos acertam o zero e as médias normalizadas caem. IC 95 %: bootstrap de
blocos móveis de 7 dias de emissão (1000 réplicas, semente 0), pareado entre as
previsões; diferenças em pontos percentuais (pp) da capacidade, negativas = nós erramos
menos.

**Referências nas mesmas linhas.** ONS `val_previsao` e `val_programado` (NE: soma dos
pontos de despacho do NE pelo mapeamento congelado da H61, `ons_compare_ne.py`; usinas:
o cache de `ons_compare.py`), média das duas meias horas. Persistência 48 h (a mesma
hora do último dia observado), climatologia hora×mês (história antes do início de cada
holdout; NE escalada pelo pico móvel de 365 dias) e NWP cru pela isotônica expansiva
mensal (não existe no prospectivo: os arquivos travados não guardam o NWP). Para uma
previsão pontual o CRPS é o MAE e o pinball médio de níveis simétricos é metade do
MAE, por isso as referências só têm as métricas pontuais.

**Ressalvas para comparar com fora.** (1) O realizado do ONS inclui o corte; as
referências estrangeiras quase nunca têm corte no alvo, por isso o recorte "sem corte"
é o mais comparável. (2) O ONS publica a previsão e o programado por volta das 19 h da
véspera, cerca de 6 h depois da nossa emissão; o `val_programado` já traz o corte
previsto e o `val_previsao` parece ser a geração potencial (ons_compare.md), então o
"com corte" desfavorece o `val_previsao`. (3) A SIGA conta usinas que não estão na
série realizada do ONS e a série do ONS não inclui a geração distribuída; a tabela de
conferência abaixo compara a SIGA com a capacidade das entidades do ONS
(`fator_capacidade_2_di`) nos dois meses em cache. (4) O desenvolvimento já foi visto; o
modelo foi escolhido olhando o mesmo período. (5) No NE, o `val_previsao` e o
`val_programado` cobrem os pontos mapeados (cobertura mínima de MW indicada em cada
série), e o cache do ONS do NE vai só até o último dia baixado.
"""


def render(results: dict, protocol_sha: str, today: str) -> str:
    snapshot = str(pd.read_parquet(SIGA)["snapshot"].iloc[0].date())
    lines = [INTRO.format(today=today, snapshot=snapshot)]
    lines += ["## Conferência da capacidade: SIGA contra o ONS", "", *capacity_check()]
    for phase, title in (
        ("dev", "Desenvolvimento (emissões 2025-01-01 a 2026-10-12, já visto)"),
        (
            "prospective",
            "Prospectivo (arquivos travados desde 2026-10-13; só descritivo, sem IC)",
        ),
    ):
        lines += [
            f"## {title}",
            "",
            "### Resumo: nossa previsão contra o ONS, nas mesmas linhas (% da capacidade no momento)",
            "",
            *_summary(results, phase),
        ]
        for s, res in results.items():
            lines += _series_section(s, res, phase)
    lines += ["## Proveniência", "", *provenance(protocol_sha)]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DOC)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    os.environ.setdefault("NEML_NWP_OFFLINE", "1")
    _forbid_network()
    os.chdir(ROOT)  # the reused modules read cwd-relative caches (data/raw/...)
    from eval_report import specs

    from evaluation.protocol import PROTOCOL_PATH, load_protocol, sha256_of

    protocol = load_protocol()
    by_id = {s.id: s for s in specs()}
    results = {}
    for s in SERIES:
        logger.info("scoring %s", s)
        results[s] = evaluate_series(by_id[s], protocol)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False)
    )
    today = pd.Timestamp.now("UTC-03:00").date().isoformat()
    args.out.write_text(render(results, sha256_of(PROTOCOL_PATH), today))
    if args.out == DOC:  # the digest follows the doc, never a scratch --out
        SUMMARY.write_text(
            json.dumps(summary(results, today, sha256_of(PROTOCOL_PATH)), indent=1, ensure_ascii=False)
            + "\n"
        )
        logger.info("wrote %s", SUMMARY)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
