#!/usr/bin/env python
"""H128: the night update (H68) with its weights refit on the served ne_points (A).

Pre-registered in docs/results/ne_points_night.md (read it first). Only local caches: no
Open-Meteo, no ONS GET.

* ``--stage train``: H68's rule (``ons_night_blend.train_weights``) on the 2025 issue days,
  first on P (must give back ``config/night_blend.toml`` [weights.ne_eol] exactly), then on
  A (NA) and on H50's placebo Z (NZ). Prints the weights; they are frozen in ``FROZEN`` by a
  commit before any metric outside 2025.
* ``--stage describe``: N0 (frozen weights on P), NA, NZ and N1 (frozen weights on A) on the
  same rows, issue days 2026-01-01 .. 2026-10-11, and the gate G128. Descriptive: no verdict.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ne_points_night.py --stage train
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import ons_night_blend as onb
import pandas as pd
from night_blend import (
    apply_weights,
    attach_ons,
    block_of,
    crps_block_skill,
    load_weights,
)

SERIES = "ne_eol"
EVAL_START, DEV_END = "2026-01-01", "2026-10-11"  # the last issue day common to P, A, Z
PREREG_SHA256 = "fd98b9279c26b8e76fd610f35c58ff24bb838e4b975a183fdb20cf9ba86aca62"
KEYS = ["issue_date", "hour"]
# NA and NZ weights per 6-h block, from ``--stage train`` (filled by the freeze commit)
FROZEN: dict[str, dict[int, tuple[float, float, float]]] = {
    "NA": {
        0: (0.5, 0.0, 0.5),
        1: (0.25, 0.0, 0.75),
        2: (0.0, 0.0, 1.0),
        3: (0.5, 0.0, 0.5),
    },
    "NZ": {
        0: (0.25, 0.0, 0.75),
        1: (0.25, 0.0, 0.75),
        2: (0.0, 0.0, 1.0),
        3: (0.25, 0.0, 0.75),
    },
}


def gate_passes(
    cis: Mapping[tuple[str, str, str], Sequence[float]], cover: float
) -> bool:
    """G128: (1) NA > N0 and (2) NA > NZ in RMSE and CRPS (lower bound > 0); (3) NZ does not
    beat N0 (lower bound <= 0 in both); (4) NA > G in RMSE; (5) NA's 80 % coverage 0.80 +- 0.03."""
    beats = all(
        cis[("NA", ref, m)][1] > 0 for ref in ("N0", "NZ") for m in ("RMSE", "CRPS")
    )
    placebo = all(cis[("NZ", "N0", m)][1] <= 0 for m in ("RMSE", "CRPS"))
    return (
        beats
        and placebo
        and cis[("NA", "G", "RMSE")][1] > 0
        and abs(cover - 0.80) <= 0.03
    )


def windows(days: pd.DatetimeIndex, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The eligible rows of the gate window (2026) and of the 2025 training year."""
    return ok & np.asarray(days >= EVAL_START), ok & np.asarray(days <= onb.TRAIN[1])


def check_reproduction(
    trained: Mapping[int, Sequence[float]], frozen: Mapping[int, Sequence[float]]
) -> None:
    for b in sorted(frozen):
        assert tuple(trained[b]) == tuple(frozen[b]), (
            f"block {b}: {trained[b]} != frozen {frozen[b]}"
        )


def check_keys(p: pd.DataFrame, other: pd.DataFrame) -> None:
    """Same (issue_date, hour, target_time) rows and the same y as P (the H50 walk-forwards
    share them)."""
    cols = [c for c in (*KEYS, "target_time") if c in p]
    a, b = p[cols].reset_index(drop=True), other[cols].reset_index(drop=True)
    assert a.equals(b), "keys differ from P's"
    assert np.allclose(
        p["y"].to_numpy(float), other["y"].to_numpy(float), equal_nan=True
    ), "y differs from P's"


def arm_spec(arm: str) -> Any:
    from eval_report import ne_points_spec, specs

    if arm == "P":
        return next(s for s in specs() if s.id == SERIES)
    if arm == "A":
        return ne_points_spec()
    # Z: the H50 placebo; no prospective logs (an absent directory globs nothing)
    return replace(
        ne_points_spec(), dev_preds="points_placebo", forecasts=Path("/nonexistent")
    )


def arm_frame(arm: str) -> tuple[pd.DataFrame, np.ndarray, Any]:
    """``ons_night_blend.series_frame`` for the arm's 13:00 input (up to DEV_END)."""
    from eval_report import build_series_frame

    from evaluation.protocol import load_protocol

    spec = arm_spec(arm)
    frame = build_series_frame(spec, load_protocol())
    dense = frame.attrs["dense"]
    frame.attrs = {}
    keep = (pd.to_datetime(frame["issue_date"]) <= DEV_END).to_numpy()
    frame, dense = frame[keep].reset_index(drop=True), dense[keep]
    last = (pd.Timestamp(DEV_END) + pd.Timedelta(days=1)).date()
    ons = onb.ons_history(SERIES, date(2024, 10, 1), last, onb.load_mapping())
    cols = ["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]
    out = attach_ons(frame[cols], ons)
    out["p_lo"], out["p_hi"] = (
        frame["conf_lo"].to_numpy(float),
        frame["conf_hi"].to_numpy(float),
    )
    return out, dense, spec


def _train_ok(rows: pd.DataFrame) -> pd.Series:
    day = pd.to_datetime(rows["issue_date"])
    ok = (day >= onb.TRAIN[0]) & (day <= onb.TRAIN[1])
    return ok & np.isfinite(rows[["y", "q0.5", "o", "g"]].to_numpy(float)).all(axis=1)


def stage_train() -> str:
    frames = {a: arm_frame(a)[0] for a in ("P", "A", "Z")}
    for a in ("A", "Z"):
        check_keys(frames["P"], frames[a])
    frozen = load_weights()[SERIES]
    check_reproduction(onb.train_weights(frames["P"], solar=False), frozen)
    lines = [
        "reprodução: a regra sobre P devolve exatamente [weights.ne_eol] de config/night_blend.toml"
    ]
    for a, name in (("A", "NA"), ("Z", "NZ")):
        rows = frames[a]
        w = onb.train_weights(rows, solar=False)
        sub = rows[_train_ok(rows)]
        lines.append(
            f"\n## {name} (entrada {a}): {len(sub)} linhas de treino, {sub['issue_date'].nunique()} dias"
        )
        for b in range(4):
            m = block_of(sub["hour"]) == b
            y = sub.loc[m, "y"].to_numpy(float)
            x, o, g = (sub.loc[m, c].to_numpy(float) for c in ("q0.5", "o", "g"))
            c = w[b][0] * x + w[b][1] * o + w[b][2] * g
            lines.append(
                f"bloco {b}: n {int(m.sum())}, pesos ({a},O,G) = {w[b]}, pesos de N0 {frozen[b]}, "
                f"RMSE treino {a} {onb.rmse(y, x):.1f} O {onb.rmse(y, o):.1f} G {onb.rmse(y, g):.1f} C {onb.rmse(y, c):.1f}"
            )
        lines.append(f"FROZEN[{name!r}] = {w}")
    return "\n".join(lines)


def _night(
    rows: pd.DataFrame, weights: Mapping[int, Sequence[float]], spec: Any
) -> pd.DataFrame:
    """The night arm on ``rows``: q50, interval and dense grid, keyed by (issue_date, hour)."""
    cf, dense = onb.c_arm(rows, weights, spec)
    out = pd.DataFrame(
        {
            "issue_date": rows["issue_date"].to_numpy(),
            "hour": rows["hour"].to_numpy(),
            "q50": cf["q0.5"].clip(0, spec.capacity).to_numpy(float),
            "lo": cf["conf_lo"].clip(0, spec.capacity).to_numpy(float),
            "hi": cf["conf_hi"].clip(0, spec.capacity).to_numpy(float),
        }
    )
    out["dense"] = list(dense)
    return out.set_index(KEYS)


def stage_describe() -> str:
    from evaluation.probabilistic import crps_dense_per_obs
    from models.d1 import block_bootstrap_skill

    assert FROZEN, "freeze NA and NZ (--stage train, then FROZEN) before describing"
    frozen = load_weights()[SERIES]
    fr = {a: arm_frame(a) for a in ("P", "A", "Z")}
    for a in ("A", "Z"):
        check_keys(fr["P"][0], fr[a][0])
    base, _, spec = fr["P"]
    nights = {
        "N0": _night(fr["P"][0], frozen, spec),
        "NA": _night(fr["A"][0], FROZEN["NA"], fr["A"][2]),
        "NZ": _night(fr["Z"][0], FROZEN["NZ"], fr["Z"][2]),
        "N1": _night(fr["A"][0], frozen, fr["A"][2]),
    }
    rows = base.set_index(KEYS)
    y = rows["y"].to_numpy(float)
    q = {
        a: fr[a][0]["q0.5"].clip(0, spec.capacity).to_numpy(float)
        for a in ("P", "A", "Z")
    }
    q["O"], q["G"] = rows["o"].to_numpy(float), rows["g"].to_numpy(float)
    q["MA"] = 0.5 * (q["A"] + q["G"])
    crps, cover = {}, {}
    for a in ("P", "A", "Z"):
        crps[a] = crps_dense_per_obs(np.nan_to_num(y), np.nan_to_num(fr[a][1]))
    crps["O"], crps["G"] = np.abs(y - q["O"]), np.abs(y - q["G"])
    ok = rows["y"].notna().to_numpy() & np.isfinite(
        np.c_[q["O"], q["G"], q["P"], q["A"], q["Z"]]
    ).all(axis=1)
    ok &= pd.to_datetime(rows.index.get_level_values("issue_date")) >= onb.TRAIN[0]
    for a in ("P", "A", "Z"):
        ok &= np.isfinite(fr[a][1]).all(axis=1)
    for n, night in nights.items():
        night = night.reindex(rows.index)
        dense = np.stack(
            [
                d if isinstance(d, np.ndarray) else np.full(fr["P"][1].shape[1], np.nan)
                for d in night["dense"]
            ]
        )
        q[n] = night["q50"].to_numpy(float)
        crps[n] = crps_dense_per_obs(np.nan_to_num(y), np.nan_to_num(dense))
        cover[n] = (y >= night["lo"].to_numpy(float)) & (
            y <= night["hi"].to_numpy(float)
        )
        ok &= np.isfinite(dense).all(axis=1) & np.isfinite(
            night[["q50", "lo", "hi"]].to_numpy(float)
        ).all(axis=1)
    days = pd.to_datetime(rows.index.get_level_values("issue_date"))
    free, train = windows(days, ok)
    hours = rows.index.get_level_values("hour").to_numpy(int)
    arms = ("N0", "NA", "NZ", "N1", "P", "A", "Z", "O", "G", "MA")

    def table(title: str, sel: np.ndarray) -> str:
        yy, recs = y[sel], {}
        for a in arms:
            recs[a] = {
                "RMSE (MW)": onb.rmse(yy, q[a][sel]),
                "CRPS (MW)": float(crps[a][sel].mean()) if a in crps else np.nan,
                "cob 80 %": float(cover[a][sel].mean()) if a in cover else np.nan,
                "viés %": 100 * float((q[a][sel] - yy).sum() / yy.sum()),
                "P(y<=q50)": float(np.mean(yy <= q[a][sel])),
            }
        return f"### {title} (n = {int(sel.sum())} horas, {days[sel].nunique()} dias)\n\n{pd.DataFrame(recs).T.round(3).to_markdown()}\n"

    lines = [
        "pesos por bloco (entrada, O, G): "
        + "; ".join(
            f"b{b}: N0 {frozen[b]}, NA {FROZEN['NA'][b]}, NZ {FROZEN['NZ'][b]}"
            for b in range(4)
        ),
        "",
        table("2026 fora da seleção (portão)", free),
        table("2025 (treino dos pesos; in-sample)", train),
    ]
    for b in range(4):
        lines.append(
            table(
                f"2026, bloco {b} ({6 * b:02d}-{6 * b + 5:02d} h-alvo)",
                free & (block_of(hours) == b),
            )
        )
    d = days[free].to_numpy()
    cis: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    pairs = [
        ("NA", "N0"),
        ("NA", "NZ"),
        ("NZ", "N0"),
        ("NA", "G"),
        ("NA", "O"),
        ("NA", "MA"),
        ("N1", "N0"),
        (
            "NA",
            "N1",
        ),  # post hoc, descriptive: the refit alone (Opus review, 2026-11-03)
        ("A", "P"),
    ]
    lines.append(
        "### Ganhos (positivo = o primeiro melhor), IC 95 % de bloco móvel de 7 dias, 2026\n"
    )
    for a, ref in pairs:
        rm = block_bootstrap_skill(y[free], q[a][free], q[ref][free], d)
        cis[(a, ref, "RMSE")] = rm
        txt = f"* {a} contra {ref}: RMSE do q50 {100 * rm[0]:+.2f} % [{100 * rm[1]:+.2f}; {100 * rm[2]:+.2f}]"
        if ref in crps:
            cr = crps_block_skill(crps[a][free], crps[ref][free], d)
            cis[(a, ref, "CRPS")] = cr
            note = (
                " (CRPS contra um ponto, favorece o primeiro)"
                if ref in ("O", "G")
                else ""
            )
            txt += f"; CRPS {100 * cr[0]:+.2f} % [{100 * cr[1]:+.2f}; {100 * cr[2]:+.2f}]{note}"
        lines.append(txt)
    cov = float(cover["NA"][free].mean())
    verdict = gate_passes(cis, cov)
    lines.append(
        f"\ncobertura de 80 % de NA em 2026: {cov:.3f}\n\n**G128: {'VALE' if verdict else 'NÃO VALE'}**"
    )
    return "\n".join(lines)


# The seed of NA's calibration history for the night shadow (scripts/forecast_night_shadow.py),
# added after the result: NA's raw quantiles on the issue days 2025-01-01..DEV_END, the
# recipe of the H68 seed (``ons_night_blend.stage_seed``) with A and FROZEN["NA"].
SEED_PATH = onb.SEED_DIR / "seed_ne_eol_h128_na.parquet"


def seed_rows(arm: str, weights: Mapping[int, Sequence[float]]) -> pd.DataFrame:
    rows, _, spec = arm_frame(arm)
    start = (pd.to_datetime(rows["issue_date"]) >= onb.TRAIN[0]).to_numpy()
    raw = apply_weights(rows[start], weights, spec.capacity)[onb.SEED_COLUMNS]
    return raw.sort_values(KEYS).reset_index(drop=True)


def stage_seed() -> str:
    """Write NA's seed once; first, the same recipe on P must give the H68 seed exactly."""
    if SEED_PATH.exists():
        raise FileExistsError(f"{SEED_PATH} exists: the seed is write-once")
    h68 = pd.read_parquet(onb.SEED_DIR / f"seed_{SERIES}.parquet")
    pd.testing.assert_frame_equal(seed_rows("P", load_weights()[SERIES]), h68)
    na = seed_rows("A", FROZEN["NA"])
    na.to_parquet(SEED_PATH)
    return (
        f"reprodução: a receita sobre P devolve exatamente seed_{SERIES}.parquet ({len(h68)} linhas)\n"
        f"NA: {len(na)} linhas, {na['issue_date'].nunique()} dias "
        f"({na['issue_date'].min():%Y-%m-%d}..{na['issue_date'].max():%Y-%m-%d}) -> {SEED_PATH}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = {"train": stage_train, "describe": stage_describe, "seed": stage_seed}
    parser.add_argument("--stage", choices=tuple(stages), required=True)
    args = parser.parse_args(argv)
    print(stages[args.stage]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
