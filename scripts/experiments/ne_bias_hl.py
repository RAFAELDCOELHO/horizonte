#!/usr/bin/env python
"""H60 `ne_bias_hl`: the training of its two free choices and its descriptive evaluation.

Pre-registered in docs/results/ne_bias_hl.md (read it first). Only local caches (no API).

* ``--stage train``: on the 2025 issue days, the tercile cuts of the raw q0.5 (MW) and the
  beta of the grid with the lowest RMSE of the q50. Prints the values to freeze in
  ``shadow.NE_BIAS_HL``.
* ``--stage describe``: P (production), B (``ne_bias``) and H (``ne_bias_hl``) on the same
  eligible rows of the development period (issue days 2025-01-01 .. 2026-10-12): P(y <= q50),
  RMSE of the q50, full CRPS (aligned 99-level grid), coverage, by year and by month of the
  issue day. Descriptive, no verdict: 2025 is in-sample for the training choices.

    PYTHONPATH=src:scripts python scripts/experiments/ne_bias_hl.py --stage train
    PYTHONPATH=src:scripts python scripts/experiments/ne_bias_hl.py --stage describe
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
from collections.abc import Mapping

import numpy as np
import pandas as pd

TRAIN = ("2025-01-01", "2025-12-31")  # issue days of the training
OUT_OF_SELECTION = "2026-01-01"  # first issue day the training never saw
BETA_GRID = (0.25, 0.5, 0.75, 1.0)
ARMS = ("P", "B", "H")
KEYS = ["issue_date", "hour"]


def terciles(q50: np.ndarray) -> tuple[float, float]:
    """The 1/3 and 2/3 quantiles of the raw q0.5, in whole MW."""
    lo, hi = np.quantile(np.asarray(q50, float), [1 / 3, 2 / 3])
    return float(round(lo)), float(round(hi))


def choose_beta(rmse_by_beta: Mapping[float, float]) -> float:
    """The beta with the lowest RMSE; a tie goes to the smaller beta."""
    return min(rmse_by_beta, key=lambda b: (rmse_by_beta[b], b))


def rmse(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(q, float)) ** 2)))


def p_le(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.mean(np.asarray(y, float) <= np.asarray(q, float)))


def load():  # noqa: ANN201
    """The eval_report frame of the NE wind (dev + warm-up + prospective rows) and its spec."""
    from eval_report import build_series_frame, specs

    from evaluation.protocol import load_protocol

    spec = next(s for s in specs() if s.id == "ne_eol")
    frame = build_series_frame(spec, load_protocol())
    preds = frame[["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]]
    preds = preds.sort_values(KEYS).reset_index(drop=True)
    preds.attrs = {}  # the dense arrays of the frame would break pandas' concat
    return frame, preds, spec


def train(preds: pd.DataFrame, cap: float) -> dict:
    import shadow

    day = pd.to_datetime(preds["issue_date"])
    rows = (day >= TRAIN[0]) & (day <= TRAIN[1]) & preds["y"].notna()
    cuts = terciles(preds.loc[rows, "q0.5"].to_numpy())
    y = preds.loc[rows, "y"].to_numpy(float)
    out: dict = {
        "cuts": cuts,
        "n": int(rows.sum()),
        "raw_rmse": rmse(y, preds.loc[rows, "q0.5"].clip(0, cap)),
        "rmse": {},
    }
    for beta in BETA_GRID:
        fixed = shadow.hl_bias_correct(preds, cap, cuts=cuts, beta=beta)
        out["rmse"][beta] = rmse(y, fixed.loc[rows[rows].index, "q0.5"])
    out["beta"] = choose_beta(out["rmse"])
    return out


def arms(preds: pd.DataFrame, cap: float) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Replayed conformal frame and aligned dense quantiles of each arm, same row order."""
    import shadow

    from models.d1 import WIND_BIAS, recent_bias_correct

    fixed = {
        "P": preds,
        "B": recent_bias_correct(preds, cap, **WIND_BIAS),
        "H": shadow.hl_bias_correct(preds, cap),
    }
    out = {}
    for name, raw in fixed.items():
        raw = raw.loc[preds.index]
        assert (raw[KEYS].to_numpy() == preds[KEYS].to_numpy()).all()
        out[name] = shadow._frame(raw, "eol")  # noqa: SLF001
    return out


def score(
    group: pd.DataFrame,
    built: Mapping[str, tuple],
    cap: float,
    crps: Mapping[str, np.ndarray],
) -> dict:
    y = group["y"].to_numpy(float)
    row: dict = {"n": len(group)}
    for name in ARMS:
        frame = built[name][0].loc[group.index]
        q50 = frame["q0.5"].clip(0, cap).to_numpy(float)
        row[f"P {name}"] = p_le(y, q50)
        row[f"RMSE {name}"] = rmse(y, q50)
        row[f"CRPS {name}"] = float(crps[name][group.index].mean())
        row[f"cob {name}"] = float(
            np.mean(
                (y >= frame["conf_lo"].clip(0, cap))
                & (y <= frame["conf_hi"].clip(0, cap))
            )
        )
    for ref in ("P", "B"):
        row[f"dRMSE H/{ref} %"] = 100 * (row["RMSE H"] / row[f"RMSE {ref}"] - 1)
        row[f"dCRPS H/{ref} %"] = 100 * (row["CRPS H"] / row[f"CRPS {ref}"] - 1)
    return row


def describe(frame: pd.DataFrame, preds: pd.DataFrame, cap: float) -> str:
    from evaluation.probabilistic import crps_dense_per_obs
    from models.d1 import block_bootstrap_skill

    built = arms(preds, cap)
    # the machinery check: the P arm is eval_report's own frame
    same = np.allclose(
        built["P"][0]["conf_lo"].to_numpy(float),
        frame.sort_values(KEYS).reset_index(drop=True)["conf_lo"].to_numpy(float),
        equal_nan=True,
    )
    day = pd.to_datetime(preds["issue_date"])
    ok = (day >= "2025-01-01") & (day <= "2026-10-12") & preds["y"].notna()
    for name in ARMS:
        fr, dense = built[name]
        ok &= (
            np.isfinite(dense).all(axis=1)
            & fr["conf_lo"].notna()
            & fr["conf_hi"].notna()
        )
    crps = {
        n: crps_dense_per_obs(preds["y"].to_numpy(float), built[n][1]) for n in ARMS
    }
    dev = preds[ok].copy()
    dev["year"] = pd.to_datetime(dev["issue_date"]).dt.year
    dev["month"] = pd.to_datetime(dev["issue_date"]).dt.strftime("%Y-%m")
    free = pd.to_datetime(dev["issue_date"]) >= OUT_OF_SELECTION
    lines = [
        f"P arm equals eval_report's conformal interval: {same}; eligible rows: {len(dev)} "
        f"({dev['issue_date'].nunique()} issue days)\n"
    ]

    def table(title: str, groups: Mapping[str, pd.DataFrame]) -> None:
        t = pd.DataFrame({k: score(g, built, cap, crps) for k, g in groups.items()}).T
        t["n"] = t["n"].astype(int)
        lines.append(f"### {title}\n{t.round(3).to_markdown()}\n")

    table(
        "por ano do dia de emissão (2025 in-sample; 2026 fora da seleção) e totais",
        {
            "2025 (in-sample)": dev[dev["year"] == 2025],
            "2026 (fora da seleção)": dev[free],
            "dev total": dev,
        },
    )
    table("por mês do dia de emissão", {k: g for k, g in dev.groupby("month")})
    lines.append(
        "### ganho do RMSE do q50 de H, IC 95 % de bloco de 7 dias (positivo = H melhor)\n"
    )
    for label, g in (("2026 fora da seleção", dev[free]), ("dev total", dev)):
        y = g["y"].to_numpy(float)
        q = {
            n: built[n][0].loc[g.index, "q0.5"].clip(0, cap).to_numpy(float)
            for n in ARMS
        }
        for ref in ("P", "B"):
            s, lo, hi = block_bootstrap_skill(
                y, q["H"], q[ref], g["issue_date"].to_numpy()
            )
            lines.append(
                f"* {label}, H contra {ref}: {100 * s:+.2f} % [{100 * lo:+.2f}; {100 * hi:+.2f}]"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("train", "describe"), required=True)
    args = parser.parse_args(argv)
    frame, preds, spec = load()
    if args.stage == "train":
        res = train(preds, spec.capacity)
        print(f"treino {TRAIN[0]}..{TRAIN[1]}: {res['n']} linhas com y")
        print(
            f"cortes (terços do q0.5 cru, MW): c1 = {res['cuts'][0]:.0f}, c2 = {res['cuts'][1]:.0f}"
        )
        print(f"RMSE do q50 sem correção: {res['raw_rmse']:.2f} MW")
        for beta, value in res["rmse"].items():
            print(
                f"beta {beta}: RMSE {value:.2f} MW ({100 * (value / res['raw_rmse'] - 1):+.2f} %)"
            )
        print(f"beta* = {res['beta']}")
    else:
        print(describe(frame, preds, spec.capacity))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
