#!/usr/bin/env python
"""H67 `ne_scale_hl`: the constant-scale model (H66, S) plus the per-cell correction of H60.

Pre-registered in docs/results/ne_scale_hl.md (read it first). Only local caches (no API).
Reuses ``ne_scale_const`` (the S walk-forward seed, the block CI of the CRPS, the gate) and
``ne_bias_hl`` (terciles, the choice of beta, the P/B/H arms).

* ``--stage train``: on the 2025 issue days, the tercile cuts of the raw q0.5 **of S** (MW)
  and the beta of the grid with the lowest RMSE of the q50. Prints the values to freeze in
  ``FROZEN`` below and in the doc, before any evaluation outside the training.
* ``--stage describe``: P, B, H, S and X (``ne_scale_hl``) on the same eligible rows of the
  development period, and the gate G on 2026-01-01 .. 2026-10-12: X against H and against
  B, lower bound of the 95 % moving-block (7 days) CI > 0 on the RMSE of the q50 and the
  full CRPS. Descriptive: no verdict.

    PYTHONPATH=src:scripts python scripts/experiments/ne_scale_hl.py --stage train
    PYTHONPATH=src:scripts python scripts/experiments/ne_scale_hl.py --stage describe
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
from typing import Any

import ne_bias_hl as hl
import ne_scale_const as sc
import pandas as pd

# The training choices (docs/results/ne_scale_hl.md, "Resultado"), copied here after
# `--stage train` and before any evaluation outside 2025; None until then.
FROZEN: dict[str, Any] | None = {"cuts": (9867.0, 14113.0), "beta": 0.75}
ARMS = ("P", "B", "H", "S", "X")


def frozen() -> dict[str, Any]:
    if FROZEN is None:
        raise RuntimeError(
            "freeze the training choices (--stage train) in FROZEN first"
        )
    return FROZEN


def s_preds(preds: pd.DataFrame, seed: pd.DataFrame) -> pd.DataFrame:
    """The rows of the correction: S's raw q0.1/q0.5/q0.9 with the observed ``y``."""
    return sc.seed_raw(preds, seed)


def train(preds: pd.DataFrame, seed: pd.DataFrame, cap: float) -> dict:
    """H60's rule (terciles of the raw q0.5, beta by the lowest q50 RMSE, 2025) on S."""
    return hl.train(s_preds(preds, seed), cap)


def correct(raw: pd.DataFrame, cap: float, *, cuts, beta: float) -> pd.DataFrame:  # noqa: ANN001
    import shadow

    return shadow.hl_bias_correct(raw, cap, cuts=cuts, beta=beta)


def build_arms(preds: pd.DataFrame, cap: float, seed: pd.DataFrame) -> dict:
    import shadow

    built = sc.arms_with_s(preds, cap, seed)
    fixed = frozen()
    raw = correct(s_preds(preds, seed), cap, cuts=fixed["cuts"], beta=fixed["beta"])
    raw = raw.loc[preds.index]
    assert (raw[hl.KEYS].to_numpy() == preds[hl.KEYS].to_numpy()).all()
    built["X"] = shadow._frame(raw, "eol")  # noqa: SLF001
    return built


def describe(preds: pd.DataFrame, cap: float, seed: pd.DataFrame) -> str:
    built = build_arms(preds, cap, seed)
    return sc.describe_arms(
        preds, cap, built, focus="X", arms=ARMS, refs=("H", "B", "S", "P")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("train", "describe"), required=True)
    args = parser.parse_args(argv)
    _, preds, spec = hl.load()
    seed = pd.read_parquet(sc.SEED_PATH)
    if args.stage == "train":
        res = train(preds, seed, spec.capacity)
        print(f"treino {hl.TRAIN[0]}..{hl.TRAIN[1]}: {res['n']} linhas com y")
        print(
            f"cortes (terços do q0.5 cru de S, MW): c1 = {res['cuts'][0]:.0f}, c2 = {res['cuts'][1]:.0f}"
        )
        print(f"RMSE do q50 de S sem correção: {res['raw_rmse']:.2f} MW")
        for beta, value in res["rmse"].items():
            print(
                f"beta {beta}: RMSE {value:.2f} MW ({100 * (value / res['raw_rmse'] - 1):+.2f} %)"
            )
        print(f"beta* = {res['beta']}")
    else:
        print(describe(preds, spec.capacity, seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
