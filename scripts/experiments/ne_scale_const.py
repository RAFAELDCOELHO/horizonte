#!/usr/bin/env python
"""H66 `ne_scale_const`: the NE wind model with a constant `scale` per fit, and its gate G.

Pre-registered in docs/results/ne_scale_const.md (read it first). Only local caches (no API).

* ``--stage seed``: the monthly walk-forward of the production recipe (q0.1/q0.5/q0.9,
  expanding window, ``operational_d1.fit_month_model``'s rule) with ``scale`` replaced by
  one constant per fit, ``c_fit`` = the production ``scale`` of the training row of the
  latest issue day. Writes ``data/processed/ne_scale_const/ne_eol.parquet`` (raw quantiles,
  out of sample: the calibration history of the shadow before its own logs exist).
* ``--stage describe``: P (production), B (``ne_bias``), H (``ne_bias_hl``) and S
  (``ne_scale_const``) on the same eligible rows of the development period, plus the gate
  G on the out-of-selection slice (issue days 2026-01-01 .. 2026-10-12): S against H and
  against B, lower bound of the 95 % moving-block (7 days) CI > 0 on both the RMSE of the
  q50 and the full CRPS. Descriptive: no verdict.

    PYTHONPATH=src:scripts python scripts/experiments/ne_scale_const.py --stage seed
    PYTHONPATH=src:scripts python scripts/experiments/ne_scale_const.py --stage describe
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED_PATH = ROOT / "data/processed/ne_scale_const/ne_eol.parquet"
DOC = ROOT / "docs/results/ne_scale_const.md"
QS = ("q0.1", "q0.5", "q0.9")
DEV_END = "2026-10-12"
ARMS = ("P", "B", "H", "S")
KEYS = ["issue_date", "hour"]


def c_fit(train: pd.DataFrame) -> float:
    """The constant of a fit: the production ``scale`` of the training row of the latest
    issue day (only rows already in the training window; no test row can reach it)."""
    ok = train[np.isfinite(train["scale"]) & (train["scale"] > 0)]
    return float(ok.loc[ok["issue_date"] == ok["issue_date"].max(), "scale"].iloc[0])


def fit_const(
    train: pd.DataFrame,
    features: Sequence[str],
    *,
    c: float | None = None,
    params: dict[str, Any] | None = None,
):  # noqa: ANN201
    """The production model fitted with ``scale = c`` on every training row."""
    from models.d1 import D1QuantileModel

    c = c_fit(train) if c is None else float(c)
    model = D1QuantileModel(features, params=params).fit(train.assign(scale=c))
    return model, c


def predict_const(model, c: float, frame: pd.DataFrame) -> pd.DataFrame:  # noqa: ANN001
    """MW quantiles of a fit: the served rows get the fit's constant, not their own scale."""
    return model.predict(frame.assign(scale=c))


def fit_month(
    frame: pd.DataFrame,
    features: Sequence[str],
    month: pd.Timestamp,
    *,
    params: dict[str, Any] | None = None,
):  # noqa: ANN201
    """``operational_d1.fit_month_model``'s window (targets observed by the cutoff of the
    month's first issue day, from ``NWP_TRAIN_START``) with the constant scale."""
    from operational_d1 import NWP_TRAIN_START, assert_nwp_complete

    from data.operational import obs_cutoff

    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    assert_nwp_complete(train, list(features))
    return fit_const(train, features, params=params)


def walk_forward(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Monthly walk-forward, raw q0.1/q0.5/q0.9 out of sample, as the production backtest."""
    from operational_d1 import WARMUP_START

    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        model, c = fit_month(frame, features, month)
        pred = predict_const(model, c, test)
        part = test[["issue_date", "hour", "target_time", "y", "scale"]].copy()
        part[list(QS)] = pred[list(QS)].to_numpy()
        part["c_fit"] = c
        out.append(part)
    return pd.concat(out, ignore_index=True)


def crps_block_skill(
    crps: Sequence[float],
    ref: Sequence[float],
    blocks: Sequence[Any],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    block_days: int = 7,
) -> tuple[float, float, float]:
    """``1 - mean CRPS / mean CRPS of the reference`` with a 95 % moving-block bootstrap
    CI (same resampling as ``models.d1.block_bootstrap_skill``); positive = better."""
    a, r = np.asarray(crps, float), np.asarray(ref, float)
    unique, inverse = np.unique(np.asarray(blocks), return_inverse=True)
    day_a, day_r = np.bincount(inverse, a), np.bincount(inverse, r)
    n_days = len(unique)
    width = max(1, min(int(block_days), n_days // 2))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, n_blocks))
    draws = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]
    skills = 1.0 - day_a[draws].sum(axis=1) / day_r[draws].sum(axis=1)
    low, high = np.percentile(skills, [2.5, 97.5])
    return float(1.0 - a.sum() / r.sum()), float(low), float(high)


def gate_passes(cis: Mapping[tuple[str, str], tuple[float, float, float]]) -> bool:
    """G: S against H and against B, the lower bound of the CI > 0 on RMSE and on CRPS."""
    need = [(ref, metric) for ref in ("H", "B") for metric in ("RMSE", "CRPS")]
    return all(cis[k][1] > 0 for k in need)


def preregistration_sha256(text: str) -> str:
    """sha256 of the text from '## Pré-registro' up to '## Resultado', trailing blanks off."""
    a = text.index("## Pré-registro")
    b = text.find("## Resultado")
    return hashlib.sha256(
        text[a : b if b >= 0 else len(text)].rstrip().encode()
    ).hexdigest()


def seed_stage() -> pd.DataFrame:
    from wind_bias_drift import build_frame

    frame, feats = build_frame()
    seed = walk_forward(frame, feats)
    SEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    seed.to_parquet(SEED_PATH)
    return seed


def seed_raw(preds: pd.DataFrame, seed: pd.DataFrame) -> pd.DataFrame:
    """``preds`` with the raw q0.1/q0.5/q0.9 of the seed (S) on the same keys, NaN where
    the seed has no row."""
    mine = seed.drop_duplicates(KEYS).set_index(KEYS)[list(QS)]
    raw = preds.copy()
    joined = mine.reindex(pd.MultiIndex.from_frame(raw[KEYS]))
    raw[list(QS)] = joined.to_numpy()
    return raw


def arms_with_s(preds: pd.DataFrame, cap: float, seed: pd.DataFrame):  # noqa: ANN201
    """The P/B/H arms of ``ne_bias_hl`` plus S: the seed's raw quantiles on the same rows."""
    import ne_bias_hl as hl
    import shadow

    built = hl.arms(preds, cap)
    built["S"] = shadow._frame(seed_raw(preds, seed), "eol")  # noqa: SLF001
    return built


def describe_arms(
    preds: pd.DataFrame,
    cap: float,
    built: Mapping[str, tuple],
    *,
    focus: str,
    arms: Sequence[str],
    refs: Sequence[str],
) -> str:
    """Tables of ``arms`` on the rows eligible in all of them, and the gate of ``focus``
    against every ``refs`` (the gate itself is ``focus`` against H and B)."""
    import ne_bias_hl as hl

    from evaluation.probabilistic import crps_dense_per_obs
    from models.d1 import block_bootstrap_skill

    day = pd.to_datetime(preds["issue_date"])
    ok = (day >= "2025-01-01") & (day <= DEV_END) & preds["y"].notna()
    for name in arms:
        fr, dense = built[name]
        ok &= (
            np.isfinite(dense).all(axis=1)
            & fr["conf_lo"].notna()
            & fr["conf_hi"].notna()
        )
    crps = {
        n: crps_dense_per_obs(preds["y"].to_numpy(float), built[n][1]) for n in arms
    }
    dev = preds[ok].copy()
    dev["year"] = pd.to_datetime(dev["issue_date"]).dt.year
    dev["month"] = pd.to_datetime(dev["issue_date"]).dt.strftime("%Y-%m")
    free = pd.to_datetime(dev["issue_date"]) >= hl.OUT_OF_SELECTION
    lines = [
        f"eligible rows (arms {''.join(arms)}): {len(dev)} ({dev['issue_date'].nunique()} issue days); "
        f"dev rows with y and no row in some arm: {int(((day >= '2025-01-01') & (day <= DEV_END) & preds['y'].notna()).sum() - len(dev))}\n"
    ]

    def q50(g: pd.DataFrame, n: str) -> np.ndarray:
        return built[n][0].loc[g.index, "q0.5"].clip(0, cap).to_numpy(float)

    def score(g: pd.DataFrame) -> dict:
        y = g["y"].to_numpy(float)
        row: dict = {"n": len(g)}
        for n in arms:
            q = q50(g, n)
            fr = built[n][0].loc[g.index]
            row[f"P {n}"] = hl.p_le(y, q)
            row[f"vies {n} %"] = 100 * float((q - y).sum() / y.sum())
            row[f"RMSE {n}"] = hl.rmse(y, q)
            row[f"CRPS {n}"] = float(crps[n][g.index].mean())
            row[f"cob {n}"] = float(
                np.mean(
                    (y >= fr["conf_lo"].clip(0, cap))
                    & (y <= fr["conf_hi"].clip(0, cap))
                )
            )
        for ref in refs:
            row[f"dRMSE {focus}/{ref} %"] = 100 * (
                row[f"RMSE {focus}"] / row[f"RMSE {ref}"] - 1
            )
            row[f"dCRPS {focus}/{ref} %"] = 100 * (
                row[f"CRPS {focus}"] / row[f"CRPS {ref}"] - 1
            )
        return row

    def table(
        title: str,
        groups: Mapping[str, pd.DataFrame],
        cols: Sequence[str] | None = None,
    ) -> None:
        t = pd.DataFrame({k: score(g) for k, g in groups.items()}).T
        t["n"] = t["n"].astype(int)
        if cols:
            t = t[["n", *cols]]
        lines.append(f"### {title}\n{t.round(3).to_markdown()}\n")

    hour = dev["hour"].astype(int)
    table(
        "por ano do dia de emissão (2025 e 2026 fora da seleção) e total",
        {
            "2025": dev[dev["year"] == 2025],
            "2026 (fora da seleção)": dev[free],
            "dev total": dev,
        },
    )
    table(
        "2026 fora da seleção: dia (06 a 17 h-alvo) e resto",
        {
            "dia": dev[free & hour.between(6, 17)],
            "resto": dev[free & ~hour.between(6, 17)],
        },
    )
    table("por mês do dia de emissão", {k: g for k, g in dev.groupby("month")})

    lines.append(
        f"### portão G: ganho de {focus} (positivo = {focus} melhor), IC 95 % de bloco móvel de 7 dias\n"
    )
    cis: dict[tuple[str, str], tuple[float, float, float]] = {}
    for label, g in (
        ("2026 fora da seleção", dev[free]),
        ("dev total (informativo)", dev),
        ("2025 (informativo)", dev[dev["year"] == 2025]),
    ):
        y, days = g["y"].to_numpy(float), g["issue_date"].to_numpy()
        for ref in refs:
            rm = block_bootstrap_skill(y, q50(g, focus), q50(g, ref), days)
            cr = crps_block_skill(crps[focus][g.index], crps[ref][g.index], days)
            lines.append(
                f"* {label}, {focus} contra {ref}: RMSE do q50 {100 * rm[0]:+.2f} % [{100 * rm[1]:+.2f}; {100 * rm[2]:+.2f}]; CRPS completo {100 * cr[0]:+.2f} % [{100 * cr[1]:+.2f}; {100 * cr[2]:+.2f}]"
            )
            if label.startswith("2026") and ref in ("H", "B"):
                cis[(ref, "RMSE")], cis[(ref, "CRPS")] = rm, cr
    verdict = "VALE" if gate_passes(cis) else "NÃO VALE"
    lines.append(
        f"\n**G {verdict}** (2026-01-01..{DEV_END}: {focus} contra H e contra B, limite inferior do IC > 0 em RMSE do q50 e em CRPS completo)\n"
    )
    return "\n".join(lines) + "\n"


def describe(preds: pd.DataFrame, cap: float, seed: pd.DataFrame) -> str:
    built = arms_with_s(preds, cap, seed)
    text = describe_arms(preds, cap, built, focus="S", arms=ARMS, refs=("H", "B", "P"))
    month = pd.to_datetime(seed["issue_date"]).dt.strftime("%Y-%m")
    per_fit = seed.groupby(month)["c_fit"].first().round(0).astype(int)
    return text + f"c_fit por ajuste mensal: {per_fit.to_dict()}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("seed", "describe"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.stage == "seed":
        seed = seed_stage()
        print(
            f"seed: {len(seed)} rows, {seed['issue_date'].nunique()} issue days -> {SEED_PATH}"
        )
        return 0
    import ne_bias_hl as hl

    _, preds, spec = hl.load()
    print(describe(preds, spec.capacity, pd.read_parquet(SEED_PATH)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
