"""The pieces of the night update (H68, docs/results/ons_night_blend.md) shared by the
experiment (``scripts/experiments/ons_night_blend.py``), the emission
(``scripts/forecast_night.py``) and the scoreboard (``scripts/night_scoreboard.py``).

P = the 13:00 D+1, O = ONS ``val_previsao``, G = ONS ``val_programado``;
C = w_P P + w_O O + w_G G with the weights of ``config/night_blend.toml``.
"""

# ruff: noqa: E501
from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/night_blend.toml"
MAPPING = ROOT / "config/ons_ne_mapping.csv"
TZ = "America/Fortaleza"
SERIES = ("cacimbas", "malhadinha", "ne_eol", "ne_sol")  # the priority order
TECH = {"cacimbas": "eol", "malhadinha": "eol", "ne_eol": "eol", "ne_sol": "sol"}
N_BLOCKS = 4
Weights = Mapping[int, Sequence[float]]


def block_of(hour: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(hour, int) // 6


def apply_weights(rows: pd.DataFrame, weights: Weights, cap: float) -> pd.DataFrame:
    """C as raw quantile rows: the shift ``q0.5(C) - q0.5(P)`` added to P's raw q0.1/q0.5/q0.9,
    clipped to [0, cap] and ordered. Rows without a finite O or G are dropped (never filled)."""
    cols = ["q0.1", "q0.5", "q0.9", "o", "g"]
    raw = rows[np.isfinite(rows[cols].to_numpy(float)).all(axis=1)].copy()
    w = np.array([weights[int(b)] for b in block_of(raw["hour"])], float).reshape(-1, 3)
    p50, o, g = (raw[c].to_numpy(float) for c in ("q0.5", "o", "g"))
    c50 = w[:, 0] * p50 + w[:, 1] * o + w[:, 2] * g
    shifted = raw[["q0.1", "q0.5", "q0.9"]].to_numpy(float) + (c50 - p50)[:, None]
    raw[["q0.1", "q0.5", "q0.9"]] = np.sort(np.clip(shifted, 0.0, cap), axis=1)
    raw["w_p"], raw["w_o"], raw["w_g"] = w[:, 0], w[:, 1], w[:, 2]
    return raw


def load_config(path: Path = CONFIG) -> dict:
    """``weights`` {series: {block: (w_P, w_O, w_G)}}, ``start`` (first issue day, or ``None``),
    ``stop`` (first day NOT issued: the re-issue stopped by an abandon rule, or ``None``)
    and ``family`` (the series of the product Holm family; the others are descriptive)."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    weights = {
        s: {int(k[1:]): tuple(float(x) for x in v) for k, v in d.items()}
        for s, d in raw["weights"].items()
    }
    start, stop = (raw.get("emission", {}).get(k) for k in ("start", "stop"))
    return {
        "weights": weights,
        "start": date.fromisoformat(start) if start else None,
        "stop": date.fromisoformat(stop) if stop else None,
        "family": list(raw.get("family", {}).get("members", [])),
    }


def load_weights(
    path: Path = CONFIG,
) -> dict[str, dict[int, tuple[float, float, float]]]:
    return load_config(path)["weights"]


def hourly_from_wide(wide: pd.DataFrame, codes: set[str], day: date) -> pd.DataFrame:
    """O (``o`` = val_previsao) and G (``g`` = val_programado) of the archived day: sum over
    ``codes``, hour = mean of its two patamares (patamar 1 = 00:00-00:30); an hour missing
    one of them (for any point) is dropped, never extrapolated."""
    sel = wide[wide["cod_usinapdp"].str.strip().isin(codes)]
    out = {}
    for name, prefix in (("o", "prev"), ("g", "prog")):
        cols = [f"{prefix}_{k:02d}" for k in range(1, 49)]
        half = sel[cols].sum(axis=0, skipna=False).to_numpy(float)
        out[name] = half.reshape(24, 2).mean(axis=1)
    idx = pd.date_range(pd.Timestamp(day, tz=TZ), periods=24, freq="h")
    return pd.DataFrame(out, index=idx).dropna()


def ne_codes(mapping: pd.DataFrame, tip: str) -> set[str]:
    return set(mapping.loc[(mapping["sub"] == "NE") & (mapping["tip"] == tip), "pdp"])


def key(ts: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(ts, utc=True))


def attach_ons(rows: pd.DataFrame, ons: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with ``o`` and ``g`` on ``target_time`` (NaN where the ONS has no hour)."""
    look = ons.copy()
    look.index = key(look.index)
    look = look[~look.index.duplicated(keep="last")]
    j = look.reindex(key(rows["target_time"]))
    out = rows.copy()
    out["o"], out["g"] = j["o"].to_numpy(float), j["g"].to_numpy(float)
    return out


def crps_block_skill(
    crps: Sequence[float],
    ref: Sequence[float],
    blocks: Sequence,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    block_days: int = 7,
) -> tuple[float, float, float]:
    """``1 - mean CRPS / mean CRPS of the reference`` with a 95 % moving-block bootstrap CI
    (the resampling of ``models.d1.block_bootstrap_skill``); positive = better."""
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
