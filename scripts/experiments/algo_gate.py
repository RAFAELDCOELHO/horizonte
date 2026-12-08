"""Shared pieces of the H83, H84 and H85 studies (pit_recal, recency_weights,
nwp_disagreement): the block-bootstrap CI at any level, the pre-registration sha256
and the "## Resultado" writer, and the small metrics of the gates."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HEADER = "## Resultado"
DEVIATION = "## Desvio do pré-registro"
ALPHA_DECISIVE = 0.05 / 3  # Bonferroni over the 3 decisive cells (98.33 % CI)
GAIN_MIN = 0.01  # 1.0 % full-CRPS gain, point estimate
COVER = (0.77, 0.83)  # 0.80 +- 0.03
CONTROL_MIN = -0.005  # Malhadinha: point estimate >= -0.5 %
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
CELLS = ("ne_eol", "ne_sol", "cacimbas")
CONTROL = "malhadinha"
LABEL = {
    "ne_eol": "NE eólica",
    "ne_sol": "NE solar",
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
}


def _prereg_end(doc: str) -> int:
    """Index of the newline that ends the pre-registration: the first of the
    ``## Resultado`` and ``## Desvio do pré-registro`` headings (or the end)."""
    start = doc.index("## Pré-registro")
    ends = [
        i
        for i in (doc.find("\n" + HEADER, start), doc.find("\n" + DEVIATION, start))
        if i >= 0
    ]
    return min(ends) if ends else len(doc)


def prereg_sha(doc: str) -> str:
    """sha256 of the text from ``## Pré-registro`` up to the line before the first
    ``## Resultado`` or ``## Desvio do pré-registro`` (or the end of the file), trailing
    newlines stripped (the rule the docs state)."""
    text = doc[doc.index("## Pré-registro") : _prereg_end(doc)]
    return hashlib.sha256(text.rstrip("\n").encode()).hexdigest()


def write_result(doc: Path, sha_prefix: str, text: str) -> None:
    """Replace (or insert) the "## Resultado" section between the pre-registration
    and the "## Desvio do pré-registro" section; the pre-registration (sha checked
    first) and the deviation section stay as they are."""
    body = doc.read_text()
    if not prereg_sha(body).startswith(sha_prefix):
        raise SystemExit("the pre-registration text changed: refusing to write")
    head = body[: _prereg_end(body)].rstrip("\n")
    dev = body.find("\n" + DEVIATION)
    tail = "" if dev < 0 else body[dev + 1 :]
    doc.write_text(
        head + "\n\n" + text.rstrip("\n") + "\n" + ("\n" + tail if tail else "")
    )


def block_skill_ci(
    a: np.ndarray,
    ref: np.ndarray,
    days: np.ndarray,
    *,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 0,
    block_days: int = 7,
) -> tuple[float, float, float]:
    """``1 - sum(a) / sum(ref)`` with a moving-block bootstrap CI of ``1 - alpha``
    (the resampling of ``night_blend.crps_block_skill``: per-day sums, 7-day blocks,
    1000 draws, seed 0); positive = ``a`` better. ``alpha = 0.05`` is that function."""
    a, r = np.asarray(a, float), np.asarray(ref, float)
    unique, inverse = np.unique(np.asarray(days), return_inverse=True)
    day_a, day_r = np.bincount(inverse, a), np.bincount(inverse, r)
    n_days = len(unique)
    width = max(1, min(int(block_days), n_days // 2))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, n_blocks))
    draws = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]
    skills = 1.0 - day_a[draws].sum(axis=1) / day_r[draws].sum(axis=1)
    low, high = np.percentile(skills, [50 * alpha, 100 - 50 * alpha])
    return float(1.0 - a.sum() / r.sum()), float(low), float(high)


def gain(a: np.ndarray, ref: np.ndarray) -> float:
    """Point estimate ``1 - mean(a) / mean(ref)``."""
    return float(1.0 - np.mean(a) / np.mean(ref))


def rmse(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(q, float)) ** 2)))


def p_le(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.mean(np.asarray(y, float) <= np.asarray(q, float)))


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def pit_max_dev(pit: np.ndarray, bins: int = 10) -> float:
    """Largest ``|share - 1/bins|`` of the PIT histogram (0 = flat)."""
    from evaluation.probabilistic import pit_histogram

    return float(np.max(np.abs(pit_histogram(pit, bins) - 1.0 / bins)))


def by_year(days: np.ndarray) -> dict[int, np.ndarray]:
    year = pd.DatetimeIndex(days).year.to_numpy()
    return {int(y): year == y for y in np.unique(year)}


def pct(t: tuple[float, float, float] | list[float], digits: int = 2) -> str:
    """``+x,xx % [+l,ll; +h,hh]`` (Portuguese decimal comma)."""
    s, lo, hi = (100 * v for v in t)
    f = f"{{:+.{digits}f}}"
    return (f"{f.format(s)} % [{f.format(lo)}; {f.format(hi)}]").replace(".", ",")


def pt(value: float, digits: int = 2) -> str:
    return f"{100 * value:+.{digits}f} %".replace(".", ",")


def num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def yes(flag: bool) -> str:
    return "vale" if flag else "não vale"


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
