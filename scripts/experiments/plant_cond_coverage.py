#!/usr/bin/env python
"""H133: does a calibrator conditioned on what the issue knows (the model's own spread,
or the forecast level) cut the conditional coverage error of the plants' 80 % band
without a less stable band? Pre-registration (text only, committed before this code):
``docs/results/plant_cond_coverage.md``.

Offline only (``NEML_NWP_OFFLINE=1``): the scoreboard frame of ``eval_report`` (the
committed calibration seed, realized in cache), replayed through the production
``dense_walk_forward`` with each arm's calibrator.

    export PYTHONPATH=src:scripts:scripts/experiments
    NEML_NWP_OFFLINE=1 python scripts/experiments/plant_cond_coverage.py
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from aifs_d1 import block_draws, gain_draws
from multi_nwp import shuffle_days
from operational_d1 import ACI_GAMMA, ALPHA, CALIBRATOR, CONFORMAL_WINDOW
from pit_by_cut_state import load_cut
from scipy import stats

from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward, pit_values
from evaluation.protocol import PROTOCOL_PATH, load_protocol
from models.d1 import MondrianMedian

logger = logging.getLogger("plant_cond_coverage")

SERIES = ("cacimbas", "malhadinha")
CANDIDATES = ("N", "L")
NOMINAL = 0.80
LEVEL_EDGES = (1 / 3, 2 / 3)  # q50 / capacity classes of L, fixed a priori
N_CLASSES = len(LEVEL_EDGES) + 1
BLOCK_HOURS = 6
CI_FAMILY = (0.625, 99.375)  # 98.75 %: Bonferroni over m = 4 (2 plants x 2 arms)
COVER_BAND = (0.78, 0.82)
ECC_HOUR_SLACK = 0.005
CRPS_FLOOR = -0.005
INSTABILITY_MAX = 1.05
CUT_FRAC = 0.01  # an hour "with cut": ONS cut > 1 % of the capacity
RESULTS = Path("data/processed/plant_cond_coverage/results.json")


def calibrator(normalised: bool = False) -> MondrianMedian:
    """The served plant calibrator (``mondrian_median_aci``); ``normalised``: N."""
    assert CALIBRATOR["eol"] == "mondrian_median_aci"
    return MondrianMedian(
        CONFORMAL_WINDOW,
        miscoverage=2 * ALPHA,
        gamma=ACI_GAMMA,
        normalised_hours=range(24) if normalised else (),
    )


def level_key(hour: np.ndarray, q50: np.ndarray, capacity: float) -> np.ndarray:
    """L's group: 6 h block x class of q50 / capacity, [0, 1/3), [1/3, 2/3), >= 2/3."""
    cls = np.digitize(np.asarray(q50, float) / capacity, LEVEL_EDGES)
    return (np.asarray(hour, int) // BLOCK_HOURS) * N_CLASSES + cls


def replay(
    frame: pd.DataFrame,
    *,
    normalised: bool = False,
    key: np.ndarray | None = None,
    spread_from: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """One arm through the production ``dense_walk_forward``. ``key`` replaces the
    Mondrian group (the ``hour`` column the calibrator reads); ``spread_from`` gives
    the q0.1/q0.9 the normalised calibrator divides by (placebo Np). The q50 of every
    row is untouched."""
    rows = frame[["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]]
    rows = rows.copy()
    if key is not None:
        rows["hour"] = np.asarray(key, int)
    if spread_from is not None:
        rows[["q0.1", "q0.9"]] = spread_from.to_numpy()
    conf, aligned, _ = dense_walk_forward(rows, calibrator(normalised))
    return {
        "lo": conf["conf_lo"].to_numpy(float),
        "hi": conf["conf_hi"].to_numpy(float),
        "dense": aligned.to_numpy(float),
    }


def arms(frame: pd.DataFrame, capacity: float) -> dict[str, dict[str, np.ndarray]]:
    hour, q50 = frame["hour"].to_numpy(int), frame["q0.5"].to_numpy(float)
    plc = shuffle_days(frame, ["q0.1", "q0.5", "q0.9"])  # one permutation, seed 0
    return {
        "P": replay(frame),
        "N": replay(frame, normalised=True),
        "L": replay(frame, key=level_key(hour, q50, capacity)),
        "Np": replay(frame, normalised=True, spread_from=plc[["q0.1_plc", "q0.9_plc"]]),
        "Lp": replay(frame, key=level_key(hour, plc["q0.5_plc"].to_numpy(), capacity)),
        # integrity: N without normalised hours and L keyed by the hour are P
        "N0": replay(frame, normalised=False),
        "L0": replay(frame, key=hour),
    }


def same(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> bool:
    """Bit for bit (NaN where NaN) on lo, hi and the grid."""
    return all(
        np.array_equal(a[k], b[k], equal_nan=True) for k in ("lo", "hi", "dense")
    )


def quintiles(q50: np.ndarray) -> np.ndarray:
    """``eval_report``'s quintile of the forecast level (rank, then qcut), 0..4."""
    return pd.qcut(pd.Series(q50).rank(method="first"), 5, labels=False).to_numpy(int)


def ecc(hit: np.ndarray, group: np.ndarray, n_groups: int) -> float:
    """Mean over groups of |coverage - 0.80|."""
    cov = np.bincount(group, hit, n_groups) / np.bincount(group, minlength=n_groups)
    return float(np.mean(np.abs(cov - NOMINAL)))


def ecc_draws(
    days: np.ndarray, hit: np.ndarray, group: np.ndarray, n_groups: int, n_boot: int
) -> np.ndarray:
    """ECC of each 7-day moving-block resample of issue days (``block_draws``, seed 0:
    the same draws for every arm of a series)."""
    codes, _ = pd.factorize(days, sort=True)
    n_days = codes.max() + 1
    hits = np.zeros((n_days, n_groups))
    cnt = np.zeros((n_days, n_groups))
    np.add.at(hits, (codes, group), hit)
    np.add.at(cnt, (codes, group), 1.0)
    draws = block_draws(n_days, n_boot)
    cov = hits[draws].sum(axis=1) / cnt[draws].sum(axis=1)
    return np.mean(np.abs(cov - NOMINAL), axis=1)


def instability(days: np.ndarray, hour: np.ndarray, width: np.ndarray) -> float:
    """Mean |w(d, h) - w(d-1, h)| over consecutive scored issue days, / mean width."""
    w = pd.Series(width, index=pd.MultiIndex.from_arrays([days, hour])).unstack()
    w = w.sort_index()
    step = pd.Series(w.index).diff().dt.days.to_numpy() == 1
    jumps = (w.diff().abs().to_numpy())[step]
    return float(np.nanmean(jumps) / np.mean(width))


def ks(pit: np.ndarray) -> float:
    return float(stats.kstest(pit, "uniform").statistic)


def score(
    frame: pd.DataFrame, ok: np.ndarray, run: Mapping[str, dict], cut: pd.Series,
    capacity: float, n_boot: int = 1000, *,
    candidates: tuple[str, ...] = CANDIDATES, ci: tuple[float, float] = CI_FAMILY,
) -> dict:  # fmt: skip
    sub = frame[ok]
    y, q50 = sub["y"].to_numpy(float), sub["q0.5"].to_numpy(float)
    days = sub["issue_date"].to_numpy()
    hour = sub["hour"].to_numpy(int)
    quint = quintiles(q50)
    year = pd.DatetimeIndex(days).year.to_numpy()
    tt = pd.DatetimeIndex(sub["target_time"])
    cut_mw = cut[~cut.index.duplicated()].reindex(tt).to_numpy(float)
    state = np.where(
        np.isnan(cut_mw),
        "desconhecido",
        np.where(cut_mw > CUT_FRAC * capacity, "com", "sem"),
    )
    per, crps, hits, eccd = {}, {}, {}, {}
    for name, r in run.items():
        lo, hi, dense = r["lo"][ok], r["hi"][ok], r["dense"][ok]
        hit = ((y >= lo) & (y <= hi)).astype(float)
        pit = pit_values(y, dense)
        crps[name] = crps_dense_per_obs(y, dense)
        hits[name] = hit
        eccd[name] = ecc_draws(days, hit, quint, 5, n_boot)
        per[name] = {
            "cover": float(hit.mean()),
            "width_mw": float(np.mean(hi - lo)),
            "crps_full_mw": float(crps[name].mean()),
            "ecc_level": ecc(hit, quint, 5),
            "ecc_hour": ecc(hit, hour, 24),
            "ecc_level_by_year": {
                str(t): ecc(hit[year == t], quint[year == t], 5) for t in (2025, 2026)
            },
            "cover_by_quintile": [float(hit[quint == k].mean()) for k in range(5)],
            "cover_by_hour": [float(hit[hour == h].mean()) for h in range(24)],
            "ks": ks(pit),
            "p_le_q20": float(np.mean(pit <= 0.2)),
            "pit10": np.histogram(pit, bins=10, range=(0, 1))[0].tolist(),
            "instability": instability(days, hour, hi - lo),
            "by_cut": {
                s: {
                    "n": int((state == s).sum()),
                    "cover": float(hit[state == s].mean()) if (state == s).any()
                    else None,
                    "p_le_q20": float(np.mean(pit[state == s] <= 0.2))
                    if (state == s).any() else None,
                }
                for s in ("sem", "com", "desconhecido")
            },
        }  # fmt: skip

    def vs(a: str, ref: str) -> dict:
        red = eccd[ref] - eccd[a]
        g = gain_draws(days, crps[a], crps[ref], root=False, n_boot=n_boot)
        return {
            "ecc_reduction": per[ref]["ecc_level"] - per[a]["ecc_level"],
            "ecc_ci": [float(v) for v in np.percentile(red, ci)],  # H143: m = 2
            "crps_gain": float(1 - crps[a].mean() / crps[ref].mean()),
            "crps_ci95": [float(v) for v in np.percentile(g, [2.5, 97.5])],
            "instability_ratio": per[a]["instability"] / per[ref]["instability"],
        }

    return {
        "n_hours": int(ok.sum()),
        "n_days": int(pd.Series(days).nunique()),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "quintile_edges_mw": [float(q50[quint == k].max()) for k in range(4)],
        "arms": per,
        "vs_P": {c: vs(c, "P") for c in candidates},
        "vs_placebo": {c: vs(c, f"{c}p") for c in candidates},
    }


def gate(res: Mapping[str, Mapping], candidates: tuple[str, ...] = CANDIDATES) -> dict:
    """G133 per (plant, candidate), applied mechanically (H143 reuses it for NR)."""
    out = {}
    for s in SERIES:
        for c in candidates:
            r, other = res[s], res[next(o for o in SERIES if o != s)]
            v, p, arm, ref = (
                r["vs_P"][c],
                r["vs_placebo"][c],
                r["arms"][c],
                r["arms"]["P"],
            )

            def crps_ok(x: Mapping) -> bool:
                return x["crps_gain"] >= CRPS_FLOOR and x["crps_ci95"][1] > 0

            checks = {
                "1_ecc_level_ci_gt_0": v["ecc_ci"][0] > 0,
                "2_vs_placebo_ci_gt_0": p["ecc_ci"][0] > 0,
                "3_ecc_hour_not_worse": arm["ecc_hour"]
                <= ref["ecc_hour"] + ECC_HOUR_SLACK,
                "4_cover_in_band": COVER_BAND[0] <= arm["cover"] <= COVER_BAND[1],
                "5_crps_not_worse": crps_ok(v),
                "6_ks_not_worse": arm["ks"] <= ref["ks"],
                "7_band_not_less_stable": v["instability_ratio"] <= INSTABILITY_MAX,
                "8_both_years": all(
                    ref["ecc_level_by_year"][t] - arm["ecc_level_by_year"][t] > 0
                    for t in ("2025", "2026")
                ),
                "9_control_other_plant": crps_ok(other["vs_P"][c]),
                "10_integrity": all(r["integrity"].values()),
            }  # fmt: skip
            checks = {k: bool(x) for k, x in checks.items()}
            if all(checks.values()):
                label = "candidata a sombra"
            elif v["ecc_ci"][1] < 0:
                label = "rejeitada"
            else:
                label = "inconclusiva"
            out[f"{s}/{c}"] = {"label": label, "checks": checks}
    return out


def _head() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def evaluate() -> dict:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("H133 runs offline only: NEML_NWP_OFFLINE=1")
    import standard_metrics as sm
    from eval_report import build_series_frame, eligible, specs

    sm._forbid_network()
    protocol = load_protocol(PROTOCOL_PATH)
    out: dict = {"hyp": "H133", "code_sha": _head()}
    for s in SERIES:
        spec = next(x for x in specs() if x.id == s)
        frame = build_series_frame(spec, protocol)
        run = arms(frame, spec.capacity)
        dev = (frame["phase"] != "prospective").to_numpy()
        ref = {
            "lo": frame["conf_lo"].to_numpy(float),
            "hi": frame["conf_hi"].to_numpy(float),
            "dense": np.asarray(frame.attrs["dense"], float),
        }
        integrity = {
            "P_is_the_scoreboard": same(
                {k: v[dev] for k, v in run["P"].items()},
                {k: v[dev] for k, v in ref.items()},
            ),
            "N0_is_P": same(run["N0"], run["P"]),
            "L0_is_P": same(run["L0"], run["P"]),
        }
        ok = eligible(frame, "dev", spec).to_numpy()
        scored = {k: v for k, v in run.items() if k not in ("N0", "L0")}
        out[s] = score(frame, ok, scored, load_cut(s), spec.capacity)
        out[s]["capacity_mw"] = spec.capacity
        out[s]["integrity"] = integrity
        logger.info("%s: %s", s, integrity)
    out["gate"] = gate(out)
    out["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    res = evaluate()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["gate"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
