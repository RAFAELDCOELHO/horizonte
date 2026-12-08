#!/usr/bin/env python
"""Shadow ``sol_week`` (H142, docs/results/ne_week_shadow.md): the NE solar week
D+2..D+6, W (H125's LightGBM) and R (H132's hourly linear QR, alpha 1e-2), frozen.

    python scripts/shadow_week.py --stage train   # once, locally: the frozen artifacts
    python scripts/shadow_week.py --stage record  # forecast-daily: Cacimbas IFS D+5..6
    python scripts/shadow_week.py --stage issue   # forecast-daily: W and R, k = 2..6
    python scripts/shadow_week.py --stage score   # the G142 reading (n >= 90, k = 2..4)

Never served. ``record`` and ``issue`` run after the D+1 commit (author's OK); a
failure is the step's, never the D+1's or the plants'. Live input: the GFS D+2..D+6
and IFS D+2..D+4 of Cacimbas that ``plants_week --stage issue`` already fetches
(``plants/inputs/week_nwp_<D>.parquet``) plus the record-only IFS D+5..D+6 of
``record``. A lead with an absent run or a NaN feature is not issued; nothing is filled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))

from operational_d1 import (  # noqa: E402
    BASE_FEATURES,
    NWP_TRAIN_START,
    ONI_CACHE,
    OPERATIONAL_DIR,
    load_store_generation,
)

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.io import write_parquet_once  # noqa: E402
from data.operational import (  # noqa: E402
    ISSUE_HOUR,
    NWP_FEATURE_PREFIX,
    issue_time,
    obs_cutoff,
)

logger = logging.getLogger("shadow_week")

NAME = "sol_week"
POINT = "cacimbas"
GFS, IFS = "gfs_global", "ecmwf_ifs025"
LEADS = (2, 3, 4, 5, 6)
LIVE_IFS_LEADS = (5, 6)  # the record-only fetch; plants_week already has 2..4
ALPHA = 1e-2  # H132's best R
TAUS = (0.1, 0.5, 0.9)
Q = [f"q{t}" for t in TAUS]
TRAIN_MONTH = pd.Timestamp("2026-11-01")  # obs_cutoff = 2026-10-31 23:00 (frozen)
ART_DIR = OPERATIONAL_DIR / "shadow_week"
LOG_DIR = Path("data/forecasts/shadow") / NAME
IFS56_DIR = LOG_DIR / "inputs"
WEEK_NWP_DIR = Path("data/forecasts/plants/inputs")  # plants_week's week_nwp_<D>
# Deviation of 2026-11-23 (docs/results/ne_week_shadow.md, "Desvio"): the live IFS
# 06/18z runs end at 144 h, so k = 5 and 6 are never issued (n = 0, no outcome seen) and
# G142 reads k = 2..4 with Holm m = 3; k = 5 and 6 are still issued when they can be,
# scored and shown, labelled OUT_OF_GATE.
GATE_LEADS = (2, 3, 4)
OUT_OF_GATE = "fora do portão (desvio 2026-11-23)"
M_HOLM = len(GATE_LEADS)
ALPHA_GATE = 0.05
MIN_DAYS = 90


def log_path(day: pd.Timestamp, directory: Path = LOG_DIR) -> Path:
    return Path(directory) / f"week_{pd.Timestamp(day):%Y-%m-%d}.parquet"


def ifs56_path(day: pd.Timestamp, directory: Path = IFS56_DIR) -> Path:
    return Path(directory) / f"ifs56_{pd.Timestamp(day):%Y-%m-%d}.parquet"


def week_nwp_path(day: pd.Timestamp, directory: Path = WEEK_NWP_DIR) -> Path:
    return Path(directory) / f"week_nwp_{pd.Timestamp(day):%Y-%m-%d}.parquet"


# --------------------------------------------------------------------------- #
# R: H57's hourly QR, fitted once and stored as numbers (no refit at issue)
# --------------------------------------------------------------------------- #


def fit_hour(x_tr: pd.DataFrame, y_tr: np.ndarray, alpha: float) -> dict[str, Any]:
    """The parameters of ``strong_baseline.fit_predict_hour``, same edge rules: an
    all-zero target -> 0, fewer than ``MIN_ROWS`` rows -> empirical quantiles."""
    from sklearn.linear_model import QuantileRegressor
    from strong_baseline import MIN_ROWS

    y_tr = np.asarray(y_tr, float)
    if len(y_tr) == 0:
        raise ValueError("no training rows for this hour")
    if float(np.max(y_tr)) <= 0.0:
        return {"kind": "zero"}
    if len(y_tr) < MIN_ROWS:
        return {"kind": "empirical", "q": np.quantile(y_tr, TAUS).clip(0, 1).tolist()}
    med = x_tr.median()
    x = x_tr.fillna(med)
    mu, sd = x.mean(), x.std(ddof=0)
    keep = (sd > 1e-12) & med.notna()
    cols = list(keep[keep].index)
    z = ((x - mu) / sd)[cols].to_numpy()
    fits = [
        QuantileRegressor(quantile=t, alpha=alpha, solver="highs").fit(z, y_tr)
        for t in TAUS
    ]
    return {
        "kind": "qr",
        "cols": cols,
        "med": med[cols].astype(float).tolist(),
        "mu": mu[cols].astype(float).tolist(),
        "sd": sd[cols].astype(float).tolist(),
        "coef": [f.coef_.astype(float).tolist() for f in fits],
        "intercept": [float(f.intercept_) for f in fits],
    }


def predict_hour(p: Mapping[str, Any], x: pd.DataFrame) -> np.ndarray:
    """``(len(x), 3)`` quantiles of ``y / scale`` from :func:`fit_hour`'s numbers,
    sorted per row and clipped to [0, 1] (``fit_predict_hour``'s output)."""
    n = len(x)
    if p["kind"] == "zero":
        return np.zeros((n, len(TAUS)))
    if p["kind"] == "empirical":
        return np.tile(np.asarray(p["q"], float), (n, 1))
    cols = list(p["cols"])
    missing = [c for c in cols if c not in x.columns]
    if missing:
        raise RuntimeError(f"R: features {missing} absent")
    med = pd.Series(p["med"], index=cols)
    z = (x[cols].astype(float).fillna(med) - np.asarray(p["mu"])) / np.asarray(p["sd"])
    out = z.to_numpy() @ np.asarray(p["coef"], float).T + np.asarray(p["intercept"])
    return np.sort(out, axis=1).clip(0.0, 1.0)


def r_predict(params: Mapping[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """R's raw ``q0.1/q0.5/q0.9`` in MW for ``frame`` (one model per hour)."""
    from strong_baseline import design

    x = design(frame, list(params["features"]))
    scale = frame["scale"].to_numpy(float)
    pred = np.full((len(frame), len(TAUS)), np.nan)
    for h in range(24):
        at = (frame["hour"] == h).to_numpy()
        if at.any():
            pred[at] = predict_hour(params["hours"][str(h)], x[at])
    return pd.DataFrame(pred * scale[:, None], columns=Q, index=frame.index)


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #


def week_frame(
    gen: pd.Series,
    days: pd.DatetimeIndex,
    gfs: pd.DataFrame,
    ifs: pd.DataFrame,
    oni: pd.Series,
    k: int,
) -> tuple[pd.DataFrame, list[str]]:
    """H125's frame (``ne_week.frames``) for the issue days ``days`` at lead ``k``:
    the NE solar target, Cacimbas GFS + IFS, versions (k, k+1); point-in-time gated."""
    from data.merge import TECH_SITES
    from data.operational import assert_point_in_time, build_d1_frame, clearsky_ghi

    grid = pd.date_range(
        gen.index.min(), days.max().tz_localize(gen.index.tz) + pd.Timedelta(days=9),
        freq="1h",
    )  # fmt: skip
    frame, prov = build_d1_frame(
        gen,
        days,
        clearsky=clearsky_ghi(TECH_SITES["sol"], grid),
        oni=oni,
        nwp=gfs,
        nwp_sites=(POINT,),
        lead_days=k,
        extra_nwp={IFS: ifs},
    )
    assert_point_in_time(frame, prov)
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    return frame, [*BASE_FEATURES, *nwp_cols]


def merge_runs(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One NWP frame from pieces of the same model (keys ``timestamp, location_id``):
    the union of the version columns; an hour two pieces both carry must agree."""
    keys = ["timestamp", "location_id"]
    if not parts:
        return pd.DataFrame(columns=keys)
    both = pd.concat(parts, ignore_index=True)
    cols = [c for c in both.columns if c not in (*keys, "model")]
    out = both.groupby(keys, sort=True)[cols].first()
    span = both.groupby(keys)[cols].agg(lambda s: s.max() - s.min())
    if (span.fillna(0).abs().to_numpy() > 1e-6).any():
        raise RuntimeError("two NWP pieces disagree on the same run and hour")
    return out.reset_index()


def live_inputs(day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(gfs, ifs)`` of Cacimbas for issue ``day``: plants_week's full week NWP plus
    the record-only IFS D+5..D+6 (absent: the IFS of 5..6 is simply missing)."""
    path = week_nwp_path(day)
    if not path.exists():
        raise RuntimeError(f"{path} absent: the plants week did not record its NWP")
    week = pd.read_parquet(path)
    week = week[week["location_id"] == POINT]
    gfs = week[week["model"] == GFS].drop(columns="model")
    ifs_parts = [week[week["model"] == IFS].drop(columns="model")]
    if ifs56_path(day).exists():
        ifs_parts.append(pd.read_parquet(ifs56_path(day)))
    else:
        print(f"::warning::{NAME}: no IFS D+5..D+6 for {day:%Y-%m-%d}", flush=True)
    ifs = merge_runs([p for p in ifs_parts if len(p)])
    if gfs.empty:
        raise RuntimeError(f"{NAME}: no GFS of {POINT} in {path}")
    return gfs.reset_index(drop=True), ifs


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def train(out_dir: Path = ART_DIR) -> dict[str, Any]:
    """The frozen W_k, R_k and climatology C_k (local caches; run once)."""
    import ne_week_strong as h132
    from operational_d1 import fit_month_model

    from data.config import Settings
    from models.d1 import ClimatologyD1

    nwp, oni = h132._inputs(Settings())  # noqa: SLF001 -- Cacimbas week caches, ONI
    gen = load_store_generation("sol")
    cutoff = obs_cutoff(TRAIN_MONTH)
    days = pd.date_range(NWP_TRAIN_START, TRAIN_MONTH - pd.Timedelta(days=1), freq="D")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for k in LEADS:
        frame, feats = week_frame(gen, days, nwp[GFS], nwp[IFS], oni, k)
        nwp_cols = [c for c in feats if c.startswith(NWP_FEATURE_PREFIX)]
        frame = frame[frame[nwp_cols].notna().all(axis=1)]  # H125: holes leave
        w = fit_month_model(frame, feats, NWP_TRAIN_START, TRAIN_MONTH)
        w_sha = w.save(out_dir / f"W_d{k}.json.gz", meta={"variant": NAME, "lead": k})
        rows = frame[
            (frame["issue_date"] >= NWP_TRAIN_START)
            & (frame["target_time"] <= cutoff)
            & frame["y"].notna()
            & (frame["scale"] > 0)
        ]
        from strong_baseline import design

        x = design(rows, feats)
        y = (rows["y"] / rows["scale"]).to_numpy(float)
        hours = {
            str(h): fit_hour(
                x[(rows["hour"] == h).to_numpy()], y[rows["hour"] == h], ALPHA
            )
            for h in range(24)
        }
        clim = ClimatologyD1().fit(rows)
        params = {
            "variant": NAME, "lead": k, "alpha": ALPHA, "features": feats,
            "trained_through": str(cutoff), "n_rows": len(rows), "hours": hours,
            "clim": {f"{h}-{m}": float(v) for (h, m), v in clim._table.items()},  # noqa: SLF001
            "clim_fallback": clim._fallback,  # noqa: SLF001
        }  # fmt: skip
        blob = json.dumps(params, sort_keys=True).encode()
        (out_dir / f"R_d{k}.json").write_bytes(blob)
        summary[str(k)] = {
            "W_sha256": w_sha, "R_sha256": hashlib.sha256(blob).hexdigest(),
            "rows": len(rows), "features": len(feats),
        }  # fmt: skip
        logger.info("D+%d: %d rows, W %s", k, len(rows), w_sha[:12])
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def record(day: pd.Timestamp, directory: Path = IFS56_DIR) -> bool:
    """The record-only IFS D+5..D+6 of Cacimbas, write-once. False if it was there."""
    from data.plants import load_plants
    from data.sources.open_meteo import live_nwp_for_issue

    path = ifs56_path(day, directory)
    if path.exists():
        logger.info("%s already recorded", path)
        return False
    loc = next(p.location for p in load_plants() if p.id == POINT)
    frame = live_nwp_for_issue(
        [loc], issue_time(day), lead_days=LIVE_IFS_LEADS, model=IFS
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_parquet_once(frame, path)


def _clim_mwh(params: Mapping[str, Any], frame: pd.DataFrame) -> float:
    month = pd.DatetimeIndex(frame["target_time"]).month
    ratio = [
        params["clim"].get(f"{h}-{m}", params["clim_fallback"])
        for h, m in zip(frame["hour"], month, strict=True)
    ]
    return float(np.sum(np.asarray(ratio) * frame["scale"].to_numpy(float)))


def issue_rows(
    day: pd.Timestamp,
    gen: pd.Series,
    gfs: pd.DataFrame,
    ifs: pd.DataFrame,
    oni: pd.Series,
    models: Mapping[int, tuple[Any, Mapping[str, Any]]],
    *,
    issued_at: pd.Timestamp,
) -> pd.DataFrame:
    """W and R for every lead whose features are complete; a lead with a NaN feature
    or a wrong target day is skipped with a warning (never filled)."""
    gen = gen[gen.index <= obs_cutoff(day)]
    if gen.empty or gen.index.max() < obs_cutoff(day):
        raise RuntimeError(f"{NAME}: no ONS solar at {obs_cutoff(day)} -- not issuing")
    parts = []
    for k in LEADS:
        w, r = models[k]
        try:
            frame, feats = week_frame(gen, pd.DatetimeIndex([day]), gfs, ifs, oni, k)
        except Exception as exc:  # noqa: BLE001 -- one lead, logged, never filled
            print(f"::warning::{NAME} D+{k}: frame not built ({exc!r})", flush=True)
            continue
        want = list(w.features)
        if len(frame) != 24 or want != list(r["features"]) or set(want) - set(frame):
            print(f"::warning::{NAME} D+{k}: rows or features differ", flush=True)
            continue
        if frame[want].isna().any().any():
            print(f"::warning::{NAME} D+{k}: NaN features (absent run)", flush=True)
            continue
        target_day = (
            pd.DatetimeIndex(frame["target_time"]).tz_localize(None).normalize()
        )
        if not (target_day == day + pd.Timedelta(days=k)).all():
            raise RuntimeError(f"{NAME} D+{k}: target day is not D+{k}")
        clim = _clim_mwh(r, frame)
        for arm, q, sha in (
            ("W", w.predict(frame)[Q], w.meta["sha256"]),
            ("R", r_predict(r, frame), r["sha256"]),
        ):
            rows = frame[["issue_date", "hour", "target_time", "scale"]].copy()
            rows[Q] = q.to_numpy(float)
            rows.insert(1, "arm", arm)
            rows.insert(2, "lead_days", k)
            rows["target_date"] = day + pd.Timedelta(days=k)
            rows["day_q50_mwh"] = float(rows["q0.5"].sum())
            rows["day_clim_mwh"] = clim
            rows["model_sha256"] = sha
            rows["model_trained_through"] = r["trained_through"]
            rows["issued_at"] = issued_at
            rows["variant"] = NAME
            parts.append(rows)
    if not parts:
        raise RuntimeError(f"{NAME}: no lead issued for {day:%Y-%m-%d}")
    out = pd.concat(parts, ignore_index=True)
    if not np.isfinite(out[[*Q, "day_q50_mwh"]].to_numpy(float)).all():
        raise RuntimeError(f"{NAME}: non-finite forecast -- refusing")
    return out


def load_models(directory: Path = ART_DIR) -> dict[int, tuple[Any, dict[str, Any]]]:
    from models.d1 import D1QuantileModel

    out = {}
    for k in LEADS:
        w = D1QuantileModel.load(Path(directory) / f"W_d{k}.json.gz")
        blob = (Path(directory) / f"R_d{k}.json").read_bytes()
        r = json.loads(blob)
        r["sha256"] = hashlib.sha256(blob).hexdigest()
        out[k] = (w, r)
    return out


def issue(day: pd.Timestamp, directory: Path = LOG_DIR) -> pd.DataFrame:
    from data.sources.enso import fetch_oni

    path = log_path(day, directory)
    if path.exists():  # locked: never re-issued
        logger.info("%s already issued", path)
        return pd.read_parquet(path)
    gfs, ifs = live_inputs(day)
    rows = issue_rows(
        day,
        load_store_generation("sol"),
        gfs,
        ifs,
        fetch_oni(cache_path=ONI_CACHE),
        load_models(),
        issued_at=pd.Timestamp.now(tz="UTC"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not write_parquet_once(rows, path):
        return pd.read_parquet(path)
    logger.info(
        "issued %s (%d rows, leads %s)", path, len(rows), sorted(set(rows["lead_days"]))
    )
    return rows


# --------------------------------------------------------------------------- #
# Score (the G142 reading)
# --------------------------------------------------------------------------- #


def daily_energy(gen: pd.Series) -> pd.Series:
    """MWh per local day; NaN unless the day has its 24 hours."""
    local = gen.index.tz_convert(FORTALEZA_TZ).tz_localize(None).normalize()
    g = gen.groupby(local)
    return g.sum(min_count=24).where(g.count() == 24)


def scored_days(logs: pd.DataFrame, energy: pd.Series, k: int) -> pd.DataFrame:
    """One row per issue day of lead ``k`` with both arms, locked before D+k 00:00 and
    an observed D+k: ``y``, ``W``, ``R``, ``C``."""
    rows = logs[logs["lead_days"] == k].drop_duplicates(["issue_date", "arm"])
    start = pd.DatetimeIndex(rows["target_date"]).tz_localize(FORTALEZA_TZ)
    rows = rows[pd.DatetimeIndex(rows["issued_at"]) < start.tz_convert("UTC")]
    wide = rows.pivot(index="issue_date", columns="arm", values="day_q50_mwh")
    clim = rows.drop_duplicates("issue_date").set_index("issue_date")["day_clim_mwh"]
    out = wide.reindex(columns=["W", "R"]).dropna()
    out["C"] = clim.reindex(out.index)
    out["target_date"] = out.index + pd.Timedelta(days=k)
    out["y"] = energy.reindex(out["target_date"]).to_numpy()
    return out.dropna(subset=["y"])


def issue_census(logs: pd.DataFrame, k: int) -> dict[str, int]:
    """H142's descriptive "fração de dias não emitidos por k, com o motivo": the issue
    days from the first log to the last, those issued (both arms, locked before D+k
    00:00) and the others by reason: no log that day; the log lacks lead ``k`` (skipped
    at issue: a NaN feature or a frame not built); one arm only; locked late."""
    first, last = logs["issue_date"].min(), logs["issue_date"].max()
    days = pd.date_range(first, last, freq="D")
    rows = logs[logs["lead_days"] == k].drop_duplicates(["issue_date", "arm"])
    start = pd.DatetimeIndex(rows["target_date"]).tz_localize(FORTALEZA_TZ)
    rows = rows.assign(
        locked=pd.DatetimeIndex(rows["issued_at"]) < start.tz_convert("UTC")
    )
    arms = rows.groupby("issue_date")["arm"].nunique()
    locked = rows.groupby("issue_date")["locked"].all()
    logged = set(logs["issue_date"])
    out = {
        "days": len(days),
        "issued": 0,
        "no_log": 0,
        "lead_skipped": 0,
        "one_arm": 0,
        "late": 0,
    }
    for d in days:
        reason = (
            "no_log" if d not in logged
            else "lead_skipped" if d not in arms.index
            else "one_arm" if arms[d] < 2
            else "late" if not locked[d]
            else "issued"
        )  # fmt: skip
        out[reason] += 1
    return out


def score(log_dir: Path = LOG_DIR) -> dict[str, Any]:
    import ne_week as h125

    from evaluation.significance import dm_test, holm_adjust
    from models.d1 import block_bootstrap_skill

    files = sorted(Path(log_dir).glob("week_*.parquet"))
    if not files:
        raise SystemExit(f"no {NAME} log in {log_dir}")
    logs = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    gen = load_store_generation("sol")
    energy = daily_energy(gen)
    res: dict[str, Any] = {"leads": {}}
    for k in LEADS:
        d = scored_days(logs, energy, k)
        d["P7"] = h125.p7_energy(gen, d.index).to_numpy()
        cell: dict[str, Any] = {
            "gate": "G142" if k in GATE_LEADS else OUT_OF_GATE,
            "n": len(d),
            "census": issue_census(logs, k),
        }
        if len(d) >= 14:  # two 7-day blocks at least
            y = d["y"].to_numpy()

            def vs(
                a: str, b: str, rows: pd.DataFrame = d, k: int = k
            ) -> dict[str, float]:
                r = rows.dropna(subset=[a, b])
                yy, aa, bb = r["y"].to_numpy(), r[a].to_numpy(), r[b].to_numpy()
                pt, lo, hi = block_bootstrap_skill(
                    yy, aa, bb, r["target_date"].to_numpy()
                )
                p = dm_test((yy - aa) ** 2, (yy - bb) ** 2, horizon=k).p_value
                return {"n": len(r), "skill": pt, "lo": lo, "hi": hi, "p": p}

            cell["W_R"] = vs("W", "R")
            cell["descriptive"] = {
                f"{a}_{b}": vs(a, b) for a in ("W", "R") for b in ("P7", "C")
            }
            cell["rmse"] = {
                a: float(np.sqrt(np.mean((y - d[a]) ** 2))) for a in ("W", "R")
            }
            cell["bias"] = {a: float(np.mean(d[a] - y)) for a in ("W", "R")}
        res["leads"][str(k)] = cell
    p = [res["leads"][str(k)].get("W_R", {}).get("p", 1.0) for k in GATE_LEADS]
    p_holm = holm_adjust(np.nan_to_num(np.asarray(p, float), nan=1.0), m=M_HOLM)
    ready = all(res["leads"][str(k)]["n"] >= MIN_DAYS for k in GATE_LEADS)
    valid = {}
    for k, ph in zip(GATE_LEADS, p_holm, strict=True):
        c = res["leads"][str(k)]
        c["p_holm"] = float(ph)
        valid[k] = bool(
            c["n"] >= MIN_DAYS
            and c.get("W_R", {}).get("skill", -1) > 0
            and ph < ALPHA_GATE
        )
    res["gate_leads"] = list(GATE_LEADS)
    res["holm_m"] = M_HOLM
    res["ready"] = ready
    res["product"] = h125.product_leads(valid) if ready else None
    return res


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _issue_day(arg: str | None) -> pd.Timestamp:
    now = pd.Timestamp.now(tz=FORTALEZA_TZ)
    if arg:
        return pd.Timestamp(arg)
    if now.hour < ISSUE_HOUR:
        raise SystemExit(f"{now}: before {ISSUE_HOUR}:00 BRT, nothing to issue")
    return now.tz_localize(None).normalize()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument(
        "--stage", choices=("train", "record", "issue", "score"), required=True
    )
    ap.add_argument("--date", help="issue day (default: today, after 13:00 BRT)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "train":
        print(json.dumps(train(), indent=1))
    elif args.stage == "record":
        record(_issue_day(args.date))
    elif args.stage == "issue":
        issue(_issue_day(args.date))
    else:
        print(json.dumps(score(), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
