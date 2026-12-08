#!/usr/bin/env python
"""Post-hoc diagnosis of the live NE solar coverage (follow-up of H64; no verdict).

Compares, day by day, the served band, the band recomputed from the logged raw
quantiles, and (with ``--network``) a re-issue of the day, and tests the candidate
mechanisms: night/edge hours, replay, NWP skew, ONS revision, calibrator seed/ACI
state, clustering of the errors by day. Text:
``docs/results/solar_live_coverage_diag.md``.

    PYTHONPATH=src:scripts python scripts/experiments/solar_live_coverage_diag.py
    PYTHONPATH=src:scripts python scripts/experiments/solar_live_coverage_diag.py \
        --network

Offline by default (reads logs, ONS store, git history, local caches). ``--network``
adds the re-issue (``forecast_daily.replay`` on a copy of the logs, never the logs) and
the live-vs-previous-runs NWP comparison. Writes only to ``data/processed``.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solar_live_coverage as base  # noqa: E402

OUT = Path("data/processed/solar_live_coverage/diag.json")
# Seed of the first service commit: what the emissions of 10-13 and 10-14 read (the
# refit of 2026-10-14 21:19 rewrote it; 10-15 and 10-16 read the one on disk).
OLD_SEED_COMMIT = "a773488"
SEED_OF = {
    "2026-10-13": "old",
    "2026-10-14": "old",
    "2026-10-15": "disk",
    "2026-10-16": "disk",
}
CALIBRATOR_OF = {"2026-10-13": "mondrian_median_aci"}  # others: sunrise (the log says)
SCORED = tuple(SEED_OF)
TOL_MW = 1.0  # night hours: y = 0 against a band of 1e-5 is not a miss


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def icc_deff(flag: pd.Series, day: pd.Series) -> dict:
    """One-way ANOVA intraclass correlation of a 0/1 flag within days and the design
    effect ``1 + (nbar - 1) * icc`` (``n / deff`` = independent hours)."""
    f = flag.astype(float)
    n_i = f.groupby(day).size()
    mean_i = f.groupby(day).mean()
    k, n, p = len(n_i), len(f), float(f.mean())
    nbar = (n - (n_i**2).sum() / n) / (k - 1)
    msb = (n_i * (mean_i - p) ** 2).sum() / (k - 1)
    msw = ((f - day.map(mean_i)) ** 2).sum() / (n - k)
    icc = (msb - msw) / (msb + (nbar - 1) * msw)
    return {"icc": float(icc), "nbar": float(nbar), "deff": float(1 + (nbar - 1) * icc)}


def episodes(
    windows: pd.Series, thresh: float, gap_days: int = 3
) -> list[pd.Timestamp]:
    """First day of each distinct episode: windows (indexed by first day) with coverage
    <= ``thresh``, those starting within ``gap_days`` of the previous one merged."""
    out: list[pd.Timestamp] = []
    last = None
    for d in windows[windows <= thresh].index:
        if last is None or (d - last).days > gap_days:
            out.append(d)
        last = d
    return out


def covered(y, lo, hi, tol: float = 0.0) -> np.ndarray:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (y >= lo - tol) & (y <= hi + tol)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def logs(day: str) -> pd.DataFrame:
    f = pd.read_parquet(base.LIVE_DIR / f"D+1_{day}.parquet")
    return f[f["tech"] == "sol"].sort_values("hour").reset_index(drop=True)


def old_seed() -> pd.DataFrame:
    import forecast_daily as fd

    blob = subprocess.run(
        ["git", "show", f"{OLD_SEED_COMMIT}:data/operational/calib_seed_sol.parquet"],
        capture_output=True,
        check=True,
    ).stdout
    return pd.read_parquet(io.BytesIO(blob))[fd.SEED_COLUMNS]


def recalibrate(
    day: str, y: pd.Series, seed: pd.DataFrame
) -> tuple[pd.DataFrame, object]:
    """The band of ``day`` recomputed from the LOGGED raw quantiles, the seed and the
    earlier logs with the production calibrator (the calibration step alone)."""
    import forecast_daily as fd
    from operational_d1 import make_calibrator

    from models.d1 import conformalize

    log = logs(day)
    hist = fd._calibration_history("sol", pd.Timestamp(day), None, seed).copy()
    hist["y"] = y.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()
    today = log.assign(**{"q0.1": log.raw_q10, "q0.5": log.q50, "q0.9": log.raw_q90})
    cal = make_calibrator(CALIBRATOR_OF.get(day, log["calibrator"].iloc[0]))
    both = pd.concat(
        [hist, today[list(hist.columns.intersection(today.columns))]], ignore_index=True
    )
    iv = conformalize(both, cal)
    return iv[iv["issue_date"] == pd.Timestamp(day)].sort_values("hour"), cal


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #


def by_day_block(
    y: pd.Series, seeds: dict[str, pd.DataFrame], replay: dict
) -> list[dict]:
    rows = []
    for day in SCORED:
        log = logs(day)
        yy = y.reindex(pd.DatetimeIndex(log["target_time"])).to_numpy()
        dt = (log["clearsky_ghi"] > 0).to_numpy()
        row = {
            "emissao": day,
            "alvo": str((pd.Timestamp(day) + pd.Timedelta(days=1)).date()),
            "n_horas": len(log),
            "n_horas_sol": int(dt.sum()),
            "cob_servida_sol": float(covered(yy, log.q10, log.q90)[dt].mean()),
            "cob_servida_24h": float(covered(yy, log.q10, log.q90).mean()),
            "cob_servida_24h_tol1mw": float(
                covered(yy, log.q10, log.q90, TOL_MW).mean()
            ),
            "cob_servida_nucleo": float(
                covered(yy, log.q10, log.q90)[
                    (log["clearsky_ghi"] >= 200).to_numpy()
                ].mean()
            ),
            "cob_bruta_sol": float(covered(yy, log.raw_q10, log.raw_q90)[dt].mean()),
            "horas_borda_y_pos_sem_sol": int(((yy > TOL_MW) & ~dt).sum()),
        }
        for name, seed in seeds.items():
            iv, _ = recalibrate(day, y, seed)
            row[f"recal_{name}_cob_sol"] = float(
                covered(yy, iv.conf_lo, iv.conf_hi)[dt].mean()
            )
            row[f"recal_{name}_max_dif_mw"] = float(
                max(
                    np.abs(iv.conf_lo.to_numpy() - log.q10.to_numpy()).max(),
                    np.abs(iv.conf_hi.to_numpy() - log.q90.to_numpy()).max(),
                )
            )
        if day in replay:
            r = replay[day]
            row["replay_cob_sol"] = float(covered(yy, r.q10, r.q90)[dt].mean())
            row["replay_max_dif_q50_mw"] = float(np.abs(r.q50 - log.q50).max())
            row["replay_max_dif_banda_mw"] = float(
                max(np.abs(r.q10 - log.q10).max(), np.abs(r.q90 - log.q90).max())
            )
        rows.append(row)
    return rows


def ons_revision_block(y_now: pd.Series) -> dict:
    """Realized as first published (the store at the first commit that holds the hour)
    against today's, for the scored hours."""
    commits = {  # first commit whose store reaches the end of each target day
        "2026-10-14": "c400ea8",
        "2026-10-15": "8f4ff4b",
        "2026-10-16": "d02eadb",
        "2026-10-17": "ff035dc",
    }
    out = {}
    for target, commit in commits.items():
        blob = subprocess.run(
            ["git", "show", f"{commit}:data/operational/ons_hourly.parquet"],
            capture_output=True,
            check=True,
        ).stdout
        first = pd.read_parquet(io.BytesIO(blob)).set_index("timestamp")["ne_sol"]
        day = first[first.index.strftime("%Y-%m-%d") == target]
        now = y_now.reindex(day.index)
        diff = (now - day).abs()
        log = logs((pd.Timestamp(target) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        yy_first = first.reindex(pd.DatetimeIndex(log["target_time"])).to_numpy()
        yy_now = y_now.reindex(pd.DatetimeIndex(log["target_time"])).to_numpy()
        dt = (log["clearsky_ghi"] > 0).to_numpy()
        out[target] = {
            "commit": commit,
            "horas_alteradas": int((diff > 0.01).sum()),
            "max_dif_mw": float(diff.max()),
            "cob_sol_primeira_publicacao": float(
                covered(yy_first, log.q10, log.q90)[dt].mean()
            ),
            "cob_sol_hoje": float(covered(yy_now, log.q10, log.q90)[dt].mean()),
        }
    return out


def state_block(y: pd.Series, seeds: dict[str, pd.DataFrame]) -> dict:
    """ACI alphas, noon offsets and where the live residuals fall in the 60-day window
    of their hour at issue (PIT; core hours 7-16)."""
    res, pits = {}, []
    for day in SCORED:
        iv, cal = recalibrate(day, y, seeds[SEED_OF[day]])
        log = logs(day)
        a = [cal.alpha(h) for h in range(7, 17)]
        w12 = np.array(cal._residuals[12])
        res[day] = {
            "alpha_min": float(min(a)),
            "alpha_max": float(max(a)),
            "janela_h12_media_mw": float(w12.mean()),
            "janela_h12_p95_mw": float(np.percentile(w12, 95)),
            "janela_h12_ultimos10_media_mw": float(w12[-10:].mean()),
            "offset_h12_mw": [float(v) for v in cal._offsets(12)],
        }
        for _, r in log[log["clearsky_ghi"] >= 200].iterrows():
            w = np.array(cal._residuals[int(r.hour)])
            e = float(y.get(r.target_time) - r.q50)
            pits.append(
                {
                    "dia": day,
                    "pit": float((w <= e).mean()),
                    "acima_max": bool(e > w.max()),
                    "abaixo_min": bool(e < w.min()),
                }
            )
    p = pd.DataFrame(pits)
    return {
        "por_emissao": res,
        "pit_nucleo": {
            "n": len(p),
            "acima_p90": float((p.pit > 0.9).mean()),
            "abaixo_p10": float((p.pit < 0.1).mean()),
            "acima_do_max_da_janela": float(p.acima_max.mean()),
            "abaixo_do_min_da_janela": float(p.abaixo_min.mean()),
            "por_dia": {
                d: {
                    "acima_p90": float((g.pit > 0.9).mean()),
                    "abaixo_p10": float((g.pit < 0.1).mean()),
                }
                for d, g in p.groupby("dia")
            },
        },
    }


def seed_block(seeds: dict[str, pd.DataFrame]) -> dict:
    m = seeds["old"].merge(
        seeds["disk"], on=["issue_date", "hour"], suffixes=("_o", "_d")
    )
    d = (m["q0.5_o"] - m["q0.5_d"]).abs()
    return {
        "linhas_old": len(seeds["old"]),
        "linhas_disk": len(seeds["disk"]),
        "linhas_q05_dif_gt_1mw": int((d > 1).sum()),
        "max_dif_q05_mw": float(d.max()),
        "ultima_emissao_alterada": str(m.loc[d > 1, "issue_date"].max().date()),
    }


def backtest_block(live: pd.DataFrame) -> dict:
    """What the 4 live days look like against the backtest of the production
    calibrator: clustering by day, the episodes of low 4-day coverage and the
    coverage by how much the day produced (post hoc conditioning on y)."""
    y = base.realized()
    bt = base.backtest_frame()
    env = base.envelope_table(y).stack()
    env.index.names = ["issue_date", "hour"]
    sun = bt[base.day_mask(bt)].copy()
    sun["cov"] = covered(sun.y, sun.lo, sun.hi)
    sun["env"] = env.reindex(
        pd.MultiIndex.from_arrays([sun.issue_date, sun.hour])
    ).to_numpy()
    sun["kt_real"] = sun.y / sun.env
    sun["res"] = (sun.y - sun.med) / sun.env
    lsun = live[base.day_mask(live)].copy()
    lsun["cov"] = covered(lsun.y, lsun.lo, lsun.hi)
    cluster = icc_deff(sun["cov"], sun["issue_date"])
    p = float(sun["cov"].mean())
    n_live = len(lsun)
    se = float(np.sqrt(p * (1 - p) / (n_live / cluster["deff"])))
    w = base.block_coverage(base.per_issue_day(bt), 4)
    core = sun[sun.clearsky_ghi >= base.CORE_CS]
    day = core.groupby("issue_date").agg(
        cov=("cov", "mean"), res=("res", "mean"), kt=("kt_real", "mean")
    )
    day["bin"] = pd.cut(day.kt, [0, 0.5, 0.7, 0.8, 0.9, 0.95, 5])
    by_real = day.groupby("bin", observed=True).agg(
        dias=("cov", "size"), cob=("cov", "mean"), res=("res", "mean")
    )
    day_all = sun.groupby("issue_date")["cov"].mean()
    return {
        "cobertura_backtest_sol": p,
        "agrupamento_por_dia": cluster
        | {
            "n_vivo": n_live,
            "n_efetivo_vivo": n_live / cluster["deff"],
            "ep_cobertura_4_dias": se,
            "z_vivo": (float(lsun["cov"].mean()) - p) / se,
        },
        "autocorr_lag1_residuo_diario": float(day.res.autocorr(1)),
        "autocorr_lag1_cobertura_diaria": float(day_all.autocorr(1)),
        "janelas_4_dias": len(w),
        "janelas_le_vivo": int((w <= lsun["cov"].mean() + 1e-9).sum()),
        "episodios_le_vivo": [
            str(d.date()) for d in episodes(w, lsun["cov"].mean() + 1e-9)
        ],
        "episodios_le_0_60": [str(d.date()) for d in episodes(w, 0.60)],
        "cobertura_por_producao_do_dia": {
            str(k): {kk: float(vv) for kk, vv in row.items()}
            for k, row in by_real.iterrows()
        },
    }


# --------------------------------------------------------------------------- #
# Network blocks (--network)
# --------------------------------------------------------------------------- #


def replay_all(seeds: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Re-issue each day on a COPY of the logs (old logs lack ``served_by``: added in
    the copy only) with the seed the emission read; approximate (no input snapshot)."""
    import forecast_daily as fd
    from operational_d1 import CALIBRATOR

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "logs").mkdir()
        for p in base.LIVE_DIR.glob(base.LIVE_GLOB):
            f = pd.read_parquet(p)
            if "served_by" not in f:
                f["served_by"] = "primary"
            f.to_parquet(tmp / "logs" / p.name)
        for day in SCORED:
            seed = seeds[SEED_OF[day]]
            fd._seed_frame = lambda tech, seed=seed: (
                seed
                if tech == "sol"
                else pd.read_parquet(
                    base.LIVE_DIR.parent / "operational" / f"calib_seed_{tech}.parquet"
                )[fd.SEED_COLUMNS]
            )
            fd.CALIBRATOR = {
                **CALIBRATOR,
                "sol": CALIBRATOR_OF.get(day, CALIBRATOR["sol"]),
            }
            fc, _ = fd.replay(
                pd.Timestamp(day),
                tmp / f"out_{day}",
                log_dir=tmp / "logs",
                inputs_dir=base.LIVE_DIR / "inputs",
            )
            out[day] = (
                fc[fc["tech"] == "sol"].sort_values("hour").reset_index(drop=True)
            )
    return out


def nwp_block() -> dict:
    """Live (Single Runs, as the issue read them) against Previous Runs (what training
    and the backtest read): shortwave, 3 solar sites, hours 7-16, selected version."""
    from forecast_daily import issue_time

    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import (
        fetch_previous_runs,
        live_nwp_for_issue,
        select_version,
    )

    sol = [
        loc
        for loc in NE_LOCATIONS
        if loc.location_id in ("juazeiro", "petrolina", "caetite")
    ]
    res: dict = {}
    for model in ("gfs_global", "ecmwf_ifs025", "icon_global"):
        prev = pd.concat(
            fetch_previous_runs(
                loc,
                pd.Timestamp("2026-10-14"),
                pd.Timestamp("2026-10-18"),
                versions=(1, 2),
                model=model,
                variables=("shortwave_radiation",),
            )
            for loc in sol
        )
        prev["timestamp"] = prev["timestamp"].dt.tz_convert("America/Fortaleza")
        for d in SCORED:
            day = pd.Timestamp(d, tz="America/Fortaleza")
            it = issue_time(day)
            live = live_nwp_for_issue(sol, it, model=model)
            live["timestamp"] = live["timestamp"].dt.tz_convert("America/Fortaleza")
            live["ver"] = select_version(live["timestamp"], it, model=model).to_numpy()
            t = live[
                (live.timestamp >= day + pd.Timedelta(days=1))
                & (live.timestamp < day + pd.Timedelta(days=2))
            ].copy()
            t["live"] = np.where(
                t.ver == 1,
                t.shortwave_radiation_previous_day1,
                t.shortwave_radiation_previous_day2,
            )
            m = t.merge(prev, on=["timestamp", "location_id"], suffixes=("", "_p"))
            m["prev"] = np.where(
                m.ver == 1,
                m.shortwave_radiation_previous_day1_p,
                m.shortwave_radiation_previous_day2_p,
            )
            m = m[(m.timestamp.dt.hour >= 7) & (m.timestamp.dt.hour <= 16)]
            res.setdefault(model, {})[d] = {
                "n": len(m),
                "radiacao_viva_media": float(m.live.mean()),
                "radiacao_previous_runs_media": float(m.prev.mean()),
                "vies_vivo_menos_previous": float((m.live - m.prev).mean()),
                "max_abs_dif": float((m.live - m.prev).abs().max()),
            }
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--network", action="store_true", help="re-issue + live-vs-previous-runs NWP"
    )
    args = ap.parse_args(argv)
    y = base.realized()
    live = base.live_frame(y)
    import forecast_daily as fd

    seeds = {
        "old": old_seed(),
        "disk": pd.read_parquet("data/operational/calib_seed_sol.parquet")[
            fd.SEED_COLUMNS
        ],
    }
    replay = replay_all(seeds) if args.network else {}
    res = {
        "por_dia": by_day_block(y, seeds, replay),
        "ons_revisao": ons_revision_block(y),
        "semente": seed_block(seeds),
        "estado_calibrador": state_block(y, seeds),
        "backtest": backtest_block(live[live["y"].notna()]),
    }
    if args.network:
        res["nwp_vivo_vs_previous_runs"] = nwp_block()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
