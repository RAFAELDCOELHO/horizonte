#!/usr/bin/env python
"""Why the NE solar 80 % interval under-covered on the live days (H64, descriptive).

Four candidate explanations (capacity, sunrise calibrator, cloud, month bias) read from
the locked logs, the ONS realized and local caches. Pre-registration, definitions and
limits: ``docs/results/solar_live_coverage.md``. No tests, no verdict, no network.

    PYTHONPATH=src:scripts python scripts/experiments/solar_live_coverage.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.prospective import join_realized

LIVE_GLOB = "D+1_*.parquet"
LIVE_DIR = Path("data/forecasts")
HOURLY = Path("data/operational/ons_hourly.parquet")
ANEEL = Path("data/operational/aneel_siga_ne.parquet")
PRED = Path("data/processed/operational_d1_preds_sol_b_mnwp.parquet")
NWP_ROOT = Path("data/operational/nwp_cache")
OUT = Path("data/processed/solar_live_coverage/results.json")
MODELS = ("gfs_global", "ecmwf_ifs025", "icon_global")
SITES = ("sidx_n", "sidx_c", "sidx_s")
NWP_COL = "shortwave_radiation_previous_day1"
SCORE_START = pd.Timestamp("2025-01-01")
CORE_CS = 200.0  # clear-sky W/m2 of the "nucleo" used for the index ratios
ENV_DAYS, ENV_Q = 60, 0.95
KT_CUTS = (0.40, 0.75)
BLOCKS = ("nascer_por", "borda", "nucleo")


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def day_mask(df: pd.DataFrame) -> pd.Series:
    """Sun hours, the scoreboard definition: clear-sky GHI > 0."""
    return df["clearsky_ghi"] > 0


def hour_block(hour: int) -> str:
    if hour in (5, 6, 17, 18):
        return "nascer_por"
    if hour in (7, 16):
        return "borda"
    return "nucleo" if 8 <= hour <= 15 else "noite"


def coverage_stats(y, lo, med, hi) -> dict:
    """Coverage of [lo, hi] (endpoints inside), shares above/below, bias of y - med."""
    y, lo, med, hi = (np.asarray(a, float) for a in (y, lo, med, hi))
    return {
        "n": int(y.size),
        "cobertura": float(np.mean((y >= lo) & (y <= hi))),
        "acima": float(np.mean(y > hi)),
        "abaixo": float(np.mean(y < lo)),
        "vies_mw": float(np.mean(y - med)),
        "vies_pct": float(100 * np.mean(y - med) / np.mean(y)),
    }


def block_coverage(per_day: pd.DataFrame, k: int = 4) -> pd.Series:
    """Coverage of every window of ``k`` consecutive issue days.

    ``per_day``: index = issue date, columns ``covered`` and ``n`` (sun hours). A window
    that spans a gap in the dates is dropped. Indexed by the window's first day.
    """
    d = per_day.sort_index()
    cov = d["covered"].rolling(k).sum().shift(-(k - 1))
    n = d["n"].rolling(k).sum().shift(-(k - 1))
    span = pd.Series(d.index, index=d.index).shift(-(k - 1)) - d.index.to_series()
    ok = (span == pd.Timedelta(days=k - 1)) & (n > 0)
    return (cov / n)[ok]


def ceiling_stats(y, lo, hi, scale) -> dict:
    """Post hoc (not in the pre-registered list): hours with y above the model's
    ``scale`` (trailing-365-day max it normalises by), the coverage on them, and the
    largest q90 over ``scale`` (a tree model cannot go past the targets it saw)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    sc = np.broadcast_to(np.asarray(scale, float), y.shape)
    above = y > sc
    return {
        "horas_y_acima_scale": int(above.sum()),
        "parcela": float(above.mean()),
        "cobertura_nelas": float(np.mean((y >= lo) & (y <= hi) & above) / above.mean())
        if above.any()
        else float("nan"),
        "max_y_sobre_scale": float(np.max(y / sc)),
        "max_q90_sobre_scale": float(np.max(hi / sc)),
    }


def share_leq(value: float, sample) -> float:
    s = np.asarray(sample, float)
    s = s[~np.isnan(s)]
    return float(np.mean(s <= value)) if s.size else float("nan")


def cap_asof(aneel: pd.DataFrame, days) -> pd.Series:
    """ANEEL NE solar MW in force each day (last known value; NaN before the first)."""
    a = aneel.sort_values("date").set_index("date")["SOL"]
    a = a[~a.index.duplicated(keep="last")]
    return a.reindex(a.index.union(pd.DatetimeIndex(days))).ffill().reindex(days)


def mean_cap(aneel: pd.DataFrame, end: pd.Timestamp, n_days: int) -> float:
    """Mean capacity over the ``n_days`` days before ``end`` (exclusive)."""
    days = pd.date_range(end - pd.Timedelta(days=n_days), periods=n_days, freq="D")
    return float(cap_asof(aneel, days).mean())


def cap_counterfactual_coverage(y, lo, hi, *, cap_ref: float, cap_live: float) -> float:
    """Coverage of y rescaled by cap_ref / cap_live (the reference fleet's realized)."""
    adj = np.asarray(y, float) * cap_ref / cap_live
    return float(
        np.mean((adj >= np.asarray(lo, float)) & (adj <= np.asarray(hi, float)))
    )


def envelope_table(
    y: pd.Series, days: int = ENV_DAYS, q: float = ENV_Q
) -> pd.DataFrame:
    """Per issue day D (rows) and hour of day (columns): the q-quantile of ``y`` at that
    hour over the ``days`` days ending D-1. Nothing from D on enters."""
    piv = pd.DataFrame(
        {
            "d": y.index.tz_localize(None).normalize(),
            "h": y.index.hour,
            "v": y.to_numpy(),
        }
    ).pivot_table(index="d", columns="h", values="v")
    piv = piv.reindex(pd.date_range(piv.index.min(), piv.index.max(), freq="D"))
    return piv.rolling(days, min_periods=max(2, int(days * 0.75))).quantile(q).shift(1)


def kt_class(kt) -> np.ndarray:
    k = np.asarray(kt, float)
    return np.where(k < KT_CUTS[0], "baixo", np.where(k < KT_CUTS[1], "medio", "alto"))


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #


def realized() -> pd.Series:
    return pd.read_parquet(HOURLY).set_index("timestamp")["ne_sol"]


def _std(df: pd.DataFrame, lo, med, hi, rlo, rhi) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(df["issue_date"]),
            "target_time": df["target_time"],
            "hour": df["target_time"].dt.hour,
            "y": df["y"],
            "lo": lo,
            "med": med,
            "hi": hi,
            "raw_lo": rlo,
            "raw_hi": rhi,
            "clearsky_ghi": df["clearsky_ghi"],
        }
    )
    return out.reset_index(drop=True)


def live_frame(y: pd.Series) -> pd.DataFrame:
    logs = pd.concat(
        (pd.read_parquet(f) for f in sorted(LIVE_DIR.glob(LIVE_GLOB))),
        ignore_index=True,
    )
    logs = logs[logs["tech"] == "sol"].drop_duplicates("target_time", keep="last")
    j = join_realized(logs, {"sol": y}).sort_values("target_time")
    f = _std(j, j["q10"], j["q50"], j["q90"], j["raw_q10"], j["raw_q90"])
    return f.assign(calibrador=j["calibrator"].to_numpy())


def backtest_frame() -> pd.DataFrame:
    from operational_d1 import make_calibrator

    from models.d1 import conformalize

    raw = pd.read_parquet(PRED)
    c = conformalize(raw, make_calibrator("mondrian_median_aci_sunrise"))
    c = c[(c["issue_date"] >= SCORE_START) & c["y"].notna() & c["conf_lo"].notna()]
    return _std(c, c["conf_lo"], c["q0.5"], c["conf_hi"], c["q0.1"], c["q0.9"])


def backtest_frame_scaled(bt: pd.DataFrame) -> pd.DataFrame:
    """Sun hours of the backtest frame with the model's own ``scale`` per row."""
    scale = pd.read_parquet(PRED, columns=["target_time", "scale"]).set_index(
        "target_time"
    )
    sun = bt[day_mask(bt)]
    return sun.assign(scale=scale["scale"].reindex(sun["target_time"]).to_numpy())


def nwp_rad(first: str, last: str) -> pd.Series:
    """Mean of GFS/IFS/ICON x 3 solar sites, previous-day-1 shortwave, by valid hour."""
    cols = []
    for m in pd.period_range(first, last, freq="M"):
        for model in MODELS:
            for site in SITES:
                p = NWP_ROOT / model / site / f"{m}.parquet"
                if p.exists():
                    f = pd.read_parquet(p, columns=["timestamp", NWP_COL])
                    cols.append(
                        f.set_index("timestamp")[NWP_COL].rename(f"{model}{site}")
                    )
    return pd.concat(cols, axis=1, sort=True).mean(axis=1, skipna=True)


def add_kt(f: pd.DataFrame, y_all: pd.Series, rad: pd.Series) -> pd.DataFrame:
    """Core-hour indices: ``kt_real = y/env``, ``kt_q50 = med/env``, ``kt_nwp``."""
    env = envelope_table(y_all).stack()
    env.index.names = ["issue_date", "hour"]
    key = pd.MultiIndex.from_arrays([f["issue_date"], f["hour"]])
    e = env.reindex(key).to_numpy()
    cs = f["clearsky_ghi"].to_numpy()
    out = f.assign(
        env=e,
        kt_real=f["y"].to_numpy() / e,
        kt_q50=f["med"].to_numpy() / e,
        kt_nwp=rad.reindex(f["target_time"]).to_numpy() / cs,
    )
    return out[out["clearsky_ghi"] >= CORE_CS]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def stats_of(f: pd.DataFrame, lo="lo", hi="hi") -> dict:
    return coverage_stats(f["y"], f[lo], f["med"], f[hi])


def by_day(f: pd.DataFrame) -> dict:
    sun = f[day_mask(f)]
    return {
        str(t.date()): stats_of(g)
        | {"max_y": float(g["y"].max()), "max_q90": float(g["hi"].max())}
        for t, g in sun.groupby(sun["target_time"].dt.normalize())
    }


def per_issue_day(f: pd.DataFrame) -> pd.DataFrame:
    sun = f[day_mask(f)].assign(
        covered=lambda d: (d["y"] >= d["lo"]) & (d["y"] <= d["hi"])
    )
    g = sun.groupby("issue_date")["covered"]
    return pd.DataFrame({"covered": g.sum(), "n": g.size()})


def capacity_block(live: pd.DataFrame, aneel: pd.DataFrame) -> dict:
    sun = live[day_mask(live)]
    tday = sun["target_time"].dt.tz_localize(None).dt.normalize()
    cap_live = cap_asof(aneel, pd.DatetimeIndex(tday.unique())).reindex(tday).to_numpy()
    out = {"cap_viva_mw": float(np.mean(cap_live))}
    for name, n in (("cap_60", 60), ("cap_365", 365)):
        ref = np.array([mean_cap(aneel, d, n) for d in sun["issue_date"]])
        adj = sun["y"].to_numpy() * ref / cap_live
        out[name] = {
            "cap_ref_mw": float(np.mean(ref)),
            "razao_ref_sobre_viva": float(np.mean(ref / cap_live)),
            "cobertura_contrafactual": float(
                np.mean((adj >= sun["lo"].to_numpy()) & (adj <= sun["hi"].to_numpy()))
            ),
        }
    return out


def calibrator_block(live: pd.DataFrame, bt: pd.DataFrame) -> dict:
    sun = live[day_mask(live)]
    miss = ~((sun["y"] >= sun["lo"]) & (sun["y"] <= sun["hi"]))
    blk = sun["hour"].map(hour_block)
    out = {
        "calibrado": stats_of(sun),
        "bruto": stats_of(sun, "raw_lo", "raw_hi"),
        "falhas": int(miss.sum()),
        "falhas_por_bloco": miss.groupby(blk).sum().astype(int).to_dict(),
        "cobertura_por_calibrador": {
            k: stats_of(g)["cobertura"] for k, g in sun.groupby("calibrador")
        },
        "cobertura_por_emissao": {
            str(k.date()): stats_of(g)["cobertura"]
            for k, g in sun.groupby("issue_date")
        },
        "cobertura_por_bloco_vivo": {
            k: stats_of(g)["cobertura"] for k, g in sun.groupby(blk)
        },
    }
    b = bt[day_mask(bt)]
    out["cobertura_por_bloco_backtest"] = {
        k: stats_of(g)["cobertura"] for k, g in b.groupby(b["hour"].map(hour_block))
    }
    return out


def cloud_block(live_kt: pd.DataFrame, bt_kt: pd.DataFrame) -> dict:
    def daily(f):
        g = f.groupby(f["target_time"].dt.normalize())
        return pd.DataFrame(
            {k: g[k].mean() for k in ("kt_real", "kt_q50", "kt_nwp")}
        ).assign(d=lambda x: x["kt_real"] - x["kt_nwp"])

    dl, db = daily(live_kt), daily(bt_kt).dropna()
    sep_nov = db[db.index.month.isin([9, 10, 11])]
    out: dict = {"dias_ao_vivo": {}}
    for t, r in dl.iterrows():
        out["dias_ao_vivo"][str(t.date())] = {
            **{k: float(r[k]) for k in ("kt_real", "kt_q50", "kt_nwp", "d")},
            "pct_d_backtest_todo": share_leq(r["d"], db["d"]),
            "pct_d_backtest_set_nov": share_leq(r["d"], sep_nov["d"]),
        }
    out["backtest_d"] = {
        "p10": float(db["d"].quantile(0.1)),
        "p50": float(db["d"].median()),
        "p90": float(db["d"].quantile(0.9)),
        "n_dias": int(len(db)),
    }
    cls = pd.Series(kt_class(live_kt["kt_q50"]), index=live_kt.index)
    out["por_faixa_kt_q50"] = {}
    for k, g in live_kt.groupby(cls):
        s = stats_of(g)
        out["por_faixa_kt_q50"][k] = {
            k2: s[k2] for k2 in ("n", "acima", "abaixo", "vies_mw")
        }
    return out


def month_block(bt: pd.DataFrame, live: pd.DataFrame) -> dict:
    sun = bt[day_mask(bt)]
    month = sun["target_time"].dt.tz_localize(None).dt.to_period("M")
    out: dict = {"por_mes": {}}
    for m, g in sun.groupby(month):
        s = stats_of(g)
        out["por_mes"][str(m)] = {
            "n_dias": int(g["issue_date"].nunique()),
            "cobertura": s["cobertura"],
            "acima": s["acima"],
            "vies_pct": s["vies_pct"],
        }
    pid = per_issue_day(bt)
    blocks = block_coverage(pid, 4)
    seasonal = blocks[blocks.index.month.isin([9, 10, 11])]
    live_cov = float(
        per_issue_day(live)["covered"].sum() / per_issue_day(live)["n"].sum()
    )
    out["janelas_4_emissoes"] = {
        "n": int(blocks.size),
        "cobertura_viva": live_cov,
        "parcela_leq_viva_todas": share_leq(live_cov, blocks),
        "n_set_nov": int(seasonal.size),
        "parcela_leq_viva_set_nov": share_leq(live_cov, seasonal),
        "mediana": float(blocks.median()),
        "p05": float(blocks.quantile(0.05)),
    }
    oct11 = sun[(sun["issue_date"] >= "2026-10-01")]
    out["out_2026_emissoes_1_a_11"] = stats_of(oct11) | {
        "n_dias": int(oct11["issue_date"].nunique())
    }
    return out


def evaluate() -> dict:
    y_all = realized()
    aneel = pd.read_parquet(ANEEL)
    live, bt = live_frame(y_all), backtest_frame()
    rad = nwp_rad("2024-09", "2026-10")
    scale = float(pd.read_parquet(PRED)["scale"].iloc[-1])
    sun_live = live[day_mask(live)]
    sun_bt = backtest_frame_scaled(bt)
    res: dict = {
        "emissoes_pontuadas": sorted(
            str(d.date()) for d in live["issue_date"].unique()
        ),
        "n_horas_sol_vivo": int(day_mask(live).sum()),
        "m0_vivo": stats_of(live[day_mask(live)]),
        "m0_por_dia_alvo": by_day(live),
        "scale_modelo_mw": scale,
        "m0_teto_vivo_post_hoc": ceiling_stats(
            sun_live["y"], sun_live["lo"], sun_live["hi"], scale
        ),
        "m0_teto_backtest_post_hoc": ceiling_stats(
            sun_bt["y"], sun_bt["lo"], sun_bt["hi"], sun_bt["scale"]
        ),
        "m1_capacidade": capacity_block(live, aneel),
        "m2_calibrador": calibrator_block(live, bt),
        "m3_nuvem": cloud_block(
            add_kt(live, y_all, rad).dropna(subset=["kt_real", "kt_nwp"]),
            add_kt(bt, y_all, rad),
        ),
        "m4_mes": month_block(bt, live),
    }
    return res


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = evaluate()
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
