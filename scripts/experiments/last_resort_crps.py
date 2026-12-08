"""Backtest of the last-resort candidates (hour x month climatology windows vs D-1
persistence + error quantiles), 2025-01..2026-10, CRPS / capacity. Run from the repo
root: PYTHONPATH=src:scripts python scripts/experiments/last_resort_crps.py"""

import numpy as np
import pandas as pd
from operational_d1 import load_capacity_reference

from evaluation.probabilistic import crps_quantile

Q = (0.1, 0.5, 0.9)
s = pd.read_parquet("data/operational/ons_hourly.parquet").set_index("timestamp")
cap = load_capacity_reference()["NE"]
days = pd.date_range("2025-01-01", "2026-10-16")


def clim(h, tgt, win):
    if win:
        h = h[h.index >= h.index[-1] - pd.Timedelta(days=win)]
    g = h.groupby([h.index.month, h.index.hour]).quantile(list(Q)).unstack()
    key = pd.MultiIndex.from_arrays([tgt.month, tgt.hour])
    return g.reindex(key).to_numpy()


def clim3(h, tgt, win=365):
    h = h[h.index >= h.index[-1] - pd.Timedelta(days=win)]
    out = np.full((len(tgt), 3), np.nan)
    for m in range(1, 13):
        sel = tgt.month == m
        if not sel.any():
            continue
        ms = {(m - 2) % 12 + 1, m, m % 12 + 1}
        hh = h[h.index.month.isin(ms)]
        g = hh.groupby(hh.index.hour).quantile(list(Q)).unstack()
        out[sel] = g.reindex(tgt[sel].hour).to_numpy()
    return out


def pers(h, tgt, lag=48, win=365):
    # D-1 same hour + trailing empirical quantiles of the 48h-lag error by hour
    base = h.reindex(tgt - pd.Timedelta(hours=lag)).to_numpy()
    e = (h - h.shift(lag, freq="h").reindex(h.index)).dropna()
    e = e[e.index >= e.index[-1] - pd.Timedelta(days=win)]
    g = e.groupby(e.index.hour).quantile(list(Q)).unstack()
    off = g.reindex(tgt.hour).to_numpy()
    out = base[:, None] + off
    out[:, 1] = base + off[:, 1]
    return np.clip(out, 0, None)


for tech in ("sol", "eol"):
    g = s[f"ne_{tech}"].dropna()
    res = {k: [] for k in ("clim_all", "clim_2y", "clim_1y", "pers48", "clim3m_1y")}
    ys = []
    for D in days:
        h = g[g.index <= pd.Timestamp(D, tz=g.index.tz) - pd.Timedelta(hours=1)]
        tgt = pd.date_range(
            pd.Timestamp(D, tz=g.index.tz) + pd.Timedelta(days=1), periods=24, freq="h"
        )
        if not tgt.isin(g.index).all():
            continue
        ys.append(g.reindex(tgt).to_numpy())
        res["clim_all"].append(clim(h, tgt, None))
        res["clim_2y"].append(clim(h, tgt, 730))
        res["clim_1y"].append(clim(h, tgt, 365))
        res["pers48"].append(pers(h, tgt))
        res["clim3m_1y"].append(clim3(h, tgt))
    y = np.concatenate(ys)
    print(tech, len(y) // 24, "days")
    for k, v in res.items():
        q = np.sort(np.concatenate(v), axis=1)
        ok = ~np.isnan(q).any(axis=1)
        c = crps_quantile(y[ok], q[ok], Q) / cap[tech.upper()]
        cov = np.mean((y[ok] >= q[ok, 0]) & (y[ok] <= q[ok, 2]))
        print(f"  {k:9s} CRPS/cap={c:.4f} cover80={cov:.3f}")
