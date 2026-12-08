#!/usr/bin/env python
"""Why does the SERVED NE wind median have P(y <= q50) = 0.614?  (diagnosis, no production change)

Reads only local caches (no API). Compares, per year and per month on the development
holdout (issue days 2025-01-01 .. 2026-10-12) and on the locked live logs:

* (a) the served q50 (``scripts/forecast_daily.py``: ``raw["q0.5"].clip(0, cap)``),
* (b) the raw model q0.5 before calibration (``data/processed/operational_d1_preds_mnx_ne_eol_multi``,
  and the calibration seed ``data/operational/calib_seed_eol.parquet`` x ``ons_hourly``),
* (c) the aligned grid of ``probabilistic_eval.md`` (level 0.5 pinned to the delivered q50)
  and the raw window grid (level 0.5 = q50 + median of the last 60 residuals of the hour),
* the 14-day hourly bias correction of the ``ne_bias`` shadow (``models.d1.recent_bias_correct``).

    PYTHONPATH=src:scripts python scripts/experiments/median_reliability.py
"""

# ruff: noqa: E501
# (long report lines)
from __future__ import annotations

import numpy as np
import pandas as pd

ALIGN_COL = 49  # DENSE_LEVELS index of tau = 0.5 (99 levels i/100)


def p_le(y: np.ndarray, q: np.ndarray) -> float:
    """P(y <= q): the reliability of a quantile forecast at its own level."""
    ok = np.isfinite(y) & np.isfinite(q)
    return float(np.mean(y[ok] <= q[ok])) if ok.any() else float("nan")


def table(
    df: pd.DataFrame, key: pd.Series, cols: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """Per group: n, P(y <= each q column), bias % = sum(y - q50) / sum(q50)."""
    out = {}
    for k, g in df.groupby(key):
        y = g["y"].to_numpy(float)
        row = {"n": len(g)}
        for name, (col, _) in cols.items():
            row[name] = p_le(y, g[col].to_numpy(float))
        row["bias_%"] = 100 * float(np.sum(y - g["q0.5"]) / np.sum(g["q0.5"]))
        out[k] = row
    return pd.DataFrame(out).T


def main() -> None:
    from eval_report import ROOT, build_series_frame, specs

    from evaluation.probabilistic import pit_values
    from evaluation.protocol import load_protocol
    from models.d1 import WIND_BIAS, recent_bias_correct

    protocol = load_protocol()
    spec = next(s for s in specs() if s.id == "ne_eol")
    frame = build_series_frame(spec, protocol)
    # warmup is not scored by eval_report; keep the same eligibility minus the phase
    base = frame["y"].notna() & np.isfinite(frame.attrs["dense"]).all(axis=1)
    base &= np.isfinite(frame["conf_lo"]) & np.isfinite(frame["conf_hi"])
    dense, window = frame.attrs["dense"], frame.attrs["window"]
    df = frame.assign(
        aligned50=dense[:, ALIGN_COL],
        window50=window[:, ALIGN_COL],
        q50_served=frame["q0.5"].clip(0.0, spec.capacity),
        year=pd.DatetimeIndex(frame["target_time"]).year,
        month=pd.DatetimeIndex(frame["target_time"]).strftime("%Y-%m"),
    )
    pit = pit_values(df["y"].to_numpy(float), dense)
    df["pit_aligned_le50"] = pit <= 0.5
    df = df[base]

    cols = {
        "raw q0.5": ("q0.5", ""),
        "served q50": ("q50_served", ""),
        "aligned 0.5": ("aligned50", ""),
        "window 0.5": ("window50", ""),
    }
    print("## (a)(b)(c) P(y <= q50) por fase e ano de alvo (ideal 0,5)\n")
    for phase in ("warmup", "dev", "prospective"):
        sub = df[df["phase"] == phase]
        if len(sub):
            t = table(sub, sub["year"], cols)
            t["PIT<=0.5 (grade alinhada)"] = sub.groupby("year")[
                "pit_aligned_le50"
            ].mean()
            print(f"### {phase}\n{t.round(3).to_markdown()}\n")
    dev = df[df["phase"] == "dev"]
    t = table(dev, dev["phase"], cols)
    t["PIT<=0.5 (grade alinhada)"] = dev["pit_aligned_le50"].mean()
    print(f"### dev total\n{t.round(3).to_markdown()}\n")

    print("## por mês (dev + prospectivo)\n")
    live = df[df["phase"].isin(["dev", "prospective"])]
    t = table(live, live["month"], cols)
    print(t.round(3).to_markdown(), "\n")

    print("## caudas do intervalo entregue (dev): P(y<lo), P(y>hi)\n")
    y = dev["y"].to_numpy(float)
    print(
        f"P(y<conf_lo)={np.mean(y < dev['conf_lo']):.3f}  P(y>conf_hi)={np.mean(y > dev['conf_hi']):.3f}  "
        f"cobertura={np.mean((y >= dev['conf_lo']) & (y <= dev['conf_hi'])):.3f}\n"
    )
    print(
        f"largura media abaixo/acima do q50 (MW): {np.mean(dev['q0.5'] - dev['conf_lo']):.0f} / "
        f"{np.mean(dev['conf_hi'] - dev['q0.5']):.0f}\n"
    )
    lvl = pd.qcut(dev["q0.5"] / spec.capacity, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    print("### dev por quintil do nivel previsto (q50 / capacidade)\n")
    print(table(dev, lvl, {"raw q0.5": ("q0.5", "")}).round(3).to_markdown(), "\n")
    hb = pd.cut(
        dev["hour"], [-1, 5, 11, 17, 23], labels=["00-05", "06-11", "12-17", "18-23"]
    )
    print("### dev por bloco de hora-alvo\n")
    print(table(dev, hb, {"raw q0.5": ("q0.5", "")}).round(3).to_markdown(), "\n")
    d = dev["aligned50"] - dev["window50"]
    print(
        f"deslocamento medio aligned50 - window50 (MW): {d.mean():.1f} (= q50 - (q50 + mediana da janela))\n"
    )

    # --- calibration seed x ons_hourly (the file named in the briefing)
    seed = pd.read_parquet(ROOT / "data/operational/calib_seed_eol.parquet")
    ons = pd.read_parquet(ROOT / "data/operational/ons_hourly.parquet").set_index(
        "timestamp"
    )["ne_eol"]
    seed["y"] = ons.reindex(pd.DatetimeIndex(seed["target_time"])).to_numpy()
    seed["year"] = pd.DatetimeIndex(seed["target_time"]).year
    seed = seed[seed["y"].notna()]
    t = table(seed, seed["year"], {"seed q0.5": ("q0.5", "")})
    print("## semente calib_seed_eol x ons_hourly\n")
    print(t.round(3).to_markdown(), "\n")
    proc = frame[["issue_date", "hour", "q0.5"]].merge(
        seed[["issue_date", "hour", "q0.5"]],
        on=["issue_date", "hour"],
        suffixes=("", "_seed"),
    )
    print(
        f"semente vs preds processadas: {len(proc)} linhas casadas, max|dq0.5| = "
        f"{(proc['q0.5'] - proc['q0.5_seed']).abs().max():.4f} MW\n"
    )

    # --- curtailment (ONS corte): does the daytime bias sit in the hours where ONS cuts most? (association only)
    cut = pd.read_parquet(ROOT / "data/processed/ons_curtailment_hourly_eol.parquet")
    lv = df[df["phase"].isin(["dev", "prospective"])].copy()
    tt = pd.DatetimeIndex(lv["target_time"])
    lv["cut_mw"] = cut["cut_mw"].reindex(tt).to_numpy()
    lv["gen_c"] = cut["gen_mw"].reindex(tt).to_numpy()
    lv = lv[lv["cut_mw"].notna()]
    lv["pot"] = lv["y"] + lv["cut_mw"]
    print("## corte do ONS (data/processed/ons_curtailment_hourly_eol.parquet)\n")
    print(
        f"max|y - gen_mw do arquivo de corte| = {(lv['y'] - lv['gen_c']).abs().max():.3f} MW\n"
    )
    hb2 = pd.cut(
        lv["hour"], [-1, 5, 11, 17, 23], labels=["00-05", "06-11", "12-17", "18-23"]
    )
    rows = {}
    for k, g in lv.groupby([lv["year"], hb2], observed=True):
        q = g["q0.5"].to_numpy(float)
        rows[f"{k[0]} {k[1]}"] = {
            "n": len(g),
            "P(y<=q50)": p_le(g["y"].to_numpy(float), q),
            "corte % do potencial": 100 * float(g["cut_mw"].sum() / g["pot"].sum()),
        }
    print(pd.DataFrame(rows).T.round(3).to_markdown(), "\n")

    # --- ne_bias: 14 d hourly bias (the plants' recipe) on the raw median
    preds = frame[["issue_date", "hour", "y", "q0.1", "q0.5", "q0.9"]].copy()
    fixed = recent_bias_correct(preds, spec.capacity, **WIND_BIAS)
    df["q50_bias"] = fixed["q0.5"].reindex(df.index)
    lv = df[df["phase"].isin(["dev", "prospective"])]
    print(
        "## ne_bias (k=14, beta=0,5, por hora): P(y <= q50) e RMSE do q50, por ano e mês\n"
    )
    for name, key in (("ano", lv["year"]), ("mes", lv["month"])):
        rows = {}
        for k, g in lv.groupby(key):
            yy = g["y"].to_numpy(float)
            rows[k] = {
                "n": len(g),
                "P raw": p_le(yy, g["q0.5"].to_numpy(float)),
                "P ne_bias": p_le(yy, g["q50_bias"].to_numpy(float)),
                "RMSE raw (MW)": float(np.sqrt(np.mean((yy - g["q0.5"]) ** 2))),
                "RMSE ne_bias (MW)": float(np.sqrt(np.mean((yy - g["q50_bias"]) ** 2))),
            }
        t = pd.DataFrame(rows).T
        t["ganho RMSE %"] = 100 * (1 - t["RMSE ne_bias (MW)"] / t["RMSE raw (MW)"])
        print(f"### por {name}\n{t.round(3).to_markdown()}\n")
    yy = lv["y"].to_numpy(float)
    print(
        f"total dev+prosp: P raw={p_le(yy, lv['q0.5'].to_numpy(float)):.3f}  "
        f"P ne_bias={p_le(yy, lv['q50_bias'].to_numpy(float)):.3f}\n"
    )
    last = lv[lv["target_time"] >= lv["target_time"].max() - pd.Timedelta(days=90)]
    print(
        f"ultimos 90 dias: bias raw = {100 * np.sum(last['y'] - last['q0.5']) / np.sum(last['q0.5']):.2f} %, "
        f"P raw={p_le(last['y'].to_numpy(float), last['q0.5'].to_numpy(float)):.3f}\n"
    )


if __name__ == "__main__":
    main()
