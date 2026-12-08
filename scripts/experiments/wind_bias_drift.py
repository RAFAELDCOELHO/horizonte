#!/usr/bin/env python
"""Why does the monthly refit not absorb the growing NE wind q50 bias?  (diagnosis only)

Descriptive backtest on local caches (no API), production untouched. Rebuilds the
production NE-wind frame (``multi_nwp_extend.run_ne``) and re-runs the monthly
walk-forward of ``operational_d1.fit_month_model`` for the median only, with one
change per arm:

* ``base``       the production recipe (checked against the cached q0.5),
* ``scale_cap``  ``scale`` = ANEEL SIGA EOL capacity in operation on each row's own issue day
  (the file is cumulative: step function, ~30 -> 32.5 GW; before 2026-10-24 it was summed
  again and came out inflated, see the "Correção de 2026-10-24" section of the doc),
* ``scale_lin``  ``scale`` = capacity growing linearly 30.3 -> 32.3 GW (2024-10 -> 2026-10),
* ``scale_flat`` ``scale`` = one constant (= no normalization: trees see raw MW),
* ``win365/180/90``  training window = the last N days before the cutoff, not expanding.

Hypotheses: (H1) scale/capacity, (H2) growing curtailment in the realized target,
(H3) training window, (H4) NWP -> power mapping drift since 2024-03.

    PYTHONPATH=src:scripts python scripts/experiments/wind_bias_drift.py [--recompute]
"""

# ruff: noqa: E501
# (long report lines)
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/wind_bias_drift_arms.parquet"
PREDS = ROOT / "data/processed/operational_d1_preds_mnx_ne_eol_multi.parquet"
WINDOWS = {"win365": 365, "win180": 180, "win90": 90}


def p_le(y: np.ndarray, q: np.ndarray) -> float:
    """P(y <= q): the reliability of a quantile forecast at its own level."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    ok = np.isfinite(y) & np.isfinite(q)
    return float(np.mean(y[ok] <= q[ok])) if ok.any() else float("nan")


def step_capacity(aneel: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """EOL capacity in operation on each day: the last row of the CUMULATIVE ANEEL SIGA file
    at or before it (step function, same as ``standard_metrics.siga_capacity``). The file
    is already cumulative, so summing its rows (the bug fixed 2026-10-24) inflates it."""
    step = pd.Series(
        aneel["EOL"].to_numpy(float), index=pd.DatetimeIndex(aneel["date"])
    ).sort_index()
    return step.reindex(days, method="ffill").to_numpy(float)


def install_capacity(aneel: pd.DataFrame, when: pd.Timestamp) -> float:
    """EOL capacity (file units) in operation on ``when``'s local date."""
    day = pd.DatetimeIndex([pd.Timestamp(when).tz_localize(None).normalize()])
    return float(step_capacity(aneel, day)[0])


def row_capacity(arm: str, issue_dates: pd.Series, aneel: pd.DataFrame) -> np.ndarray:
    """Capacity (MW or file units) the arm normalizes each row by, from its issue day."""
    day = pd.DatetimeIndex(issue_dates).tz_localize(None).normalize()
    if arm == "scale_lin":
        years = (day - pd.Timestamp("2024-10-01")).days / 365.0
        return 30300.0 + 1000.0 * years
    return step_capacity(aneel, day)


def drift_regression(month: pd.DataFrame) -> dict:
    """OLS of the monthly mean bias (q50 - y, MW) on the curtailment drift (MW) =
    mean cut of the month minus the mean cut of the training window the model saw."""
    x, y = month["cut_drift"].to_numpy(float), month["err"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    slope, icpt = np.polyfit(x[ok], y[ok], 1)
    return {
        "slope": float(slope),
        "intercept": float(icpt),
        "r": float(np.corrcoef(x[ok], y[ok])[0, 1]),
        "n": int(ok.sum()),
    }


def scale_ratio(gen: pd.Series, test_scale: pd.Series, month: pd.Timestamp) -> float:
    """Mean ``scale`` of the month's test rows over the mean ``scale`` of the training rows
    (one value per issue day from ``NWP_TRAIN_START`` to the cutoff): the factor by which
    the model's MW output is multiplied at test time relative to what it was trained on."""
    s = gen.rolling("365D", min_periods=24 * 30).max()
    days = pd.date_range("2024-03-01", month - pd.Timedelta(days=1), freq="D")
    train = s.reindex(
        pd.DatetimeIndex(days).tz_localize("America/Fortaleza") - pd.Timedelta(hours=1)
    )
    return float(test_scale.mean() / train.mean())


def build_frame() -> tuple[pd.DataFrame, list[str]]:
    from multi_nwp_extend import read_cache
    from operational_d1 import build_frames, drop_nwp_gaps
    from plants_d1 import EXTRA_NWP_MODELS

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import NWP_MODEL

    settings = Settings()
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_NWP_MODELS}
    frame, _, feats = build_frames(settings, "eol", nwp, extra_nwp=extra)
    frame, _ = drop_nwp_gaps(frame, feats, label="ne_eol")
    return frame, feats


def walk_median(
    frame: pd.DataFrame,
    feats: list[str],
    arm: str,
    aneel: pd.DataFrame,
    *,
    in_sample: list | None = None,
) -> pd.DataFrame:
    """Monthly walk-forward of the median only (same rows/dates as the production backtest)."""
    from operational_d1 import NWP_TRAIN_START, WARMUP_START, assert_nwp_complete

    from data.operational import obs_cutoff
    from models.d1 import D1QuantileModel

    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    flat = None
    for month in pd.date_range(WARMUP_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        cutoff = obs_cutoff(month)
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START) & (frame["target_time"] <= cutoff)
        ]
        if arm in WINDOWS:
            train = train[
                train["target_time"] > cutoff - pd.Timedelta(days=WINDOWS[arm])
            ]
        train, test = train.copy(), test.copy()
        if arm in ("scale_cap", "scale_lin"):
            for part in (train, test):
                part["scale"] = row_capacity(arm, part["issue_date"], aneel)
        elif arm == "scale_flat":
            flat = float(train["scale"].iloc[-1]) if flat is None else flat
            train["scale"] = test["scale"] = flat
        assert_nwp_complete(train, feats)
        model = D1QuantileModel(feats, quantiles=(0.5,)).fit(train)
        pred = model.predict(test)["q0.5"]
        res = test[["issue_date", "target_time", "hour", "y"]].assign(
            q50=pred.to_numpy()
        )
        res["arm"] = arm
        out.append(res)
        if (
            in_sample is not None
        ):  # in-sample reliability on the last 30 days of training
            tail = train[train["target_time"] > cutoff - pd.Timedelta(days=30)]
            in_sample.append(
                {"month": month, "p_in": p_le(tail["y"], model.predict(tail)["q0.5"])}
            )
    return pd.concat(out)


def arms_table(arms: pd.DataFrame) -> pd.DataFrame:
    """P(y <= q50) and bias per arm for 2025, 2026 and the daytime block."""
    rows = {}
    for arm, g in arms.groupby("arm"):
        tt = pd.DatetimeIndex(g["target_time"])
        d = (tt.hour >= 6) & (tt.hour <= 17)
        sel = tt.year >= 2025
        y, q = g["y"].to_numpy(float), g["q50"].to_numpy(float)
        rows[arm] = {
            "P 2025": p_le(y[tt.year == 2025], q[tt.year == 2025]),
            "P 2026": p_le(y[tt.year == 2026], q[tt.year == 2026]),
            "P dia 06-17 (2025+)": p_le(y[d & sel], q[d & sel]),
            "P noite (2025+)": p_le(y[~d & sel], q[~d & sel]),
            "viés % (2025+)": 100 * float((y[sel] - q[sel]).sum() / q[sel].sum()),
            "RMSE MW (2025+)": float(np.sqrt(np.mean((y[sel] - q[sel]) ** 2))),
        }
    return pd.DataFrame(rows).T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    aneel = pd.read_parquet(ROOT / "data/operational/aneel_siga_ne.parquet")
    cut = pd.read_parquet(ROOT / "data/processed/ons_curtailment_hourly_eol.parquet")
    base_cached = pd.read_parquet(PREDS)
    ins_path = CACHE.with_name("wind_bias_drift_insample.parquet")
    nwp_path = CACHE.with_name("wind_bias_drift_nwp.parquet")

    if args.recompute or not CACHE.exists():
        frame, feats = build_frame()
        in_sample: list = []
        arms = pd.concat(
            [
                walk_median(
                    frame, feats, a, aneel, in_sample=in_sample if a == "base" else None
                )
                for a in ("base", "scale_cap", "scale_lin", "scale_flat", *WINDOWS)
            ]
        )
        arms.attrs = {}
        pd.DataFrame(in_sample).to_parquet(ins_path)
        wind = ["issue_date", "target_time"] + [
            c for c in frame.columns if c.startswith("nwp_wind_speed_100m_")
        ]
        frame[wind].to_parquet(nwp_path)
        arms.to_parquet(CACHE)
    arms = pd.read_parquet(CACHE)
    ins = pd.read_parquet(ins_path)

    print("## Reprodução: braço base x q0.5 em cache\n")
    b = arms[arms["arm"] == "base"].merge(
        base_cached[["issue_date", "hour", "q0.5"]], on=["issue_date", "hour"]
    )
    dq = (b.q50 - b["q0.5"]).abs()
    print(
        f"{len(b)} linhas, |base - cache|: média {dq.mean():.1f} MW, mediana {dq.median():.1f} MW, máx {dq.max():.0f} MW (o cache é de uma versão anterior dos dados; P e viés abaixo batem com ele)\n"
    )

    print("## H1 escala / capacidade\n")
    cap = {
        m: install_capacity(aneel, pd.Timestamp(m, tz="America/Fortaleza"))
        for m in ("2024-10-01", "2025-10-01", "2026-10-01")
    }
    sc = (
        base_cached.assign(
            m=pd.DatetimeIndex(base_cached["target_time"]).strftime("%Y-%m")
        )
        .groupby("m")["scale"]
        .mean()
    )
    print(
        "capacidade EOL em operação no arquivo ANEEL SIGA (cumulativo, degrau; MW): "
        + ", ".join(f"{k}: {v / 1e3:.2f} GW" for k, v in cap.items())
    )
    print(
        f"scale servido (máx. móvel 365 d da geração ONS, MW): 2024-12 {sc['2024-12']:.0f}, 2025-10 {sc['2025-10']:.0f}, 2026-09 {sc['2026-09']:.0f}\n"
    )

    print("## H1 + H3 braços (P(y<=q50), ideal 0,5)\n")
    print(arms_table(arms).round(3).to_markdown(), "\n")

    print("## H2 corte crescente\n")
    tt = pd.DatetimeIndex(base_cached["target_time"])
    d = base_cached.assign(
        cut=cut["cut_mw"].reindex(tt).to_numpy(), m=tt.strftime("%Y-%m")
    )
    d["err"] = d["q0.5"] - d["y"]
    d = d[d["cut"].notna()]
    month = d.groupby("m").agg(cut=("cut", "mean"), err=("err", "mean"))
    month["P"] = d.groupby("m").apply(
        lambda x: p_le(x.y, x["q0.5"]), include_groups=False
    )
    ct = cut["cut_mw"].dropna()
    ct = ct[ct.index >= pd.Timestamp("2024-03-01", tz="America/Fortaleza")]
    month["cut_train"] = [
        ct[ct.index < pd.Timestamp(m + "-01", tz="America/Fortaleza")].mean()
        for m in month.index
    ]
    month["cut_drift"] = month["cut"] - month["cut_train"]
    reg = drift_regression(month)
    print(month.round(2).to_markdown(), "\n")
    print(
        f"bias(q50-y, MW) = {reg['intercept']:.0f} + {reg['slope']:.2f} x deriva do corte (MW); r = {reg['r']:.2f}, n = {reg['n']} meses\n"
    )
    print(
        f"corte médio (MW) 2024-10..12: {month.loc['2024-10':'2024-12', 'cut'].mean():.0f}; 2025: {month.loc['2025-01':'2025-12', 'cut'].mean():.0f}; 2026: {month.loc['2026-01':, 'cut'].mean():.0f}\n"
    )

    print("## H3 dentro da amostra x fora da amostra\n")
    ins["m"] = pd.to_datetime(ins["month"]).dt.strftime("%Y-%m")
    ins = ins.set_index("m").join(month["P"].rename("P fora (mês seguinte)"))
    print(ins[["p_in", "P fora (mês seguinte)"]].round(3).T.to_markdown(), "\n")
    print(
        f"média: dentro {ins.p_in.mean():.3f} (últimos 30 d do treino), fora {ins['P fora (mês seguinte)'].mean():.3f}\n"
    )

    print(
        "## H2b a escala (máx. móvel 365 d da geração ONS) multiplica a saída na hora do teste\n"
    )
    ons = (
        pd.read_parquet(ROOT / "data/operational/ons_hourly.parquet")
        .set_index("timestamp")["ne_eol"]
        .dropna()
    )
    tm = pd.DatetimeIndex(base_cached["target_time"])
    sc_by_month = base_cached.groupby(tm.strftime("%Y-%m"))["scale"]
    mrow = []
    for mth, sc_m in sc_by_month:
        first = pd.Timestamp(mth + "-01")
        r = scale_ratio(ons, sc_m, first)
        sel = d[d["m"] == mth]
        mrow.append(
            {
                "m": mth,
                "scale_teste/scale_treino - 1 (%)": 100 * (r - 1),
                "viés q50-y (% de y)": 100 * float(sel["err"].sum() / sel["y"].sum()),
            }
        )
    sr = pd.DataFrame(mrow).set_index("m")
    a, bcoef = np.polyfit(sr.iloc[:, 0], sr.iloc[:, 1], 1)[::-1]
    print(sr.round(2).T.to_markdown(), "\n")
    print(
        f"viés % = {a:.2f} + {bcoef:.2f} x razão-1 %; r = {np.corrcoef(sr.iloc[:, 0], sr.iloc[:, 1])[0, 1]:.2f}; razão média 2025+ = {sr.iloc[:, 0].loc['2025-01':].mean():.2f} %, viés médio 2025+ = {sr.iloc[:, 1].loc['2025-01':].mean():.2f} %\n"
    )

    print(
        "## H4 mapeamento NWP -> potência (y/escala por quartil do vento NWP de 100 m, média dos sítios; km/h na API)\n"
    )
    nwp = pd.read_parquet(nwp_path)
    gfs = [c for c in nwp.columns if c.startswith("nwp_wind_speed_100m_")]
    nwp["w"] = nwp[gfs].mean(axis=1)
    m = nwp.merge(
        base_cached[["issue_date", "target_time", "y", "scale"]],
        on=["issue_date", "target_time"],
    )
    m["yn"] = m.y / m.scale
    ti = pd.DatetimeIndex(m["target_time"])
    m["half"] = ti.strftime("%Y") + "H" + (1 + (ti.month > 6)).astype(str)
    m["wbin"] = pd.qcut(m.w, 4, labels=["Q1 fraco", "Q2", "Q3", "Q4 forte"])
    print(
        "y (MW) médio por quartil de vento NWP (quartis globais) e semestre, só as horas do dia 06-17\n"
    )
    day = m[(ti.hour >= 6) & (ti.hour <= 17)]
    print(
        day.assign(y=day.y)
        .pivot_table(
            index="wbin", columns="half", values="y", aggfunc="mean", observed=True
        )
        .round(0)
        .to_markdown(),
        "\n",
    )
    print(
        m.groupby("half")["w"]
        .mean()
        .round(2)
        .to_frame("vento NWP médio")
        .T.to_markdown()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
