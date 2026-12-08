#!/usr/bin/env python
"""Do ONS constrained-off (curtailment) features improve the D+1 forecast?

Same protocol as model (b) of ``scripts/operational_d1.py`` (issue D 13:00 BRT,
target D+1 00-23 h, monthly-refit LightGBM quantile + GFS NWP, ACI-Mondrian
conformal, scored on issue days >= 2025-01-01) with four extra features built by
``data.sources.ons_curtailment`` (curtailed share of potential energy on the
newest published day, over 7 days, its hourly peak, and at the target's clock
hour). Variants:

- ``b``            cached baseline predictions (read-only);
- ``b_cut``        + features, day D-1 assumed published at D 13:00 (lag 1);
- ``b_cut_lag2``   + features, conservative lag 2 (D-2 is the newest day);
- ``b_placebo``    + the lag-1 features with days shuffled (same marginal, no
                   information): the cost of adding 4 noisy columns.

Also prints the 2026-10-12 / out-of-band-days diagnosis and the alternative
"gross generation" view (realized + curtailed) for traders.

    PYTHONPATH=src:scripts python scripts/experiments/curtailment_d1.py --stage all
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import operational_d1 as od
import pandas as pd

from data.config import Settings
from data.sources import ons_curtailment as oc
from evaluation.metrics import rmse
from models.d1 import QUANTILES, conformalize

logger = logging.getLogger("curtailment_d1")

FIRST_MONTH = {"sol": "2024-04", "eol": "2024-02"}  # wind: 2 months of 7d warm-up
VARIANT_LAG = {"b_cut": 1, "b_cut_lag2": 2}
PLACEBO_SEEDS = (0, 1, 2, 3)  # seed 0 keeps the name ``b_placebo``
FOCUS_DAY = pd.Timestamp("2026-10-12")
N_BOOT = 1000
LINES: list[str] = []


def say(text: str = "") -> None:
    LINES.append(text)
    print(text)


def raw_dir(settings: Settings) -> Path:
    return settings.raw_dir / "ons_curtailment"


def hourly_path(settings: Settings, tech: str) -> Path:
    return settings.processed_dir / f"ons_curtailment_hourly_{tech}.parquet"


def preds_path(settings: Settings, tech: str, name: str) -> Path:
    return settings.processed_dir / f"curtailment_d1_preds_{tech}_{name}.parquet"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def stage_fetch(settings: Settings) -> None:
    today = pd.Timestamp.now(tz="America/Fortaleza").tz_localize(None)
    for tech in ("sol", "eol"):
        month_list = oc.months(tech, today, FIRST_MONTH[tech])
        for month in month_list:
            # the current and previous month are rewritten daily / on reprocessing
            fresh = month >= month_list[-2]
            oc.download_month(tech, month, raw_dir(settings), force=fresh)
        logger.info("%s: %d monthly files", tech, len(month_list))


def load_hourly(settings: Settings, tech: str) -> pd.DataFrame:
    path = hourly_path(settings, tech)
    files = sorted(raw_dir(settings).glob(f"{oc._STEM[tech]}_*.csv"))
    if not files:
        raise SystemExit(f"no raw files for {tech}: run --stage fetch")
    newest = max(f.stat().st_mtime for f in files)
    if path.exists() and path.stat().st_mtime >= newest:
        return pd.read_parquet(path)
    hourly = oc.load_hourly(
        tech, raw_dir(settings), oc.months(tech, pd.Timestamp.now(), FIRST_MONTH[tech])
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(path)
    return hourly


def read_baseline(settings: Settings, tech: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Cached model-(b) walk-forward (never written here)."""
    path = settings.processed_dir / f"operational_d1_preds_{tech}_b.parquet"
    raw = pd.read_parquet(path)
    if raw["issue_date"].max() != frame["issue_date"].max():
        raise SystemExit(f"{path} is stale vs the frame; refit via operational_d1")
    return raw


def shuffle_days(frame: pd.DataFrame, columns: list[str], seed: int) -> pd.DataFrame:
    """Give every issue day the features of another random day (placebo)."""
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    donor = pd.Series(np.random.default_rng(seed).permutation(days), index=days)
    src = frame[["issue_date", "hour", *columns]].rename(
        columns={"issue_date": "donor"}
    )
    key = frame[["issue_date", "hour"]].assign(donor=frame["issue_date"].map(donor))
    out = frame.copy()
    out[columns] = key.merge(src, on=["donor", "hour"], how="left")[columns].to_numpy()
    return out


def variant_preds(
    settings: Settings,
    tech: str,
    name: str,
    frame: pd.DataFrame,
    feats: list[str],
    *,
    refit: bool,
) -> pd.DataFrame:
    path = preds_path(settings, tech, name)
    if path.exists() and not refit:
        cached = pd.read_parquet(path)
        if cached["issue_date"].max() == frame["issue_date"].max():
            return cached
    logger.info("%s %s: walk-forward (%d features)", tech, name, len(feats))
    preds = od.walk_forward(frame, feats, od.NWP_TRAIN_START)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(path)
    return preds


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise mean pinball loss over (q10, q50, q90) — CRPS up to a constant."""
    taus = np.asarray(QUANTILES)
    diff = y[:, None] - q
    return np.maximum(taus * diff, (taus - 1.0) * diff).mean(axis=1)


def paired_gain(
    frame: pd.DataFrame, preds: dict[str, pd.DataFrame], ref: str = "b"
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Paired day-block bootstrap of (skill - skill_b) and CRPS gain vs ``ref``.

    Rows are exactly those ``od.score`` uses (test period, all targets/quantiles
    present). Returns ``{name: {"d_skill": (point, lo, hi), "crps_gain": ...}}``.
    """
    base = frame[frame["issue_date"] >= od.TEST_START]
    ok = base["y"].notna() & base["same_hour_d1"].notna()
    for p in preds.values():
        ok &= p["q0.5"].reindex(base.index).notna()
    base = base[ok]
    y = base["y"].to_numpy()
    persist = base["same_hour_d1"].to_numpy()
    q = {
        n: p.loc[base.index, ["q0.1", "q0.5", "q0.9"]].to_numpy()
        for n, p in preds.items()
    }
    unique, inverse = np.unique(base["issue_date"].to_numpy(), return_inverse=True)
    err_ref = np.bincount(inverse, (y - persist) ** 2)
    draws = np.random.default_rng(0).integers(
        0, len(unique), size=(N_BOOT, len(unique))
    )

    def skill_draws(name: str) -> tuple[float, np.ndarray]:
        err = np.bincount(inverse, (y - q[name][:, 1]) ** 2)
        point = 1 - np.sqrt(err.sum() / err_ref.sum())
        return point, 1 - np.sqrt(err[draws].sum(1) / err_ref[draws].sum(1))

    def loss_draws(name: str) -> tuple[float, np.ndarray]:
        loss = np.bincount(inverse, pinball(y, q[name]))
        return loss.sum(), loss[draws].sum(1)

    s_ref, s_ref_d = skill_draws(ref)
    l_ref, l_ref_d = loss_draws(ref)
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for name in preds:
        if name == ref:
            continue
        s, s_d = skill_draws(name)
        loss, loss_d = loss_draws(name)
        d_lo, d_hi = np.percentile(s_d - s_ref_d, [2.5, 97.5])
        g_lo, g_hi = np.percentile(1 - loss_d / l_ref_d, [2.5, 97.5])
        out[name] = {
            "d_skill": (s - s_ref, d_lo, d_hi),
            "crps_gain": (1 - loss / l_ref, g_lo, g_hi),
        }
    out["_n"] = {"rows": (float(len(base)), 0.0, 0.0)}
    return out


def placebo_name(seed: int) -> str:
    return "b_placebo" if seed == 0 else f"b_placebo_{seed}"


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def render_table(tech: str, res: dict, paired: dict) -> None:
    lo, hi = res["range"]
    say(f"### ne_{tech}: {res['n_days']} issue days, {res['n_hours']} target hours")
    say(f"({lo} .. {hi})\n")
    say(
        "| model | skill (95% CI) | Δskill vs b (paired 95% CI) | CRPS | "
        "CRPS gain vs b (95% CI) | cover | width |"
    )
    say("|---|---|---|---|---|---|---|")
    for name, row in res["rows"].items():
        if name != "model_b" and name not in VARIANT_LAG and "placebo" not in name:
            continue
        label = "b" if name == "model_b" else name
        ci = row["skill_ci"]
        p = paired.get(label)
        d = (
            f"{p['d_skill'][0]:+.3f} ({p['d_skill'][1]:+.3f}, {p['d_skill'][2]:+.3f})"
            if p
            else "—"
        )
        g = (
            f"{100 * p['crps_gain'][0]:+.1f}% ({100 * p['crps_gain'][1]:+.1f}, "
            f"{100 * p['crps_gain'][2]:+.1f})"
            if p
            else "—"
        )
        say(
            f"| {label} | {fmt(row['skill'])} ({fmt(ci[0])}, {fmt(ci[1])}) | {d} | "
            f"{fmt(row['crps'], 4)} | {g} | {fmt(row['cover'])} | "
            f"{fmt(row['width'], 4)} |"
        )
    names = [placebo_name(k) for k in PLACEBO_SEEDS]
    base_skill = res["rows"]["model_b"]["skill"]
    floor = np.array([res["rows"][n]["skill"] for n in names]) - base_skill
    say(
        f"\nNoise floor (adding the 4 columns with shuffled days, {len(names)} "
        f"seeds): Δskill vs b = {floor.mean():+.3f} (min {floor.min():+.3f}, "
        f"max {floor.max():+.3f}). Real features net of the mean placebo: "
        + ", ".join(
            f"{n} {res['rows'][n]['skill'] - base_skill - floor.mean():+.3f}"
            for n in VARIANT_LAG
        )
        + "."
    )
    say()


# --------------------------------------------------------------------------- #
# Diagnosis: how much of the miss is curtailment?
# --------------------------------------------------------------------------- #


def diagnose(tech: str, frame: pd.DataFrame, cal_b: pd.DataFrame, hourly: pd.DataFrame):
    c = cal_b[cal_b["issue_date"] >= od.TEST_START].copy()
    c["cut_mw"] = (
        hourly["cut_mw"].reindex(pd.DatetimeIndex(c["target_time"])).to_numpy()
    )
    c["day"] = c["target_time"].dt.tz_localize(None).dt.normalize()
    c = c[c["cut_mw"].notna() & c["y"].notna() & c["conf_lo"].notna()]
    if tech == "sol":
        c = c[c["clearsky_ghi"] > 0]
    c["gross"] = c["y"] + c["cut_mw"]
    c["short_q50"] = (c["q0.5"] - c["y"]).clip(lower=0)
    c["below_lo"] = (c["conf_lo"] - c["y"]).clip(lower=0)

    say(f"### ne_{tech}: diagnosis (model b, conformal q10-q90, {len(c)} scored hours)")
    focus = c[c["day"] == FOCUS_DAY]
    if not focus.empty:
        say(
            f"\nFocus day {FOCUS_DAY.date()} "
            f"(issue {(FOCUS_DAY - pd.Timedelta(days=1)).date()}):"
        )
        say(
            "\n| hour | y MW | lo | q50 | hi | curtailed MW | y+cut | y<lo | "
            "y+cut in band |"
        )
        say("|---|---|---|---|---|---|---|---|---|")
        for _, r in focus.iterrows():
            inside = r["conf_lo"] <= r["gross"] <= r["conf_hi"]
            say(
                f"| {int(r['hour']):02d} | {r['y']:.0f} | {r['conf_lo']:.0f} | "
                f"{r['q0.5']:.0f} | {r['conf_hi']:.0f} | {r['cut_mw']:.0f} | "
                f"{r['gross']:.0f} | {'yes' if r['y'] < r['conf_lo'] else ''} | "
                f"{'yes' if inside else 'no'} |"
            )
        shortfall = focus["short_q50"].sum()
        explained_day = np.minimum(focus["cut_mw"], focus["short_q50"]).sum()
        say(
            f"\nΣ(q50 - y)+ = {shortfall:,.0f} MWh; "
            f"Σ curtailed = {focus['cut_mw'].sum():,.0f} "
            f"MWh; explained share Σmin(cut, shortfall)/Σshortfall = "
            f"{explained_day / shortfall:.1%}; "
            f"hours below q10-band: {(focus['y'] < focus['conf_lo']).sum()} -> after "
            f"adding the cut back: {(focus['gross'] < focus['conf_lo']).sum()}"
        )

    below = c[c["y"] < c["conf_lo"]]
    explained = np.minimum(below["cut_mw"], below["below_lo"]).sum()
    say(
        f"\nAll test hours with y < conf_lo: {len(below)} "
        f"({len(below) / len(c):.1%} of scored). Σ(conf_lo - y)+ = "
        f"{below['below_lo'].sum():,.0f} MWh, of which curtailment accounts for "
        f"{explained / below['below_lo'].sum():.1%}; hours back inside the band once "
        f"the cut is added: {(below['gross'] >= below['conf_lo']).mean():.1%}"
    )
    resid = c["y"] - c["q0.5"]
    slope, intercept = np.polyfit(-c["cut_mw"], resid, 1)
    r2 = np.corrcoef(-c["cut_mw"], resid)[0, 1] ** 2
    say(f"OLS (y - q50) = {intercept:+.0f} + {slope:.3f} * (-cut_MW): R^2 = {r2:.3f}")
    say(
        f"(q50 RMSE vs realized y: {rmse(c['y'], c['q0.5']):.0f} MW; vs gross y+cut: "
        f"{rmse(c['gross'], c['q0.5']):.0f} MW - the model forecasts post-curtailment "
        "output, it does not forecast the curtailment itself)"
    )
    predictability(c, hourly)
    day = c.groupby("day").agg(
        below=("below_lo", "sum"),
        cut=("cut_mw", "sum"),
        pot=("gross", "sum"),
    )
    day["cut_share"] = day["cut"] / day["pot"]
    day["explained"] = (
        c.assign(e=np.minimum(c["cut_mw"], c["below_lo"])).groupby("day")["e"].sum()
    )
    worst = day.sort_values("below", ascending=False).head(8)
    say("\nWorst days by energy below the band (MWh):")
    say("\n| day | Σ(lo - y)+ | Σ curtailed | cut / potential | explained by cut |")
    say("|---|---|---|---|---|")
    for d, r in worst.iterrows():
        exp = r["explained"] / r["below"] if r["below"] > 0 else float("nan")
        say(
            f"| {d.date()} | {r['below']:,.0f} | {r['cut']:,.0f} | "
            f"{r['cut_share']:.0%} | "
            f"{exp:.0%} |"
        )
    say()


def predictability(c: pd.DataFrame, hourly: pd.DataFrame) -> None:
    """Why (not) useful: is tomorrow's cut share predictable from D-1's, and does
    the information in the lag-1 feature explain what model (b) still gets wrong?"""
    daily = oc._daily_table(hourly)
    share = (daily["cut"] / daily["pot"]).where(daily["pot"] > 0)
    share.index = share.index.tz_localize(None)
    full = share.reindex(pd.date_range(share.index.min(), share.index.max()))
    ar2 = full.corr(full.shift(2))
    ar7 = full.corr(full.shift(2).rolling(7, min_periods=7).mean())
    d = c.groupby("day").agg(
        y_sum=("y", "sum"), q50=("q0.5", "sum"), pot=("gross", "sum")
    )
    d["rel_resid"] = (d["y_sum"] - d["q50"]) / d["pot"]
    d["last"] = full.shift(2).reindex(d.index)  # L = D-1 for target day D+1
    d["last7"] = full.shift(2).rolling(7, min_periods=7).mean().reindex(d.index)
    d["share"] = full.reindex(d.index)
    say(
        f"Daily cut share: corr with its value 2 days earlier (target day vs last "
        f"published day) = {ar2:.2f}; vs 7-day mean = {ar7:.2f}. Residual of (b) "
        f"[(y - q50)/potential, daily] vs lag-1 feature: corr = "
        f"{d['rel_resid'].corr(d['last']):+.2f}; vs realized share of the target "
        f"day: {d['rel_resid'].corr(d['share']):+.2f} (not knowable at issue)."
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def stage_evaluate(
    settings: Settings, *, refit: bool, techs: tuple[str, ...] = ("sol", "eol")
) -> None:
    nwp = od.stage_nwp(settings)
    cal = od.make_calibrator
    for tech in techs:
        hourly = load_hourly(settings, tech)
        frame, _, feats_b = od.build_frames(settings, tech, nwp)
        raw_b = read_baseline(settings, tech, frame)
        say(f"## ne_{tech}\n")
        say(
            f"Curtailment hourly store: {hourly.index.min()} .. {hourly.index.max()} "
            f"({len(hourly)} h); coverage vs ONS generation "
            f"{coverage_vs_store(hourly, tech):.1%}\n"
        )
        raw: dict[str, pd.DataFrame] = {"b": raw_b}
        variants: dict[str, pd.DataFrame] = {}
        for name, lag in VARIANT_LAG.items():
            variants[name] = oc.add_curtailment_features(frame, hourly, lag_days=lag)
        for seed in PLACEBO_SEEDS:
            variants[placebo_name(seed)] = shuffle_days(
                variants["b_cut"], list(oc.FEATURES), seed
            )
        feats = [*feats_b, *oc.FEATURES]
        for name, fr in variants.items():
            raw[name] = variant_preds(settings, tech, name, fr, feats, refit=refit)
        preds = {
            ("model_b" if n == "b" else n): conformalize(r, cal(od.RECOMMENDED))
            for n, r in raw.items()
        }
        res = od.score(tech, frame, preds)
        paired = paired_gain(
            frame, {("b" if n == "model_b" else n): p for n, p in preds.items()}
        )
        n_rows = int(paired.pop("_n")["rows"][0])
        if n_rows != res["n_hours"]:
            say(f"(note: paired rows {n_rows} != score rows {res['n_hours']})")
        render_table(tech, res, paired)
        diagnose(tech, frame, preds["model_b"], hourly)
        gross_view(settings, tech, nwp, hourly, preds["model_b"], refit=refit)


def coverage_vs_store(hourly: pd.DataFrame, tech: str) -> float:
    """Σ generation of the constrained-off plants / ONS ne_{tech} generation."""
    store = pd.read_parquet(od.ONS_STORE).set_index("timestamp")[f"ne_{tech}"]
    joined = hourly["gen_mw"].to_frame("coff").join(store.rename("ons"), how="inner")
    return float(joined["coff"].sum() / joined["ons"].sum())


def gross_view(
    settings: Settings,
    tech: str,
    nwp: pd.DataFrame,
    hourly: pd.DataFrame,
    cal_b: pd.DataFrame,
    *,
    refit: bool,
) -> None:
    """Forecast of generation *without* curtailment (realized + curtailed MW)."""
    gen = od.load_generation(settings, tech)
    cut = hourly["cut_mw"].reindex(gen.index).fillna(0.0)
    gross = gen + cut
    frame_g, _, feats_b = od.build_frames(settings, tech, nwp, gen=gross)
    raw_g = variant_preds(settings, tech, "gross", frame_g, feats_b, refit=refit)
    preds = {
        "b_trained_on_realized": cal_b,
        "b_trained_on_gross": conformalize(raw_g, od.make_calibrator(od.RECOMMENDED)),
    }
    res = od.score(tech, frame_g, preds)
    say(f"#### ne_{tech}: alternative target = gross generation (realized + curtailed)")
    say("\nScored against y_gross; persistence = same hour D-1 of the gross series.")
    say("Not the headline metric (realized generation is). Coverage is vs gross.\n")
    say("| model | skill vs gross persistence (95% CI) | CRPS | cover |")
    say("|---|---|---|---|")
    for name, row in res["rows"].items():
        if name not in preds:
            continue
        ci = row["skill_ci"]
        say(
            f"| {name} | {fmt(row['skill'])} ({fmt(ci[0])}, {fmt(ci[1])}) | "
            f"{fmt(row['crps'], 4)} | {fmt(row['cover'])} |"
        )
    say()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("fetch", "evaluate", "all"), default="evaluate"
    )
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--tech", choices=("sol", "eol"), action="append")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    if args.stage in ("fetch", "all"):
        stage_fetch(settings)
    if args.stage in ("evaluate", "all"):
        stage_evaluate(
            settings, refit=args.refit, techs=tuple(args.tech or ("sol", "eol"))
        )
        out = settings.processed_dir / "curtailment_d1_report.md"
        out.write_text("\n".join(LINES) + "\n")
        logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
