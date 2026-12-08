#!/usr/bin/env python
"""Does a national-holiday signal improve the D+1 forecast (model b)?

Same protocol as model (b) of ``scripts/operational_d1.py`` (monthly-refit
LightGBM quantile + GFS NWP, production conformal calibrator, scored on issue
days >= 2025-01-01) plus calendar flags of the *target* day from
``data.holidays_br`` (holiday / eve / day after / Mon-Fri bridge). Variants:

- ``b``           cached baseline predictions (read-only);
- ``b_hol``       + the 4 flags;
- ``b_hol_min``   + ``hol_today`` only (are eve / after / bridge worth it?);
- ``b_placebo*``  + the 4 flags with days shuffled (same marginal, no
                  information): the noise floor of adding 4 columns.

Besides the overall table it scores the holiday/eve/... slices (where the
curtailment misses concentrate), paired against ``b`` with a day-block bootstrap.

    PYTHONPATH=src:scripts python scripts/experiments/holiday_d1.py
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import operational_d1 as od
import pandas as pd

from data.config import Settings
from data.holidays_br import FEATURES, add_holiday_features, national_holidays
from models.d1 import QUANTILES, conformalize

logger = logging.getLogger("holiday_d1")

PLACEBO_SEEDS = (0, 1, 2, 3)
VARIANTS = ("b_hol", "b_hol_min")
N_BOOT = 1000
LINES: list[str] = []
SLICES = {
    "holiday (D+1)": lambda f: f["hol_today"] == 1,
    "eve": lambda f: f["hol_eve"] == 1,
    "day after": lambda f: f["hol_after"] == 1,
    "bridge (Mon/Fri)": lambda f: f["hol_bridge"] == 1,
    "holiday 2025": lambda f: (f["hol_today"] == 1) & (f["year"] == 2025),
    "holiday 2026": lambda f: (f["hol_today"] == 1) & (f["year"] == 2026),
    "holiday or eve": lambda f: (f["hol_today"] | f["hol_eve"]) == 1,
    "any flag": lambda f: f[list(FEATURES)].sum(axis=1) > 0,
    "no flag": lambda f: f[list(FEATURES)].sum(axis=1) == 0,
}


def say(text: str = "") -> None:
    LINES.append(text)
    print(text)


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def placebo_name(seed: int) -> str:
    return "b_placebo" if seed == 0 else f"b_placebo_{seed}"


def shuffle_days(frame: pd.DataFrame, columns: list[str], seed: int) -> pd.DataFrame:
    """Give every issue day the flags of another random day (placebo)."""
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
    path = settings.processed_dir / f"holiday_d1_preds_{tech}_{name}.parquet"
    if path.exists() and not refit:
        cached = pd.read_parquet(path)
        if cached["issue_date"].max() == frame["issue_date"].max():
            return cached
    logger.info("%s %s: walk-forward (%d features)", tech, name, len(feats))
    preds = od.walk_forward(frame, feats, od.NWP_TRAIN_START)
    preds.to_parquet(path)
    return preds


def read_baseline(settings: Settings, tech: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Cached model-(b) walk-forward (never written here)."""
    path = settings.processed_dir / f"operational_d1_preds_{tech}_b.parquet"
    raw = pd.read_parquet(path)
    if raw["issue_date"].max() != frame["issue_date"].max():
        raise SystemExit(f"{path} is stale vs the frame; refit via operational_d1")
    return raw


# --------------------------------------------------------------------------- #
# Paired scoring on slices
# --------------------------------------------------------------------------- #


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise mean pinball loss over (q10, q50, q90): CRPS up to a constant."""
    taus = np.asarray(QUANTILES)
    diff = y[:, None] - q
    return np.maximum(taus * diff, (taus - 1.0) * diff).mean(axis=1)


class Paired:
    """Rows scored by ``od.score`` (test period, every model present), with
    day-block bootstrap of Δskill and CRPS gain vs ``ref`` on any row subset."""

    def __init__(
        self,
        frame: pd.DataFrame,
        preds: dict[str, pd.DataFrame],
        *,
        tech: str,
        ref: str = "b",
    ) -> None:
        base = frame[frame["issue_date"] >= od.TEST_START]
        ok = base["y"].notna() & base["same_hour_d1"].notna()
        for p in preds.values():
            ok &= p["q0.5"].reindex(base.index).notna()
        self.rows = base[ok]
        self.tech, self.ref = tech, ref
        self.y = self.rows["y"].to_numpy()
        self.persist = self.rows["same_hour_d1"].to_numpy()
        idx = self.rows.index
        self.q = {n: p.loc[idx, list(_Q)].to_numpy() for n, p in preds.items()}
        self.lo = {n: p.loc[idx, "conf_lo"].to_numpy() for n, p in preds.items()}
        self.hi = {n: p.loc[idx, "conf_hi"].to_numpy() for n, p in preds.items()}
        self.day = self.rows["issue_date"].to_numpy()
        self.daytime = (
            (self.rows["clearsky_ghi"] > 0).to_numpy()
            if tech == "sol"
            else np.ones(len(self.rows), dtype=bool)
        )

    def stats(self, sel: np.ndarray, names: list[str]) -> dict[str, dict]:
        """Skill, bias, coverage per model plus paired Δ vs ref on ``sel`` rows."""
        y, persist, day = self.y[sel], self.persist[sel], self.day[sel]
        unique, inv = np.unique(day, return_inverse=True)
        draws = np.random.default_rng(0).integers(
            0, len(unique), size=(N_BOOT, len(unique))
        )
        err_ref = np.bincount(inv, (y - persist) ** 2)

        def skill(name: str) -> tuple[float, np.ndarray]:
            err = np.bincount(inv, (y - self.q[name][sel, 1]) ** 2)
            return (
                1 - np.sqrt(err.sum() / err_ref.sum()),
                1 - np.sqrt(err[draws].sum(1) / err_ref[draws].sum(1)),
            )

        def loss(name: str) -> tuple[float, np.ndarray]:
            tot = np.bincount(inv, pinball(y, self.q[name][sel]))
            return tot.sum(), tot[draws].sum(1)

        s_ref, s_ref_d = skill(self.ref)
        l_ref, l_ref_d = loss(self.ref)
        out: dict[str, dict] = {}
        dt = self.daytime[sel]
        for name in names:
            s, s_d = skill(name)
            lo_, hi_ = self.lo[name][sel], self.hi[name][sel]
            m = dt & ~np.isnan(lo_)
            cover = float(np.mean((y[m] >= lo_[m]) & (y[m] <= hi_[m])))
            row = {
                "n_days": len(unique),
                "skill": s,
                "bias": float(np.mean((y - self.q[name][sel, 1])[dt])),
                "cover": cover,
            }
            if name != self.ref:
                ls, ls_d = loss(name)
                row["d_skill"] = (s - s_ref, *np.percentile(s_d - s_ref_d, [2.5, 97.5]))
                row["crps_gain"] = (
                    1 - ls / l_ref,
                    *np.percentile(1 - ls_d / l_ref_d, [2.5, 97.5]),
                )
            out[name] = row
        return out


_Q = ("q0.1", "q0.5", "q0.9")


def _delta(t: tuple[float, float, float], scale: float = 1.0, signed: str = "+") -> str:
    return (
        f"{scale * t[0]:{signed}.3f} ({scale * t[1]:{signed}.3f}, "
        f"{scale * t[2]:{signed}.3f})"
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def render_overall(tech: str, res: dict, pair: dict[str, dict]) -> None:
    lo, hi = res["range"]
    say(f"### ne_{tech}: {res['n_days']} issue days, {res['n_hours']} target hours")
    say(f"({lo} .. {hi})\n")
    say(
        "| model | skill (95% CI) | Δskill vs b (paired 95% CI) | CRPS | "
        "CRPS gain vs b (95% CI) | cover | width |"
    )
    say("|---|---|---|---|---|---|---|")
    for name, row in res["rows"].items():
        if name != "model_b" and name not in VARIANTS and "placebo" not in name:
            continue
        label = "b" if name == "model_b" else name
        p = pair[label]
        ci = row["skill_ci"]
        d = _delta(p["d_skill"]) if "d_skill" in p else "—"
        g = (
            f"{100 * p['crps_gain'][0]:+.1f}% ({100 * p['crps_gain'][1]:+.1f}, "
            f"{100 * p['crps_gain'][2]:+.1f})"
            if "crps_gain" in p
            else "—"
        )
        say(
            f"| {label} | {fmt(row['skill'])} ({fmt(ci[0])}, {fmt(ci[1])}) | {d} | "
            f"{fmt(row['crps'], 4)} | {g} | {fmt(row['cover'])} | "
            f"{fmt(row['width'], 4)} |"
        )
    base = res["rows"]["model_b"]["skill"]
    floor = np.array([res["rows"][placebo_name(s)]["skill"] for s in PLACEBO_SEEDS])
    floor -= base
    net = {n: res["rows"][n]["skill"] - base - floor.mean() for n in VARIANTS}
    say(
        f"\nNoise floor ({len(floor)} placebo seeds): Δskill vs b = "
        f"{floor.mean():+.3f} (min {floor.min():+.3f}, max {floor.max():+.3f}). "
        f"Net of the mean placebo: b_hol {net['b_hol']:+.3f}, "
        f"b_hol_min {net['b_hol_min']:+.3f}.\n"
    )


def render_slices(tech: str, paired: Paired, flags: pd.DataFrame) -> None:
    names = ["b", "b_hol", "b_hol_min", *(placebo_name(s) for s in PLACEBO_SEEDS)]
    say(f"#### ne_{tech}: slices by target-day calendar flag (test period)\n")
    say(
        "Skill is vs persistence *within the slice*; bias = mean(y - q50) in MW "
        "(daytime for solar); cover = conformal 80% interval. Placebo: models "
        "trained with shuffled flags, scored on the TRUE slice (noise floor).\n"
    )
    say(
        "| slice | days | skill b | bias b (MW) | cover b | skill b_hol | "
        "Δskill b_hol (95% CI) | CRPS gain b_hol (95% CI) | cover b_hol | "
        "Δskill b_hol_min | placebo Δskill mean (min..max) |"
    )
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    fl = flags.loc[paired.rows.index].assign(year=paired.rows["issue_date"].dt.year)
    for label, rule in SLICES.items():
        sel = rule(fl).to_numpy()
        if sel.sum() == 0:
            continue
        s = paired.stats(sel, names)
        pl = np.array([s[placebo_name(k)]["d_skill"][0] for k in PLACEBO_SEEDS])
        h = s["b_hol"]
        say(
            f"| {label} | {s['b']['n_days']} | {fmt(s['b']['skill'])} | "
            f"{s['b']['bias']:+.0f} | {fmt(s['b']['cover'])} | {fmt(h['skill'])} | "
            f"{_delta(h['d_skill'])} | "
            f"{100 * h['crps_gain'][0]:+.1f}% ({100 * h['crps_gain'][1]:+.1f}, "
            f"{100 * h['crps_gain'][2]:+.1f}) | {fmt(h['cover'])} | "
            f"{s['b_hol_min']['d_skill'][0]:+.3f} | "
            f"{pl.mean():+.3f} ({pl.min():+.3f}..{pl.max():+.3f}) |"
        )
    say()


def render_days(tech: str, paired: Paired) -> None:
    """Per holiday: how far (b) and (b_hol) sit from the realised day, in MW."""
    names = national_holidays(range(2024, 2028))
    r = paired.rows
    target_day = r["target_time"].dt.tz_localize(None).dt.normalize()
    day_name = target_day.map(lambda d: names.get(d.date()))
    scope = "daytime hours" if tech == "sol" else "hours"
    say(f"#### ne_{tech}: per holiday (target day), mean over {scope}\n")
    say(
        "| day | holiday | weekday | mean y (MW) | q50 b | q50 b_hol | "
        "abs err b | abs err b_hol |"
    )
    say("|---|---|---|---|---|---|---|---|")
    ok = paired.daytime & day_name.notna().to_numpy()
    for day in sorted(target_day[ok].unique()):
        m = ok & (target_day == day).to_numpy()
        y = paired.y[m]
        qb, qh = paired.q["b"][m, 1], paired.q["b_hol"][m, 1]
        say(
            f"| {day.date()} | {names[day.date()]} | {day.day_name()[:3]} | "
            f"{y.mean():.0f} | {qb.mean():.0f} | {qh.mean():.0f} | "
            f"{np.abs(y - qb).mean():.0f} | {np.abs(y - qh).mean():.0f} |"
        )
    say()


def stage_evaluate(
    settings: Settings, *, refit: bool, techs: tuple[str, ...] = ("sol", "eol")
) -> None:
    nwp = od.stage_nwp(settings)
    for tech in techs:
        frame, _, feats_b = od.build_frames(settings, tech, nwp)
        raw_b = read_baseline(settings, tech, frame)
        say(f"## ne_{tech}\n")
        hol = add_holiday_features(frame)
        flags = hol[list(FEATURES)]
        n_test = hol[hol["issue_date"] >= od.TEST_START].drop_duplicates("issue_date")
        say(
            "Flagged target days in the test period: "
            + ", ".join(f"{c}={int(n_test[c].sum())}" for c in FEATURES)
            + f" of {len(n_test)}\n"
        )
        variants = {"b_hol": (hol, list(FEATURES)), "b_hol_min": (hol, ["hol_today"])}
        for seed in PLACEBO_SEEDS:
            variants[placebo_name(seed)] = (
                shuffle_days(hol, list(FEATURES), seed),
                list(FEATURES),
            )
        raw = {"b": raw_b}
        for name, (fr, cols) in variants.items():
            raw[name] = variant_preds(
                settings, tech, name, fr, [*feats_b, *cols], refit=refit
            )
        cal = od.make_calibrator(od.CALIBRATOR[tech])
        preds = {
            ("model_b" if n == "b" else n): conformalize(r, cal) for n, r in raw.items()
        }
        res = od.score(tech, frame, preds)
        paired = Paired(
            frame,
            {("b" if n == "model_b" else n): p for n, p in preds.items()},
            tech=tech,
        )
        if len(paired.rows) != res["n_hours"]:
            say(
                f"(note: paired rows {len(paired.rows)} != score rows {res['n_hours']})"
            )
        allsel = np.ones(len(paired.rows), dtype=bool)
        render_overall(tech, res, paired.stats(allsel, list(raw)))
        render_slices(tech, paired, flags)
        render_days(tech, paired)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--tech", choices=("sol", "eol"), action="append")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    stage_evaluate(settings, refit=args.refit, techs=tuple(args.tech or ("sol", "eol")))
    out = settings.processed_dir / "holiday_d1_report.md"
    out.write_text("\n".join(LINES) + "\n")
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
