"""Level-scaled / ramp-Mondrian conformal: opt-in variants of ``MondrianMedian``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.d1 import (
    HeteroscedasticMedian,
    MondrianMedian,
    conformalize,
    level_scale,
)

CAP = 1000.0
MIDNIGHT = pd.Timestamp("2025-01-01")


def _preds(n_days: int = 40, seed: int = 0, *, het: bool = False) -> pd.DataFrame:
    """D+1 predictions: q50 curve with a steep ramp; ``het``: noise ~ s(level)."""
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    base = 500 + 400 * np.sin((hours - 6) / 24 * 2 * np.pi)
    base[10:13] += np.array([0.0, 200.0, 300.0])  # ramp up between 10h and 13h
    rows = []
    for i in range(n_days):
        day = MIDNIGHT + pd.Timedelta(days=i)
        day_level = rng.uniform(0.2, 1.6) if het else 1.0  # same hour, different level
        q50 = np.clip(base * day_level + rng.normal(0, 20, 24), 1.0, CAP - 1.0)
        scale = level_scale("cap")(pd.DataFrame({"q0.5": q50, "cap": CAP}))
        sd = 60.0 * scale / scale.mean() if het else np.full(24, 60.0)
        rows.append(
            pd.DataFrame(
                {
                    "issue_date": day,
                    "hour": hours,
                    "target_time": (day + pd.to_timedelta(hours + 24, "h")).tz_localize(
                        "-03:00"
                    ),
                    "q0.1": q50 - 50,
                    "q0.5": q50,
                    "q0.9": q50 + 50,
                    "y": q50 + rng.normal(0, 1, 24) * sd,
                    "cap": CAP,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _run(cal, preds: pd.DataFrame) -> pd.DataFrame:
    return conformalize(preds, cal)


def test_level_scale_form() -> None:
    f = level_scale("cap")
    s = f(pd.DataFrame({"q0.5": [0.0, 500.0, 1000.0, 2000.0, -5.0], "cap": CAP}))
    assert s == pytest.approx([0.15, 0.65, 0.15, 0.15, 0.15])


def test_default_is_bit_for_bit_the_production_calibrator() -> None:
    preds = _preds()
    kw = {"miscoverage": 0.2, "gamma": 0.005, "normalised_hours": (5, 6)}
    base = _run(MondrianMedian(60, **kw), preds)
    new = _run(HeteroscedasticMedian(60, **kw), preds)
    pd.testing.assert_frame_equal(base, new, check_exact=True)
    assert base["conf_lo"].notna().any()  # the comparison is not vacuous


def test_constant_scale_equals_the_base() -> None:
    preds = _preds()
    kw = {"miscoverage": 0.2, "gamma": 0.005, "normalised_hours": (5, 6)}
    base = _run(MondrianMedian(60, **kw), preds)
    flat = _run(
        HeteroscedasticMedian(60, score_scale=lambda r: np.full(len(r), 4.0), **kw),
        preds,
    )
    # the normalised hours keep the production divisor, the rest is scaled by 4
    # (a power of two, so the round trip is exact)
    pd.testing.assert_frame_equal(base, flat, check_exact=True)


def test_scale_returns_to_the_original_level() -> None:
    # Window and issued row at the same level: the offset is back in MW.
    rows = pd.DataFrame(
        {"hour": 0, "q0.1": 0.0, "q0.5": 300.0, "q0.9": 0.0, "cap": CAP},
        index=range(10),
    )
    rows["y"] = 300.0 + np.arange(1, 11) * 10.0
    plain = MondrianMedian(100, miscoverage=0.2)
    het = HeteroscedasticMedian(100, miscoverage=0.2, score_scale=level_scale("cap"))
    for cal in (plain, het):
        cal.update(rows)
    lo_p, hi_p = plain.interval(rows.iloc[:1])
    lo_h, hi_h = het.interval(rows.iloc[:1])
    assert hi_h[0] == pytest.approx(hi_p[0]) and lo_h[0] == pytest.approx(lo_p[0])
    # the same residuals asked at a level with a larger scale give a wider band
    hi_row = rows.iloc[:1].assign(**{"q0.5": 500.0})
    s_ratio = level_scale("cap")(hi_row)[0] / level_scale("cap")(rows.iloc[:1])[0]
    _, hi_wide = het.interval(hi_row)
    assert hi_wide[0] - 500.0 == pytest.approx((hi_p[0] - 300.0) * s_ratio)


def test_level_scale_balances_coverage_when_noise_follows_the_level() -> None:
    preds = _preds(n_days=200, seed=1, het=True)
    kw = {"miscoverage": 0.2, "gamma": 0.0}
    out = {}
    for name, cal in (
        ("base", MondrianMedian(60, **kw)),
        ("het", HeteroscedasticMedian(60, score_scale=level_scale("cap"), **kw)),
    ):
        d = _run(cal, preds)
        d = d[
            d["conf_lo"].notna() & (d["issue_date"] >= MIDNIGHT + pd.Timedelta(days=70))
        ]
        hit = ((d["y"] >= d["conf_lo"]) & (d["y"] <= d["conf_hi"])).astype(float)
        q = pd.qcut(d["q0.5"].rank(method="first"), 5, labels=False)
        by = hit.groupby(q).mean()
        out[name] = float((by - 0.8).abs().max())
    assert out["het"] < out["base"]


def _ramp_cal(**kw) -> HeteroscedasticMedian:
    return HeteroscedasticMedian(60, miscoverage=0.2, ramp_group=True, **kw)


def test_ramp_group_widens_only_the_ramp_rows_of_the_same_hour() -> None:
    # Hour 12 jumps from hour 9: on every third day the 3 h change is large (ramp)
    # and the miss is 40 MW, otherwise the change is small and the miss 5 MW.
    preds = _preds(n_days=40)
    day = preds["issue_date"].sub(MIDNIGHT).dt.days
    is_ramp = (day % 3 == 0).to_numpy()
    shift = np.where((preds["hour"] == 9) & ~is_ramp, 150.0, 0.0)  # smaller Δ
    for col in ("q0.1", "q0.5", "q0.9"):
        preds[col] = preds[col] + shift
    miss = np.where(is_ramp & (preds["hour"] == 12), 40.0, 5.0)
    preds["y"] = preds["q0.5"] + miss * np.where(day % 2 == 0, 1.0, -1.0)

    def width(cal, issue_day: int) -> float:
        d = conformalize(preds, cal)
        row = d[(day == issue_day).to_numpy() & (d["hour"] == 12).to_numpy()]
        return float((row["conf_hi"] - row["conf_lo"]).iloc[0])

    # day 39 is a ramp day, day 38 is not
    assert width(_ramp_cal(), 39) > 3 * width(_ramp_cal(), 38)
    base = MondrianMedian(60, miscoverage=0.2)
    assert width(base, 39) < 1.5 * width(base, 38)  # pooled: the same band


def test_ramp_flag_uses_only_the_same_issue_and_earlier_hours() -> None:
    preds = _preds(n_days=30)
    cal_a, cal_b = _ramp_cal(), _ramp_cal()
    past, today = (
        preds[preds["issue_date"] < "2025-01-30"],
        preds[preds["issue_date"] == "2025-01-30"],
    )
    for cal in (cal_a, cal_b):
        cal.update(past)
    poisoned = today.copy()
    later = poisoned["hour"] > 14
    poisoned.loc[later, ["q0.1", "q0.5", "q0.9"]] += 10_000.0  # hours after 14h
    poisoned["y"] = np.nan  # the outcome is unknown at issue
    lo_a, hi_a = cal_a.interval(today)
    lo_b, hi_b = cal_b.interval(poisoned)
    early = (today["hour"] <= 14).to_numpy()
    np.testing.assert_array_equal(lo_a[early], lo_b[early])
    np.testing.assert_array_equal(hi_a[early], hi_b[early])


def test_ramp_variant_ignores_targets_not_yet_observed() -> None:
    preds = _preds(n_days=30)
    changed = preds.copy()
    # the last issue day's outcomes cannot enter any interval issued on that day
    last = changed["issue_date"] == changed["issue_date"].max()
    changed.loc[last, "y"] = 1e6
    a = conformalize(preds, _ramp_cal(score_scale=level_scale("cap")))
    b = conformalize(changed, _ramp_cal(score_scale=level_scale("cap")))
    pd.testing.assert_frame_equal(
        a[["conf_lo", "conf_hi"]], b[["conf_lo", "conf_hi"]], check_exact=True
    )


def test_small_ramp_group_falls_back_to_the_whole_window() -> None:
    # 12 residuals per hour: no group reaches 10 rows, so the band equals the plain one.
    preds = _preds(n_days=13)
    cal, plain = _ramp_cal(), MondrianMedian(60, miscoverage=0.2)
    for c in (cal, plain):
        c.update(preds[preds["issue_date"] < "2025-01-13"])
    today = preds[preds["issue_date"] == "2025-01-13"]
    np.testing.assert_array_equal(cal.interval(today)[1], plain.interval(today)[1])
