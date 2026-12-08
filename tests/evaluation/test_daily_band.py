"""Day-level readings: the energy band, how normal the day is, the change.

Every expected number below is computed by a plain loop over explicit dates (numpy
quantiles of explicit windows), not by the rolling code under test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation import daily_band as db

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2025-01-01")


def _resid(n: int = 520, seed: int = 3) -> pd.Series:
    """Daily residuals with a drift and a few holes (days missing in either source)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, periods=n)
    values = rng.normal(0, 1000, n) + 300 * np.sin(np.arange(n) / 40)
    out = pd.Series(values, index=days)
    return out.drop(days[[i for i in (17, 80, 81, 200, 333) if i < n]])


# --------------------------------------------------------------------------- #
# Oracle: the procedure written out day by day
# --------------------------------------------------------------------------- #


class Oracle:
    def __init__(self, resid: pd.Series) -> None:
        self.r = {d: float(v) for d, v in resid.items()}
        self._band: dict = {}
        self._hit: dict = {}
        self._tail: dict = {}

    def band(self, day: pd.Timestamp, p: float) -> tuple[float, float, int] | None:
        key = (day, p)
        if key not in self._band:
            window = [
                self.r[day - k * DAY]
                for k in range(db.GAP_DAYS, db.GAP_DAYS + db.WINDOW_DAYS)
                if day - k * DAY in self.r
            ]
            self._band[key] = (
                (
                    float(np.quantile(window, p)),
                    float(np.quantile(window, 1 - p)),
                    len(window),
                )
                if len(window) >= db.MIN_DAYS
                else None
            )
        return self._band[key]

    def hit(self, day: pd.Timestamp, p: float) -> float | None:
        if (day, p) not in self._hit:
            band = self.band(day, p)
            self._hit[day, p] = (
                None
                if band is None or day not in self.r
                else float(band[0] <= self.r[day] <= band[1])
            )
        return self._hit[day, p]

    def _past_hits(self, day: pd.Timestamp, p: float) -> list[float]:
        days = (day - k * DAY for k in range(db.GAP_DAYS, db.GAP_DAYS + 365))
        return [h for d in days if (h := self.hit(d, p)) is not None]

    def tail(self, day: pd.Timestamp) -> float:
        if day not in self._tail:
            self._tail[day] = self._pick(day)
        return self._tail[day]

    def _pick(self, day: pd.Timestamp) -> float:
        best, best_gap = db.DEFAULT_TAIL, None
        for p in db.TAILS:  # largest tail first: the first minimum wins
            hits = self._past_hits(day, p)
            if len(hits) < db.MIN_DAYS:
                continue
            gap = abs(sum(hits) / len(hits) - db.NOMINAL)
            if best_gap is None or gap < best_gap:
                best, best_gap = p, gap
        return best

    def row(self, day: pd.Timestamp) -> dict | None:
        p = self.tail(day)
        band = self.band(day, p)
        past = []
        for k in range(db.GAP_DAYS, db.GAP_DAYS + 365):
            d = day - k * DAY
            if (h := self.hit(d, self.tail(d))) is not None:
                past.append(h)
        if band is None or len(past) < db.MIN_DAYS:
            return None
        return {
            "lo": band[0],
            "hi": band[1],
            "tail": p,
            "n_days": band[2],
            "coverage": sum(past) / len(past),
            "coverage_days": len(past),
        }


@pytest.fixture(scope="module")
def oracle() -> Oracle:
    return Oracle(_resid())


@pytest.mark.parametrize("back", [-1, 30, 100])
def test_band_matches_the_day_by_day_oracle(back: int, oracle: Oracle) -> None:
    resid = _resid()
    table = db.band_table(resid)
    day = resid.index.max() - back * DAY  # -1: the day after the last residual
    want = oracle.row(day)
    got = table.loc[day]
    assert want is not None
    assert got["lo"] == pytest.approx(want["lo"])
    assert got["hi"] == pytest.approx(want["hi"])
    assert got["tail"] == pytest.approx(want["tail"])
    assert got["n_days"] == want["n_days"]
    assert got["coverage_days"] == want["coverage_days"]
    assert got["coverage"] == pytest.approx(want["coverage"])


def test_energy_band_contract_and_units(oracle: Oracle) -> None:
    resid = _resid()
    table = db.band_table(resid)
    day = resid.index.max() + DAY
    band = db.energy_band(table, day, 240_000.0)
    want = oracle.row(day)
    assert band is not None and want is not None
    assert set(band) >= {"q10_mwh", "q90_mwh", "n_days", "coverage", "window_days"}
    assert band["q10_mwh"] == pytest.approx(240_000 + want["lo"], abs=0.06)
    assert band["q90_mwh"] == pytest.approx(240_000 + want["hi"], abs=0.06)
    assert band["window_days"] == 90 and band["n_days"] >= 60
    assert 0.0 <= band["coverage"] <= 1.0  # a fraction, like week.json band_cover
    assert isinstance(band["n_days"], int) and isinstance(band["q10_mwh"], float)
    # a band never goes below zero energy
    low = db.energy_band(table, day, 10.0)
    assert low is not None and low["q10_mwh"] == 0.0


def test_out_of_sample_coverage_lands_near_the_nominal_level() -> None:
    """The coverage of the bands as issued (level and band chosen before the day)."""
    resid = _resid(n=900)
    table = db.band_table(resid)
    days = pd.date_range(resid.index.max() - 364 * DAY, resid.index.max())
    inside = []
    for day in days:
        row = table.loc[day]
        if day in resid.index and not np.isnan(row["lo"]):
            inside.append(row["lo"] <= resid[day] <= row["hi"])
    assert abs(np.mean(inside) - 0.80) <= 0.03
    last = table.loc[resid.index.max() + 2 * DAY]  # what the issue of D-1 would read
    assert abs(last["coverage"] - 0.80) <= 0.03


def test_band_row_never_reads_the_last_known_days() -> None:
    """Row ``d`` reads residuals up to ``d - 2``: poisoning later days is a no-op."""
    resid = _resid()
    day = resid.index.max() - 5 * DAY
    poisoned = resid.copy()
    poisoned[poisoned.index >= day - DAY] = 1e9
    a, b = db.band_table(resid).loc[day], db.band_table(poisoned).loc[day]
    for col in ("lo", "hi", "tail", "n_days", "coverage", "coverage_days"):
        assert a[col] == b[col], col


def test_too_little_history_gives_no_band() -> None:
    resid = _resid(n=110)  # 60 days of window, but under 60 days of measured hits
    table = db.band_table(resid)
    assert db.energy_band(table, resid.index.max() + DAY, 1000.0) is None
    assert db.energy_band(pd.DataFrame(), pd.Timestamp("2026-01-01"), 1.0) is None
    short = _resid(n=40)
    assert db.energy_band(db.band_table(short), short.index.max() + DAY, 1.0) is None


def test_daily_energy_and_residuals_keep_only_complete_days() -> None:
    idx = pd.date_range("2026-03-01", periods=72, freq="1h", tz="-03:00")
    real = pd.Series(10.0, index=idx).drop(idx[30])  # day 2 loses one hour
    pred = pd.Series(8.0, index=idx).drop(idx[60])  # day 3 loses one hour
    out = db.daily_residuals(pred, real)
    assert list(out.index) == [pd.Timestamp("2026-03-01")]
    assert out.iloc[0] == pytest.approx(24 * 10 - 24 * 8)


# --------------------------------------------------------------------------- #
# How normal is the day
# --------------------------------------------------------------------------- #


def _daily(years: range, rng_seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(rng_seed)
    days = pd.date_range(f"{years.start}-01-01", f"{years.stop - 1}-12-31")
    return pd.Series(rng.uniform(1000, 2000, len(days)), index=days)


def test_typical_is_the_percentile_among_same_season_days_of_closed_years() -> None:
    daily = _daily(range(2020, 2027))
    target = pd.Timestamp("2026-10-19")
    energy = 1500.0
    got = db.typical_range(daily, target, energy)
    pool = []
    for year in range(2020, 2026):  # the target's own year is not closed
        centre = pd.Timestamp(year, 10, 19)
        pool += [daily[centre + k * DAY] for k in range(-15, 16)]
    pool = np.array(pool)
    assert got is not None
    assert got["n_days"] == len(pool) == 6 * 31
    assert got["years"] == [2020, 2021, 2022, 2023, 2024, 2025]
    assert got["percentile"] == pytest.approx(100 * np.mean(pool < energy), abs=0.05)
    for key, q in (("p10_mwh", 0.1), ("p50_mwh", 0.5), ("p90_mwh", 0.9)):
        assert got[key] == pytest.approx(np.quantile(pool, q), abs=0.06)
    last = np.array(
        [daily[pd.Timestamp(2025, 10, 19) + k * DAY] for k in range(-15, 16)]
    )
    assert got["last_year"] == {
        "year": 2025,
        "p50_mwh": pytest.approx(np.median(last), abs=0.06),
        "n_days": 31,
    }
    assert 0 <= got["percentile"] <= 100


def test_typical_counts_a_tie_as_half() -> None:
    days = pd.date_range("2024-01-01", "2025-12-31")
    daily = pd.Series(100.0, index=days)
    got = db.typical_range(daily, pd.Timestamp("2026-06-10"), 100.0)
    assert got is not None and got["percentile"] == 50.0


def test_typical_needs_45_days_and_ignores_the_target_year() -> None:
    daily = _daily(range(2025, 2027))  # one closed year: 31 days
    assert db.typical_range(daily, pd.Timestamp("2026-10-19"), 1500.0) is None
    only_now = _daily(range(2026, 2027))
    assert db.typical_range(only_now, pd.Timestamp("2026-10-19"), 1500.0) is None
    assert (
        db.typical_range(pd.Series(dtype=float), pd.Timestamp("2026-10-19"), 1.0)
        is None
    )


def test_typical_window_follows_the_calendar_across_the_new_year_and_29_feb() -> None:
    daily = _daily(range(2019, 2027))
    got = db.typical_range(daily, pd.Timestamp("2026-01-05"), 1500.0)
    assert got is not None
    pool = [
        daily[d]
        for y in range(2019, 2026)
        for k in range(-15, 16)
        if (d := pd.Timestamp(y, 1, 5) + k * DAY) in daily.index  # 2019 starts on 1 Jan
    ]
    assert got["n_days"] == len(pool)
    leap = db.typical_range(daily, pd.Timestamp("2028-02-29"), 1500.0)
    assert leap is not None and leap["years"] == list(range(2019, 2027))


def test_capacity_scale_brings_old_days_to_todays_fleet() -> None:
    """A fleet that doubled: today's usual output is mid-pack, not the top."""
    days = pd.date_range("2022-01-01", "2026-10-18", freq="1h", tz="-03:00")
    growth = 1 + (days - days[0]).days / 365.0  # capacity grows ~1 per year
    shape = 0.5 + 0.5 * np.sin(np.arange(len(days)) / 7.0) ** 2
    hourly = pd.Series(growth * shape * 100, index=days)
    daily = db.daily_energy(hourly)
    scale = db.capacity_scale(hourly)
    today = float(daily.iloc[-5:].mean())
    raw = db.typical_range(daily, pd.Timestamp("2026-10-19"), today)
    scaled = db.typical_range(daily, pd.Timestamp("2026-10-19"), today, scale)
    assert raw is not None and scaled is not None
    assert raw["percentile"] > 90  # growth alone makes today look huge
    assert 20 < scaled["percentile"] < 80
    assert scaled["scaled_to_capacity"] is True and raw["scaled_to_capacity"] is False
    # independent check of the scaling of one day
    day = pd.Timestamp("2023-10-19")
    ref = hourly.groupby(hourly.index.normalize().tz_localize(None)).max()
    old = ref[(ref.index > day - 365 * DAY) & (ref.index <= day)].max()
    assert scale[day] == pytest.approx(old)


def test_change_since_issue() -> None:
    got = db.change_since_issue(972.0, 910.6)
    assert got == {"previous_mwh": 910.6, "delta_mwh": 61.4, "delta_pct": 6.7}
    assert db.change_since_issue(500.0, 0.0) is None
    assert db.change_since_issue(float("nan"), 10.0) is None


# --------------------------------------------------------------------------- #
# "Tenho X MWh vendidos": the 19 quantiles of the day's energy
# --------------------------------------------------------------------------- #


def test_sold_quantiles_are_the_median_plus_the_window_quantiles() -> None:
    resid = _resid()
    day = pd.Timestamp("2026-04-30")
    got = db.sold_quantiles(resid, day, 50_000.0)
    # oracle: the 90 calendar days ending at day - 2, by plain dict lookups
    known = {d: float(v) for d, v in resid.items()}
    window = [
        known[day - k * DAY]
        for k in range(db.GAP_DAYS, db.GAP_DAYS + db.WINDOW_DAYS)
        if day - k * DAY in known
    ]
    assert got is not None
    assert got["levels"] == list(range(5, 100, 5)) and len(got["mwh"]) == 19
    assert got["n_days"] == len(window) and got["window_days"] == db.WINDOW_DAYS
    want = [
        round(50_000.0 + float(np.quantile(window, p / 100)), 1) for p in got["levels"]
    ]
    assert got["mwh"] == pytest.approx(want, abs=0.051)
    assert got["mwh"] == sorted(got["mwh"])


def test_sold_quantiles_never_read_the_last_gap_days() -> None:
    """A residual of day-1 (or of the day itself) cannot move the quantiles: the
    forecast of ``day`` is issued before those days are published."""
    resid = _resid()
    day = pd.Timestamp("2026-04-30")
    base = db.sold_quantiles(resid, day, 1000.0)
    moved = resid.copy()
    for k in (0, 1):  # day itself and day - 1
        moved[day - k * DAY] = 9e6
    moved[day + DAY] = 9e6
    assert db.sold_quantiles(moved, day, 1000.0) == base
    moved[day - db.GAP_DAYS * DAY] = 9e6  # the newest day it may use
    assert db.sold_quantiles(moved, day, 1000.0) != base


def test_sold_quantiles_need_enough_days_and_never_go_negative() -> None:
    resid = _resid()
    assert db.sold_quantiles(resid.iloc[:40], pd.Timestamp("2025-03-01"), 1.0) is None
    assert db.sold_quantiles(resid, pd.Timestamp("2026-04-30"), float("nan")) is None
    low = db.sold_quantiles(resid, pd.Timestamp("2026-04-30"), 100.0)
    assert low is not None and min(low["mwh"]) == 0.0  # energy cannot be negative
    assert (
        db.sold_quantiles(pd.Series(dtype=float), pd.Timestamp("2026-04-30"), 5.0)
        is None
    )


# --------------------------------------------------------------------------- #
# Bias and reliability by hour: closed-form fixtures
# --------------------------------------------------------------------------- #

TZ = "-03:00"


def _hourly(days: int, error, start: str = "2025-01-01") -> tuple[pd.Series, pd.Series]:
    """(q50, realized) hourly; realized = q50 + error(day_index, hour)."""
    idx = pd.date_range(start, periods=24 * days, freq="1h", tz=TZ)
    q50 = pd.Series(100.0 + (idx.hour * 2.0), index=idx)
    real = q50 + [error(i // 24, i % 24) for i in range(len(idx))]
    return q50, pd.Series(np.asarray(real, float), index=idx)


def test_full_day_pairs_keep_only_days_complete_in_both() -> None:
    q50, real = _hourly(10, lambda d, h: 1.0)
    real = real.drop(real.index[24 * 3 + 5])  # day 3 loses an hour
    q50 = q50.drop(q50.index[24 * 6 : 24 * 6 + 24])  # day 6 has no forecast
    pairs = db.full_day_pairs(q50, real)
    days = pairs.index.tz_localize(None).normalize().unique()
    assert len(days) == 8 and len(pairs) == 8 * 24
    assert set(pairs.columns) == {"y", "q50"}


def test_bias_is_sum_of_errors_over_sum_of_forecast_with_a_block_ci() -> None:
    q50, real = _hourly(40, lambda d, h: 5.0 if d % 2 else 3.0)  # +4 on average
    pairs = db.full_day_pairs(q50, real)
    got = db.bias_reading(pairs)
    want = (real.sum() - q50.sum()) / q50.sum() * 100  # oracle, plain sums
    assert got is not None
    assert got["bias_pct"] == pytest.approx(want, abs=0.051)
    lo, hi = got["bias_ci"]
    assert lo <= got["bias_pct"] <= hi and got["n_days"] == 40
    assert got["from"] == "2025-01-01" and got["to"] == "2025-02-09"
    # deterministic: the same inputs give the same interval
    assert db.bias_reading(pairs) == got


def test_bias_window_takes_the_last_days_and_waits_for_seven() -> None:
    q50, real = _hourly(40, lambda d, h: 10.0 if d >= 30 else -10.0)
    pairs = db.full_day_pairs(q50, real)
    last10 = db.bias_reading(pairs, last_days=10)
    assert last10 is not None and last10["n_days"] == 10 and last10["bias_pct"] > 0
    assert db.bias_reading(pairs)["bias_pct"] < last10["bias_pct"]  # type: ignore[index]
    assert db.bias_reading(pairs, last_days=6) is None  # below one bootstrap block
    assert db.bias_reading(pairs.iloc[:0]) is None


def test_bias_interval_is_not_estimable_when_the_block_covers_every_day() -> None:
    # with n_days == block the shared bootstrap has one possible resample: the
    # interval collapses onto the point and must not be read as "clear"
    q50, real = _hourly(db.BIAS_MIN_DAYS, lambda d, h: 5.0)
    short = db.bias_reading(db.full_day_pairs(q50, real))
    assert short is not None and short["ci_estimable"] is False
    # 8 days still leave ~4 distinct resamples: not an interval either
    q50, real = _hourly(db.BIAS_MIN_DAYS + 1, lambda d, h: 5.0 if d % 2 else 3.0)
    few = db.bias_reading(db.full_day_pairs(q50, real))
    assert few is not None and few["ci_estimable"] is False
    q50, real = _hourly(db.BIAS_CI_MIN_DAYS, lambda d, h: 5.0 if d % 2 else 3.0)
    longer = db.bias_reading(db.full_day_pairs(q50, real))
    assert longer is not None and longer["ci_estimable"] is True
    assert longer["bias_ci"][0] < longer["bias_ci"][1]




def test_hour_profile_reports_mae_and_bias_per_hour_with_n() -> None:
    # hour 8 misses by 19 low, hour 15 by 8 high, the rest by 12 alternating
    def err(d: int, h: int) -> float:
        return {8: -19.0, 15: 8.0}.get(h, 12.0 if d % 2 else -12.0)

    q50, real = _hourly(60, err)
    prof = db.hour_profile(db.full_day_pairs(q50, real), 200.0, "eol")
    assert prof is not None and prof["n_days"] == 60 and len(prof["hours"]) == 24
    h8, h15 = prof["hours"][8], prof["hours"][15]
    assert (h8["mae_mw"], h8["bias_mw"], h8["n"]) == (19.0, -19.0, 60)
    assert (h15["mae_mw"], h15["bias_mw"]) == (8.0, 8.0)
    assert h8["mae_pct"] == pytest.approx(9.5) and h8["bias_pct"] == pytest.approx(-9.5)
    assert prof["best"]["hour"] == 15 and prof["best"]["mae_mw"] == 8.0
    assert prof["worst"]["hour"] == 8 and prof["worst"]["mae_mw"] == 19.0
    assert prof["capacity_mw"] == 200.0 and not prof["daylight_only"]


def test_solar_best_and_worst_ignore_the_night() -> None:
    idx = pd.date_range("2025-01-01", periods=24 * 60, freq="1h", tz=TZ)
    sun = np.where(
        (idx.hour >= 6) & (idx.hour <= 17),
        50.0 * np.sin((idx.hour - 6) / 11 * np.pi),
        0.0,
    )
    q50 = pd.Series(sun, index=idx)
    real = q50 + np.where(idx.hour == 12, 9.0, np.where(idx.hour == 7, 1.0, 0.0))
    prof = db.hour_profile(db.full_day_pairs(q50, real), 100.0, "sol")
    assert prof is not None and prof["daylight_only"]
    assert (
        prof["hours"][2]["daylight"] is False and prof["hours"][12]["daylight"] is True
    )
    assert prof["worst"]["hour"] == 12
    assert prof["best"]["hour"] not in range(0, 6)  # 0 MW at night is not "reliable"


def test_hour_profile_needs_thirty_days() -> None:
    q50, real = _hourly(20, lambda d, h: 1.0)
    assert db.hour_profile(db.full_day_pairs(q50, real), 100.0, "eol") is None
