"""Brazilian national-holiday calendar features (known ahead: no leakage)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from data.holidays_br import (
    FEATURES,
    add_holiday_features,
    easter,
    holiday_features,
    national_holidays,
    ne_state_holiday_share,
    state_holiday_flag,
    state_holidays,
)


def test_easter_known_dates() -> None:
    assert easter(2025) == date(2025, 4, 20)
    assert easter(2026) == date(2026, 4, 5)
    assert easter(2024) == date(2024, 3, 31)


def test_movable_holidays_2026() -> None:
    h = national_holidays([2026])
    assert h[date(2026, 2, 16)] == "carnaval"
    assert h[date(2026, 2, 17)] == "carnaval"
    assert h[date(2026, 4, 3)] == "sexta_santa"
    assert h[date(2026, 6, 4)] == "corpus_christi"
    assert h[date(2026, 10, 12)] == "nossa_senhora"
    assert date(2026, 11, 20) in h  # national since 2024
    assert date(2023, 11, 20) not in national_holidays([2023])


def test_flags_around_thursday_holiday() -> None:
    # Corpus Christi 2026-06-04 (Thu): Wed eve, Fri = after + bridge
    days = pd.date_range("2026-06-03", "2026-06-06")
    f = holiday_features(days)
    assert list(f.columns) == list(FEATURES)
    assert f.loc["2026-06-04", "hol_today"] == 1
    assert f.loc["2026-06-03", "hol_eve"] == 1
    assert f.loc["2026-06-05", ["hol_after", "hol_bridge"]].tolist() == [1, 1]
    assert f.loc["2026-06-06"].sum() == 0
    assert f.loc["2026-06-04", ["hol_eve", "hol_after", "hol_bridge"]].sum() == 0


def test_ordinary_day_and_year_edges() -> None:
    f = holiday_features(pd.DatetimeIndex(["2026-03-11", "2025-12-31", "2026-01-01"]))
    assert f.loc["2026-03-11"].sum() == 0
    assert f.loc["2025-12-31", "hol_eve"] == 1  # eve across the year boundary
    assert f.loc["2026-01-01", "hol_today"] == 1


def test_add_holiday_features_uses_target_day_not_issue_day() -> None:
    # issue 2026-10-11 -> target 2026-10-12 (holiday)
    tz = "America/Fortaleza"
    frame = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-10-11"] * 2 + ["2026-10-12"] * 2),
            "target_time": pd.to_datetime(
                ["2026-10-12 03:00", "2026-10-12 15:00"]
                + ["2026-10-13 03:00", "2026-10-13 15:00"]
            ).tz_localize(tz),
        }
    )
    out = add_holiday_features(frame)
    assert out["hol_today"].tolist() == [1, 1, 0, 0]
    assert out["hol_after"].tolist() == [0, 0, 1, 1]
    assert "hol_today" not in frame.columns  # input untouched


# --------------------------------------------------------------------------- #
# State holidays (UF): known ahead like the national ones
# --------------------------------------------------------------------------- #


def test_ce_state_holidays() -> None:
    h = state_holidays("CE", [2026])
    assert h == {date(2026, 3, 19): "sao_jose", date(2026, 3, 25): "data_magna_ce"}


def test_ba_state_holiday_is_2_july() -> None:
    assert date(2026, 7, 2) in state_holidays("BA", [2026])


def test_every_ne_state_has_a_registry_entry_and_unknown_uf_fails() -> None:
    for uf in ("MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"):
        assert state_holidays(uf, [2026]), uf
    with pytest.raises(KeyError):
        state_holidays("XX", [2026])


def test_state_flag_marks_only_that_uf() -> None:
    days = pd.DatetimeIndex(["2026-03-18", "2026-03-19", "2026-03-25", "2026-07-02"])
    assert state_holiday_flag(days, "CE").tolist() == [0, 1, 1, 0]
    assert state_holiday_flag(days, "BA").tolist() == [0, 0, 0, 1]


def test_holiday_features_with_uf_adds_state_days_to_all_flags() -> None:
    days = pd.DatetimeIndex(["2026-03-18", "2026-03-19", "2026-03-20"])
    nat = holiday_features(days)
    ce = holiday_features(days, uf="CE")
    assert nat["hol_today"].tolist() == [0, 0, 0]
    assert ce["hol_today"].tolist() == [0, 1, 0]
    assert ce["hol_eve"].tolist() == [1, 0, 0]
    assert ce["hol_after"].tolist() == [0, 0, 1]


def test_ne_share_is_fraction_of_nine_states() -> None:
    days = pd.DatetimeIndex(["2026-07-02", "2026-07-03"])
    assert ne_state_holiday_share(days).tolist() == pytest.approx([1 / 9, 0.0])
