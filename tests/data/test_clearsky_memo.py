"""``clearsky_ghi`` memo == the plain computation, bit for bit, and safe to reuse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib
import pytest

from data import operational
from data.locations import NE_LOCATIONS
from data.operational import clearsky_ghi

SITES = ("juazeiro", "petrolina", "caetite")


def _reference(location_ids, index):  # noqa: ANN001, ANN202
    """The original implementation, no memo."""
    sites = {loc.location_id: loc for loc in NE_LOCATIONS}
    mid = index + pd.Timedelta(minutes=30)
    total = np.zeros(len(index))
    for location_id in location_ids:
        site = sites[location_id]
        place = pvlib.location.Location(site.latitude, site.longitude)
        total += place.get_clearsky(mid, model="haurwitz")["ghi"].to_numpy()
    return pd.Series(total / len(location_ids), index=index, name="clearsky_ghi")


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    operational._clearsky_mean.cache_clear()


GRIDS = {
    "aware_hourly": pd.date_range("2026-03-20", periods=96, freq="1h", tz="-03:00"),
    "naive_hourly": pd.date_range("2026-03-20", periods=96, freq="1h"),
    "aware_us": pd.date_range("2026-03-20", periods=96, freq="1h", tz="-03:00").as_unit(
        "us"
    ),
    "irregular": pd.DatetimeIndex(
        ["2026-03-20 05:00", "2026-03-20 09:00", "2026-03-21 11:00"], tz="-03:00"
    ),
}


@pytest.mark.parametrize("grid", GRIDS)
def test_memoised_clearsky_equals_the_plain_computation_hit_or_miss(grid: str) -> None:
    index = GRIDS[grid]
    want = _reference(SITES, index)
    for _ in range(2):  # miss, then hit
        got = clearsky_ghi(SITES, index)
        pd.testing.assert_series_equal(got, want, check_exact=True)
    assert want.max() > 0  # not vacuous
    assert operational._clearsky_mean.cache_info().hits == 1


def test_a_second_call_does_not_recompute_and_the_copy_is_private(monkeypatch) -> None:  # noqa: ANN001
    index = GRIDS["aware_hourly"]
    first = clearsky_ghi(SITES, index)
    calls = []
    original = pvlib.location.Location.get_clearsky

    def spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        calls.append(1)
        return original(self, *a, **k)

    monkeypatch.setattr(pvlib.location.Location, "get_clearsky", spy)
    first.iloc[:] = -1.0  # a caller scribbling on its result must not reach the memo
    again = clearsky_ghi(SITES, index)
    assert calls == []
    pd.testing.assert_series_equal(again, _reference(SITES, index), check_exact=True)


def test_other_sites_or_other_instants_never_share_an_entry() -> None:
    a = pd.DatetimeIndex(["2026-03-20 05:00", "2026-03-20 09:00", "2026-03-21 11:00"])
    b = pd.DatetimeIndex(["2026-03-20 05:00", "2026-03-20 10:00", "2026-03-21 11:00"])
    for index in (a, b):  # same first, last and length, different middle
        pd.testing.assert_series_equal(
            clearsky_ghi(SITES, index), _reference(SITES, index), check_exact=True
        )
    one, two = clearsky_ghi(SITES[:1], a), clearsky_ghi(SITES[:2], a)
    pd.testing.assert_series_equal(one, _reference(SITES[:1], a), check_exact=True)
    pd.testing.assert_series_equal(two, _reference(SITES[:2], a), check_exact=True)
    assert not one.equals(two)
