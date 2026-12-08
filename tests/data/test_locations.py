"""Tests for the typed NE location constants and bounding-box invariant.

Domain rule (CLAUDE.md + user): the 5 study sites are fixed constants and every
site must fall inside the Nordeste bounding box: lat in [-18, -2], lon in [-45, -34].
"""

from __future__ import annotations

import dataclasses

import pytest

from data.locations import (
    CAETITE,
    FORTALEZA,
    JUAZEIRO,
    MOSSORO,
    NE_BBOX,
    NE_LOCATIONS,
    PETROLINA,
    Location,
)

# Coordinates the user pinned, used as the source of truth for the spec test.
EXPECTED_COORDS = {
    "fortaleza": (-3.73, -38.52),
    "mossoro": (-5.19, -37.34),
    "juazeiro": (-9.41, -40.50),
    "petrolina": (-9.39, -40.50),
    "caetite": (-14.06, -42.48),
}


def test_exactly_five_sites() -> None:
    assert len(NE_LOCATIONS) == 5


def test_location_ids_are_unique() -> None:
    ids = [loc.location_id for loc in NE_LOCATIONS]
    assert len(set(ids)) == len(ids)


def test_all_expected_sites_present() -> None:
    ids = {loc.location_id for loc in NE_LOCATIONS}
    assert ids == set(EXPECTED_COORDS)


@pytest.mark.parametrize(
    "location",
    [FORTALEZA, MOSSORO, JUAZEIRO, PETROLINA, CAETITE],
    ids=lambda loc: loc.location_id,
)
def test_each_constant_coordinates_match_spec(location: Location) -> None:
    expected_lat, expected_lon = EXPECTED_COORDS[location.location_id]
    assert location.latitude == pytest.approx(expected_lat)
    assert location.longitude == pytest.approx(expected_lon)


@pytest.mark.parametrize(
    "location",
    NE_LOCATIONS,
    ids=lambda loc: loc.location_id,
)
def test_every_site_inside_ne_bbox(location: Location) -> None:
    assert NE_BBOX.contains(location.latitude, location.longitude)


def test_bbox_bounds_match_domain_rule() -> None:
    assert NE_BBOX.lat_min == -18.0
    assert NE_BBOX.lat_max == -2.0
    assert NE_BBOX.lon_min == -45.0
    assert NE_BBOX.lon_max == -34.0


@pytest.mark.parametrize(
    "lat,lon,inside",
    [
        (-9.39, -40.50, True),  # Petrolina, well inside
        (-2.0, -34.0, True),  # NE corner, inclusive boundary
        (-18.0, -45.0, True),  # SW corner, inclusive boundary
        (-1.5, -38.0, False),  # too far north (above -2)
        (-19.0, -40.0, False),  # too far south (below -18)
        (-9.0, -33.0, False),  # too far east (above -34)
        (-9.0, -46.0, False),  # too far west (below -45)
    ],
)
def test_bbox_contains_boundaries(lat: float, lon: float, inside: bool) -> None:
    assert NE_BBOX.contains(lat, lon) is inside


def test_location_outside_bbox_raises() -> None:
    # A site north of the NE box must be rejected at construction (invariant).
    with pytest.raises(ValueError, match="outside"):
        Location(
            location_id="atlantic",
            name="Mid-Atlantic",
            uf="ZZ",
            latitude=0.0,
            longitude=-30.0,
        )


def test_location_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        FORTALEZA.latitude = 0.0  # type: ignore[misc]


def test_bounding_box_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        NE_BBOX.lat_min = 0.0  # type: ignore[misc]
