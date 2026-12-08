"""Fixed study sites for the Nordeste solar/wind forecasting work.

The five sites are pinned constants (see ``NE_LOCATIONS``). Every ``Location`` is
validated at construction against the Nordeste bounding box ``NE_BBOX`` so an
out-of-region coordinate can never enter the pipeline.

Domain rule (CLAUDE.md): coordinates are decimal degrees, WGS84. Latitude is
negative in the southern hemisphere; longitude is negative west of Greenwich.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Inclusive geographic bounding box in decimal degrees."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def contains(self, latitude: float, longitude: float) -> bool:
        """Return True if the point lies inside the box (boundaries inclusive)."""
        return (
            self.lat_min <= latitude <= self.lat_max
            and self.lon_min <= longitude <= self.lon_max
        )


# Nordeste bounding box: latitude in [-18, -2], longitude in [-45, -34].
NE_BBOX = BoundingBox(lat_min=-18.0, lat_max=-2.0, lon_min=-45.0, lon_max=-34.0)


# Brazil bounding box for per-plant sites outside the Nordeste (MG / SP, say):
# latitude [-34, 6], longitude [-74, -32] covers the mainland
# plus Fernando de Noronha. Deliberately loose: it only keeps a sign slip or a
# swapped lat/lon out of the pipeline; it does not prove the point is on land.
BRAZIL_BBOX = BoundingBox(lat_min=-34.0, lat_max=6.0, lon_min=-74.0, lon_max=-32.0)


@dataclass(frozen=True, slots=True)
class Location:
    """A study site. Guaranteed to sit inside ``bbox`` (``NE_BBOX`` by default)."""

    location_id: str
    name: str
    uf: str  # Brazilian state abbreviation (e.g. "CE")
    latitude: float
    longitude: float
    bbox: BoundingBox = field(default=NE_BBOX, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.bbox.contains(self.latitude, self.longitude):
            raise ValueError(
                f"Location {self.location_id!r} at "
                f"(lat={self.latitude}, lon={self.longitude}) is outside the "
                f"bounding box {self.bbox}."
            )


FORTALEZA = Location(
    location_id="fortaleza",
    name="Fortaleza",
    uf="CE",
    latitude=-3.73,
    longitude=-38.52,
)
MOSSORO = Location(
    location_id="mossoro",
    name="Mossoró",
    uf="RN",
    latitude=-5.19,
    longitude=-37.34,
)
JUAZEIRO = Location(
    location_id="juazeiro",
    name="Juazeiro",
    uf="BA",
    latitude=-9.41,
    longitude=-40.50,
)
PETROLINA = Location(
    location_id="petrolina",
    name="Petrolina",
    uf="PE",
    latitude=-9.39,
    longitude=-40.50,
)
CAETITE = Location(
    location_id="caetite",
    name="Caetité",
    uf="BA",
    latitude=-14.06,
    longitude=-42.48,
)

# Canonical ordered collection consumed by ingestion/config layers.
NE_LOCATIONS: tuple[Location, ...] = (
    FORTALEZA,
    MOSSORO,
    JUAZEIRO,
    PETROLINA,
    CAETITE,
)

__all__ = [
    "BoundingBox",
    "Location",
    "NE_BBOX",
    "BRAZIL_BBOX",
    "NE_LOCATIONS",
    "FORTALEZA",
    "MOSSORO",
    "JUAZEIRO",
    "PETROLINA",
    "CAETITE",
]
