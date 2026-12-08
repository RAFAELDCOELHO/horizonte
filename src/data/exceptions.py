"""Exception hierarchy for the data layer.

Every pipeline-specific failure derives from :class:`DataError` so callers can
catch the whole family with one ``except DataError`` while still distinguishing
the failure mode when they care.

``DataValidationError`` is named to avoid shadowing :class:`pydantic.ValidationError`;
the two are distinct — pydantic validates the schema, this signals a domain-rule
violation detected outside pydantic (e.g. generation above installed capacity).
"""

from __future__ import annotations


class DataError(Exception):
    """Base class for all data-layer failures."""


class SourceError(DataError):
    """Raised when an upstream source fetch fails (HTTP, CDS, CKAN, parsing)."""


class ContractError(DataError):
    """Raised when raw data cannot be mapped onto the canonical contract."""


class DataValidationError(DataError):
    """Raised when a domain rule is violated (e.g. MW exceeds installed capacity)."""
