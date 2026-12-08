"""Tests for the data-layer exception hierarchy.

All pipeline-specific failures derive from ``DataError`` so callers can catch the
whole family with one ``except`` while still distinguishing fetch vs. contract vs.
domain-rule failures.
"""

from __future__ import annotations

import pytest

from data.exceptions import (
    ContractError,
    DataError,
    DataValidationError,
    SourceError,
)


@pytest.mark.parametrize("exc_type", [SourceError, ContractError, DataValidationError])
def test_subclasses_derive_from_data_error(exc_type: type[Exception]) -> None:
    assert issubclass(exc_type, DataError)


def test_data_error_is_an_exception() -> None:
    assert issubclass(DataError, Exception)


@pytest.mark.parametrize("exc_type", [SourceError, ContractError, DataValidationError])
def test_catching_data_error_catches_each_subclass(exc_type: type[Exception]) -> None:
    with pytest.raises(DataError):
        raise exc_type("boom")


def test_subclasses_are_distinct() -> None:
    assert not issubclass(SourceError, ContractError)
    assert not issubclass(ContractError, DataValidationError)
