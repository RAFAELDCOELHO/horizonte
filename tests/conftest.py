"""Shared pytest configuration.

Network tests (``@pytest.mark.network``) hit live external APIs and are skipped
by default. Set ``NETWORK_TESTS=1`` to run them (kept out of the CI coverage gate).
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if os.environ.get("NETWORK_TESTS") == "1":
        return
    skip_network = pytest.mark.skip(reason="network test; set NETWORK_TESTS=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


@pytest.fixture(autouse=True)
def _no_real_throttle_sleep(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """The Open-Meteo 429/5xx backoff waits 10 s or more: never in the suite. A
    network case run with NETWORK_TESTS=1 is the live skew guard of production
    (scripts/ops/skew_guard.sh): it keeps the real backoff and Retry-After, or every
    429 is retried at once (2026-11-07: "3 failed in 12.97s", attempt 4 included)."""
    from data.sources import open_meteo

    live = os.environ.get("NETWORK_TESTS") == "1"
    if live and request.node.get_closest_marker("network") is not None:
        return

    monkeypatch.setattr(open_meteo._get_json.retry, "sleep", lambda _s: None)  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def _no_persistent_nwp_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A suite run from a shell that sets NEML_NWP_CACHE_DIR (the refit runner's) must
    never write a mocked response into the real cache under a valid key; the cache's
    own tests set it to a tmp dir."""
    monkeypatch.delenv("NEML_NWP_CACHE_DIR", raising=False)


@pytest.fixture(autouse=True, scope="session")
def _one_code_sha_per_run() -> Iterator[None]:
    """Emissions stamp ``git rev-parse HEAD`` (``replay_inputs.code_sha``). The bot and
    other sessions commit in this tree, so a commit landing between an emission and
    its replay inside one test failed the exact log comparisons (2026-10-27). Read
    HEAD once per run."""
    import replay_inputs

    sha = replay_inputs.code_sha()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(replay_inputs, "code_sha", lambda: sha)
        yield
