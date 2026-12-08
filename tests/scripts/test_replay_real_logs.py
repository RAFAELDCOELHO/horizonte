"""Real locked emissions of this repo replay exactly (run by CI, no network).

``test_replay_golden.py`` replays a synthetic fixture. This replays what the service
really issued: every NE and per-plant log in ``data/forecasts`` that records an
``inputs_sha256`` (from 2026-10-17 on, one more each day the bot issues), from its
committed input snapshot, the artifacts named by its ``model_sha256`` and the
calibration seed it read. A day served by another recipe (``ne_points`` from
2026-11-04) is rebuilt by ``serve`` and compared too, and so are P's rows kept in
``shadow/prod_legacy``. If a refactor, a dependency or a refit changes a published
number of a past emission, this fails -- decide whether that is intended before
touching anything; the logs are locked and never regenerated.

Why not every day: the logs of 2026-10-13..16 were issued before the snapshots existed
(no ``inputs_sha256``), so their NWP, ONS and ONI are gone and no code can replay them.
A day is picked by what its log promises, not by the files in ``inputs/``: a log with
an ``inputs_sha256`` whose snapshot is gone fails (``SnapshotError``), never drops out.

Tolerance, not bit equality: the logs were written by the GitHub runner (Linux x86_64)
and even CI's replay differs by 1 ulp in ``clearsky_ghi`` and ~1e-6 MW in the torch
ensemble; on Darwin arm64 ``clearsky_ghi`` moves by 3e-13 and the per-plant wind
ensemble by 6e-6 MW. The frame is compared within TOLERANCE on every platform.
"""

from __future__ import annotations

import platform
from pathlib import Path

import forecast_daily
import forecast_plants
import pandas as pd
import pytest
import replay_inputs as ri

from data import serving

REPO = Path(__file__).parents[2]


def _snapshot_days(directory: Path) -> list[pd.Timestamp]:
    """The days whose locked log records the snapshot it was issued from."""
    days = []
    for log in sorted(directory.glob("D+1_*.parquet")):
        sha = pd.read_parquet(log).get("inputs_sha256")
        if sha is not None and sha.notna().any():
            days.append(pd.Timestamp(log.stem.removeprefix("D+1_")))
    return days


# ponytail: every snapshot day, one more per day; when CI time matters, replay the last
# 30 days here and the full list in a weekly job. The NE replay runs production and the
# served recipe only (shadows=False): replay() would also re-issue every shadow logged
# that day, ne_chronos_c9 included, whose verdicts this file never asserted (replay_all
# logs and swallows them; the shadows' replay is tested on fixtures in test_shadow_*.py,
# shadows=False in test_shadow_chronos.py). On the Mac runner (junit of run
# 45179203411, 2026-11-23) that unchecked work took an NE day from 9-18 s to 36-49 s
# from 11-05, the day ne_chronos_c9 started, and shard d to the 30-min job limit.
NE_DAYS = _snapshot_days(REPO / forecast_daily.FORECAST_DIR)
# Measured on the CI runner 2026-10-18: even on Linux x86_64 (the bot's platform) the
# replay differs from the logs by 1 ulp in clearsky_ghi (NE) and ~1e-6 MW in the torch
# ensemble (plants), so equality is checked within TOLERANCE on every platform.
# The NE frame agrees to 1e-9; the per-plant frame carries a
# torch ensemble (N-HiTS, TFT), seen to differ by ~6e-6 MW across platforms.
TOLERANCE = {"ne": {"rtol": 1e-9}, "plants": {"rtol": 1e-5, "atol": 1e-4}}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)  # the services' paths are relative to the repo root

    def no_network(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("replaying a locked emission must not use the network")

    for module in (forecast_daily, forecast_plants):
        for name in ("live_nwp_for_issue", "fetch_oni", "live_extra_nwp"):
            monkeypatch.setattr(module, name, no_network)


def _compare(
    scope: str, replayed: pd.DataFrame, logged: pd.DataFrame, keys: list
) -> None:
    logged = logged[logged[keys[0]].isin(replayed[keys[0]])]
    pd.testing.assert_frame_equal(
        replayed.drop(columns="code_sha").reset_index(drop=True),
        logged.drop(columns="code_sha").reset_index(drop=True),
        **TOLERANCE[scope],
    )


def test_every_day_since_the_snapshots_is_replayed() -> None:
    """The discovery cannot silently shrink: 10-17 on, minus the days with no issue."""
    first = pd.Timestamp("2026-10-17")
    assert NE_DAYS[0] == first
    assert len(NE_DAYS) >= 17  # as of 2026-11-03


@pytest.mark.parametrize("day", NE_DAYS, ids=lambda d: f"{d:%m-%d}")
def test_a_real_ne_emission_replays_from_its_snapshot(
    day: pd.Timestamp, tmp_path: Path
) -> None:
    replayed, _ = forecast_daily.replay(day, tmp_path, shadows=False)
    logged = pd.read_parquet(forecast_daily.forecast_path(day))
    _compare("ne", replayed, logged, ["tech", "hour"])
    legacy = serving.legacy_path(forecast_daily.forecast_path(day))
    if legacy.exists():  # another recipe served: P's rows are replayed too
        mine = serving.legacy_path(forecast_daily.forecast_path(day, tmp_path))
        _compare("ne", pd.read_parquet(mine), pd.read_parquet(legacy), ["tech", "hour"])
    if platform.system() == "Darwin":
        # everything the user sees (quantiles, medians, raw, persistence) is bit for
        # bit even here; only the clear-sky column moves by a last-bit libm difference
        assert ri.compare_exact(replayed, logged, ["tech", "hour"]) in (
            [],
            ["clearsky_ghi"],
        )




def test_a_real_emission_replays_after_the_seed_on_disk_was_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NE calibration seed is rewritten by a refit; the emission kept its own."""
    day = pd.Timestamp("2026-10-17")
    reference, _ = forecast_daily.replay(day, tmp_path / "before", shadows=False)
    refit = {}
    for tech in forecast_daily.TECHS:
        seed = pd.read_parquet(forecast_daily.calib_seed_path(tech))
        seed["q0.5"] = seed["q0.5"] * 1.05 + 3.0  # the calibrator scores the median
        refit[tech] = tmp_path / f"refit_{tech}.parquet"
        seed.to_parquet(refit[tech])
    monkeypatch.setattr(forecast_daily, "calib_seed_path", lambda t: refit[t])
    replayed, _ = forecast_daily.replay(day, tmp_path / "after", shadows=False)
    pd.testing.assert_frame_equal(
        replayed.drop(columns="code_sha"),
        reference.drop(columns="code_sha"),
        check_exact=True,
    )


SHADOW_DAY = pd.Timestamp("2026-11-22")  # every NE shadow of the registry logged
SKIP_SHADOWS = {"ne_chronos_c9"}  # ~25 s a day; test_shadow_chronos replays a fixture


def test_the_shadows_of_a_real_day_replay_from_their_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The per-day test above replays production and the served recipe only; here the
    NE shadows' own issues of one real locked day are re-issued from its snapshot and
    their verdicts asserted (the fixture tests in test_shadow_*.py never read a real
    log). The expected set comes from the registry and the logs on disk, so a shadow
    whose replay is skipped or fails cannot drop out unseen. Each is bit for bit or
    differs only in clearsky_ghi, the last-bit libm column the NE replay above allows
    (measured 2026-11-23 on Darwin: all 12 differ in clearsky_ghi alone)."""
    import logging
    import re

    import shadow

    registry = shadow.load_registry()
    monkeypatch.setattr(
        shadow,
        "load_registry",
        lambda: [v for v in registry if v.name not in SKIP_SHADOWS],
    )
    expected = {
        v.name
        for v in registry
        if v.scope == "ne"
        and v.name in shadow.BUILDERS
        and v.name not in SKIP_SHADOWS
        and shadow.shadow_path(SHADOW_DAY, v.name).exists()
    }
    assert len(expected) >= 12  # 13 NE shadows logged on 11-22, Chronos left out
    exact: dict = {}
    with caplog.at_level(logging.ERROR, logger="shadow"):
        forecast_daily.replay(SHADOW_DAY, tmp_path, shadow_exact=exact)
    said = re.compile(r"shadow (\S+) \S+ NOT bit for bit: (.*) differ")
    differ = {
        m[1]: m[2] for r in caplog.records if (m := said.fullmatch(r.getMessage()))
    }
    ok = {n: v or differ.get(n) == "['clearsky_ghi']" for n, v in exact.items()}
    assert ok == dict.fromkeys(expected, True), {n: differ.get(n) for n in exact}
