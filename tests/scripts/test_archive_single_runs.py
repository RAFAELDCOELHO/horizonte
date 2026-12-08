"""scripts/archive_single_runs.py: run plan (parity with production), parsing,
write-once, holes stay holes, resumable backfill with a quota budget.
No network: httpx.MockTransport.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import archive_single_runs as asr
import httpx
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import FORTALEZA, MOSSORO
from data.sources import open_meteo as om
from data.sources.open_meteo import SINGLE_RUN_ATTEMPTS

DAY = date(2026, 10, 17)
SITES = [FORTALEZA, MOSSORO]
GONE = {"error": True, "reason": "The requested model run is not available. Model: x"}


class FakeApi:
    """Open-Meteo Single Runs stand-in. A value is the hours since the run's init, so a
    row in the file proves WHICH run it came from. ``gone`` inits answer 400."""

    def __init__(self, gone: set[str] | None = None) -> None:
        self.gone = gone or set()
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        q = request.url.params
        init = pd.Timestamp(q["run"], tz="UTC")
        if q["run"] in self.gone:
            return httpx.Response(400, json=GONE)
        times = pd.date_range(init, periods=int(q["forecast_days"]) * 24, freq="1h")
        hours = [(t - init) / pd.Timedelta(hours=1) for t in times]
        lats = q["latitude"].split(",")
        out = []
        for lat in lats:
            hourly: dict[str, Any] = {
                "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]
            }
            for var in q["hourly"].split(","):
                hourly[var] = [h % 100 if var.startswith("cloud") else h for h in hours]
            out.append({"latitude": float(lat), "longitude": -38.0, "hourly": hourly})
        return httpx.Response(200, json=out if len(out) > 1 else out[0])


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


@pytest.fixture
def client(api: FakeApi) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(api))


@pytest.fixture(autouse=True)
def narrow(monkeypatch: pytest.MonkeyPatch) -> None:
    """One variable per model keeps the fixtures small; the plan is what is tested."""
    monkeypatch.setattr(
        asr,
        "MODELS",
        {
            "gfs_global": ("cloud_cover_low", "visibility"),
            "icon_global": ("cloud_cover_low",),
        },
    )
    monkeypatch.setattr(asr, "VARIABLES", ("cloud_cover_low", "visibility"))


def _source(client: httpx.Client, budget: asr.Budget | None = None) -> asr.RunSource:
    return asr.RunSource(
        client, SITES, budget or asr.Budget(10**6), sleep=lambda s: None
    )


# --------------------------------------------------------------------------- plan


def test_plan_is_exactly_what_the_production_issue_reads(client: httpx.Client) -> None:
    """Same (version, run) pairs as live_nwp_for_issue at the 13:00 BRT issue."""
    seen: list[httpx.Request] = []

    def prod(request: httpx.Request) -> httpx.Response:  # in-range zeros for the 4 vars
        seen.append(request)
        q = request.url.params
        init = pd.Timestamp(q["run"], tz="UTC")
        times = pd.date_range(init, periods=int(q["forecast_days"]) * 24, freq="1h")
        hourly: dict[str, Any] = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
        hourly.update({v: [0.0] * len(times) for v in q["hourly"].split(",")})
        return httpx.Response(
            200, json={"latitude": -3.7, "longitude": -38.5, "hourly": hourly}
        )

    pc = httpx.Client(transport=httpx.MockTransport(prod))
    om.live_nwp_for_issue(
        [FORTALEZA],
        pd.Timestamp(DAY, tz=FORTALEZA_TZ) + pd.Timedelta(hours=13),
        client=pc,
    )
    prod_inits = {pd.Timestamp(r.url.params["run"], tz="UTC") for r in seen}
    plan = asr.plan(DAY, "gfs_global")
    assert set(plan["run_init"]) == prod_inits
    assert sorted(plan["version"].unique()) == [1, 2, 3]
    # 25 valid hours (D+1 00:00 .. D+2 00:00 BRT) are all covered by some version
    assert plan["valid"].nunique() == 25
    issue = pd.Timestamp(DAY, tz=FORTALEZA_TZ) + pd.Timedelta(hours=13)
    assert (plan["run_init"] + pd.Timedelta(hours=8) <= issue).all()  # point in time


def test_plan_never_uses_the_12z_run_of_the_issue_day() -> None:
    plan = asr.plan(DAY, "gfs_global")
    assert pd.Timestamp("2026-10-17 12:00", tz="UTC") not in set(plan["run_init"])
    assert pd.Timestamp("2026-10-17 06:00", tz="UTC") in set(plan["run_init"])


# --------------------------------------------------------------------------- fetch


def test_fetch_run_parses_one_frame_per_location_in_order(
    client: httpx.Client, api: FakeApi
) -> None:
    init = pd.Timestamp("2026-10-17 00:00", tz="UTC")
    got = _source(client)("gfs_global", init)
    assert got is not None and list(got) == ["fortaleza", "mossoro"]
    frame = got["fortaleza"]
    assert list(frame.columns) == ["cloud_cover_low", "visibility"]
    assert (
        frame.index[0] == init
        and frame.loc[init + pd.Timedelta(hours=30), "visibility"] == 30
    )
    assert len(api.requests) == 1  # both sites in one request
    q = api.requests[0].url.params
    assert (
        q["models"] == "gfs_global"
        and q["forecast_days"] == "4"
        and q["timezone"] == "GMT"
    )


def test_a_run_the_api_no_longer_has_is_none_not_an_error(
    client: httpx.Client, api: FakeApi
) -> None:
    api.gone = {"2026-04-01T00:00"}
    assert _source(client)("gfs_global", pd.Timestamp("2026-04-01", tz="UTC")) is None


def test_other_http_errors_are_source_errors() -> None:
    bad = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    )
    with pytest.raises(SourceError):
        _source(bad)("gfs_global", pd.Timestamp("2026-10-17", tz="UTC"))


def test_minutely_limit_waits_and_asks_again() -> None:
    n = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        n["calls"] += 1
        # _get_json retries SINGLE_RUN_ATTEMPTS times on its own: one full round fails
        if n["calls"] <= SINGLE_RUN_ATTEMPTS:
            return httpx.Response(
                429,
                json={"error": True, "reason": "Minutely API request limit exceeded"},
            )
        return FakeApi()(request)

    slept: list[float] = []
    src = asr.RunSource(
        httpx.Client(transport=httpx.MockTransport(handler)),
        SITES,
        asr.Budget(10**6),
        sleep=slept.append,
    )
    assert src("gfs_global", pd.Timestamp("2026-10-17", tz="UTC")) is not None
    assert slept and max(slept) >= 60


def test_hourly_or_daily_limit_stops_with_quota_exhausted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        reason = "Daily API request limit exceeded"
        return httpx.Response(429, json={"error": True, "reason": reason})

    src = _source(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(asr.QuotaExhaustedError):
        src("gfs_global", pd.Timestamp("2026-10-17", tz="UTC"))


def test_answer_for_the_wrong_sites_is_refused(client: httpx.Client) -> None:
    one = httpx.Client(transport=httpx.MockTransport(lambda r: FakeApi()(r)))
    src = asr.RunSource(
        one, [FORTALEZA, MOSSORO], asr.Budget(10**6), sleep=lambda s: None
    )
    # swap: the server answers MOSSORO's latitude first
    swapped = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=list(reversed(FakeApi()(r).json())))
        )
    )
    src = asr.RunSource(
        swapped, [FORTALEZA, MOSSORO], asr.Budget(10**6), sleep=lambda s: None
    )
    with pytest.raises(SourceError, match="order"):
        src("gfs_global", pd.Timestamp("2026-10-17", tz="UTC"))


def test_value_outside_the_physical_range_is_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        r = FakeApi()(request)
        payload = r.json()
        payload = payload if isinstance(payload, list) else [payload]
        payload[0]["hourly"]["cloud_cover_low"][5] = 250
        return httpx.Response(200, json=payload)

    src = _source(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(SourceError, match="cloud_cover_low"):
        src("gfs_global", pd.Timestamp("2026-10-17", tz="UTC"))


# --------------------------------------------------------------------------- day file


def test_day_file_rows_come_from_the_planned_run(
    client: httpx.Client, tmp_path: Path
) -> None:
    status = asr.archive_day(DAY, tmp_path, _source(client), kind="live")
    assert status == "written"
    path = tmp_path / f"{DAY}.parquet"
    assert pq.ParquetFile(path).metadata.row_group(0).column(0).compression == "ZSTD"
    df = pd.read_parquet(path)
    assert set(df["model"]) == {"gfs_global", "icon_global"}
    assert set(df["location_id"]) == {"fortaleza", "mossoro"}
    # value == hours since init: the row is the planned (version, init) of that hour
    lead = (df["valid_time"] - df["run_init"]) / pd.Timedelta(hours=1)
    assert (df["visibility"].dropna() == lead[df["visibility"].notna()]).all()
    # version k means a lead of k*24 h .. k*24 + 5 h
    assert ((lead // 24) == df["version"]).all()
    assert df["valid_time"].min() == pd.Timestamp(
        DAY + timedelta(days=1), tz=FORTALEZA_TZ
    )
    assert df["valid_time"].max() == pd.Timestamp(
        DAY + timedelta(days=2), tz=FORTALEZA_TZ
    )
    assert (df["kind"] == "live").all() and (df["issue_date"] == DAY).all()
    # icon has no visibility in this fixture: the column is NaN, not filled
    assert df.loc[df["model"] == "icon_global", "visibility"].isna().all()
    assert not df.duplicated(["model", "version", "valid_time", "location_id"]).any()


def test_write_once_second_run_touches_nothing_and_asks_nothing(
    client: httpx.Client, api: FakeApi, tmp_path: Path
) -> None:
    src = _source(client)
    asr.archive_day(DAY, tmp_path, src, kind="live")
    path = tmp_path / f"{DAY}.parquet"
    before, n = path.read_bytes(), len(api.requests)
    assert asr.archive_day(DAY, tmp_path, src, kind="live") == "exists"
    assert path.read_bytes() == before and len(api.requests) == n
    assert not list(tmp_path.glob(".*tmp"))


def test_missing_run_is_not_written_for_a_live_day_but_is_for_a_backfill(
    client: httpx.Client, api: FakeApi, tmp_path: Path, capsys: Any
) -> None:
    gone = asr.plan(DAY, "gfs_global")["run_init"].min()
    api.gone = {gone.strftime("%Y-%m-%dT%H:%M")}
    assert asr.archive_day(DAY, tmp_path, _source(client), kind="live") == "incomplete"
    assert not (tmp_path / f"{DAY}.parquet").exists()
    assert "::warning::" in capsys.readouterr().out
    # backfill: nothing brings that run back, so what exists is saved, with a warning
    assert asr.archive_day(DAY, tmp_path, _source(client), kind="backfill") == "written"
    df = pd.read_parquet(tmp_path / f"{DAY}.parquet")
    assert gone not in set(
        df.loc[df["model"] == "gfs_global", "run_init"].dt.tz_convert("UTC")
    )
    assert "::warning::" in capsys.readouterr().out


def test_a_transient_error_never_writes_a_partial_day(tmp_path: Path) -> None:
    bad = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(503, text="x"))
    )
    with pytest.raises(SourceError):
        asr.archive_day(DAY, tmp_path, _source(bad), kind="backfill")
    assert not list(tmp_path.iterdir())


def test_future_day_is_refused(client: httpx.Client, tmp_path: Path) -> None:
    tomorrow = pd.Timestamp.now(tz=FORTALEZA_TZ).date() + timedelta(days=1)
    with pytest.raises(SystemExit):
        asr.archive_day(tomorrow, tmp_path, _source(client), kind="live")


# --------------------------------------------------------------------------- budget


def test_budget_hard_cap_and_pacing() -> None:
    now = {"t": 0.0}
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now["t"] += s

    b = asr.Budget(
        max_units=10, per_minute=4, per_hour=100, clock=lambda: now["t"], sleep=sleep
    )
    for _ in range(4):
        b.spend(1)
    assert not slept  # inside the minute budget
    b.spend(1)  # the 5th within a minute waits for the first to leave the window
    assert slept and slept[0] >= 59
    with pytest.raises(asr.BudgetExhaustedError):
        b.spend(6)  # 5 spent + 6 > 10
    assert b.spent == 5


# --------------------------------------------------------------------------- backfill


def test_backfill_shares_runs_between_days_and_is_resumable(
    client: httpx.Client, api: FakeApi, tmp_path: Path
) -> None:
    d0, d1 = date(2026, 10, 10), date(2026, 10, 11)
    src = _source(client)
    n_days = len(asr.needed_runs(d0, "gfs_global")) + len(
        asr.needed_runs(d0, "icon_global")
    )
    r = asr.backfill([d0, d1], tmp_path, src)
    assert r == {d0: "written", d1: "written"}
    # consecutive days overlap in runs: far fewer requests than two independent days
    assert len(api.requests) < 2 * n_days
    # re-run: nothing to do, nothing asked
    api.requests.clear()
    assert asr.backfill([d0, d1], tmp_path, _source(client)) == {
        d0: "exists",
        d1: "exists",
    }
    assert not api.requests


def test_backfill_stops_before_a_day_it_cannot_pay_for(
    client: httpx.Client, api: FakeApi, tmp_path: Path
) -> None:
    d0, d1 = date(2026, 10, 10), date(2026, 10, 11)
    one_day = (
        len(asr.needed_runs(d0, "gfs_global")) + len(asr.needed_runs(d0, "icon_global"))
    ) * len(SITES)
    src = _source(client, asr.Budget(one_day))
    r = asr.backfill([d0, d1], tmp_path, src)
    assert r[d0] == "written" and r[d1] == "budget"
    assert (tmp_path / f"{d0}.parquet").exists() and not (
        tmp_path / f"{d1}.parquet"
    ).exists()
    assert src.budget.spent <= one_day  # never a day left half-paid


def test_estimate_counts_each_shared_run_once() -> None:
    est = asr.estimate(
        [date(2026, 10, 10), date(2026, 10, 11), date(2026, 10, 12)], n_locations=7
    )
    per_day = len(asr.needed_runs(date(2026, 10, 10), "gfs_global"))
    assert est["requests"] < 3 * per_day * 2
    assert est["units"] == est["requests"] * 7


def test_main_dry_run_prints_the_estimate_and_asks_nothing(
    capsys: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(asr, "all_locations", lambda: SITES)
    rc = asr.main(
        [
            "--backfill-from",
            "2026-10-10",
            "--backfill-to",
            "2026-10-12",
            "--out",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "3 days" in out and "requests" in out and "units" in out
    assert not list(tmp_path.iterdir())


def test_main_dry_run_also_stops_a_live_day_before_any_request(
    capsys: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(asr, "all_locations", lambda: SITES)
    monkeypatch.setattr(asr.httpx, "Client", lambda **kw: pytest.fail("no client"))
    assert asr.main(["--date", "2026-10-17", "--out", str(tmp_path), "--dry-run"]) == 0
    assert "requests" in capsys.readouterr().out and not list(tmp_path.iterdir())
