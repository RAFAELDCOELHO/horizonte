"""Open-Meteo Ensemble client: parsing of the real response shape, run bookkeeping,
the minutely rate limit. No network (respx); ``open_meteo_ensemble.json`` is a real
answer of 2026-10-17 trimmed to 6 hours and 2 sites."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import respx

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import FORTALEZA, MOSSORO
from data.sources import open_meteo_ensemble as oe

FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo_ensemble.json"
LOCS = [FORTALEZA, MOSSORO]
META = {
    "last_run_initialisation_time": 1792195200,
    "last_run_availability_time": 1792237399,
}


def _hourly(model: str, times: list[str], value: float = 5.0) -> dict[str, Any]:
    """Real response shape: control column plus ``_memberNN`` per variable."""
    hourly: dict[str, Any] = {"time": times}
    for variable in oe.ENSEMBLE_MODELS[model]:
        hourly[variable] = [value] * len(times)
        for n in range(1, oe.EXPECTED_MEMBERS[model]):
            hourly[f"{variable}_member{n:02d}"] = [value + n] * len(times)
    return hourly


def _day_times(day: date, hours: range = range(24)) -> list[str]:
    return [f"{day.isoformat()}T{h:02d}:00" for h in hours]


def _mock(day: date, *, n_days: int = 2, mutate: Any = None) -> respx.Router:
    """One answer per model, one entry per location, covering D+1..D+n_days (BRT)."""
    first = day + timedelta(days=1)
    times = [
        t for i in range(n_days + 1) for t in _day_times(first + timedelta(days=i))
    ]
    router = respx.mock(assert_all_called=False)

    def answer(request: httpx.Request) -> httpx.Response:
        model = request.url.params["models"]
        n = len(request.url.params["latitude"].split(","))
        hourly = _hourly(model, times)
        if mutate:
            mutate(model, hourly)
        return httpx.Response(200, json=[{"hourly": hourly}] * n)

    router.get(oe.ENSEMBLE_URL).mock(side_effect=answer)
    router.get(url__regex=r".*/static/meta\.json").mock(
        return_value=httpx.Response(200, json=META)
    )
    return router


def test_real_fixture_has_the_documented_members_and_ranges() -> None:
    real = json.loads(FIXTURE.read_text())
    for model, answers in real["models"].items():
        for answer, loc in zip(answers, ["fortaleza", "cacimbas"], strict=True):
            frame = oe.response_to_frame(answer, model, loc)
            per_var = frame.groupby("variable", observed=True)["member"].nunique()
            assert set(per_var) == {oe.EXPECTED_MEMBERS[model]}
            assert set(per_var.index) == set(oe.ENSEMBLE_MODELS[model])
            assert frame["member"].min() == 0  # control = unsuffixed column
            assert frame["target_time"].dt.tz == FORTALEZA_TZ
            assert (frame["value"] >= 0).all()
    # GFS 0.25 has no wind above 10 m: asking for it returns nulls only
    assert "wind_speed_100m" not in oe.ENSEMBLE_MODELS["gfs025"]


def test_null_member_stays_absent_not_zero() -> None:
    times = _day_times(date(2026, 10, 18), range(3))
    hourly = _hourly("ecmwf_ifs025", times)
    hourly["wind_speed_100m_member07"] = [None, 4.0, None]
    frame = oe.response_to_frame({"hourly": hourly}, "ecmwf_ifs025", "x")
    m7 = frame[(frame.member == 7) & (frame.variable == "wind_speed_100m")]
    assert m7["value"].tolist() == [4.0]
    assert len(frame) == 3 * 3 * 51 - 2


@pytest.mark.parametrize(
    ("variable", "bad"),
    [("wind_speed_100m", -0.5), ("shortwave_radiation", -3.0), ("cloud_cover", 105.0)],
)
def test_out_of_range_raises(variable: str, bad: float) -> None:
    hourly = _hourly("ecmwf_ifs025", ["2026-10-18T00:00", "2026-10-18T01:00"])
    hourly[f"{variable}_member03"] = [1.0, bad]
    with pytest.raises(SourceError, match="outside"):
        oe.response_to_frame({"hourly": hourly}, "ecmwf_ifs025", "x")


def test_cloud_rounding_artifact_is_clipped() -> None:
    hourly = _hourly("gfs05", ["2026-10-18T00:00"])
    hourly["cloud_cover_member01"] = [100.6]
    frame = oe.response_to_frame({"hourly": hourly}, "gfs05", "x")
    assert frame.loc[frame.variable == "cloud_cover", "value"].max() == 100.0


def test_forecast_frame_shape_runs_and_window() -> None:
    day = date(2026, 10, 17)
    with _mock(day):
        frame = oe.fetch_ensembles(LOCS, day)
    assert list(frame.columns) == list(oe.COLUMNS)
    assert set(frame["kind"]) == {"forecast"}
    assert set(frame["issue_date"]) == {day}
    # BRT D+1 00:00 .. D+2 23:00 = 48 h; the UTC-day edges of the request are cut
    assert frame["target_time"].min() == pd.Timestamp(
        "2026-10-18 00:00", tz=FORTALEZA_TZ
    )
    assert frame["target_time"].max() == pd.Timestamp(
        "2026-10-19 23:00", tz=FORTALEZA_TZ
    )
    per_model = frame.groupby("model", observed=True)["member"].nunique().to_dict()
    assert per_model == oe.EXPECTED_MEMBERS
    assert oe.missing_members(frame, list(oe.ENSEMBLE_MODELS), LOCS) == []
    init = frame["run_init"].iloc[0]
    assert init == pd.Timestamp(1792195200, unit="s", tz="UTC")
    assert (frame["run_available"] > frame["run_init"]).all()
    assert frame["value"].dtype == "float32" and frame["member"].dtype == "int8"
    # sorted for compression: one model/variable/location block after the other
    assert frame["model"].is_monotonic_increasing


def test_missing_members_names_the_short_ensemble() -> None:
    day = date(2026, 10, 17)

    def drop(model: str, hourly: dict[str, Any]) -> None:
        if model == "ecmwf_aifs025":
            del hourly["cloud_cover_member50"]
            hourly["cloud_cover_member49"] = [None] * len(hourly["time"])

    with _mock(day, mutate=drop):
        frame = oe.fetch_ensembles(LOCS, day)
    problems = oe.missing_members(frame, list(oe.ENSEMBLE_MODELS), LOCS)
    assert len(problems) == 2  # one per location
    assert "ecmwf_aifs025 cloud_cover fortaleza: 49/51" in problems[0]


def test_a_model_with_no_data_is_absent_from_the_frame() -> None:
    day = date(2026, 10, 17)

    def nulls(model: str, hourly: dict[str, Any]) -> None:
        if model == "gfs05":
            for key in hourly:
                if key != "time":
                    hourly[key] = [None] * len(hourly["time"])

    with _mock(day, mutate=nulls):
        frame = oe.fetch_ensembles(LOCS, day)
    assert "gfs05" not in set(frame["model"])
    assert any(
        p.startswith("gfs05 ") for p in oe.missing_members(frame, ["gfs05"], LOCS)
    )


def test_stitched_history_has_no_run_and_only_finished_days() -> None:
    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    day = today - timedelta(days=3)  # D+1 and D+2 are over
    with _mock(day):
        frame = oe.fetch_ensembles(LOCS, day, kind="stitched_history")
    assert set(frame["kind"]) == {"stitched_history"}
    assert frame["run_init"].isna().all() and frame["run_available"].isna().all()
    assert frame["target_time"].dt.tz == FORTALEZA_TZ
    # D = yesterday: D+1 is today, not over: nothing to keep
    empty = oe.fetch_ensembles(LOCS, today - timedelta(days=1), kind="stitched_history")
    assert empty.empty and list(empty.columns) == list(oe.COLUMNS)


def test_rejects_unknown_kind_and_dates_beyond_the_api_window() -> None:
    with pytest.raises(ValueError, match="kind"):
        oe.fetch_ensembles(LOCS, date(2026, 10, 17), kind="analysis")
    with pytest.raises(SourceError, match="older"):
        oe.fetch_ensembles(LOCS, date(2020, 1, 1), kind="stitched_history")


def test_run_changing_mid_fetch_refetches_then_gives_up() -> None:
    day = date(2026, 10, 17)
    with _mock(day) as router:
        newer = {
            **META,
            "last_run_initialisation_time": META["last_run_initialisation_time"]
            + 21600,
        }
        # model 1: before=old, after=new, then stable; every later meta call stable
        router.get(url__regex=r".*/static/meta\.json").mock(
            side_effect=[
                httpx.Response(200, json=META),
                httpx.Response(200, json=newer),
            ]
            + [httpx.Response(200, json=newer)] * 20
        )
        frame = oe.fetch_ensembles(LOCS, day, models=["gfs05"])
    assert frame["run_init"].iloc[0] == pd.Timestamp(
        newer["last_run_initialisation_time"], unit="s", tz="UTC"
    )

    flapping = [
        httpx.Response(200, json={**META, "last_run_initialisation_time": i})
        for i in range(20)
    ]
    with _mock(day) as router:
        router.get(url__regex=r".*/static/meta\.json").mock(side_effect=flapping)
        with pytest.raises(SourceError, match="changed on every attempt"):
            oe.fetch_ensembles(LOCS, day, models=["gfs05"])


def test_minutely_limit_waits_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(oe, "sleep", waits.append)
    day = date(2026, 10, 17)
    limited = httpx.Response(
        429, json={"error": True, "reason": "Minutely API request limit exceeded."}
    )
    with _mock(day) as router:
        ok = router.routes[0].side_effect
        calls = {"n": 0}

        def flaky(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            # _get_json retries 3x per attempt: the first attempt burns 3 calls
            return limited if calls["n"] <= 3 else ok(request)

        router.routes[0].mock(side_effect=flaky)
        frame = oe.fetch_ensembles(LOCS, day, models=["gfs05"])
    assert waits == [oe.MINUTELY_WAIT_S]
    assert not frame.empty


def test_other_http_errors_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oe, "sleep", lambda s: pytest.fail("must not wait"))
    day = date(2026, 10, 17)
    with _mock(day) as router:
        router.routes[0].mock(
            return_value=httpx.Response(
                429, json={"error": True, "reason": "Daily API request limit exceeded."}
            )
        )
        with pytest.raises(SourceError, match="429"):
            oe.fetch_ensembles(LOCS, day, models=["gfs05"])


def test_answer_count_must_match_locations() -> None:
    day = date(2026, 10, 17)
    with _mock(day) as router:
        router.routes[0].mock(return_value=httpx.Response(200, json=[{"hourly": {}}]))
        with pytest.raises(SourceError, match="answers"):
            oe.fetch_ensembles(LOCS, day, models=["gfs05"])


def test_meta_failure_is_a_source_error() -> None:
    day = date(2026, 10, 17)
    with _mock(day) as router:
        router.routes[1].mock(return_value=httpx.Response(200, json={"x": 1}))
        with pytest.raises(SourceError, match="meta"):
            oe.fetch_ensembles(LOCS, day, models=["gfs05"])


def test_oldest_data_is_the_first_hour_with_a_value() -> None:
    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    times = _day_times(today - timedelta(days=3), range(0, 24, 6))

    def partly_null(request: httpx.Request) -> httpx.Response:
        model = request.url.params["models"]
        assert request.url.params["hourly"] == "cloud_cover"  # one cheap variable
        hourly = _hourly(model, times)
        for key in hourly:
            if key != "time":
                hourly[key] = [None, None, 3.0, 4.0]
        return httpx.Response(200, json=[{"hourly": hourly}])

    with respx.mock() as router:
        router.get(oe.ENSEMBLE_URL).mock(side_effect=partly_null)
        found = oe.oldest_data(["gfs05"], FORTALEZA)
    expected = pd.Timestamp(f"{times[2]}+00:00").tz_convert(FORTALEZA_TZ)
    assert found == {"gfs05": expected}

    with respx.mock() as router:
        router.get(oe.ENSEMBLE_URL).mock(
            return_value=httpx.Response(
                200, json=[{"hourly": {"time": times, "cloud_cover": [None] * 4}}]
            )
        )
        assert oe.oldest_data(["gfs05"], FORTALEZA) == {"gfs05": None}
