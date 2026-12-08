"""scripts/archive_ensembles.py: write-once zstd file, all-or-nothing per day, kinds."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import archive_ensembles as ae
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import FORTALEZA
from data.sources import open_meteo_ensemble as oe

TODAY = pd.Timestamp.now(tz=FORTALEZA_TZ).date()


def _frame(day: date, kind: str, *, members: int = 31) -> pd.DataFrame:
    t = pd.Timestamp(day + timedelta(days=1), tz=FORTALEZA_TZ)
    n = 2
    avail = t - pd.Timedelta(days=1, hours=-5) if kind == "forecast" else pd.NaT
    rows = [
        ("gfs05", m, "fortaleza", t + pd.Timedelta(hours=h), "cloud_cover", 1.0)
        for m in range(members)
        for h in range(n)
    ]
    frame = pd.DataFrame(
        rows,
        columns=["model", "member", "location_id", "target_time", "variable", "value"],
    )
    frame["run_init"], frame["run_available"] = avail, avail
    frame["issue_date"], frame["kind"] = day, kind
    return frame[list(oe.COLUMNS)]


@pytest.fixture
def one_site(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    monkeypatch.setattr(ae, "all_locations", lambda: [FORTALEZA])
    monkeypatch.setattr(ae, "ENSEMBLE_MODELS", {"gfs05": ("cloud_cover",)})
    monkeypatch.setitem(oe.ENSEMBLE_MODELS, "gfs05", ("cloud_cover",))
    return [FORTALEZA]


def _fake_fetch(monkeypatch: pytest.MonkeyPatch, frame_for: Any) -> list[tuple]:
    calls: list[tuple] = []

    def fetch(locations: Any, day: date, *, kind: str = "forecast") -> pd.DataFrame:
        calls.append((day, kind))
        return frame_for(day, kind)

    monkeypatch.setattr(ae, "fetch_ensembles", fetch)
    return calls


def test_today_is_a_live_forecast_written_once_as_zstd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any], capsys: Any
) -> None:
    calls = _fake_fetch(monkeypatch, lambda d, k: _frame(d, k))
    assert ae.archive_day(TODAY, tmp_path, one_site) == "written"
    path = tmp_path / f"{TODAY}.parquet"
    meta = pq.ParquetFile(path).metadata
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert calls == [(TODAY, "forecast")]
    before = path.read_bytes()
    # second run: no network, file untouched
    assert ae.archive_day(TODAY, tmp_path, one_site) == "exists"
    assert calls == [(TODAY, "forecast")] and path.read_bytes() == before
    assert not list(tmp_path.glob(".*tmp"))
    assert "members={'gfs05': 31}" in capsys.readouterr().out


def test_past_day_is_stitched_and_future_day_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any]
) -> None:
    calls = _fake_fetch(monkeypatch, lambda d, k: _frame(d, k))
    past = TODAY - timedelta(days=3)
    assert ae.archive_day(past, tmp_path, one_site) == "written"
    assert calls == [(past, "stitched_history")]
    with pytest.raises(SystemExit, match="future"):
        ae.archive_day(TODAY + timedelta(days=1), tmp_path, one_site)


def test_short_ensemble_is_not_written_unless_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any], capsys: Any
) -> None:
    _fake_fetch(monkeypatch, lambda d, k: _frame(d, k, members=30))
    assert ae.archive_day(TODAY, tmp_path, one_site) == "incomplete"
    assert not (tmp_path / f"{TODAY}.parquet").exists()
    assert "30/31 members" in capsys.readouterr().out
    assert ae.archive_day(TODAY, tmp_path, one_site, allow_partial=True) == "written"
    assert len(pd.read_parquet(tmp_path / f"{TODAY}.parquet")["member"].unique()) == 30


def test_run_newer_than_the_13h_issue_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any], capsys: Any
) -> None:
    def late(day: date, kind: str) -> pd.DataFrame:
        frame = _frame(day, kind)
        frame["run_available"] = pd.Timestamp(day, tz=FORTALEZA_TZ) + pd.Timedelta(
            hours=15
        )
        return frame

    _fake_fetch(monkeypatch, late)
    assert ae.archive_day(TODAY, tmp_path, one_site) == "written"
    assert "newer than the 13:00 issue: ['gfs05']" in capsys.readouterr().out


def test_empty_answer_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any]
) -> None:
    _fake_fetch(monkeypatch, lambda d, k: pd.DataFrame(columns=list(oe.COLUMNS)))
    assert ae.archive_day(TODAY - timedelta(days=2), tmp_path, one_site) == "empty"
    assert not list(tmp_path.glob("*.parquet"))


def _oldest(monkeypatch: pytest.MonkeyPatch, first: date | None) -> None:
    stamp = None if first is None else pd.Timestamp(first, tz=FORTALEZA_TZ)
    monkeypatch.setattr(
        ae, "oldest_data", lambda models, loc: {m: stamp for m in models}
    )


def test_main_live_fails_on_empty_and_error_backfill_does_not_on_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any]
) -> None:
    _oldest(monkeypatch, TODAY - timedelta(days=3))
    _fake_fetch(monkeypatch, lambda d, k: pd.DataFrame(columns=list(oe.COLUMNS)))
    assert ae.main(["--out", str(tmp_path)]) == 1  # today, nothing served
    start = (TODAY - timedelta(days=3)).isoformat()
    assert ae.main(["--backfill-from", start, "--out", str(tmp_path)]) == 0

    def boom(d: date, k: str) -> pd.DataFrame:
        raise SourceError("down")

    _fake_fetch(monkeypatch, boom)
    assert ae.main(["--backfill-from", start, "--out", str(tmp_path)]) == 1


def test_backfill_runs_d0_to_yesterday_and_skips_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any]
) -> None:
    calls = _fake_fetch(monkeypatch, lambda d, k: _frame(d, k))
    d0 = TODAY - timedelta(days=4)
    _oldest(monkeypatch, d0 + timedelta(days=2))  # API data starts 2 days after d0
    (tmp_path / f"{d0}.parquet").write_bytes(b"keep")
    # asked from far back: cut to (oldest - 2 d) = d0, which already exists
    far = (TODAY - timedelta(days=80)).isoformat()
    assert ae.main(["--backfill-from", far, "--out", str(tmp_path)]) == 0
    assert [c[0] for c in calls] == [d0 + timedelta(days=i) for i in (1, 2, 3)]
    assert {c[1] for c in calls} == {"stitched_history"}
    assert (tmp_path / f"{d0}.parquet").read_bytes() == b"keep"


def test_backfill_with_no_data_at_all_does_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_site: list[Any]
) -> None:
    calls = _fake_fetch(monkeypatch, lambda d, k: _frame(d, k))
    _oldest(monkeypatch, None)
    start = (TODAY - timedelta(days=5)).isoformat()
    assert ae.main(["--backfill-from", start, "--out", str(tmp_path)]) == 0
    assert calls == []


def test_all_locations_are_the_sites_plus_the_plants() -> None:
    ids = [loc.location_id for loc in ae.NE_LOCATIONS]
    assert ids[:2] == ["fortaleza", "mossoro"]
    got = [loc.location_id for loc in ae.all_locations()]
    assert got[: len(ids)] == ids and len(got) > len(ids)
    assert len(set(got)) == len(got)
