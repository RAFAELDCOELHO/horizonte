"""ONS constrained-off client and point-in-time curtailment features."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import respx
from tenacity import wait_none

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.sources import ons_curtailment as oc
from models.forecasting import LeakageError

HEADER = (
    "id_subsistema;nom_usina;din_instante;val_geracao;"
    "val_geracaonaorealizadaapurada;cod_razaorestricao"
)


def _csv(tmp_path: Path, rows: list[str], header: str = HEADER) -> Path:
    path = tmp_path / "month.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=FORTALEZA_TZ)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


def test_month_url_per_tech() -> None:
    m = pd.Period("2026-10")
    assert oc.month_url("sol", m).endswith(
        "restricao_coff_fotovoltaica_tm/RESTRICAO_COFF_FOTOVOLTAICA_2026_10.csv"
    )
    assert oc.month_url("eol", m).endswith(
        "restricao_coff_eolica_tm/RESTRICAO_COFF_EOLICA_2026_10.csv"
    )


def test_read_month_keeps_ne_and_zero_fills_cut(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        [
            "NE;A;2026-10-01 12:00:00;80.0;20.0;ENE",
            "NE;B;2026-10-01 12:00:00;50.0;;",
            "NE;B;2026-10-02;7.0;;",  # real files drop 00:00:00 on some midnights
            "SE;C;2026-10-01 12:00:00;999.0;;",
        ],
    )
    out = oc.read_month(path)
    assert out["gen_mw"].tolist() == [80.0, 50.0, 7.0]
    assert out["cut_mw"].tolist() == [20.0, 0.0, 0.0]
    assert out["timestamp"].iloc[2] == _ts("2026-10-02 00:00")
    assert str(out["timestamp"].dt.tz) == str(FORTALEZA_TZ)


def test_read_month_clips_night_noise_but_rejects_corrupt_negatives(
    tmp_path: Path,
) -> None:
    ok = oc.read_month(_csv(tmp_path, ["NE;A;2026-10-01 04:00:00;-1.4;;"]))
    assert ok["gen_mw"].tolist() == [0.0]
    with pytest.raises(Exception, match="MW below"):
        oc.read_month(_csv(tmp_path, ["NE;A;2026-10-01 12:00:00;-50.0;;"]))


def test_read_month_rejects_missing_columns(tmp_path: Path) -> None:
    bad = _csv(
        tmp_path, ["NE;A;2026-10-01 12:00:00"], "id_subsistema;nom_usina;din_instante"
    )
    with pytest.raises(SourceError, match="missing columns"):
        oc.read_month(bad)


def test_hourly_curtailment_sums_plants_then_averages_half_hours(
    tmp_path: Path,
) -> None:
    path = _csv(
        tmp_path,
        [
            "NE;A;2026-10-01 12:00:00;60;40;ENE",
            "NE;B;2026-10-01 12:00:00;40;0;",
            "NE;A;2026-10-01 12:30:00;80;20;ENE",
            "NE;B;2026-10-01 12:30:00;20;0;",
            "NE;A;2026-10-01 13:00:00;10;0;",  # lone half hour -> hour dropped
        ],
    )
    hourly = oc.hourly_curtailment(oc.read_month(path))
    assert list(hourly.index) == [_ts("2026-10-01 12:00")]
    row = hourly.iloc[0]
    assert (row["gen_mw"], row["cut_mw"], row["potential_mw"]) == (100.0, 30.0, 130.0)
    assert row["cut_frac"] == pytest.approx(30 / 130)


@respx.mock
def test_download_month_writes_file_and_skips_when_present(tmp_path: Path) -> None:
    month = pd.Period("2026-10")
    route = respx.get(oc.month_url("sol", month)).mock(
        return_value=httpx.Response(200, content=b"abc")
    )
    dest = oc.download_month("sol", month, tmp_path)
    assert dest.read_bytes() == b"abc"
    oc.download_month("sol", month, tmp_path)
    assert route.call_count == 1  # second call is a cache hit


@respx.mock
def test_download_month_retries_then_raises_source_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(oc._download.retry, "wait", wait_none())
    month = pd.Period("2026-10")
    route = respx.get(oc.month_url("eol", month)).mock(return_value=httpx.Response(503))
    with pytest.raises(SourceError):
        oc.download_month("eol", month, tmp_path)
    assert route.call_count == 3
    assert not oc.month_path(tmp_path, "eol", month).exists()


# --------------------------------------------------------------------------- #
# Point-in-time features
# --------------------------------------------------------------------------- #


def _hourly(n_days: int = 30, start: str = "2026-09-01") -> pd.DataFrame:
    """Fleet-like series; each day has a distinct cut level so any leak shows."""
    index = pd.date_range(start, periods=24 * n_days, freq="1h", tz=FORTALEZA_TZ)
    day = np.repeat(np.arange(n_days), 24)
    hour = index.hour.to_numpy()
    potential = np.where((hour >= 6) & (hour < 18), 100.0, 0.0)
    cut = potential * (0.02 * (day + 1)) * (1 + hour / 100)
    frame = pd.DataFrame(
        {"gen_mw": potential - cut, "cut_mw": cut, "potential_mw": potential},
        index=index,
    )
    frame["cut_frac"] = (frame["cut_mw"] / frame["potential_mw"]).where(
        frame["potential_mw"] > 0
    )
    return frame


def _issue(day: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(day)])


def test_features_values_for_lag_one() -> None:
    hourly = _hourly()
    feat, _ = oc.curtailment_features(hourly, _issue("2026-09-20"), lag_days=1)
    last = feat[feat["hour"] == 12].iloc[0]
    # day L = 2026-09-19 -> day index 18 -> level 0.02 * 19
    assert last["cut_frac_samehour_last"] == pytest.approx(0.02 * 19 * 1.12)
    assert last["cut_frac_peak_last"] == pytest.approx(0.02 * 19 * 1.17)
    assert 0.02 * 13 < last["cut_frac_7d"] < last["cut_frac_last"] * 1.0001


@pytest.mark.parametrize("lag_days", [1, 2])
@pytest.mark.parametrize("issue", ["2026-09-12", "2026-09-20", "2026-09-29"])
def test_features_invariant_to_data_after_publication_cutoff(
    issue: str, lag_days: int
) -> None:
    """Fails if any feature reads an hour later than (D - lag) 23:00."""
    hourly = _hourly()
    cutoff = oc.publication_cutoff(pd.Timestamp(issue), lag_days)
    full, prov = oc.curtailment_features(hourly, _issue(issue), lag_days=lag_days)
    truncated, _ = oc.curtailment_features(
        hourly[hourly.index <= cutoff], _issue(issue), lag_days=lag_days
    )
    poisoned = hourly.copy()
    later = poisoned.index > cutoff
    poisoned.loc[later, ["cut_mw", "cut_frac"]] = 1e6
    dirty, _ = oc.curtailment_features(poisoned, _issue(issue), lag_days=lag_days)
    cols = list(oc.FEATURES)
    pd.testing.assert_frame_equal(full[cols], truncated[cols])
    pd.testing.assert_frame_equal(full[cols], dirty[cols])
    assert (prov.stack() <= cutoff).all()
    oc.assert_curtailment_point_in_time(full["issue_date"], prov, lag_days=lag_days)


def test_lag_two_uses_older_day_than_lag_one() -> None:
    hourly = _hourly()
    f1, _ = oc.curtailment_features(hourly, _issue("2026-09-20"), lag_days=1)
    f2, _ = oc.curtailment_features(hourly, _issue("2026-09-20"), lag_days=2)
    assert (f2["cut_frac_last"] < f1["cut_frac_last"]).all()


def test_gate_raises_when_provenance_is_past_the_cutoff() -> None:
    hourly = _hourly()
    feat, prov = oc.curtailment_features(hourly, _issue("2026-09-20"), lag_days=1)
    cutoff = oc.publication_cutoff(pd.Timestamp("2026-09-20"), 1)
    assert cutoff == _ts("2026-09-19 23:00")
    leaky = prov.assign(cut_frac_7d=cutoff + pd.Timedelta(hours=1))
    with pytest.raises(LeakageError, match="cut_frac_7d"):
        oc.assert_curtailment_point_in_time(feat["issue_date"], leaky, lag_days=1)
    # one lag-1 day of data is *not* acceptable under the conservative lag 2
    with pytest.raises(LeakageError):
        oc.assert_curtailment_point_in_time(feat["issue_date"], prov, lag_days=2)


def test_incomplete_or_missing_days_give_nan_not_partial_values() -> None:
    hourly = _hourly()
    hourly = hourly.drop(hourly.index[(hourly.index.day == 19)][:3])  # day 19 partial
    feat, _ = oc.curtailment_features(hourly, _issue("2026-09-20"), lag_days=1)
    assert feat["cut_frac_last"].isna().all()
    assert feat["cut_frac_7d"].isna().all()  # 7-day window needs all 7 complete days


def test_add_curtailment_features_preserves_rows_and_aligns_hours() -> None:
    hourly = _hourly()
    days = pd.date_range("2026-09-15", "2026-09-17", freq="D")
    frame = pd.DataFrame(
        {"issue_date": np.repeat(days, 24), "hour": np.tile(np.arange(24), 3)}
    ).sample(frac=1.0, random_state=0)  # shuffled: join must not rely on order
    out = oc.add_curtailment_features(frame, hourly, lag_days=1)
    assert out.index.equals(frame.index) and len(out) == len(frame)
    row = out[(out["issue_date"] == days[1]) & (out["hour"] == 12)].iloc[0]
    # issue 09-16 -> L = 09-15 (day index 14) -> 0.02 * 15 * 1.12
    assert row["cut_frac_samehour_last"] == pytest.approx(0.02 * 15 * 1.12)
    night = out[out["hour"] == 2]
    assert night["cut_frac_samehour_last"].isna().all()  # no potential at night


def test_hourly_curtailment_missing_generation_stays_nan_not_zero() -> None:
    idx = [_ts("2026-10-01 00:00"), _ts("2026-10-01 00:30")]
    half = pd.DataFrame(
        {"gen_mw": [np.nan, np.nan], "cut_mw": [5.0, 5.0]}, index=pd.Index(idx)
    )
    half = half.rename_axis("timestamp").reset_index()
    hourly = oc.hourly_curtailment(half)
    assert np.isnan(hourly["gen_mw"].iloc[0])  # unknown, not a 0 MW plant
    assert np.isnan(hourly["cut_frac"].iloc[0])  # not 5 / (0 + 5) = 100 %


def test_load_hourly_warns_on_missing_month(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    have, gone = pd.Period("2026-09"), pd.Period("2026-10")
    rows = [
        "NE;A;2026-09-01 00:00:00;10;2;CNF",
        "NE;A;2026-09-01 00:30:00;10;2;CNF",
    ]
    oc.month_path(tmp_path, "sol", have).write_text("\n".join([HEADER, *rows]) + "\n")
    with caplog.at_level(logging.WARNING):
        oc.load_hourly("sol", tmp_path, [have, gone])
    assert "2026-10" in caplog.text
