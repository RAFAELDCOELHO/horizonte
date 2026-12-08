"""Input snapshots: exact round trip, shared ONS base, write-once, tamper evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import replay_inputs as ri

from data.contracts import FORTALEZA_TZ

HOURS = pd.date_range(
    pd.Timestamp("2025-01-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2025-03-20 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
MONTH = pd.Timestamp("2025-03-01", tz=FORTALEZA_TZ)


def _inputs(through: pd.Timestamp = HOURS[-1], *, bump: float = 0.0) -> ri.Inputs:
    rng = np.random.default_rng(3)
    gen = rng.uniform(0, 9000, len(HOURS)) + bump
    gen[5] = np.nan
    keep = HOURS <= through
    hours, gen = HOURS[keep].rename("timestamp"), gen[keep]
    nwp = pd.DataFrame(
        {
            "timestamp": hours[-30:],
            "location_id": "juazeiro",
            "wind_speed_100m_previous_day1": rng.normal(size=30),
            "wind_speed_100m_previous_day2": np.nan,
        }
    )
    oni = pd.Series(
        [-0.5, 0.1, 1.0 / 3.0],
        index=pd.to_datetime(["2024-12-31", "2025-01-31", "2025-02-28"]),
        name="oni_anom",
    )
    return ri.Inputs(
        nwp=nwp,
        extra={"icon_global": nwp.assign(location_id="mossoro"), "ecmwf_ifs025": None},
        series={
            "ne_sol": pd.Series(gen, index=hours, name="ne_sol"),
            "ne_eol": pd.Series(gen * 0.5 + 1, index=hours, name="ne_eol"),
        },
        oni=oni,
        meta={"capacity_mw": {"sol": 9000.123456789, "eol": 25000.0}},
    )


def _reader(enc: ri.Encoded):  # noqa: ANN202
    return lambda name: enc.bases[name]


def test_round_trip_is_exact_with_and_without_a_base() -> None:
    inputs = _inputs()
    for boundary in (None, MONTH):
        enc = ri.encode(inputs, boundary)
        back = ri.decode(enc.blob, _reader(enc))
        assert bool(boundary) == bool(enc.bases)
        pd.testing.assert_frame_equal(back.nwp, inputs.nwp, check_exact=True)
        assert back.extra["ecmwf_ifs025"] is None
        pd.testing.assert_frame_equal(
            back.extra["icon_global"], inputs.extra["icon_global"], check_exact=True
        )
        for name, series in inputs.series.items():
            pd.testing.assert_series_equal(
                back.series[name], series, check_exact=True, check_freq=False
            )
        pd.testing.assert_series_equal(back.oni, inputs.oni, check_exact=True)
        assert back.meta["capacity_mw"] == inputs.meta["capacity_mw"]


def test_the_base_is_shared_by_emissions_of_the_same_month() -> None:
    early = ri.encode(_inputs(HOURS[-1] - pd.Timedelta(days=3)), MONTH)
    late = ri.encode(_inputs(), MONTH)
    assert early.bases.keys() == late.bases.keys()  # same hash, same file
    assert early.sha256 != late.sha256
    full = ri.encode(_inputs(), None)
    assert len(late.blob) < 0.6 * len(full.blob)  # only the month, not the history


def test_a_revised_old_value_makes_a_new_base() -> None:
    a, b = ri.encode(_inputs(), MONTH), ri.encode(_inputs(bump=0.001), MONTH)
    assert a.bases.keys() != b.bases.keys()


def test_a_base_that_does_not_match_its_hash_is_refused() -> None:
    enc = ri.encode(_inputs(), MONTH)
    (name,) = enc.bases
    other = ri.encode(_inputs(bump=1.0), MONTH).bases
    with pytest.raises(ri.SnapshotError, match="does not match its hash"):
        ri.decode(enc.blob, lambda _: next(iter(other.values())))
    assert name


def test_publish_is_write_once_and_idempotent(tmp_path: Path) -> None:
    enc = ri.encode(_inputs(), MONTH)
    path = ri.snapshot_path(tmp_path, pd.Timestamp("2025-03-21"), "ne")
    ri.publish(tmp_path, path, enc)
    ri.publish(tmp_path, path, enc)  # same inputs again: fine
    other = ri.encode(_inputs(bump=1.0), MONTH)
    with pytest.raises(ri.SnapshotError, match="already exists with other inputs"):
        ri.publish(tmp_path, path, other)
    assert path.read_bytes() == enc.blob
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_locate_and_load_check_the_logged_hash(tmp_path: Path) -> None:
    enc = ri.encode(_inputs(), MONTH)
    day = pd.Timestamp("2025-03-21")
    path = ri.snapshot_path(tmp_path, day, "ne")
    ri.publish(tmp_path, path, enc)
    assert ri.locate(tmp_path, day, enc.sha256) == path
    assert ri.locate(tmp_path, day, "0" * 64) is None
    assert ri.load(path, enc.sha256).meta["capacity_mw"]["eol"] == 25000.0
    with pytest.raises(ri.SnapshotError, match="inputs_sha256"):
        ri.load(path, "0" * 64)
    path.write_bytes(enc.blob[:-1] + bytes([enc.blob[-1] ^ 1]))  # one flipped bit
    with pytest.raises(ri.SnapshotError, match="inputs_sha256"):
        ri.load(path, enc.sha256)


def test_table_sha256_sees_one_ulp() -> None:
    frame = pd.DataFrame({"t": HOURS[:3], "v": [1.0, 2.0, 3.0], "s": list("abc")})
    bumped = frame.assign(v=[1.0, 2.0, np.nextafter(3.0, 4.0)])
    assert ri.table_sha256(frame) == ri.table_sha256(frame.copy())
    assert ri.table_sha256(frame) != ri.table_sha256(bumped)


def test_compare_exact_names_the_columns_that_moved() -> None:
    logged = pd.DataFrame(
        {"hour": [0, 1], "q50": [1.0, np.nan], "code_sha": ["a", "a"], "s": ["x", "y"]}
    )
    assert ri.compare_exact(logged.assign(code_sha="b"), logged, ["hour"]) == []
    moved = logged.assign(q50=[np.nextafter(1.0, 2.0), np.nan])
    assert ri.compare_exact(moved, logged, ["hour"]) == ["q50"]
    assert ri.compare_exact(logged.iloc[:1], logged, ["hour"]) == ["<rows>"]
