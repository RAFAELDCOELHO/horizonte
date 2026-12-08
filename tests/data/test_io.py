"""Tests for the parquet IO layer and deterministic snapshot ids."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from data.contracts import FORTALEZA_TZ, CanonicalRecord
from data.io import (
    canonical_columns,
    read_parquet,
    records_to_frame,
    snapshot_id,
    write_parquet,
)


def _sample_records() -> list[CanonicalRecord]:
    return [
        CanonicalRecord(
            location_id="fortaleza",
            timestamp=datetime(2024, 1, 15, 12, 0, tzinfo=FORTALEZA_TZ),
            source="nasa_power",
            ghi_wm2=820.0,
            wind_speed_10m=4.2,
        ),
        CanonicalRecord(
            location_id="fortaleza",
            timestamp=datetime(2024, 1, 15, 13, 0, tzinfo=FORTALEZA_TZ),
            source="nasa_power",
            ghi_wm2=910.5,
            wind_speed_10m=5.1,
        ),
    ]


def test_snapshot_id_is_deterministic() -> None:
    parts = {"dataset": "nasa_power", "seed": "42"}
    assert snapshot_id(parts) == snapshot_id(parts)


def test_snapshot_id_changes_with_input() -> None:
    assert snapshot_id({"seed": "1"}) != snapshot_id({"seed": "2"})


def test_snapshot_id_independent_of_key_order() -> None:
    assert snapshot_id({"a": "1", "b": "2"}) == snapshot_id({"b": "2", "a": "1"})


def test_records_to_frame_has_canonical_columns() -> None:
    frame = records_to_frame(_sample_records())
    assert list(frame.columns) == canonical_columns()
    assert len(frame) == 2


def test_records_to_frame_empty_keeps_columns() -> None:
    frame = records_to_frame([])
    assert list(frame.columns) == canonical_columns()
    assert len(frame) == 0


def test_write_read_roundtrip_preserves_values(tmp_path: Path) -> None:
    frame = records_to_frame(_sample_records())
    out = tmp_path / "nested" / "fortaleza.parquet"
    written = write_parquet(frame, out)
    assert written.exists()

    loaded = read_parquet(out)
    assert len(loaded) == 2
    assert list(loaded["ghi_wm2"]) == [820.0, 910.5]
    assert list(loaded["location_id"]) == ["fortaleza", "fortaleza"]


def test_write_read_roundtrip_preserves_utc_minus_3(tmp_path: Path) -> None:
    frame = records_to_frame(_sample_records())
    out = tmp_path / "fortaleza.parquet"
    write_parquet(frame, out)
    loaded = read_parquet(out)
    first = loaded["timestamp"].iloc[0]
    assert first.utcoffset().total_seconds() == -3 * 3600


def test_write_parquet_once_never_overwrites(tmp_path) -> None:  # noqa: ANN001
    import pandas as pd

    from data.io import write_parquet_once

    path = tmp_path / "D+1_2026-10-13.parquet"
    assert write_parquet_once(pd.DataFrame({"a": [1]}), path) is True
    before = path.read_bytes()
    assert write_parquet_once(pd.DataFrame({"a": [2]}), path) is False
    assert path.read_bytes() == before


def test_concurrent_style_writes_leave_no_tmp_and_no_corruption(
    tmp_path,
) -> None:  # noqa: ANN001
    import pandas as pd

    from data.io import write_parquet_atomic, write_parquet_once

    once = tmp_path / "once.parquet"
    results = [write_parquet_once(pd.DataFrame({"a": [i]}), once) for i in range(3)]
    assert results == [True, False, False]
    assert pd.read_parquet(once)["a"].tolist() == [0]

    atomic = tmp_path / "atomic.parquet"
    for i in range(3):
        write_parquet_atomic(pd.DataFrame({"a": [i]}), atomic)
    assert pd.read_parquet(atomic)["a"].tolist() == [2]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "atomic.parquet",
        "once.parquet",
    ]


def test_write_parquet_once_loses_the_race_cleanly(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    import pandas as pd

    from data import io

    path = tmp_path / "x.parquet"
    real = io._write_unique_tmp

    def slow(frame, target):  # noqa: ANN001, ANN202
        tmp = real(frame, target)
        pd.DataFrame({"a": [9]}).to_parquet(target)  # a rival lands while we write
        return tmp

    monkeypatch.setattr(io, "_write_unique_tmp", slow)
    assert io.write_parquet_once(pd.DataFrame({"a": [1]}), path) is False
    assert pd.read_parquet(path)["a"].tolist() == [9]
    assert [p.name for p in tmp_path.iterdir()] == ["x.parquet"]


def test_written_files_keep_the_usual_permissions(tmp_path) -> None:  # noqa: ANN001
    """mkstemp makes 0600 files; the final parquet keeps 0666 & ~umask."""
    import os

    import pandas as pd

    from data.io import write_parquet_atomic, write_parquet_once

    mask = os.umask(0)
    os.umask(mask)
    frame = pd.DataFrame({"a": [1]})
    once, atomic = tmp_path / "once.parquet", tmp_path / "atomic.parquet"
    assert write_parquet_once(frame, once)
    write_parquet_atomic(frame, atomic)
    for path in (once, atomic):
        assert path.stat().st_mode & 0o777 == 0o666 & ~mask


def test_atomic_writers_give_the_same_bytes_as_the_plain_writes(
    tmp_path,
) -> None:  # noqa: ANN001
    """Swapping ``write_text`` / ``to_parquet`` for the atomic ones changes no byte."""
    import pandas as pd

    from data.io import write_bytes_atomic, write_parquet_atomic, write_text_atomic

    text = '{"é": [1, 2]}\n'
    write_text_atomic(tmp_path / "a.json", text)
    (tmp_path / "b.json").write_text(text)
    write_text_atomic(tmp_path / "a8.txt", text, encoding="utf-8")
    (tmp_path / "b8.txt").write_text(text, encoding="utf-8")
    write_bytes_atomic(tmp_path / "a.bin", b"\x00\x01")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert (tmp_path / "a8.txt").read_bytes() == (tmp_path / "b8.txt").read_bytes()
    assert (tmp_path / "a.bin").read_bytes() == b"\x00\x01"

    frame = pd.DataFrame({"x": [1.5, 2.5]}, index=pd.Index([10, 20], name="timestamp"))
    frame.to_parquet(tmp_path / "plain.parquet")
    write_parquet_atomic(frame, tmp_path / "none.parquet", index=None)
    assert (tmp_path / "plain.parquet").read_bytes() == (
        tmp_path / "none.parquet"
    ).read_bytes()
    frame.to_parquet(tmp_path / "plain_f.parquet", index=False)
    write_parquet_atomic(frame, tmp_path / "false.parquet")
    assert (tmp_path / "plain_f.parquet").read_bytes() == (
        tmp_path / "false.parquet"
    ).read_bytes()


def test_a_failed_text_write_keeps_the_old_file_and_leaves_no_tmp(
    tmp_path,  # noqa: ANN001
    monkeypatch,  # noqa: ANN001
) -> None:
    import pytest

    from data import io

    path = tmp_path / "state.json"
    io.write_text_atomic(path, "old\n")

    def boom(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        self.open("w").write("half")  # a partial write, then the process "dies"
        raise OSError("disk full")

    monkeypatch.setattr(io.Path, "write_text", boom)
    with pytest.raises(OSError):
        io.write_text_atomic(path, "new\n")
    assert path.read_text() == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]
