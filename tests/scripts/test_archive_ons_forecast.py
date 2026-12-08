"""scripts/archive_ons_forecast.py: the ONS val_previsao file as published, write-once,
with Last-Modified and sha256 of the bytes. No network: httpx.MockTransport.
"""

from __future__ import annotations

import hashlib
import io
import lzma
from datetime import date
from pathlib import Path
from typing import Any

import archive_ons_forecast as ao
import httpx
import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError

DAY = date(2026, 10, 19)
HEADER = (
    "dat_programacao;num_patamar;cod_usinapdp;nom_usinapdp;val_previsao;val_programado"
)
LAST_MODIFIED = "Sun, 18 Oct 2026 22:18:07 GMT"  # 19:18 BRT of the day before


def _csv(day: date = DAY, plants: int = 120, patamares: int = 48) -> bytes:
    rng = np.random.default_rng(0)
    lines = [HEADER]
    for p in range(plants):
        code = f"P{p:03d}".ljust(12)  # the real file pads the code with blanks
        name = f"Usina {p}".ljust(30)
        for k in range(1, patamares + 1):
            prev = round(float(rng.integers(0, 100000)) / 100, 2)
            prog = prev if k % 5 else round(prev + 0.5, 2)
            lines.append(f"{day:%Y%m%d};{k};{code};{name};{prev:.2f};{prog:.2f}")
    return ("\n".join(lines) + "\n").encode()


def _client(
    body: bytes | None, last_modified: str | None = LAST_MODIFIED
) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if body is None:
            return httpx.Response(404, text="<Error>NoSuchKey</Error>")
        headers = {"ETag": '"abc"'}
        if last_modified:
            headers["Last-Modified"] = last_modified
        return httpx.Response(200, content=body, headers=headers)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


# --------------------------------------------------------------------------- target


def test_target_is_tomorrow_in_the_evening_and_today_after_a_midnight_slip() -> None:
    evening = pd.Timestamp("2026-10-18 20:30", tz=FORTALEZA_TZ)
    slipped = pd.Timestamp("2026-10-19 00:40", tz=FORTALEZA_TZ)
    assert ao.target_day(evening) == date(2026, 10, 19)
    assert ao.target_day(slipped) == date(2026, 10, 19)


def test_url_is_the_ons_file_of_that_programming_day() -> None:
    assert ao.url_for(DAY).endswith("/PROGRAMACAO_X_PREVISAO_2026_10_19.csv")


# --------------------------------------------------------------------------- parse


def test_wide_frame_keeps_every_value_and_strips_the_padding() -> None:
    raw = _csv()
    wide = ao.to_wide(raw, DAY)
    assert len(wide) == 120 and wide["cod_usinapdp"].iloc[0] == "P000"
    assert wide["nom_usinapdp"].iloc[0] == "Usina 0"
    long = pd.read_csv(io.BytesIO(raw), sep=";", dtype={"cod_usinapdp": str}).assign(
        cod_usinapdp=lambda d: d["cod_usinapdp"].str.strip()
    )
    row = long[(long.cod_usinapdp == "P007") & (long.num_patamar == 13)].iloc[0]
    w = wide.set_index("cod_usinapdp").loc["P007"]
    assert w["prev_13"] == row.val_previsao and w["prog_13"] == row.val_programado
    assert list(wide.columns[:2]) == ["cod_usinapdp", "nom_usinapdp"]
    assert wide.shape[1] == 2 + 48 * 2


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.replace("val_previsao", "previsao", 1), "columns"),
        (lambda t: t.replace("20261019", "20261020", 3), "dat_programacao"),
        (lambda t: t + t.splitlines()[1] + "\n", "duplicate"),
        (lambda t: t.replace(";48;", ";49;", 1), "patamar"),
    ],
)
def test_a_file_that_is_not_the_published_shape_is_refused(
    mutate: Any, match: str
) -> None:
    with pytest.raises(SourceError, match=match):
        ao.to_wide(mutate(_csv().decode()).encode(), DAY)


def test_a_truncated_file_is_refused() -> None:
    with pytest.raises(SourceError, match="plants"):
        ao.to_wide(_csv(plants=3), DAY)


def test_a_missing_patamar_stays_blank_with_a_warning(capsys: Any) -> None:
    text = _csv().decode().splitlines()
    text = [
        ln
        for ln in text
        if not (ln.split(";")[1] == "7" and ln.split(";")[2].startswith("P005"))
    ]
    wide = ao.to_wide(("\n".join(text) + "\n").encode(), DAY)
    assert np.isnan(wide.set_index("cod_usinapdp").loc["P005", "prev_07"])
    assert "::warning::" in capsys.readouterr().out


# --------------------------------------------------------------------------- archive


def test_archive_writes_the_wide_file_with_provenance_and_it_reads_back(
    tmp_path: Path,
) -> None:
    raw = _csv()
    client, seen = _client(raw)
    assert ao.archive_day(DAY, tmp_path, client) == "written"
    path = tmp_path / "2026-10-19.csv.xz"
    meta, frame = ao.read_day(path)
    assert meta["sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["last_modified"] == LAST_MODIFIED and meta["bytes"] == str(len(raw))
    assert meta["etag"] == '"abc"' and meta["source"] == ao.url_for(DAY)
    assert pd.Timestamp(meta["fetched_utc"]).tzinfo is not None
    pd.testing.assert_frame_equal(frame, ao.to_wide(raw, DAY), check_dtype=False)
    assert path.stat().st_size < len(raw) / 5  # the point of the format
    assert not list(tmp_path.glob(".*tmp"))
    assert len(seen) == 1


def test_write_once_second_run_asks_nothing_and_touches_nothing(tmp_path: Path) -> None:
    client, seen = _client(_csv())
    ao.archive_day(DAY, tmp_path, client)
    path = tmp_path / "2026-10-19.csv.xz"
    before = path.read_bytes()
    other, other_seen = _client(_csv().replace(b"0.5", b"9.9"))
    assert ao.archive_day(DAY, tmp_path, other) == "exists"
    assert path.read_bytes() == before and not other_seen


def test_not_published_yet_is_reported_and_writes_nothing(
    tmp_path: Path, capsys: Any
) -> None:
    client, _ = _client(None)
    assert ao.archive_day(DAY, tmp_path, client) == "unpublished"
    assert not list(tmp_path.iterdir())
    assert "::warning::" in capsys.readouterr().out


def test_server_error_is_a_source_error_and_writes_nothing(tmp_path: Path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(SourceError):
        ao.archive_day(DAY, tmp_path, client)
    assert not list(tmp_path.iterdir())


def test_a_copy_modified_after_its_day_started_is_flagged_not_hidden(
    tmp_path: Path, capsys: Any
) -> None:
    client, _ = _client(
        _csv(), last_modified="Mon, 19 Oct 2026 14:00:00 GMT"
    )  # 11:00 BRT of the day
    assert ao.archive_day(DAY, tmp_path, client) == "written"
    assert "::warning::" in capsys.readouterr().out
    assert ao.read_day(tmp_path / "2026-10-19.csv.xz")[0]["last_modified"].startswith(
        "Mon, 19 Oct"
    )


def test_main_exit_code_is_1_when_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = _client(None)
    monkeypatch.setattr(ao, "make_client", lambda: client)
    assert ao.main(["--date", "2026-10-19", "--out", str(tmp_path)]) == 1
    monkeypatch.setattr(ao, "make_client", lambda: _client(_csv())[0])
    assert ao.main(["--date", "2026-10-19", "--out", str(tmp_path)]) == 0
    assert ao.main(["--date", "2026-10-19", "--out", str(tmp_path)]) == 0  # exists


def test_the_file_is_plain_xz_text_a_human_can_read(tmp_path: Path) -> None:
    client, _ = _client(_csv())
    ao.archive_day(DAY, tmp_path, client)
    text = lzma.open(tmp_path / "2026-10-19.csv.xz", "rt").read()
    assert (
        text.startswith("# source: ") and "\ncod_usinapdp;nom_usinapdp;prev_01;" in text
    )
