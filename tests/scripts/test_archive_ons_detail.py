"""scripts/archive_ons_detail.py: the ONS per-plant constrained-off detail (measured
wind / irradiance) of day D-1 as published, write-once. No network: MockTransport.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import archive_ons_detail as ad
import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.exceptions import SourceError

DAY = date(2026, 10, 20)
LAST_MODIFIED = "Wed, 21 Oct 2026 15:07:04 GMT"


def _table(
    tech: str = "eolica",
    days: tuple[date, ...] = (DAY - timedelta(days=1), DAY),
    slots: int = 48,
    bump: float = 0.0,
) -> pa.Table:
    schema = ad.SCHEMAS[tech]
    rows: dict[str, list[object]] = {f.name: [] for f in schema}
    for day in days:
        for sub, plant in (("NE", "CEEBC2"), ("NE", "CEEMAU"), ("SE", "SPX001")):
            for k in range(slots):
                ts = datetime(day.year, day.month, day.day) + timedelta(minutes=30 * k)
                for f in schema:
                    if f.name == "id_subsistema":
                        value: object = sub
                    elif f.name == "id_ons":
                        value = plant
                    elif f.name == "din_instante":
                        value = ts
                    elif f.name == "val_geracaoreferenciafinal":
                        value = None  # blank as published: must stay blank
                    elif pa.types.is_floating(f.type):
                        value = 7.5 + k / 10 + bump
                    elif pa.types.is_integer(f.type):
                        value = 0
                    else:
                        value = f"{f.name}-{plant}"
                    rows[f.name].append(value)
    table = pa.table(rows, schema=schema)
    return table.take(list(range(table.num_rows))[::-1])  # unsorted, like any file


def _bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


class Server:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files  # tech -> bytes; 404 when absent
        self.urls: list[str] = []

    def client(self) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.urls.append(url)
            for tech, raw in self.files.items():
                if f"/{ad.FOLDER[tech]}/" in url:
                    headers = {"Last-Modified": LAST_MODIFIED, "ETag": '"abc-3"'}
                    return httpx.Response(200, content=raw, headers=headers)
            return httpx.Response(404)

        return httpx.Client(transport=httpx.MockTransport(handler))


def test_url_is_the_month_of_the_day() -> None:
    assert ad.url_for("eolica", date(2026, 9, 30)).endswith(
        "/restricao_coff_eolica_detail_tm/RESTRICAO_COFF_EOLICA_DETAIL_2026_09.parquet"
    )
    assert ad.url_for("fotovoltaica", DAY).endswith(
        "/restricao_coff_fotovoltaica_detail_tm/"
        "RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_10.parquet"
    )


def test_writes_ne_rows_of_the_day_once_with_provenance(tmp_path: Path) -> None:
    raw = _bytes(_table())
    server = Server({"eolica": raw})
    with server.client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client) == "written"
        assert ad.archive("eolica", DAY, tmp_path, client) == "exists"
    assert len(server.urls) == 1  # the second call never downloads
    path = tmp_path / "eolica" / f"{DAY}.parquet"
    table = pq.read_table(path)
    assert set(table["id_subsistema"].to_pylist()) == {"NE"}
    stamps = table["din_instante"].to_pylist()
    assert {s.date() for s in stamps} == {DAY} and len(stamps) == 2 * 48
    assert table["id_ons"].to_pylist() == sorted(table["id_ons"].to_pylist())
    assert table["val_geracaoreferenciafinal"].null_count == table.num_rows
    assert table.schema.remove_metadata().equals(ad.SCHEMAS["eolica"])
    meta = ad.read_meta(path)
    assert meta["sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["last_modified"] == LAST_MODIFIED and meta["etag"] == '"abc-3"'
    assert meta["version"] == "first" and meta["rows"] == 96 and meta["plants"] == 2
    assert meta["source"] == ad.url_for("eolica", DAY) and meta["fetched_utc"]


def test_solar_has_its_own_schema(tmp_path: Path) -> None:
    server = Server({"fotovoltaica": _bytes(_table("fotovoltaica"))})
    with server.client() as client:
        assert ad.archive("fotovoltaica", DAY, tmp_path, client) == "written"
    table = pq.read_table(tmp_path / "fotovoltaica" / f"{DAY}.parquet")
    assert "val_irradianciaverificado" in table.column_names


def test_schema_change_fails_clearly_and_writes_nothing(tmp_path: Path) -> None:
    names = _table().column_names
    table = _table().rename_columns(
        ["val_vento" if c == "val_ventoverificado" else c for c in names]
    )
    with Server({"eolica": _bytes(table)}).client() as client:
        with pytest.raises(SourceError, match="schema"):
            ad.archive("eolica", DAY, tmp_path, client)
    assert not (tmp_path / "eolica").exists()


def test_incomplete_or_missing_day_is_not_written(tmp_path: Path) -> None:
    with Server({"eolica": _bytes(_table(slots=47))}).client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client) == "unpublished"
    with Server({"eolica": _bytes(_table(days=(DAY - timedelta(1),)))}).client() as c:
        assert ad.archive("eolica", DAY, tmp_path, c) == "unpublished"
    with Server({}).client() as client:  # 404
        assert ad.archive("eolica", DAY, tmp_path, client) == "unpublished"
    assert not (tmp_path / "eolica").exists()


def test_duplicate_rows_fail(tmp_path: Path) -> None:
    table = _table()
    with Server({"eolica": _bytes(pa.concat_tables([table, table]))}).client() as c:
        with pytest.raises(SourceError, match="duplicate"):
            ad.archive("eolica", DAY, tmp_path, c)


def test_second_version_only_when_the_source_changed(tmp_path: Path) -> None:
    first = _bytes(_table())
    with Server({"eolica": first}).client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client) == "written"
        assert ad.archive("eolica", DAY, tmp_path, client, second=True) == "unchanged"
    v19 = tmp_path / "eolica" / f"{DAY}.v19.parquet"
    marker = tmp_path / "eolica" / f"{DAY}.v19.json"
    assert not v19.exists() and not marker.exists()

    # the file was rewritten (another day changed) but day D-1 is the same
    other = _table(days=(DAY - timedelta(1),), bump=1.0)
    same_day = _bytes(pa.concat_tables([_table(days=(DAY,)), other]))
    with Server({"eolica": same_day}).client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client, second=True) == "same"
    info = json.loads(marker.read_text())
    assert info["identical_to_first"] is True
    assert info["sha256"] == hashlib.sha256(same_day).hexdigest()
    assert not v19.exists()


def test_second_version_keeps_the_revised_day(tmp_path: Path) -> None:
    with Server({"eolica": _bytes(_table())}).client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client) == "written"
    server = Server({"eolica": _bytes(_table(bump=0.5))})
    with server.client() as client:
        assert ad.archive("eolica", DAY, tmp_path, client, second=True) == "revised"
        assert ad.archive("eolica", DAY, tmp_path, client, second=True) == "exists"
    assert len(server.urls) == 1
    v19 = tmp_path / "eolica" / f"{DAY}.v19.parquet"
    assert ad.read_meta(v19)["version"] == "v19"
    old = pq.read_table(tmp_path / "eolica" / f"{DAY}.parquet")
    new = pq.read_table(v19)
    diff = [
        b - a
        for a, b in zip(
            old["val_ventoverificado"].to_pylist(),
            new["val_ventoverificado"].to_pylist(),
            strict=True,
        )
    ]
    assert all(abs(d - 0.5) < 1e-9 for d in diff)


def test_main_archives_both_technologies_of_yesterday(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server(
        {"eolica": _bytes(_table()), "fotovoltaica": _bytes(_table("fotovoltaica"))}
    )
    monkeypatch.setattr(ad, "make_client", server.client)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "eolica" / f"{DAY}.parquet").is_file()
    assert (tmp_path / "fotovoltaica" / f"{DAY}.parquet").is_file()
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path), "--second"]) == 0
    detail = [u for u in server.urls if "_detail_tm/" in u]
    assert len(detail) == 4  # one request per file per run


def test_main_fails_when_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server({"eolica": _bytes(_table())})  # solar 404
    monkeypatch.setattr(ad, "make_client", server.client)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 1
    assert (tmp_path / "eolica" / f"{DAY}.parquet").is_file()  # wind still saved


def test_default_day_is_yesterday_in_fortaleza() -> None:
    import pandas as pd

    now = pd.Timestamp("2026-10-21 02:00", tz="UTC")  # 23:00 BRT of the 20th
    assert ad.default_day(now) == date(2026, 10, 19)


def test_archive_paths_are_not_gitignored(tmp_path: Path) -> None:
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    paths = [
        f"data/ons_detail/{t}/{DAY}{s}"
        for t in ad.FOLDER
        for s in (".parquet", ".v19.parquet", ".v19.json")
    ] + [
        f"data/ons_detail/punctuality/{DAY}.json",
        f"data/ons_detail/punctuality/{DAY}_cut_ne.parquet",
    ]
    out = subprocess.run(
        ["git", "check-ignore", *paths], cwd=repo, capture_output=True, text=True
    )
    assert out.stdout == ""  # the workflow commit would silently skip them


# --------------------------------------------------------------------------- #
# Punctuality of the ONS monthly curtailment file (H108's ne_points_cut reads it)
# --------------------------------------------------------------------------- #

CUT_LM = "Wed, 21 Oct 2026 15:07:11 GMT"
CUT_HEADER = (
    "id_subsistema;nom_subsistema;id_estado;nom_estado;nom_usina;id_ons;ceg;"
    "din_instante;val_geracao\n"
)


def _cut_csv(last: str) -> bytes:
    rows = [
        f"SE;Sudeste;MG;Minas;Conj. X;CJU_X;-;2026-10-{d:02d} {h:02d}:{m:02d}:00;1.0\n"
        for d in range(1, 21)
        for h in range(24)
        for m in (0, 30)
    ]
    rows.append(f"SE;Sudeste;MG;Minas;Conj. X;CJU_X;-;{last};1.0\n")
    return (CUT_HEADER + "".join(rows)).encode()


class CutServer(Server):
    """The detail files as ``Server``; the monthly curtailment files answer HEAD and
    a suffix Range GET (206), or 200 with the whole body when ``ranges`` is False."""

    def __init__(self, files, cut: bytes, *, ranges: bool = True, fail: bool = False):  # noqa: ANN001
        super().__init__(files)
        self.cut, self.ranges, self.fail = cut, ranges, fail
        self.cut_calls: list[tuple[str, str, str]] = []

    def client(self) -> httpx.Client:
        detail = super().client()._transport

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "/restricao_coff_eolica_tm/" not in url:
                return detail.handle_request(request)
            self.cut_calls.append(
                (
                    request.method,
                    url.rsplit("/", 1)[-1],
                    request.headers.get("Range", ""),
                )
            )
            if self.fail:
                raise httpx.ConnectError("boom", request=request)
            headers = {
                "Last-Modified": CUT_LM,
                "ETag": '"cut-1"',
                "Content-Length": str(len(self.cut)),
            }
            if request.method == "HEAD":
                return httpx.Response(200, headers=headers)
            rng = request.headers.get("Range", "")
            if self.ranges and rng.startswith("bytes=-"):
                n = int(rng.removeprefix("bytes=-"))
                part = self.cut[-n:]
                return httpx.Response(
                    206,
                    content=part,
                    headers={**headers, "Content-Length": str(len(part))},
                )
            return httpx.Response(200, content=self.cut, headers=headers)

        return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_months_are_the_ones_the_cut_columns_of_d_read() -> None:
    # issue day D = data day + 1; the 30-day trail is D-30..D-1
    assert ad.cut_months(date(2026, 10, 20)) == [date(2026, 9, 1), date(2026, 10, 1)]
    assert ad.cut_months(date(2026, 10, 30)) == [date(2026, 10, 1)]
    assert ad.cut_months(date(2026, 10, 29)) == [date(2026, 9, 1), date(2026, 10, 1)]


def test_punctuality_records_head_of_each_month_and_the_tail_of_d_minus_1(
    tmp_path: Path,
) -> None:
    server = CutServer({}, _cut_csv("2026-10-20 23:30:00"))
    with server.client() as client:
        path = ad.record_punctuality(DAY, tmp_path, client)
    assert path == tmp_path / "punctuality" / f"{DAY}.json"
    rec = json.loads(path.read_text())
    assert rec["data_day"] == "2026-10-20" and rec["issue_day"] == "2026-10-21"
    assert set(rec["files"]) == {"2026-09", "2026-10"}
    oct_ = rec["files"]["2026-10"]
    assert oct_["source"].endswith(
        "restricao_coff_eolica_tm/RESTRICAO_COFF_EOLICA_2026_10.csv"
    )
    assert oct_["status"] == 200 and oct_["last_modified"] == CUT_LM
    assert oct_["etag"] == '"cut-1"' and oct_["content_length"] == len(server.cut)
    assert oct_["tail_last_instant"] == "2026-10-20 23:30:00"
    assert oct_["has_d1_2330"] is True
    assert "tail_last_instant" not in rec["files"]["2026-09"]
    assert rec["fetched_utc"].endswith("+00:00")
    # one HEAD per month, one suffix Range GET for the month of D-1 only
    assert sorted(server.cut_calls) == [
        ("GET", "RESTRICAO_COFF_EOLICA_2026_10.csv", f"bytes=-{ad.TAIL_BYTES}"),
        ("HEAD", "RESTRICAO_COFF_EOLICA_2026_09.csv", ""),
        ("HEAD", "RESTRICAO_COFF_EOLICA_2026_10.csv", ""),
    ]


def test_punctuality_says_no_when_the_tail_stops_before_23_30(tmp_path: Path) -> None:
    server = CutServer({}, _cut_csv("2026-10-20 23:00:00"))
    with server.client() as client:
        rec = json.loads(ad.record_punctuality(DAY, tmp_path, client).read_text())
    assert rec["files"]["2026-10"]["has_d1_2330"] is False


def test_punctuality_skips_the_tail_without_range_support(tmp_path: Path) -> None:
    server = CutServer({}, _cut_csv("2026-10-20 23:30:00"), ranges=False)
    with server.client() as client:
        rec = json.loads(ad.record_punctuality(DAY, tmp_path, client).read_text())
    oct_ = rec["files"]["2026-10"]
    assert oct_["has_d1_2330"] is None and oct_["tail_last_instant"] is None
    assert oct_["last_modified"] == CUT_LM


def test_punctuality_is_write_once(tmp_path: Path) -> None:
    with CutServer({}, _cut_csv("2026-10-20 23:00:00")).client() as client:
        first = ad.record_punctuality(DAY, tmp_path, client)
    before = first.read_text()
    with CutServer({}, _cut_csv("2026-10-20 23:30:00")).client() as client:
        assert ad.record_punctuality(DAY, tmp_path, client) is None
    assert first.read_text() == before  # the first observation is the one kept


def test_main_records_punctuality_on_the_first_copy_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = CutServer(
        {"eolica": _bytes(_table()), "fotovoltaica": _bytes(_table("fotovoltaica"))},
        _cut_csv("2026-10-20 23:30:00"),
    )
    monkeypatch.setattr(ad, "make_client", server.client)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path), "--second"]) == 0
    assert not (tmp_path / "punctuality").exists()
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "punctuality" / f"{DAY}.json").is_file()


def test_a_punctuality_failure_never_fails_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    server = CutServer(
        {"eolica": _bytes(_table()), "fotovoltaica": _bytes(_table("fotovoltaica"))},
        b"",
        fail=True,
    )
    monkeypatch.setattr(ad, "make_client", server.client)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "eolica" / f"{DAY}.parquet").is_file()
    assert not (tmp_path / "punctuality" / f"{DAY}.json").exists()
    assert "::warning::punctuality" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# First harvest of the NE rows of D-1 of the monthly curtailment file
# --------------------------------------------------------------------------- #

CUT_NE_HEADER = (
    "id_subsistema;nom_subsistema;id_estado;nom_estado;nom_usina;id_ons;ceg;"
    "din_instante;val_geracao;val_geracaonaorealizadaapurada;cod_razaorestricao\n"
)


def _cut_ne_csv(d1_slots: int = 48) -> bytes:
    """NE and SE rows of D-2, D-1 (``d1_slots`` half hours) and D; the NE plant is cut
    by 2 MW on D-1 from 12:00 on (reason ENE), blank (not restricted) before."""
    rows = []
    days = (
        (DAY - timedelta(days=1), 48),
        (DAY, d1_slots),
        (DAY + timedelta(days=1), 4),
    )
    for day, slots in days:
        for sub in ("NE", "SE"):
            for k in range(slots):
                ts = datetime(day.year, day.month, day.day) + timedelta(minutes=30 * k)
                cut = "2.0" if (sub == "NE" and day == DAY and k >= 24) else ""
                why = "ENE" if cut else ""
                rows.append(
                    f"{sub};X;MG;Minas;Conj;{sub}_1;-;{ts:%Y-%m-%d %H:%M:%S};10.0;"
                    f"{cut};{why}\n"
                )
    return (CUT_NE_HEADER + "".join(rows)).encode()


def test_cut_vintage_keeps_only_the_ne_rows_of_d_minus_1_with_provenance(
    tmp_path: Path,
) -> None:
    import pandas as pd

    raw = _cut_ne_csv()
    server = CutServer({}, raw)
    with server.client() as client:
        path = ad.record_cut_vintage(DAY, tmp_path, client)
    assert path == tmp_path / "punctuality" / f"{DAY}_cut_ne.parquet"
    frame = pq.read_table(path).to_pandas()
    assert list(frame.columns) == ["timestamp", "gen_mw", "cut_mw"]
    assert len(frame) == 48  # NE only (SE and the other days dropped)
    assert frame["timestamp"].dt.date.eq(DAY).all()
    assert frame["timestamp"].iloc[0] == pd.Timestamp(
        "2026-10-20 00:00", tz="America/Fortaleza"
    )
    assert frame["cut_mw"].iloc[:24].eq(0.0).all()
    assert frame["cut_mw"].iloc[24:].eq(2.0).all()
    meta = ad.read_meta(path)
    assert str(meta["source"]).endswith(
        "restricao_coff_eolica_tm/RESTRICAO_COFF_EOLICA_2026_10.csv"
    )
    assert meta["last_modified"] == CUT_LM and meta["etag"] == '"cut-1"'
    assert meta["sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["bytes"] == len(raw)
    assert str(meta["fetched_utc"]).endswith("+00:00")
    assert meta["rows"] == 48 and meta["slots"] == 48


def test_cut_vintage_is_write_once(tmp_path: Path) -> None:
    with CutServer({}, _cut_ne_csv(d1_slots=40)).client() as client:
        first = ad.record_cut_vintage(DAY, tmp_path, client)
    assert first is not None
    before = first.read_bytes()
    assert ad.read_meta(first)["slots"] == 40  # kept as it was at the first look
    with CutServer({}, _cut_ne_csv()).client() as client:
        assert ad.record_cut_vintage(DAY, tmp_path, client) is None
    assert first.read_bytes() == before


def test_cut_vintage_without_the_day_writes_nothing(tmp_path: Path) -> None:
    with CutServer({}, _cut_ne_csv(d1_slots=0)).client() as client:
        with pytest.raises(SourceError):
            ad.record_cut_vintage(DAY, tmp_path, client)
    assert not list(tmp_path.rglob("*_cut_ne.parquet"))


def _full_gets(server: CutServer) -> list[tuple[str, str, str]]:
    return [c for c in server.cut_calls if c[0] == "GET" and c[2] == ""]


def test_main_harvests_the_cut_on_the_first_copy_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = CutServer(
        {"eolica": _bytes(_table()), "fotovoltaica": _bytes(_table("fotovoltaica"))},
        _cut_ne_csv(),
    )
    monkeypatch.setattr(ad, "make_client", server.client)
    target = tmp_path / "punctuality" / f"{DAY}_cut_ne.parquet"
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path), "--second"]) == 0
    assert not target.exists() and not _full_gets(server)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert target.is_file() and len(_full_gets(server)) == 1
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert len(_full_gets(server)) == 1  # already there: no second 33 MB download


def test_a_cut_vintage_failure_is_a_warning_and_never_changes_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    server = CutServer(
        {"eolica": _bytes(_table()), "fotovoltaica": _bytes(_table("fotovoltaica"))},
        b"",
        fail=True,
    )
    monkeypatch.setattr(ad, "make_client", server.client)
    assert ad.main(["--date", str(DAY), "--out", str(tmp_path)]) == 0
    assert not list(tmp_path.rglob("*_cut_ne.parquet"))
    assert "::warning::cut vintage" in capsys.readouterr().out
