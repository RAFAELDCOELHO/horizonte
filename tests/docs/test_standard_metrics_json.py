"""docs/results/standard_metrics.json (what the site reads) matches the doc's run.

Both are written by scripts/experiments/standard_metrics.py; the JSON is the digest the
build copies (the full results.json lives in data/processed, outside git). Each block
of the JSON must rebuild, digit for digit, the matching row of the doc's summary
tables (development with CI, prospective without), so a JSON from another run, or a
hand edit, fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MD = (ROOT / "docs" / "results" / "standard_metrics.md").read_text(encoding="utf-8")
DATA = json.loads(
    (ROOT / "docs" / "results" / "standard_metrics.json").read_text(encoding="utf-8")
)
CUTS = {"todas": "todas", "com_corte": "com corte", "sem_corte": "sem corte"}


def _cell(c: dict, signed: bool = False) -> str:
    f = (lambda x: f"{x:+.2f}") if signed else (lambda x: f"{x:.2f}")
    return f"{f(c['v'])} [{f(c['lo'])}; {f(c['hi'])}]" if "lo" in c else f(c["v"])


def _section(phase: str) -> str:
    head = "## Desenvolvimento" if phase == "dev" else "## Prospectivo"
    start = MD.index(head)
    end = MD.find("\n## ", start + 1)
    return MD[start:end]


def _blocks():
    for sid, s in DATA["series"].items():
        for phase, hsets in s["phases"].items():
            for hset, cuts in hsets.items():
                for key, label in CUTS.items():
                    yield sid, s["label"], phase, hset, label, cuts[key]


@pytest.mark.parametrize(
    "sid,label,phase,hset,cut,b", list(_blocks()), ids=lambda v: str(v)[:12]
)
def test_each_block_rebuilds_its_summary_row(sid, label, phase, hset, cut, b):
    hours = DATA["hours"][hset]
    sec = _section(phase)
    if b is None:
        assert f"| {label} | {hours} | {cut} | 0 | — |" in sec
        return
    head = (
        f"| {label} | {hours} | {cut} | {b['n_days']} | {_cell(b['ours']['nmae'])} | "
        f"{_cell(b['ours']['nrmse'])} |"
    )
    tail = (
        f"| {b['prev']['nmae']['v']:.2f} | {b['prog']['nmae']['v']:.2f} | "
        f"{b['prev']['nrmse']['v']:.2f} | {b['prog']['nrmse']['v']:.2f} | "
        f"{_cell(b['ours-prev']['nrmse'], True)} | "
        f"{_cell(b['ours-prog']['nrmse'], True)} |"
    )
    row = next((r for r in sec.splitlines() if r.startswith(head)), None)
    assert row is not None, head
    assert row.endswith(tail), (row, tail)
    assert b["ci"] is (phase == "dev")


def test_the_two_wind_cis_are_two_row_sets():
    """The doc's NE wind CI is [4.85; 5.35] on the rows where the ONS exists (644 days)
    and [4.83; 5.34] on every row (646 days): the JSON keeps both, labelled."""
    blk = DATA["series"]["ne_eol"]["phases"]["dev"]["todas"]
    assert blk["todas"]["n_days"] == 644
    assert _cell(blk["todas"]["ours"]["nmae"]) == "5.08 [4.85; 5.35]"
    assert blk["ours_all_rows"]["n_days"] == 646
    assert _cell(blk["ours_all_rows"]["nmae"]) == "5.08 [4.83; 5.34]"
    assert "646 dias, 15414 horas." in MD and "644 dias, 15366 horas." in MD
    assert "5.08 [4.83; 5.34]" in MD and "5.08 [4.85; 5.35]" in MD


def test_prospective_is_descriptive_and_dated():
    for s in DATA["series"].values():
        for cuts in s["phases"]["prospective"].values():
            b = cuts["todas"]
            assert b is None or (not b["ci"] and b["first_day"] >= "2026-10-13")
    assert DATA["descriptive"] is True
    assert "sem IC" in DATA["periods"]["prospective"]
