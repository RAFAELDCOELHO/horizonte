"""docs/results/external_benchmark.json (what the site shows) only repeats the doc.

Every number token of every text field, and every link, must be written in
docs/results/external_benchmark.md: the JSON is a hand-made digest, so nothing in it
may be a number the doc does not carry. The blocked parts of the doc stay out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MD = (ROOT / "docs" / "results" / "external_benchmark.md").read_text(encoding="utf-8")
DATA = json.loads(
    (ROOT / "docs" / "results" / "external_benchmark.json").read_text(encoding="utf-8")
)
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _texts(node, key=""):
    if isinstance(node, str):
        yield key, node
    elif isinstance(node, list):
        for item in node:
            yield from _texts(item, key)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _texts(v, k)


def test_every_number_of_the_json_is_in_the_doc():
    missing = sorted(
        {
            f"{key}: {tok}"
            for key, text in _texts(DATA)
            if key not in ("link", "doc", "note")
            for tok in NUM.findall(text)
            if tok not in MD
        }
    )
    assert not missing, "numbers not in external_benchmark.md: " + "; ".join(missing)


def test_every_link_is_in_the_doc():
    links = [r["link"] for r in DATA["references"]]
    assert links and all(link in MD for link in links)


def test_each_reference_has_the_fields_the_site_shows():
    need = {"id", "name", "link", "period", "metric", "published", "ours", "caveats"}
    for ref in DATA["references"]:
        assert need <= ref.keys(), ref["id"]
        assert ref["caveats"], ref["id"]
        assert f"| {ref['id']} |" in MD  # a verified reference of table 1


def test_the_worst_case_is_shown_and_the_blocked_parts_are_not():
    assert any(r.get("worst") for r in DATA["references"])
    assert len(DATA["worst"]) >= 2
    flat = json.dumps([DATA["references"], DATA["worst"]], ensure_ascii=False)
    # section 3b (night update, H68) is barred from the site by its pre-registration;
    # the 24 h persistence rMAE comes from a script outside the repository
    for banned in ("noite (C)", "night_blend", "0,83", "rMAE"):
        assert banned not in flat, banned


def test_the_mutant_number_is_caught():
    # a number the doc does not carry must fail the check above
    assert "6,66" not in MD and "6,66" in NUM.findall("valor 6,66 %")
