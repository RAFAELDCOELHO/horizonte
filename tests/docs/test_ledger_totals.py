"""hypothesis_ledger.md: the header totals are recomputed from the table, and the
pre-registration -> code -> result order of the rows that cite commits is proved by git.

Counting is done here, from the table; the header is only a claim and fails when it
diverges. The order test follows tests/docs/test_results_hashes.py: skipped without a
usable (non-shallow) history.
"""

from __future__ import annotations

import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

REBASED: dict[str, str] = {}  # commit ids rebased in the private history: not shipped

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "docs" / "results" / "hypothesis_ledger.md"

# A 7-char commit id (the ledger always cites the short form); sha256 fragments such as
# `da82b18a31ab…687bd6` are removed before the search.
SHA = re.compile(r"(?<![0-9a-zA-Z])(?=[0-9a-f]*[0-9])[0-9a-f]{7}(?![0-9a-zA-Z])")
ELIDED = re.compile(r"`[^`]*…[^`]*`")
# "## Resultado" holds the placeholder "pendente." in a pre-registration commit.
RESULT_SECTION = re.compile(r"^## Resultados?\b[^\n]*\n(.*?)(?=^## |\Z)", re.M | re.S)
PLACEHOLDERS = ("pendente", "ainda não medido", "ainda não rodado")  # H146 at a734a68
# Rows whose cited commit is not a text-only pre-registration, with the reason.
EXEMPT = {
    # 9385c3d is the shadow's code commit; its doc already held the retrospective result
    # of H53. H55 is prospective (nº = 0) and claims only "before the first emission".
    "H55": "9385c3d",
}
# The commit came together with the result, or does not exist yet: it proves the content
# and a latest date, not that the criterion preceded the result (ledger policy, item 2).
NO_ORDER = ("junto com o resultado", "commit pendente")
# Gate rows whose "nº" cell lists the pairs but not the total (counted by hand).
GATE_BY_HAND = {"H102": 2, "H104": 2, "H105": 4, "H110": 4}


# ---------------------------------------------------------------- table counting


def parse_rows(text: str) -> list[dict[str, str]]:
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| id | data"))
    keys = ["id", "date", "doc", "hyp", "series", "n", "sel", "pre", "verdict", "dest"]
    rows = []
    for ln in lines[start + 2 :]:
        if not ln.startswith("| H"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split(" | ")]
        assert len(cells) == len(keys), ln[:60]
        rows.append(dict(zip(keys, cells, strict=True)))
    return rows


def lead_int(cell: str) -> int:
    m = re.match(r"([\d.]+)(?: \(|$)", cell)
    return int(m.group(1).replace(".", "")) if m else 0


def gate_accounts(row: dict[str, str]) -> int:
    """Gate accounts a row declares in its 'nº' cell (rows with no verdict only)."""
    if lead_int(row["n"]) or not re.search(r"contas?\b|de portão", row["n"]):
        return 0
    inner = row["n"].split(" (", 1)[1]  # drop the leading "0 ("
    head = re.sub(r"\([^()]*\)", "", inner).split(";")[0]  # ';' inside parentheses
    if "controle da Malhadinha" in head:
        m = re.search(r"controle da Malhadinha = (\d+)", head)
        if m:
            return int(m.group(1))
        return int(re.search(r"= (\d+) contas", head).group(1)) + 1  # + the control
    found = re.findall(
        r"(?<! m )(?:=|:) (\d+)(?= contas?\b| de portão| de família|$)", head
    )
    return int(found[-1]) if found else GATE_BY_HAND[row["id"]]


def pre_kind(row: dict[str, str]) -> str:
    """git: commit cited, order checkable; weak: declared, order not provable; none."""
    pre = row["pre"]
    if not pre.startswith("s"):
        return "none"
    cited = SHA.findall(ELIDED.sub("", pre))
    if cited and not any(k in pre for k in NO_ORDER):
        return "git"
    return "weak"


def table_totals(text: str) -> dict[str, int]:
    rows = parse_rows(text)
    out = {"verdict": 0, "selection": 0, "gate": 0, "git": 0, "weak": 0, "none": 0}
    for r in rows:
        n = lead_int(r["n"])
        out["verdict"] += n
        out["selection"] += lead_int(r["sel"])
        out["gate"] += gate_accounts(r)
        if n:
            out[pre_kind(r)] += n
    out["unverifiable"] = out["weak"] + out["none"]
    out["accounts"] = out["verdict"] + out["selection"]
    out["accounts_with_gates"] = out["accounts"] + out["gate"]
    out["declared"] = out["git"] + out["weak"]
    return out


# Header lines that carry a total, by the phrase that starts the first column.
HEADER_KEYS = {
    "Comparações de veredito": "verdict",
    "Pontuações de seleção": "selection",
    "Total de contas candidato-contra-referência": "accounts",
    "Contas de portão": "gate",
    "Total de contas contando as de portão": "accounts_with_gates",
    "Das 249 de veredito, declaradas pré-registradas": "declared",
    "Das 249 de veredito, com a ordem pré-registro": "git",
    "Das 249 de veredito, pré-registradas sem ordem": "weak",
    "Das 249 de veredito, sem pré-registro (": "none",
    "Das 249 de veredito, sem pré-registro verificável": "unverifiable",
}


def header_totals(text: str) -> dict[str, int]:
    out = {}
    for ln in text.split("## Política")[0].splitlines():
        if not ln.startswith("| "):
            continue
        label = ln.split(" | ")[0][2:]
        for prefix, key in HEADER_KEYS.items():
            if label.startswith(prefix):
                m = re.search(r"\*\*([\d.]+)\*\*", ln)
                assert m, ln[:80]
                out[key] = int(m.group(1).replace(".", ""))
    return out


def test_header_totals_match_the_table():
    text = LEDGER.read_text("utf-8")
    assert header_totals(text) == {
        k: v for k, v in table_totals(text).items() if k in set(HEADER_KEYS.values())
    }


def test_the_last_table_row_repeats_the_totals():
    text = LEDGER.read_text("utf-8")
    t = table_totals(text)
    line = next(ln for ln in text.splitlines() if ln.startswith("| | | | | |"))
    assert f"**{t['verdict']}**" in line
    assert f"**{t['selection']:,}**".replace(",", ".") in line


def test_updated_date_is_not_older_than_the_newest_row():
    text = LEDGER.read_text("utf-8")
    stamped = re.search(r"Atualizado em (\d{4}-\d\d-\d\d)", text).group(1)
    assert stamped >= max(r["date"] for r in parse_rows(text))


def test_a_stale_header_is_caught():
    text = LEDGER.read_text("utf-8")
    t = table_totals(text)
    stale = text.replace(f"**{t['verdict']}**", f"**{t['verdict'] + 1}**", 1)
    assert header_totals(stale) != header_totals(text)


def _prose_counts(text: str) -> tuple[int, int]:
    """The gate line's '... não entram nas V nem nas S': the counts its prose cites."""
    m = re.search(r"não entram nas ([\d.]+) nem nas ([\d.]+)", text)
    assert m, "the gate line lost its 'não entram nas V nem nas S'"
    return int(m.group(1).replace(".", "")), int(m.group(2).replace(".", ""))


def test_the_gate_line_prose_cites_the_current_counts():
    """judge r4: the prose said 2.455, the selection was 2.583, and no test looked."""
    text = LEDGER.read_text("utf-8")
    t = table_totals(text)
    assert _prose_counts(text) == (t["verdict"], t["selection"])
    now = f"nem nas {t['selection']:,}".replace(",", ".")
    stale = text.replace(now, "nem nas 2.455")
    assert _prose_counts(stale) != (t["verdict"], t["selection"])


def test_the_counter_reads_known_rows():
    rows = {r["id"]: r for r in parse_rows(LEDGER.read_text("utf-8"))}
    assert lead_int(rows["H44"]["n"]) == 48
    assert lead_int(rows["H21"]["sel"]) == 1200  # "1.200"
    assert gate_accounts(rows["H81"]) == 24  # "6 contas de portão × 4 séries = 24"
    assert gate_accounts(rows["H110"]) == 4  # "3 contas, mais o controle da Malhadinha"
    assert gate_accounts(rows["H84"]) == 7
    assert gate_accounts(rows["H44"]) == 0
    assert pre_kind(rows["H48"]) == "git" and pre_kind(rows["H53"]) == "weak"
    assert pre_kind(rows["H44"]) == "none" and pre_kind(rows["H17"]) == "none"


# ---------------------------------------------------------------- order by git


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def _need_history() -> None:
    top = _git("rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != ROOT:
        pytest.skip("no .git for this checkout")
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("shallow checkout: the cited commits may not be fetched")
    # the Mac runners share one workspace across workflows, and the sparse checkouts in
    # refit-monthly/monthly-report leave it a blob:none partial clone: old docs are not
    # local and the lazy fetch has no credentials (11-06). The full local suite checks.
    if _git("config", "--get", "remote.origin.promisor").stdout.strip() == "true":
        pytest.skip("partial clone: the docs at the cited commits may not be local")


@cache
def _ancestor(a: str, b: str) -> bool:
    return _git("merge-base", "--is-ancestor", a, b).returncode == 0


@cache
def _doc_at(commit: str, doc: str) -> str | None:
    r = _git("show", f"{commit}:docs/results/{doc}")
    return r.stdout if r.returncode == 0 else None


def has_result(doc_text: str | None) -> bool:
    """True when the Resultado section holds more than a placeholder."""
    m = RESULT_SECTION.search(doc_text or "")
    body = (m.group(1) if m else "").strip().lower().lstrip("*(")
    # a leading "sha256 da seção ..." / "sha256 do pré-registro ..." line is the
    # pre-registration's own provenance (H127 at 7659f2f, H137 at 89d880a), not a
    # result: skip it before looking for the placeholder ("(pendente: ...)", H138)
    if body.startswith(("sha256 da seção", "sha256 do pré-registro")):
        body = body.partition("\n")[2].strip().lstrip("*(")
    return bool(body) and not body.startswith(PLACEHOLDERS)


def test_a_provenance_line_before_the_placeholder_is_not_a_result() -> None:
    sha = "sha256 da seção: `37a4`, 2026-11-03 22:54 UTC."
    assert not has_result(f"## Resultado\n\n{sha}\n\nPendente (depois do disparo).\n")
    assert has_result(f"## Resultado\n\n{sha}\n\nD contra P: +1,2 %.\n")
    pre = "sha256 do pré-registro (`algo_gate.prereg_sha`): `9c91`, 2026-11-06."
    assert not has_result(f"## Resultado\n\n{pre}\n")
    assert has_result(f"## Resultado\n\n{pre}\n\nM contra S: +1,2 %.\n")
    assert not has_result("## Resultado\n\n(pendente: preenchido pelo script)\n")
    assert has_result("## Resultado\n\n(a) M contra S: +1,2 %.\n")
    assert not has_result("## Resultado\n\nAinda não rodado.\n")


def order_violations(row: dict[str, str]) -> list[str]:
    """Reasons the row's cited commits do not prove pre-registration -> code -> result.

    The first commit in the 'pré' cell is the pre-registration; the others (code,
    deviation, parity, pending line) must be strictly after it. The doc at the
    pre-registration has no 'Resultado' section, and a later commit that touches the doc
    adds it (that commit is the result).
    """
    cited = [REBASED.get(s, s) for s in SHA.findall(ELIDED.sub("", row["pre"]))]
    pre, later = cited[0], cited[1:]
    doc = re.search(r"`([\w.]+\.md)`", row["doc"]).group(1)
    bad = []
    for c in cited:
        if _git("cat-file", "-e", f"{c}^{{commit}}").returncode != 0:
            return [f"{row['id']}: {c} is not a commit in this history"]
    if not _ancestor(pre, "HEAD"):
        bad.append(f"{row['id']}: pre-registration {pre} is not in the history of HEAD")
    bad += [
        f"{row['id']}: {c} is not strictly after the pre-registration {pre}"
        for c in later
        if c == pre or not _ancestor(pre, c)
    ]
    at_pre = _doc_at(pre, doc)
    if at_pre is None:
        bad.append(f"{row['id']}: {doc} does not exist at {pre}")
    elif has_result(at_pre):
        bad.append(f"{row['id']}: {doc} already has a Resultado section at {pre}")
    if has_result(_doc_at("HEAD", doc)):
        revs = _git(
            "rev-list", "--reverse", f"{pre}..HEAD", "--", f"docs/results/{doc}"
        )
        result = next(
            (c for c in revs.stdout.split() if has_result(_doc_at(c, doc))),
            None,
        )
        if result is None or not _ancestor(pre, result) or result == pre:
            bad.append(
                f"{row['id']}: no commit after {pre} adds the Resultado of {doc}"
            )
    return bad


def _rows_with_commits() -> list[dict[str, str]]:
    rows = parse_rows(LEDGER.read_text("utf-8"))
    return [
        r
        for r in rows
        if r["pre"].startswith("s")
        and SHA.findall(ELIDED.sub("", r["pre"]))
        and not any(k in r["pre"] for k in NO_ORDER)
        and r["id"] not in EXEMPT
    ]




