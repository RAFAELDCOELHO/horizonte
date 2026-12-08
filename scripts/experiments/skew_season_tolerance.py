#!/usr/bin/env python
"""H141 (docs/results/skew_season_tolerance.md): per-season tolerances of the skew guard.

Pre-registered in 8503649 before this file existed. Two sources, both offline at run
time: the guard's verdict history harvested from the GitHub Actions logs (``--harvest``,
read-only ``gh``; never Open-Meteo) into a versioned events file, and a replay of the
guard's own D+1 IFS comparison (the test module's ``_with_live_holes`` and
``_nwp_features``, imported unchanged; ``_ifs_skew``'s checks re-implemented in
``column_stats``/``flagged``, which the gate needs as statistics) on the issue's input snapshot
(live) against the local previous-runs cache (archive). Study and text proposal only.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:tests/data nice -n 15 \\
        .venv/bin/python scripts/experiments/skew_season_tolerance.py [--harvest]
"""

# ruff: noqa: E501
# (markdown rows of the report)
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "skew_season_tolerance.md"
EVENTS = ROOT / "docs" / "results" / "skew_season_tolerance_events.json"
WORKFLOWS = ("forecast-daily.yml", "forecast-morning.yml", "refit-monthly.yml")
KEEP = re.compile(
    r"::warning::|::error::|AssertionError|skew|FAILED|passed|failed|"
    r"ConnectTimeout|ReadTimeout|HTTPStatusError|ConnectError|real=|D-8|^E\s",
    re.IGNORECASE,
)
SECRET = re.compile(r"api_?key|token|secret|password|authorization", re.IGNORECASE)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = re.compile(r"^﻿?\d{4}-\d\d-\d\dT[\d:.]+Z ")


def _gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def guard_lines(log: str) -> dict[str, list[str]]:
    """The kept lines of every skew-guard step, by step; secrets never kept.

    GitHub-hosted logs name each step; the self-hosted runners' logs say "UNKNOWN
    STEP", so there a step starts at its ``##[group]Run`` header line, and a step
    is a guard step when that header mentions the skew test or script. The key is
    the step name, or ``"<n>: <header>"`` for an unnamed step (n-th in the log)."""
    out: dict[str, list[str]] = {}
    current, n = None, 0
    for raw in log.splitlines():
        parts = raw.split("\t", 2)
        if len(parts) != 3:
            continue
        line = STAMP.sub("", ANSI.sub("", parts[2])).strip()
        if parts[1] != "UNKNOWN STEP":
            current = parts[1] if "skew" in parts[1].lower() else None
        elif line.startswith("##[group]Run "):
            n += 1
            current = f"{n}: {line[:300]}" if "skew" in line.lower() else None
        if current and line and KEEP.search(line) and not SECRET.search(line):
            out.setdefault(current, []).append(line)
    return out


def harvest() -> list[dict]:
    events = []
    for wf in WORKFLOWS:
        runs = json.loads(
            _gh("run", "list", "--workflow", wf, "--limit", "400", "--json",
                "databaseId,createdAt,conclusion,event")
        )  # fmt: skip
        for run in runs:
            log = None
            for _ in range(2):  # one retry: the API answers 502 now and then
                try:
                    log = _gh("run", "view", str(run["databaseId"]), "--log")
                    break
                except subprocess.CalledProcessError as exc:
                    error = exc.stderr[:200]
            if log is None:
                events.append({**run, "workflow": wf, "steps": {}, "log": error})
                continue
            events.append({**run, "workflow": wf, "steps": guard_lines(log)})
            print(wf, run["databaseId"], run["createdAt"][:10], flush=True)
    return sorted(events, key=lambda e: e["createdAt"])


# --------------------------------------------------------------------------- #
# The verdict history (pure, unit-tested)
# --------------------------------------------------------------------------- #

PAST_DAYS = 7  # the guard's D-7 issue date (skew_guard.sh; D-8 for the re-check)
NETWORK = re.compile(
    r"Too Many Requests|Service Unavailable|ConnectTimeout|ReadTimeout|ConnectError"
    r"|handshake operation timed out|50[234] "
)
WARN_D1 = re.compile(r"live != archive beyond the measured bounds: (.*)$")
WARN_EXTRA = re.compile(
    r"(\w+) (?:week D\+\d|morning lead \d) interpolated-hour max off"
)
ASSERT_D1 = re.compile(
    r"AssertionError: (nwp_ifs_\w+): (native-step|mean) skew ([\d.]+)"
)
PAIR = re.compile(r"'(nwp_\w+)': \(np\.float64\(([\d.]+)\), np\.float64\(([\d.]+)\)\)")
ITEM_D1 = re.compile(r"(nwp_ifs_\w+): (native-step|mean) ([\d.]+)")
EXACT = re.compile(
    r"AssertionError: (?:skew:|icon_global skew:|morning skew \(lead \d\):|skew by lead:"
    r"|ecmwf_ifs025 skew:)"
)
# the guard's current measured bounds (tests/data/test_train_serve_skew.py), read
# from the test module at run time and checked against these copies
SW_ATOL, SW_RTOL = 12.0, 0.03
INTERP = {"wind_speed_100m": 2.0, "temperature_2m": 0.8,
          "shortwave_radiation": 20.0, "cloud_cover": 12.0}  # fmt: skip
VARIABLES = ("wind_speed_100m", "temperature_2m", "shortwave_radiation", "cloud_cover")


def season(day) -> str:
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA"}.get(day.month, "SON")  # fmt: skip


def variable(column: str) -> str:
    return next(v for v in VARIABLES if f"_{v}_" in column)


def product(step: str) -> str:
    low = step.lower()
    if "plants morning" in low or low.endswith("guard, morning"):
        return "morning"
    if any(k in low for k in ("guard, plants", "skew_guard.sh plants", "grep -ve")):
        return "plants"
    if any(k in low for k in ("ne aggregate", "skew_guard.sh ne", "[ne(")):
        return "ne"
    return "all"


def parse_step(lines: list[str]) -> dict:
    """One guard step: per phase (the D-7 check, then the D-8 re-check), its status
    and the measured-bound items ``(kind, column, stat, value)``, with kind
    ``warned`` (a ``::warning::``, never blocks) or ``blocked`` (an assertion)."""
    phases: dict[str, dict] = {"d7": {"items": [], "flags": set()}}
    cur = phases["d7"]
    seen_assert: set[tuple] = set()
    for line in lines:
        if "re-checking D-8" in line:
            cur = phases.setdefault("d8", {"items": [], "flags": set()})
            continue
        if "D-8 does not diverge" in line:
            phases["d7"]["flags"].add("d8_cleared")
            continue
        if NETWORK.search(line):
            cur["flags"].add("network")
        if "backtest NWP has gaps" in line:
            cur["flags"].add("gap")
        if EXACT.search(line):
            cur["flags"].add("exact")
        if re.search(r"\d+ passed", line) and "failed" not in line:
            cur["flags"].add("passed")
        if re.search(r"\d+ failed", line):
            cur["flags"].add("failed")
        m = WARN_D1.search(line)
        if m and "::warning::" in line:
            for col, stat, val in ITEM_D1.findall(m.group(1)):
                cur["items"].append(("warned", col, stat, float(val)))
            continue
        if WARN_EXTRA.search(line) and "::warning::" in line:
            for col, _mean, mx in PAIR.findall(line):
                cur["items"].append(("warned", col, "extra-max", float(mx)))
            continue
        m = ASSERT_D1.search(line)
        if m and ("D1", m.groups()) not in seen_assert:
            seen_assert.add(("D1", m.groups()))
            cur["items"].append(("blocked", m.group(1), m.group(2), float(m.group(3))))
            cur["flags"].add("measured")
            continue
        if line.startswith("E ") and "assert not" not in line:
            for col, mean, mx in PAIR.findall(line):
                if ("X", col, mean, mx) in seen_assert:
                    continue
                seen_assert.add(("X", col, mean, mx))
                cur["items"].append(("blocked", col, "extra-mean", float(mean)))
                cur["items"].append(("blocked", col, "extra-max", float(mx)))
                cur["flags"].add("measured")
    for ph in phases.values():
        flags = ph["flags"]
        if flags & {"exact", "measured"}:
            ph["status"] = "assert"
        elif "network" in flags:
            ph["status"] = "network"
        elif "gap" in flags:
            ph["status"] = "gap"
        elif "passed" in flags:
            ph["status"] = "passed"
        else:
            ph["status"] = "none"
        ph["flags"] = sorted(flags)
    return phases


def checks(events: list[dict]) -> list[dict]:
    """Every guard step of every run, parsed, with its D-7 issue date (BRT)."""
    out = []
    for e in events:
        created = pd.Timestamp(e["createdAt"]).tz_convert("America/Fortaleza")
        for step, lines in e["steps"].items():
            if "notify.py" in step or "::error::" in step or "Fail the run" in step:
                continue
            phases = parse_step(lines)
            issue = created.tz_localize(None).normalize() - pd.Timedelta(days=PAST_DAYS)
            out.append({
                "run": e["databaseId"], "workflow": e["workflow"],
                "created": str(created), "issue": issue, "product": product(step),
                "phases": phases,
            })  # fmt: skip
    return out


def classify(rows: list[dict]) -> pd.DataFrame:
    """Measured-bound items, one row each, classified by the pre-registered rule:
    a blocked item whose D-8 re-check also asserted is a true positive (``tp``);
    every warned item, and a blocked one not confirmed by D-8, is a false alarm."""
    recs = []
    for r in rows:
        d7, d8 = r["phases"]["d7"], r["phases"].get("d8")
        confirmed = d8 is not None and d8["status"] == "assert"
        for phase, ph in (("d7", d7), ("d8", d8)):
            if ph is None:
                continue
            for kind, col, stat, val in ph["items"]:
                issue = r["issue"] - pd.Timedelta(days=1 if phase == "d8" else 0)
                tp = kind == "blocked" and phase == "d7" and confirmed
                recs.append({
                    "run": r["run"], "issue": issue, "season": season(issue),
                    "product": r["product"], "phase": phase, "kind": kind,
                    "column": col, "variable": variable(col), "stat": stat,
                    "value": val, "class": "tp" if tp else "fa",
                })  # fmt: skip
    cols = ["run", "issue", "season", "product", "phase", "kind", "column",
            "variable", "stat", "value", "class"]  # fmt: skip
    return pd.DataFrame(recs, columns=cols)


# --------------------------------------------------------------------------- #
# The offline replay: the guard's own D+1 comparison, snapshot vs local archive
# --------------------------------------------------------------------------- #

RAW = ROOT / "data" / "raw" / "open_meteo"
INPUTS = ROOT / "data" / "forecasts" / "inputs"
IFS = "ecmwf_ifs025"
EXACT_MODELS = ("gfs_global", "icon_global")  # the replay's validity check


def shift_hour(live: pd.DataFrame) -> pd.DataFrame:
    """PC1: the live values one hour late."""
    return live.assign(timestamp=live["timestamp"] + pd.Timedelta(hours=1))


def other_run(live: pd.DataFrame) -> pd.DataFrame:
    """PC2: version k+1 (an older run) served as version k."""
    out = live.copy()
    for v in VARIABLES:
        cols = sorted(c for c in live.columns if c.startswith(f"{v}_previous_day"))
        for a, b in zip(cols, cols[1:], strict=False):
            out[a] = live[b]
        out[cols[-1]] = float("nan")
    return out


def native_mask(column: str) -> np.ndarray:
    hours = np.arange(24)  # the 24 target hours, UTC-3 == UTC mod 3
    return (hours + (1 if "_next_" in column else 0)) % 3 == 0


def column_stats(expected: pd.DataFrame, diff: pd.DataFrame) -> list[dict]:
    """Per IFS column: the native-step max |diff|, the native shortwave excess over
    its relative part (|diff| - RTOL x |value|) and the interpolated-hour mean."""
    out = []
    for col in expected.columns:
        nat = native_mask(col)
        d, e = diff[col].to_numpy(float), expected[col].to_numpy(float)
        out.append({
            "column": col, "variable": variable(col),
            # NaN-aware: the 1 h shift leaves one hour with no live value (the guard
            # itself would fail that on "live NWP has gaps"; here the measured
            # checks are scored on the hours that have one)
            "native_max": float(np.nanmax(d[nat])),
            "native_excess": float(np.nanmax(d[nat] - SW_RTOL * np.abs(e[nat]))),
            "interp_mean": float(np.nanmean(d[~nat])),
        })  # fmt: skip
    return out


def flagged(stats: dict, bounds: dict) -> dict[str, bool]:
    """Which measured checks a column trips under ``bounds`` (as the guard applies
    them: the native shortwave against atol + rtol x value, every interpolated mean
    against its variable's bound)."""
    out = {"interp_mean": stats["interp_mean"] > bounds["interp"][stats["variable"]]}
    if stats["variable"] == "shortwave_radiation":
        out["native_sw"] = stats["native_excess"] > bounds["sw_atol"]
    return out


def _archive(model: str, sites: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat(
        pd.read_parquet(RAW / model / site / "2026.parquet") for site in sites
    )


def replay(skew) -> tuple[list[dict], dict]:
    """IFS column stats of every replayable (day, case), for the live snapshot and its
    two positive controls; plus the count of (day, case) the exact models validated."""
    import replay_inputs as ri

    from data.locations import NE_LOCATIONS
    from data.plants import load_plants

    cases = {"ne": tuple(loc.location_id for loc in NE_LOCATIONS)}
    cases |= {p.id: (p.location.location_id,) for p in load_plants()}
    rows, validity = [], {"cases": 0, "exact_ok": 0, "exact_bad": [], "gaps": 0}
    for path in sorted(INPUTS.glob("*_*.parquet")):
        day_s, scope = path.stem.split("_", 1)
        if scope not in ("ne", "plants"):
            continue
        day = pd.Timestamp(day_s)
        snap = ri.load(path)
        tables = {
            "gfs_global": snap.nwp,
            **{m: snap.extra.get(m) for m in (IFS, "icon_global")},
        }
        names = ["ne"] if scope == "ne" else [c for c in cases if c != "ne"]
        for case in names:
            sites = cases[case]
            got = {}
            for model, live in tables.items():
                if live is None or not live["location_id"].isin(sites).any():
                    break  # the issue ran without this model (e.g. NE 10-25: no GFS)
                live = live[live["location_id"].isin(sites)]
                back = skew._with_live_holes(_archive(model, sites), live)
                kw = {} if model == "gfs_global" else {"model": model}
                exp = skew._nwp_features(back, day, sites, **kw)
                if exp.isna().any().any() or len(exp) != 24:
                    break
                got[model] = (
                    live,
                    back,
                    exp,
                    skew._nwp_features(live, day, sites, **kw),
                    kw,
                )
            if len(got) != 3:
                validity["gaps"] += 1
                continue
            validity["cases"] += 1
            bad = [m for m in EXACT_MODELS
                   if (got[m][3] - got[m][2]).abs().max().max() > 1e-6]  # fmt: skip
            if bad:
                validity["exact_bad"].append((day_s, case, bad))
                continue
            validity["exact_ok"] += 1
            live, back, exp, act, kw = got[IFS]
            for arm, frame in (("live", live), ("pc1", shift_hour(live)),
                               ("pc2", other_run(live))):  # fmt: skip
                actual = (
                    act
                    if arm == "live"
                    else skew._nwp_features(frame, day, sites, **kw)
                )
                diff = (actual - exp).abs()
                for st in column_stats(exp, diff):
                    if not np.isfinite([st["native_max"], st["interp_mean"]]).all():
                        continue  # a control with no value at those hours
                    rows.append({"issue": day, "season": season(day), "case": case,
                                 "arm": arm, **st})  # fmt: skip
    return rows, validity


# --------------------------------------------------------------------------- #
# The gate (pre-registered in 8503649) and the report
# --------------------------------------------------------------------------- #

MARGIN = 1.5
MIN_LOG_DAYS, MIN_REPLAY_DAYS = 20, 5
DETECTION_RATIO = 0.95
SEASONS = ("DJF", "MAM", "JJA", "SON")


def current_bounds() -> dict:
    return {"sw_atol": SW_ATOL, "interp": dict(INTERP)}


def candidate(current: float, worst: float) -> float:
    """max(current; 1.5 x the worst SON value of a false alarm), never below it."""
    return max(current, MARGIN * worst) if np.isfinite(worst) else current


def detection(stats: pd.DataFrame, bounds: dict, check: str) -> float:
    """Share of the control column-cases that ``check`` trips under ``bounds``."""
    if check == "native_sw":
        stats = stats[stats["variable"] == "shortwave_radiation"]
    hits = [flagged(r, bounds)[check] for r in stats.to_dict("records")]
    return float(np.mean(hits)) if hits else float("nan")


def gate(items: pd.DataFrame, rep: pd.DataFrame, log_days: int, rep_days: int) -> dict:
    """Per measured bound of the D+1 IFS: the SON candidate and G1, G2, G3."""
    fa, tp = items[items["class"] == "fa"], items[items["class"] == "tp"]
    live = rep[rep["arm"] == "live"]
    g1 = log_days >= MIN_LOG_DAYS and rep_days >= MIN_REPLAY_DAYS
    out = {}
    specs = [("native_sw", "shortwave_radiation", "native-step", "native_excess")]
    specs += [(f"interp:{v}", v, "mean", "interp_mean") for v in VARIABLES]
    for key, var, stat, rep_col in specs:
        logs = fa[(fa["variable"] == var) & (fa["stat"] == stat)]["value"]
        reps = live[live["variable"] == var][rep_col]
        worst = (
            float(pd.concat([logs, reps]).max()) if len(logs) + len(reps) else np.nan
        )
        now = SW_ATOL if key == "native_sw" else INTERP[var]
        cand = candidate(now, worst)
        lost = tp[
            (tp["variable"] == var) & (tp["stat"] == stat) & (tp["value"] <= cand)
        ]
        bounds_now, bounds_new = current_bounds(), current_bounds()
        check = "native_sw" if key == "native_sw" else "interp_mean"
        if key == "native_sw":
            bounds_new["sw_atol"] = cand
        else:
            bounds_new["interp"][var] = cand
        g3, rates = True, {}
        for arm in ("pc1", "pc2"):
            ctrl = rep[(rep["arm"] == arm) & (rep["variable"] == var)]
            a, b = (
                detection(ctrl, bounds_now, check),
                detection(ctrl, bounds_new, check),
            )
            rates[arm] = (a, b)
            g3 &= bool(np.isfinite(a) and b >= DETECTION_RATIO * a)
        whole = {}  # descriptive: the whole guard (the exact native check too)
        for arm in ("pc1", "pc2"):
            ctrl = rep[(rep["arm"] == arm) & (rep["variable"] == var)]
            hits = [
                (r["native_max"] > 1e-6 and var != "shortwave_radiation")
                or any(flagged(r, bounds_new).values())
                for r in ctrl.to_dict("records")
            ]
            whole[arm] = float(np.mean(hits)) if hits else float("nan")
        out[key] = {
            "whole_guard_candidate": whole,
            "variable": var, "current": now, "worst_son": worst, "candidate": cand,
            "n_fa_logs": int(len(logs)), "n_fa_days": int(fa[(fa["variable"] == var) & (fa["stat"] == stat)]["issue"].nunique()),
            "tp": tp[(tp["variable"] == var) & (tp["stat"] == stat)][["issue", "column", "value"]].assign(issue=lambda x: x["issue"].astype(str)).drop_duplicates().to_dict("records"),
            "tp_lost": int(len(lost)), "rates": rates,
            "g1": g1, "g2": len(lost) == 0, "g3": g3,
        }  # fmt: skip
        out[key]["proposed"] = g1 and out[key]["g2"] and out[key]["g3"] and cand > now
    return out


def run(events: list[dict], skew) -> dict:
    assert (skew.IFS_NATIVE_SHORTWAVE_ATOL, skew.IFS_NATIVE_SHORTWAVE_RTOL) == (
        SW_ATOL, SW_RTOL), "the guard's shortwave bound changed"  # fmt: skip
    assert skew.IFS_INTERP_MEAN_TOL == INTERP, "the guard's interpolated bounds changed"
    rows = checks(events)
    items = classify(rows)
    verdict = [r for r in rows if r["phases"]["d7"]["status"] in ("passed", "assert")]
    days = pd.Series([r["issue"] for r in verdict])
    log_days = {s: int(days[days.map(season) == s].nunique()) for s in SEASONS}
    rep_rows, validity = replay(skew)
    rep = pd.DataFrame(rep_rows)
    rep_days = {s: int(rep[rep["season"] == s]["issue"].nunique()) for s in SEASONS}
    status = pd.Series([r["phases"]["d7"]["status"] for r in rows]).value_counts()
    week = items[items["stat"].str.startswith("extra")]
    return {
        "log_days": log_days, "rep_days": rep_days, "validity": validity,
        "steps": int(len(rows)), "status": status.to_dict(),
        "d8_cleared": int(sum("d8_cleared" in r["phases"]["d7"]["flags"] for r in rows)),
        "exact_failures": int(sum("exact" in r["phases"]["d7"]["flags"] for r in rows)),
        "son": gate(items[items["season"] == "SON"], rep[rep["season"] == "SON"],
                    log_days["SON"], rep_days["SON"]),
        "week": week.groupby(["variable", "stat", "kind", "class"])["value"]
                    .agg(["size", "max"]).reset_index().to_dict("records"),
        "issues": [str(days.min().date()), str(days.max().date())],
        "replay_days": sorted(rep["issue"].dt.strftime("%Y-%m-%d").unique()),
    }  # fmt: skip


LABEL = {
    "native_sw": "shortwave nos passos nativos (`IFS_NATIVE_SHORTWAVE_ATOL`, com o RTOL de 3 % mantido)",
    "interp:wind_speed_100m": "média das horas interpoladas, vento a 100 m (km/h)",
    "interp:temperature_2m": "média das horas interpoladas, temperatura (°C)",
    "interp:shortwave_radiation": "média das horas interpoladas, shortwave (W/m²)",
    "interp:cloud_cover": "média das horas interpoladas, nuvem (%)",
}  # fmt: skip


def _n(x: float, d: int = 2) -> str:
    return "—" if not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")


def render(out: dict, load: tuple) -> str:
    v = out["validity"]
    lines = [
        "## Resultado", "",
        "Gerado por `scripts/experiments/skew_season_tolerance.py` (sem rede ao "
        "Open-Meteo; o histórico vem de `skew_season_tolerance_events.json`, colhido "
        f"com `gh`). Carga da máquina (1, 5, 15 min) no início {load[0]} e no fim "
        f"{load[1]}.", "",
        "### Volume (G1)", "",
        "| estação | datas de emissão com veredicto nos logs | dias de replay |",
        "|---|---|---|",
    ]  # fmt: skip
    for s in SEASONS:
        lines.append(f"| {s} | {out['log_days'][s]} | {out['rep_days'][s]} |")
    st = out["status"]
    lines += [
        "",
        f"Etapas da guarda lidas: {out['steps']}, com datas de emissão (D−7) de "
        f"{out['issues'][0]} a {out['issues'][1]}. Na checagem de D−7, "
        f"{st.get('passed', 0)} passaram, {st.get('assert', 0)} tiveram asserção, "
        f"{st.get('network', 0)} falharam só na rede, {st.get('gap', 0)} tiveram "
        f"buraco no arquivo e {st.get('none', 0)} não teve linha de resultado. "
        f"Houve {out['exact_failures']} etapas com falha de checagem exata (fora do "
        f"estudo) e {out['d8_cleared']} em que a reconferência de D−8 liberou o dia.",
        f"Replay: {v['cases']} casos (dia × caso) com o snapshot e o arquivo "
        f"completos, nos dias {', '.join(out['replay_days'])}; GFS e ICON idênticos "
        f"ao arquivo (≤ 1e−6) em {v['exact_ok']} de {v['cases']}, ou seja, o replay "
        f"reproduz a checagem exata; {v['gaps']} (dia × caso) sem o modelo no "
        "snapshot ou sem o arquivo local (que termina em 25 a 27/10).",
        "", "### SON: candidato e portão", "",
        "| limite | atual | pior valor de SON (falsos alarmes e replay) | candidato "
        "(1,5 ×) | positivos verdadeiros | execuções com positivo verdadeiro perdido pelo candidato (G2) | PC1 atual → "
        "candidato | PC2 atual → candidato | G3 | guarda inteira com o candidato, "
        "PC1 / PC2 | proposta |",
        "|" + "---|" * 11,
    ]  # fmt: skip
    for key, g in out["son"].items():
        tp = "; ".join(f"{t['issue']} {t['column'].removeprefix('nwp_ifs_')} {_n(t['value'])}"
                       for t in g["tp"]) or "nenhum"  # fmt: skip
        r = g["rates"]
        w = g["whole_guard_candidate"]
        lines.append(
            f"| {LABEL[key]} | {_n(g['current'])} | {_n(g['worst_son'])} | "
            f"{_n(g['candidate'])} | {tp} | {g['tp_lost']} {'(G2 falha)' if not g['g2'] else ''} | "
            f"{_n(r['pc1'][0], 3)} → {_n(r['pc1'][1], 3)} | {_n(r['pc2'][0], 3)} → "
            f"{_n(r['pc2'][1], 3)} | {'vale' if g['g3'] else 'falha'} | "
            f"{_n(w['pc1'], 3)} / {_n(w['pc2'], 3)} | {'sim' if g['proposed'] else 'não'} |"
        )  # fmt: skip
    lines += [
        "",
        "PC1 = os valores ao vivo uma hora atrasados; PC2 = a versão k+1 (uma rodada "
        "anterior) no lugar da k. A taxa é a fração dos casos (dia × caso × coluna do "
        "IFS daquela variável) que a checagem do limite marca; \"guarda inteira\" "
        "soma a checagem exata dos passos nativos (vento, temperatura e nuvem) e todas "
        "as checagens medidas, com o candidato no lugar do limite atual (descritivo, "
        "fora do portão).",
        "", "### Semana e manhã (`WEEK_EXTRA_TOL`, só nos logs)", "",
        "| variável | estatística | tipo | classe | n | máximo |", "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for w in out["week"]:
        lines.append(f"| {w['variable']} | {w['stat']} | {w['kind']} | {w['class']} | "
                     f"{w['size']} | {_n(w['max'], 3)} |")  # fmt: skip
    lines += [
        "",
        "Sem replay da semana e da manhã (os snapshots guardam só a D+1), G3 não se "
        "mede para `WEEK_EXTRA_TOL`: pela regra, nenhuma proposta para esses limites, "
        "que são os únicos medidos que bloqueiam.",
        "",
        "### Outras estações",
        "",
        "DJF, MAM e JJA: nenhuma data de emissão nos logs e nenhum dia de replay. Sem "
        "dados, sem proposta.",
    ]
    return "\n".join(lines) + "\n"


NOTES = "\n## Leitura"


def write_doc(text: str) -> None:
    body = DOC.read_text(encoding="utf-8")
    cut = re.search(r"^## Resultado$", body, flags=re.MULTILINE)
    head, tail = (body[: cut.start()], body[cut.start() :]) if cut else (body, "")
    notes = tail[tail.index(NOTES) :] if NOTES in tail else ""
    DOC.write_text(head.rstrip("\n") + "\n\n" + text.rstrip("\n") + "\n" + notes,
                   encoding="utf-8")  # fmt: skip


def main() -> None:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--harvest", action="store_true", help="re-read the Actions logs")
    args = ap.parse_args()
    if args.harvest:
        EVENTS.write_text(json.dumps(harvest(), indent=1, ensure_ascii=False) + "\n")
    import warnings

    import test_train_serve_skew as skew

    warnings.simplefilter("ignore", RuntimeWarning)  # nanmean of an all-NaN control
    start = tuple(round(x, 2) for x in os.getloadavg())
    out = run(json.loads(EVENTS.read_text()), skew)
    end = tuple(round(x, 2) for x in os.getloadavg())
    write_doc(render(out, (list(start), list(end))))
    print(json.dumps(out["son"], indent=1, default=str))


if __name__ == "__main__":
    main()
