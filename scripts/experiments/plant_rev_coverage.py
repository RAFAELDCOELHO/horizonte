#!/usr/bin/env python
"""H143: the plants' 80 % band with N's normalisation scale moved toward the model's own
width by at most the forecast revision (NR). Pre-registration (text only, committed
before this code, 67ed5ed): ``docs/results/plant_rev_coverage.md``.

r(d, h) = raw D+1 q50 issued on d for target t minus the raw D+2 q50 issued on d-1
for the same t (the served week variant, ``..._week_d2_multi``), known at d 13:00.
Per hour, over issue days in order: s = w on the first day, after a missing d-1 row or
without r; else s = s_prev + clip(w - s_prev, -|r|, +|r|). NR is H133's N with s in
place of the row's q0.9 - q0.1; the gate is H133's G133 unchanged with m = 2. Offline
only, the scoreboard frame of ``eval_report``.

    export PYTHONPATH=src:scripts:scripts/experiments
    NEML_NWP_OFFLINE=1 nice -n 15 .venv/bin/python scripts/experiments/plant_rev_coverage.py
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import algo_gate
import numpy as np
import pandas as pd
import plant_cond_coverage as h133
from multi_nwp import shuffle_days

from evaluation.protocol import PROTOCOL_PATH, load_protocol

logger = logging.getLogger("plant_rev_coverage")

DOC = Path("docs/results/plant_rev_coverage.md")
PREREG_SHA = "bb7da35a463f"  # algo_gate.prereg_sha of 67ed5ed
RESULTS = Path("data/processed/plant_rev_coverage/results.json")
CANDIDATES = ("NR",)
CI_FAMILY = (1.25, 98.75)  # 97.5 %: Bonferroni over m = 2 (2 plants x 1 arm)
D2_CACHE = "operational_d1_preds_mnx_{plant}_week_d2_multi.parquet"  # in processed_dir
# H133's published N (the integrity item reproduces them at the published digits)
H133_N = {"cacimbas": (0.0199, 0.108), "malhadinha": (0.0299, 0.122)}
DAY = pd.Timedelta(days=1)


def revision(frame: pd.DataFrame, d2: pd.DataFrame) -> np.ndarray:
    """r per row of ``frame``: its raw q0.5 minus the raw D+2 q0.5 issued one day
    earlier for the same ``target_time``; NaN without that D+2 row (no fill)."""
    prev = d2[["issue_date", "target_time", "q0.5"]].rename(
        columns={"issue_date": "d2_issue", "q0.5": "d2_q50"}
    )
    if prev["target_time"].duplicated().any():
        raise RuntimeError("the D+2 cache has two issues for one target")
    m = frame[["issue_date", "target_time"]].merge(prev, on="target_time", how="left")
    same = (m["d2_issue"] == m["issue_date"] - DAY).to_numpy()
    q50 = frame["q0.5"].to_numpy(float)
    return np.where(same, q50 - m["d2_q50"].to_numpy(float), np.nan)


def scale(frame: pd.DataFrame, r: np.ndarray) -> tuple[np.ndarray, dict]:
    """s per row (MW), the pre-registered rule, hour by hour over issue days in order.
    The bounded step is exact: s = w whenever |w - s_prev| <= |r| (so |r| = inf gives
    s = w bit for bit)."""
    w = (frame["q0.9"] - frame["q0.1"]).to_numpy(float)
    day = pd.DatetimeIndex(frame["issue_date"]).to_numpy()
    hour = frame["hour"].to_numpy(int)
    s = np.full(len(frame), np.nan)
    counts = {"reset": 0, "no_r": 0, "limited": 0, "followed": 0}
    for h in np.unique(hour):
        idx = np.flatnonzero(hour == h)
        idx = idx[np.argsort(day[idx], kind="stable")]
        prev_s, prev_day = np.nan, None
        for i in idx:
            gap = prev_day is None or (day[i] - prev_day) != np.timedelta64(DAY)
            if gap or not np.isfinite(prev_s):
                s[i], key = w[i], "reset"
            elif not np.isfinite(r[i]):
                s[i], key = w[i], "no_r"
            else:
                step, bound = w[i] - prev_s, abs(r[i])
                if abs(step) <= bound:
                    s[i], key = w[i], "followed"
                else:
                    s[i], key = prev_s + np.sign(step) * bound, "limited"
            counts[key] += 1
            prev_s, prev_day = s[i], day[i]
    return s, counts


def spread_rows(frame: pd.DataFrame, s: np.ndarray) -> pd.DataFrame:
    """The q0.1/q0.9 the normalised calibrator reads for NR: the row's own where s is
    its width (bit for bit), else q0.5 -/+ s/2 (it only reads q0.9 - q0.1)."""
    w = (frame["q0.9"] - frame["q0.1"]).to_numpy(float)
    q50 = frame["q0.5"].to_numpy(float)
    own = s == w
    lo = np.where(own, frame["q0.1"].to_numpy(float), q50 - s / 2)
    hi = np.where(own, frame["q0.9"].to_numpy(float), q50 + s / 2)
    return pd.DataFrame({"q0.1": lo, "q0.9": hi}, index=frame.index)


def arms(frame: pd.DataFrame, r: np.ndarray) -> tuple[dict, dict]:
    r_plc = shuffle_days(frame.assign(r=r), ["r"])["r_plc"].to_numpy(float)
    s, counts = scale(frame, r)
    s_plc, _ = scale(frame, r_plc)
    s_inf, _ = scale(frame, np.full(len(frame), np.inf))
    run = {
        "P": h133.replay(frame),
        "N": h133.replay(frame, normalised=True),
        "NR": h133.replay(frame, normalised=True, spread_from=spread_rows(frame, s)),
        "NRp": h133.replay(
            frame, normalised=True, spread_from=spread_rows(frame, s_plc)
        ),
        # integrity: |r| = inf everywhere is N
        "NRinf": h133.replay(
            frame, normalised=True, spread_from=spread_rows(frame, s_inf)
        ),
    }
    return run, counts


def jumps_by_revision(
    days: np.ndarray,
    hour: np.ndarray,
    width: np.ndarray,
    absr: np.ndarray,
    edges: np.ndarray,
) -> list[float]:
    """Descriptive (reading A): mean |w(d, h) - w(d-1, h)| over consecutive scored
    issue days, per quintile of |r(d, h)| (fixed edges), / the arm's mean width."""
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(days), hour])
    w = pd.Series(width, index=idx).unstack().sort_index()
    a = pd.Series(absr, index=idx).unstack().reindex_like(w)
    step = pd.Series(w.index).diff().dt.days.to_numpy() == 1
    jump = w.diff().abs().to_numpy()[step].ravel()
    q = a.to_numpy()[step].ravel()
    ok = np.isfinite(jump) & np.isfinite(q)
    k = np.digitize(q[ok], edges)
    return [float(jump[ok][k == i].mean() / np.mean(width)) for i in range(5)]


def descriptive(
    frame: pd.DataFrame, ok: np.ndarray, run: Mapping, r: np.ndarray
) -> dict:
    sub = frame[ok]
    y = sub["y"].to_numpy(float)
    days, hour = sub["issue_date"].to_numpy(), sub["hour"].to_numpy(int)
    absr = np.abs(r[ok])
    fin = np.isfinite(absr)
    edges = np.quantile(absr[fin], [0.2, 0.4, 0.6, 0.8])
    out: dict = {
        "abs_r_quintile_edges_mw": edges.tolist(),
        "share_rows_without_r": float(1 - fin.mean()),
    }
    for name in ("P", "N", "NR"):
        lo, hi = run[name]["lo"][ok], run[name]["hi"][ok]
        hit = ((y >= lo) & (y <= hi)).astype(float)
        k = np.digitize(absr[fin], edges)
        out[name] = {
            "jump_by_abs_r_quintile": jumps_by_revision(
                days, hour, hi - lo, absr, edges
            ),
            "cover_by_abs_r_quintile": [
                float(hit[fin][k == i].mean()) for i in range(5)
            ],
            "ecc_by_abs_r": h133.ecc(hit[fin], k, 5),
        }
    p = out["P"]["jump_by_abs_r_quintile"]
    for name in ("N", "NR"):
        out[name]["jump_ratio_vs_P"] = [
            a / b for a, b in zip(out[name]["jump_by_abs_r_quintile"], p, strict=True)
        ]
    return out


def evaluate() -> dict:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("H143 runs offline only: NEML_NWP_OFFLINE=1")
    import standard_metrics as sm
    from eval_report import build_series_frame, eligible, specs
    from pit_by_cut_state import load_cut

    from data.config import Settings

    sm._forbid_network()
    protocol = load_protocol(PROTOCOL_PATH)
    processed = Settings().processed_dir
    out: dict = {"hyp": "H143", "prereg_sha": PREREG_SHA, "code_sha": h133._head()}
    for s in h133.SERIES:
        spec = next(x for x in specs() if x.id == s)
        frame = build_series_frame(spec, protocol)
        r = revision(frame, pd.read_parquet(processed / D2_CACHE.format(plant=s)))
        run, counts = arms(frame, r)
        dev = (frame["phase"] != "prospective").to_numpy()
        ref = {
            "lo": frame["conf_lo"].to_numpy(float),
            "hi": frame["conf_hi"].to_numpy(float),
            "dense": np.asarray(frame.attrs["dense"], float),
        }
        ok = eligible(frame, "dev", spec).to_numpy()
        scored = {k: v for k, v in run.items() if k != "NRinf"}
        res = h133.score(
            frame, ok, scored, load_cut(s), spec.capacity,
            candidates=CANDIDATES, ci=CI_FAMILY,
        )  # fmt: skip
        n = res["arms"]["N"]
        res["integrity"] = {
            "P_is_the_scoreboard": h133.same(
                {k: v[dev] for k, v in run["P"].items()},
                {k: v[dev] for k, v in ref.items()},
            ),
            "NR_inf_is_N": h133.same(run["NRinf"], run["N"]),
            "N_is_H133": (round(n["ecc_level"], 4), round(n["instability"], 3))
            == H133_N[s],
        }
        res["scale_steps"] = counts
        res["descriptive"] = descriptive(frame, ok, run, r)
        res["NR_vs_N"] = {
            "ecc_reduction": n["ecc_level"] - res["arms"]["NR"]["ecc_level"],
            "crps_gain": 1 - res["arms"]["NR"]["crps_full_mw"] / n["crps_full_mw"],
            "instability_ratio": res["arms"]["NR"]["instability"] / n["instability"],
        }
        res["capacity_mw"] = spec.capacity
        out[s] = res
        logger.info("%s: %s %s", s, res["integrity"], counts)
    out["gate"] = h133.gate(out, candidates=CANDIDATES)
    return out


def stable(res: Mapping) -> str:
    """The results without the stamps, for the two-run check."""
    return json.dumps(
        {k: v for k, v in res.items() if k not in ("code_sha", "created_utc")},
        sort_keys=True,
    )


def _f(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _p(x: float) -> str:
    return f"{100 * x:+.2f} %".replace(".", ",")


def _ci(v: list[float], d: int = 4) -> str:
    return f"[{_f(v[0], d)}; {_f(v[1], d)}]"


def render(res: Mapping) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plant_rev_coverage.py`, código `{(res.get('code_sha') or '?')[:12]}`, "
        f"em {res['created_utc']}, `NEML_NWP_OFFLINE=1`. Pré-registro sha `{PREREG_SHA}`. "
        "Período de desenvolvimento, sem poder de veredito. IC de 97,5 % (m = 2) nos itens 1 e 2; "
        "CRPS com IC 95 %.",
    ]
    for s in h133.SERIES:
        r = res[s]
        lines += [
            "",
            f"### {s.capitalize()}",
            "",
            f"{r['n_days']} dias de emissão ({r['first_day']} a {r['last_day']}), {r['n_hours']} horas. "
            f"Integridade: `{json.dumps(r['integrity'])}`. Passos da escala: `{json.dumps(r['scale_steps'])}`.",
            "",
            "| braço | cobertura | largura (MW) | CRPS (MW) | ECC nível | ECC hora | cobertura por quintil | KS | P(y ≤ q0,2) | instabilidade |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name in ("P", "N", "NR", "NRp"):
            a = r["arms"][name]
            lines.append(
                f"| {name} | {_f(a['cover'], 3)} | {_f(a['width_mw'], 2)} | {_f(a['crps_full_mw'], 3)} | "
                f"{_f(a['ecc_level'])} | {_f(a['ecc_hour'])} | "
                + " / ".join(_f(c, 3) for c in a["cover_by_quintile"])
                + f" | {_f(a['ks'])} | {_f(a['p_le_q20'], 3)} | {_f(a['instability'], 3)} |"
            )
        v, pl, n = r["vs_P"]["NR"], r["vs_placebo"]["NR"], r["NR_vs_N"]
        by = r["arms"]["NR"]["ecc_level_by_year"]
        byp = r["arms"]["P"]["ecc_level_by_year"]
        lines += [
            "",
            f"- NR contra P: redução de ECC {_f(v['ecc_reduction'])} {_ci(v['ecc_ci'])}; ganho de CRPS "
            f"{_p(v['crps_gain'])} [{_p(v['crps_ci95'][0])}; {_p(v['crps_ci95'][1])}]; instabilidade NR/P "
            f"{_f(v['instability_ratio'], 2)}; redução em 2025 / 2026 "
            f"{_f(byp['2025'] - by['2025'])} / {_f(byp['2026'] - by['2026'])}.",
            f"- NR contra NRp: {_f(pl['ecc_reduction'])} {_ci(pl['ecc_ci'])}.",
            f"- NR contra N (descritivo): redução de ECC {_f(n['ecc_reduction'])}; ganho de CRPS "
            f"{_p(n['crps_gain'])}; instabilidade NR/N {_f(n['instability_ratio'], 2)}.",
        ]
        d = r["descriptive"]
        lines += [
            "",
            "Descritivo, a instabilidade condicionada à revisão (salto médio / largura média, por quintil de |r|, "
            f"limites {' / '.join(_f(e, 2) for e in d['abs_r_quintile_edges_mw'])} MW; "
            f"{_p(d['share_rows_without_r']).lstrip('+')} das linhas sem r):",
            "",
            "| braço | salto por quintil de |r| | razão contra P | cobertura por quintil de |r| | ECC por |r| |",
            "|---|---|---|---|---|",
        ]
        for name in ("P", "N", "NR"):
            x = d[name]
            ratio = " / ".join(_f(q, 2) for q in x.get("jump_ratio_vs_P", [])) or "—"
            lines.append(
                f"| {name} | "
                + " / ".join(_f(q, 3) for q in x["jump_by_abs_r_quintile"])
                + f" | {ratio} | "
                + " / ".join(_f(q, 3) for q in x["cover_by_abs_r_quintile"])
                + f" | {_f(x['ecc_by_abs_r'])} |"
            )
    lines += [
        "",
        "### Portão G143",
        "",
        "| item | " + " | ".join(h133.SERIES) + " |",
        "|---|---|---|",
    ]
    keys = list(res["gate"][f"{h133.SERIES[0]}/NR"]["checks"])
    for k in keys:
        lines.append(
            f"| {k} | "
            + " | ".join(
                "vale" if res["gate"][f"{s}/NR"]["checks"][k] else "**não vale**"
                for s in h133.SERIES
            )
            + " |"
        )
    lines.append(
        "| **rótulo** | "
        + " | ".join(f"**{res['gate'][f'{s}/NR']['label']}**" for s in h133.SERIES)
        + " |"
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    first = evaluate()
    second = evaluate()
    same_runs = stable(first) == stable(second)
    for s in h133.SERIES:
        first[s]["integrity"]["two_runs_identical"] = same_runs
    first["gate"] = h133.gate(first, candidates=CANDIDATES)  # item 10 with the 2 runs
    first["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(first, indent=1) + "\n")
    algo_gate.write_result(DOC, PREREG_SHA, render(first))
    print(json.dumps(first["gate"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
