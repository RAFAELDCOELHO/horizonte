#!/usr/bin/env python
"""H124: the median bias of the served NE wind recipe (``ne_points``): H66's constant scale
plus H60's hour x level cell correction, transplanted from P onto H50's recipe.

Pre-registered in docs/results/ne_points_bias.md (commit b7024f6, read it first). Only
local caches: ``NEML_NWP_OFFLINE=1``, the network refused (``h100.real_world``).

* ``--stage train``: S (H50's walk-forward with ``scale`` constant per fit, cached in
  ``data/processed/ne_points_bias/S.parquet``) and, on the 2025 issue days, H60's rule
  (terciles of the raw q0.5, beta of the lowest q50 RMSE) on S (for X) and on A (for Ah).
  Prints the values to freeze in ``FROZEN`` and in the doc before any metric outside 2025.
* ``--stage describe``: A, S, X, Ah, Xp delivered by ``ne_ifs_ens.deliver`` on the same
  rows, the gate G on 2026-01-01 .. 2026-10-11 and the descriptive cuts. No verdict.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_points_bias.py --stage train|describe
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("ne_points_bias")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_points_bias.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_points_bias"
S_PATH = OUT_DIR / "S.parquet"
KEYS = ["issue_date", "hour"]
QS = ["q0.1", "q0.5", "q0.9"]
HOLDOUT = ("2026-01-01", "2026-10-11")
LAG_PLACEBO = 28  # days, fixed in the pre-registration
SMALL_BIAS_MW = 250.0  # |A's monthly bias| <= this: the small-bias months (item 6)
ARMS = ("A", "S", "X", "Ah", "Xp")

# The training choices (doc, "Resultado"), copied here after ``--stage train`` and before
# any evaluation outside 2025; None until then.
FROZEN: dict[str, dict[str, Any]] | None = {
    "X": {"cuts": (9862.0, 14465.0), "beta": 0.5},
    "Ah": {"cuts": (10409.0, 15316.0), "beta": 0.75},
}


def frozen() -> dict[str, dict[str, Any]]:
    if FROZEN is None:
        raise RuntimeError(
            "freeze the training choices (--stage train) in FROZEN first"
        )
    return FROZEN


def placebo_correct(
    raw: pd.DataFrame, cap: float, *, lag: int = LAG_PLACEBO, **kw: Any
) -> pd.DataFrame:
    """``shadow.hl_bias_correct`` with every issue day's error moved ``lag`` days forward:
    the window of D reads the issue days D-lag-2 .. D-lag-k-1. ``lag = 0`` is exactly
    ``hl_bias_correct``. The rows' own quantiles are what gets shifted."""
    import shadow

    raw = raw.reset_index(drop=True)
    hist = raw.assign(
        issue_date=pd.to_datetime(raw["issue_date"]) + pd.Timedelta(days=lag)
    )
    today = raw.assign(y=np.nan)
    both = pd.concat([today, hist], ignore_index=True)  # today keeps index 0..n-1
    fixed = shadow.hl_bias_correct(both, cap, **kw)
    out = fixed.loc[range(len(raw))].sort_index()
    out["y"] = raw["y"].to_numpy()  # only the window was masked, not the row
    return out


def s_walk_forward(
    frame: pd.DataFrame, feats: list[str], *, recompute: bool
) -> pd.DataFrame:
    """S: ``ne_scale_const.walk_forward`` on H50's frame, cached with the frame's key."""
    import ne_scale_const as sc

    key = hashlib.sha256(
        json.dumps([feats, str(frame["issue_date"].max()), len(frame)]).encode()
    ).hexdigest()[:16]
    if S_PATH.exists() and not recompute:
        cached = pd.read_parquet(S_PATH)
        if cached.attrs.get("key") == key:
            return cached
    s = sc.walk_forward(frame, feats)
    s.attrs = {"key": key}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s.to_parquet(S_PATH)
    s.attrs = {}
    return s


def load(*, recompute: bool = False) -> dict[str, Any]:
    import ne_points_linear_qr as lqr
    import ne_wind_points_plan as h100
    import ne_wind_union as union

    from evaluation.prospective import reference_capacity

    w, winfo = h100.real_world()  # offline: refuses the network and any NWP fetch
    frame, feats = w.frame_a, list(w.feats_a)
    raw_a = pd.read_parquet(union.POINTS_A)
    check = lqr.check_cache(raw_a, frame, feats)
    if not check["ok"]:
        raise SystemExit(f"the stored A does not match H50's frame: {check}")
    raw_s = s_walk_forward(frame, feats, recompute=recompute)
    a = raw_a.reset_index(drop=True)
    s = raw_s.reset_index(drop=True)
    assert s[KEYS].equals(a[KEYS]) and np.array_equal(s["y"], a["y"], equal_nan=True)
    return {
        "world": w, "frame": frame, "feats": feats, "check": check, "winfo": winfo,
        "cap": reference_capacity()["eol"],
        "raw": {"A": a[[*KEYS, "target_time", "y", *QS]], "S": s[[*KEYS, "target_time", "y", *QS]]},
        "sha": {"A": sha256(union.POINTS_A), "S": sha256(S_PATH)},
    }  # fmt: skip


def train(d: dict[str, Any]) -> dict[str, Any]:
    import ne_bias_hl as hl

    return {
        "X": hl.train(d["raw"]["S"], d["cap"]),
        "Ah": hl.train(d["raw"]["A"], d["cap"]),
    }


def raw_arms(d: dict[str, Any]) -> dict[str, pd.DataFrame]:
    import shadow

    fx, cap = frozen(), d["cap"]
    a, s = d["raw"]["A"], d["raw"]["S"]
    kx = {"cuts": tuple(fx["X"]["cuts"]), "beta": fx["X"]["beta"]}
    ka = {"cuts": tuple(fx["Ah"]["cuts"]), "beta": fx["Ah"]["beta"]}
    out = {
        "A": a,
        "S": s,
        "X": shadow.hl_bias_correct(s, cap, **kx).loc[s.index],
        "Ah": shadow.hl_bias_correct(a, cap, **ka).loc[a.index],
        "Xp": placebo_correct(s, cap, **kx),
    }
    for k, r in out.items():
        assert r[KEYS].equals(a[KEYS]), k
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def scored(
    delivered: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The rows every arm can score (observed y, finite interval and grid), from 2025 on.
    Returns the common frame (keys, y, per-arm q50/lo/hi) and each arm's per-row CRPS."""
    from evaluation.probabilistic import crps_dense_per_obs

    base = delivered["A"]
    ok = (base["issue_date"] >= "2025-01-01") & base["y"].notna()
    for o in delivered.values():
        ok &= o["conf_lo"].notna() & o["conf_hi"].notna()
        ok &= np.isfinite(o.attrs["dense"]).all(axis=1)
    ok = ok.to_numpy()
    rows = base.loc[ok, [*KEYS, "target_time", "y"]].reset_index(drop=True)
    crps = {}
    for k, o in delivered.items():
        rows[f"q50_{k}"] = o["q0.5"].to_numpy(float)[ok]
        rows[f"lo_{k}"] = o["conf_lo"].to_numpy(float)[ok]
        rows[f"hi_{k}"] = o["conf_hi"].to_numpy(float)[ok]
        crps[k] = crps_dense_per_obs(rows["y"].to_numpy(float), o.attrs["dense"][ok])
    return rows, crps


def arm_stats(rows: pd.DataFrame, crps: np.ndarray, k: str, cap: np.ndarray) -> dict:
    y, q = rows["y"].to_numpy(float), rows[f"q50_{k}"].to_numpy(float)
    inside = (y >= rows[f"lo_{k}"]) & (y <= rows[f"hi_{k}"])
    return {
        "n": int(len(y)),
        "nmae": float(100 * np.mean(np.abs(q - y) / cap)),
        "rmse": float(np.sqrt(np.mean((q - y) ** 2))),
        "crps": float(np.mean(crps)),
        "p_le": float(np.mean(y <= q)),
        "bias": float(np.mean(q - y)),
        "cover": float(np.mean(inside)),
    }


def gains(
    rows: pd.DataFrame, crps: dict[str, np.ndarray], a: str, ref: str, sel: np.ndarray
) -> dict:
    import ne_scale_const as sc

    from models.d1 import block_bootstrap_skill

    y, days = rows["y"].to_numpy(float)[sel], rows["issue_date"].to_numpy()[sel]
    return {
        "rmse": list(
            block_bootstrap_skill(
                y,
                rows[f"q50_{a}"].to_numpy(float)[sel],
                rows[f"q50_{ref}"].to_numpy(float)[sel],
                days,
            )
        ),
        "crps": list(sc.crps_block_skill(crps[a][sel], crps[ref][sel], days)),
    }


def gate(res: dict[str, Any]) -> dict[str, Any]:
    h = res["holdout"]
    x = h["arms"]["X"]
    items = {
        "1 X vs A (CRPS, RMSE)": h["vs"]["X/A"]["crps"][1] > 0
        and h["vs"]["X/A"]["rmse"][1] > 0,
        "2 X vs Ah (CRPS, RMSE)": h["vs"]["X/Ah"]["crps"][1] > 0
        and h["vs"]["X/Ah"]["rmse"][1] > 0,
        "3 X vs Xp (CRPS)": h["vs"]["X/Xp"]["crps"][1] > 0,
        "4 coverage 0.77..0.83": 0.77 <= x["cover"] <= 0.83,
        "5 |P(y<=q50) - 0.5| <= 0.05": abs(x["p_le"] - 0.5) <= 0.05,
        "6 small-bias months": bool(res["small_bias"]["months"])
        and res["small_bias"]["crps"][0] >= -0.01
        and res["small_bias"]["crps"][2] > 0,
    }
    return {"items": items, "passes": all(items.values())}


def evaluate(delivered: dict[str, pd.DataFrame]) -> dict[str, Any]:
    import ne_scale_const as sc
    import standard_metrics as sm

    rows, crps = scored(delivered)
    tt = pd.DatetimeIndex(rows["target_time"])
    cap = sm.siga_capacity(rows["target_time"], "eol")
    ons, cut, _ = sm.ne_ons("eol")
    cmw = cut[~cut.index.duplicated()].reindex(tt).to_numpy(float)
    prog = ons["prog"].reindex(tt).to_numpy(float)
    day = pd.to_datetime(rows["issue_date"])
    hold = ((day >= HOLDOUT[0]) & (day <= HOLDOUT[1])).to_numpy()
    yr = day.dt.year.to_numpy()

    def block(sel: np.ndarray, pairs: list[tuple[str, str]]) -> dict:
        r = rows[sel].reset_index(drop=True)
        c = {k: v[sel] for k, v in crps.items()}
        out = {"arms": {k: arm_stats(r, c[k], k, cap[sel]) for k in ARMS}}
        out["vs"] = {f"{a}/{b}": gains(rows, crps, a, b, sel) for a, b in pairs}
        return out

    pairs = [("X", "A"), ("X", "Ah"), ("X", "Xp"), ("S", "A"), ("Ah", "A"), ("X", "S")]
    res: dict[str, Any] = {
        "holdout": block(hold, pairs),
        "train_2025": block(yr == 2025, pairs),
        "dev": block(np.ones(len(rows), bool), pairs),
    }
    # item 6: target months where A's mean bias is small (|bias| <= 250 MW), pooled
    month = tt.to_period("M").astype(str).to_numpy()
    err_a = rows["q50_A"].to_numpy(float) - rows["y"].to_numpy(float)
    by_month = pd.Series(err_a).groupby(month).mean()
    small = sorted(m for m, b in by_month.items() if abs(b) <= SMALL_BIAS_MW)
    sel = np.isin(month, small)
    res["small_bias"] = {
        "months": small,
        "crps": list(
            sc.crps_block_skill(
                crps["X"][sel], crps["A"][sel], rows["issue_date"].to_numpy()[sel]
            )
        )
        if sel.any()
        else [np.nan] * 3,
    }
    res["by_month"] = {
        m: {
            "bias_A": float(by_month[m]),
            "bias_X": float(
                np.mean(
                    rows["q50_X"].to_numpy(float)[month == m]
                    - rows["y"].to_numpy(float)[month == m]
                )
            ),
            "crps_gain_X_A": float(
                1 - crps["X"][month == m].mean() / crps["A"][month == m].mean()
            ),
            "n": int((month == m).sum()),
        }
        for m in by_month.index
    }
    hb = (rows["hour"].to_numpy(int) // 6) * 6
    res["by_block_holdout"] = {
        f"{b:02d}-{b + 5:02d}": {
            k: arm_stats(
                rows[hold & (hb == b)].reset_index(drop=True),
                crps[k][hold & (hb == b)],
                k,
                cap[hold & (hb == b)],
            )
            for k in ("A", "S", "X", "Ah")
        }
        for b in (0, 6, 12, 18)
    }
    has_cut = np.nan_to_num(cmw) > 0.01 * cap
    res["by_cut_holdout"] = {
        lab: {
            k: arm_stats(
                rows[hold & m].reset_index(drop=True),
                crps[k][hold & m],
                k,
                cap[hold & m],
            )
            for k in ("A", "S", "X", "Ah")
        }
        for lab, m in (("com corte", has_cut), ("sem corte", ~has_cut))
    }
    okp = hold & np.isfinite(prog)
    y = rows["y"].to_numpy(float)
    res["prog_holdout"] = {
        "n": int(okp.sum()),
        "nmae_prog": float(100 * np.mean(np.abs(prog[okp] - y[okp]) / cap[okp])),
        **{
            f"nmae_{k}": float(
                100
                * np.mean(
                    np.abs(rows[f"q50_{k}"].to_numpy(float)[okp] - y[okp]) / cap[okp]
                )
            )
            for k in ("A", "X")
        },
    }
    res["n_hours"], res["n_days"] = int(len(rows)), int(day.nunique())
    res["gate"] = gate(res)
    return res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: list[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _arms_table(arms: dict[str, dict]) -> list[str]:
    out = [
        "| braço | NMAE % cap | RMSE q50 | CRPS | P(y ≤ q50) | viés q50 − y (MW) | cobertura 80 % |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, a in arms.items():
        out.append(
            f"| {k} | {a['nmae']:.3f} | {a['rmse']:.1f} | {a['crps']:.1f} | {a['p_le']:.3f} | {a['bias']:+.0f} | {a['cover']:.3f} |"
        )
    return out


def _vs_table(vs: dict[str, dict]) -> list[str]:
    out = [
        "| ganho (positivo = o primeiro melhor) | RMSE q50 | CRPS completo |",
        "|---|---|---|",
    ]
    out += [
        f"| {k.replace('/', ' contra ')} | {_pct(v['rmse'])} | {_pct(v['crps'])} |"
        for k, v in vs.items()
    ]
    return out


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    g = res["gate"]
    lines = [
        "## Resultado",
        "",
        "Saída literal de `scripts/experiments/ne_points_bias.py --stage describe` (só caches locais, rede recusada).",
        "",
        f"* Escolhas do treino (2025, congeladas antes desta passada): {json.dumps(info['frozen'], ensure_ascii=False)}.",
        f"* Linhas: {res['n_hours']} h em {res['n_days']} dias de emissão (2025-01-01..2026-10-11), as mesmas em todos os braços.",
        f"* Proveniência: git {info['git']['sha']} (árvore suja: {info['git']['dirty']}), sha256 A `{info['sha']['A'][:16]}…`, sha256 S `{info['sha']['S'][:16]}…`, sha256 do pré-registro `{info['prereg_sha'][:16]}…`; load average {info['load_start']} → {info['load_end']}.",
        f"* Checagem do A guardado contra o frame da H50: {info['check']}.",
        "",
        f"### Portão G (holdout {HOLDOUT[0]}..{HOLDOUT[1]}): **{'vale' if g['passes'] else 'não vale'}**",
        "",
        "| item | vale? |",
        "|---|---|",
        *[f"| {k} | {'sim' if v else 'não'} |" for k, v in g["items"].items()],
        "",
        *_arms_table(res["holdout"]["arms"]),
        "",
        *_vs_table(res["holdout"]["vs"]),
        "",
        f"### Meses de viés pequeno (\\|viés de A\\| ≤ {SMALL_BIAS_MW:.0f} MW, período inteiro)",
        "",
        f"Meses: {', '.join(res['small_bias']['months']) or 'nenhum'}. Ganho de CRPS de X contra A, juntos: {_pct(res['small_bias']['crps']) if res['small_bias']['months'] else 'n/a'}.",
        "",
        "| mês-alvo | n | viés A (MW) | viés X (MW) | ganho de CRPS X contra A |",
        "|---|---|---|---|---|",
        *[
            f"| {m} | {v['n']} | {v['bias_A']:+.0f} | {v['bias_X']:+.0f} | {100 * v['crps_gain_X_A']:+.2f} % |"
            for m, v in res["by_month"].items()
        ],
        "",
        "### Treino (2025, onde β e os cortes foram escolhidos; só descreve)",
        "",
        *_arms_table(res["train_2025"]["arms"]),
        "",
        *_vs_table(res["train_2025"]["vs"]),
        "",
        "### Holdout por bloco de 6 h-alvo (descritivo)",
        "",
        "| bloco | braço | P(y ≤ q50) | viés (MW) | CRPS |",
        "|---|---|---|---|---|",
        *[
            f"| {b} | {k} | {a['p_le']:.3f} | {a['bias']:+.0f} | {a['crps']:.1f} |"
            for b, arms in res["by_block_holdout"].items()
            for k, a in arms.items()
        ],
        "",
        "### Holdout com e sem corte na hora-alvo (corte > 1 % da capacidade; condiciona no resultado, só descreve)",
        "",
        "| recorte | braço | n | P(y ≤ q50) | viés (MW) | NMAE % cap | CRPS |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {lab} | {k} | {a['n']} | {a['p_le']:.3f} | {a['bias']:+.0f} | {a['nmae']:.3f} | {a['crps']:.1f} |"
            for lab, arms in res["by_cut_holdout"].items()
            for k, a in arms.items()
        ],
        "",
        f"Contra o `prog` do ONS no holdout ({res['prog_holdout']['n']} h com `prog`): NMAE A {res['prog_holdout']['nmae_A']:.2f} %, X {res['prog_holdout']['nmae_X']:.2f} %, `prog` {res['prog_holdout']['nmae_prog']:.2f} %.",
    ]
    return "\n".join(lines) + "\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prereg_sha() -> str:
    """sha256 of the doc's "## Pré-registro" section (up to the next "## "), trailing
    whitespace stripped."""
    body = DOC.read_text(encoding="utf-8")
    start = body.index("## Pré-registro")
    nxt = body.find("\n## ", start + 1)
    return hashlib.sha256(
        body[start : nxt if nxt > 0 else None].rstrip().encode()
    ).hexdigest()


def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "sha": run("rev-parse", "--short", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--", "scripts", "src", "config")),
    }


def write_doc(text: str) -> None:
    body = DOC.read_text(encoding="utf-8")
    cut = body.find("\n## Resultado\n")
    head = body if cut < 0 else body[: cut + 1]
    DOC.write_text(head.rstrip("\n") + "\n\n" + text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("train", "describe"), required=True)
    ap.add_argument("--recompute", action="store_true", help="refit S")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": git_state(),
    }
    d = load(recompute=args.recompute)
    if args.stage == "train":
        print(json.dumps(train(d), indent=1, default=float))
        return 0
    import ne_ifs_ens as ens

    delivered = {k: ens.deliver(r, d["world"].capacity) for k, r in raw_arms(d).items()}
    res = evaluate(delivered)
    info.update(
        load_end=[round(x, 2) for x in os.getloadavg()], sha=d["sha"], check=d["check"],
        frozen=frozen(), prereg_sha=prereg_sha(),
    )  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(
        json.dumps({"results": res, "info": info}, indent=1, default=str)
    )
    text = render(res, info)
    write_doc(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
