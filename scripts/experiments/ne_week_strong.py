#!/usr/bin/env python
"""H132 (docs/results/ne_week_strong.md): the NE solar week of H125 against a strong
reference with the weekday.

Pre-registered in e8e4f02 before this file existed. W = H125's W (cached walk-forward,
checked against the rebuilt frame); R = H57's per-hour linear quantile regression
(``strong_baseline.qr_walk_forward``, unchanged) on W's own features and rows, alpha
1e-3 primary, 1e-2 and 3e-2 sensitivity. Daily energy RMSE skill of W over R with a
7-day block CI and DM-HLN (horizon k), Holm m = 5 over k = 2..6. Offline only.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_week_strong.py [--workers 3] \\
        [--recompute]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ne_week as h125
import numpy as np
import pandas as pd
import strong_baseline as h57
from operational_d1 import (
    NWP_TRAIN_START,
    ONI_CACHE,
    TEST_START,
    WARMUP_START,
)
from plants_week import daily_table

from data.config import Settings
from data.plants import load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import WEEK_VERSIONS, load_nwp
from evaluation.metrics import rmse
from evaluation.significance import holm_adjust
from models.d1 import ClimatologyD1

DOC = Path("docs/results/ne_week_strong.md")
OUT_DIR = Path("data/processed/ne_week_strong")
TECH = "sol"
LEADS = h125.GATE_LEADS  # k = 2..6
ALPHA_PRIMARY = 1e-3
ALPHAS = (ALPHA_PRIMARY, 1e-2, 3e-2)
M_HOLM = len(LEADS)
ALPHA = 0.05


def check_cache(cached: pd.DataFrame, frame: pd.DataFrame, feats: list[str]) -> None:
    """The cached W rows (the walk-forward's test rows, issues from WARMUP_START) are
    the rebuilt frame's from that day on: same keys, y, features (NaN = NaN)."""
    keys = ["issue_date", "hour"]
    a = cached[[*keys, "y", *feats]].reset_index(drop=True)
    b = frame.loc[frame["issue_date"] >= WARMUP_START, [*keys, "y", *feats]]
    b = b.reset_index(drop=True)
    if len(a) != len(b) or not a[keys].equals(b[keys]):
        raise RuntimeError("W cache rows differ from the rebuilt frame")
    for c in ["y", *feats]:
        x, z = a[c].to_numpy(float), b[c].to_numpy(float)
        if not np.array_equal(x, z, equal_nan=True):
            raise RuntimeError(f"W cache column {c} differs from the rebuilt frame")


def daily_q50(raw: pd.DataFrame) -> pd.Series:
    """MWh per issue day from hourly q0.5; NaN unless the day has its 24 hours."""
    return raw.groupby("issue_date")["q0.5"].sum(min_count=24)


def survives(p_holm: float, skill: float, skill_vs_best: float) -> bool:
    """The pre-registered cell rule."""
    return skill > 0 and p_holm < ALPHA and skill_vs_best > 0


def _inputs(settings: Settings):
    plant = next(p for p in load_plants() if p.id == h125.POINT)
    nwp = {
        m: load_nwp(
            [plant.location],
            list(range(2024, 2027)),
            root=settings.raw_dir / "open_meteo" / f"{m}_week",
            versions=WEEK_VERSIONS,
            ahead_days=7,
            model=m,
        )
        for m in h125.MODELS
    }
    return nwp, fetch_oni(cache_path=ONI_CACHE)


def run_job(job: tuple[int, float, bool]) -> str:
    """One (k, alpha) walk-forward of R on H125's frame, cached. Returns the path."""
    k, alpha, recompute = job
    settings = Settings()
    nwp, oni = _inputs(settings)
    _, frame, feats, _ = h125.frames(settings, TECH, nwp, oni, k)
    cols = ["issue_date", "hour", "target_time", "y", "scale", *feats]
    blob = json.dumps(
        [feats, alpha, list(h57.TAUS), str(TEST_START), str(NWP_TRAIN_START)]
    )
    digest = hashlib.sha256(blob.encode())
    digest.update(pd.util.hash_pandas_object(frame[cols], index=False).to_numpy())
    path = OUT_DIR / f"{TECH}_d{k}_a{alpha:g}_{digest.hexdigest()[:12]}.parquet"
    if recompute or not path.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        h57.qr_walk_forward(
            frame, feats, alpha, first_month=TEST_START, train_start=NWP_TRAIN_START
        ).to_parquet(path)
    return str(path)


def _cell(daily: pd.DataFrame, fcst: str, ref: str, k: int) -> dict:
    """``h125.cell`` with ``fcst`` as the forecast scored against ``ref``."""
    return h125.cell(daily[["y", "target_date", ref]].assign(q50=daily[fcst]), ref, k)


def score(k: int, paths: dict[float, str], settings: Settings, nwp, oni) -> dict:
    gen, frame, feats, share = h125.frames(settings, TECH, nwp, oni, k)
    raws = {
        arm: pd.read_parquet(
            settings.processed_dir
            / f"operational_d1_preds_ne_week_{TECH}_d{k}_{arm}.parquet"
        )
        for arm in ("W", "B0")
    }
    w_raw = raws["W"]
    check_cache(w_raw, frame, feats)
    tz = frame["target_time"].dt.tz
    clim = ClimatologyD1().fit(
        frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
    )
    daily = daily_table(w_raw, clim.predict(w_raw)).rename(
        columns={"persist": "P1", "clim": "C"}
    )
    daily["P7"] = h125.p7_energy(gen, daily.index)
    daily["B0"] = daily_q50(raws["B0"]).reindex(daily.index)
    daily = daily[daily.index >= TEST_START]
    arms = {}
    for alpha, path in paths.items():
        name = f"R{alpha:g}"
        daily[name] = daily_q50(pd.read_parquet(path)).reindex(daily.index)
        if daily[name].isna().any():
            raise RuntimeError(f"D+{k}: {name} misses days that W has")
        arms[name] = alpha
    y = daily["y"].to_numpy()
    res: dict = {
        "n_days": len(daily),
        "from": str(daily.index.min().date()),
        "to": str(daily.index.max().date()),
        "hole_share": share,
        "mean_mwh": float(y.mean()),
        "rmse": {a: float(rmse(y, daily[a].to_numpy())) for a in ["q50", *arms]},
        "mae": {a: float(np.mean(np.abs(y - daily[a]))) for a in ["q50", *arms]},
        "bias": {a: float(np.mean(daily[a] - y)) for a in ["q50", *arms]},
        "w_vs": {a: _cell(daily, "q50", a, k) for a in [*arms, "B0"]},
        "r_vs": {
            ref: _cell(daily, f"R{ALPHA_PRIMARY:g}", ref, k)
            for ref in ("P1", "P7", "C")
        },
    }
    best = min(arms, key=lambda a: res["rmse"][a])
    res["best"] = best
    return res


def run(workers: int, recompute: bool) -> dict:
    jobs = [(k, a, recompute) for k in LEADS for a in ALPHAS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        paths = dict(zip(jobs, pool.map(run_job, jobs), strict=True))
    settings = Settings()
    nwp, oni = _inputs(settings)
    out = {
        k: score(k, {a: paths[k, a, recompute] for a in ALPHAS}, settings, nwp, oni)
        for k in LEADS
    }
    primary = f"R{ALPHA_PRIMARY:g}"
    adjusted = holm_adjust([out[k]["w_vs"][primary]["p"] for k in LEADS], m=M_HOLM)
    for k, p in zip(LEADS, adjusted, strict=True):
        c = out[k]
        c["p_holm"] = float(p)
        c["survives"] = survives(
            float(p), c["w_vs"][primary]["skill"], c["w_vs"][c["best"]]["skill"]
        )
    return out


def render(out: dict, load: tuple) -> str:
    pct, num = h125._pct, h125._num
    ci = lambda r: f"{pct(r['skill'])} [{pct(r['lo'])}; {pct(r['hi'])}]"  # noqa: E731
    p3 = lambda p: f"{p:.3g}".replace(".", ",")  # noqa: E731
    primary = f"R{ALPHA_PRIMARY:g}"
    lines = [
        "## Resultado",
        "",
        "Gerado por `scripts/experiments/ne_week_strong.py` (sem rede, "
        "`NEML_NWP_OFFLINE=1`). Solar do NE, energia diária em MWh; skill = "
        "1 − RMSE(W)/RMSE(ref), IC 95 % de bloco móvel de 7 dias; p = DM-HLN "
        "bilateral, `horizon = k`; p Holm com m = 5. W e B0 são os caches da H125; "
        f"R é a regressão quantílica linear por hora da H57 com as features de W. "
        f"Carga da máquina (1, 5, 15 min) no início {load[0]} e no fim {load[1]}.",
        "",
        "### Portão: W contra R",
        "",
        "| k | dias | RMSE W | RMSE R 1e-3 | skill × R 1e-3 [IC] | p | p Holm | "
        "skill × R 1e-2 [IC] | skill × R 3e-2 [IC] | melhor R | skill × melhor | "
        "célula |",
        "|" + "---|" * 12,
    ]
    valid = {}
    for k in LEADS:
        c = out[k]
        valid[k] = c["survives"]
        lines.append(
            f"| {k} | {c['n_days']} | {num(c['rmse']['q50'])} | "
            f"{num(c['rmse'][primary])} | {ci(c['w_vs'][primary])} | "
            f"{p3(c['w_vs'][primary]['p'])} | {p3(c['p_holm'])} | "
            f"{ci(c['w_vs']['R0.01'])} | {ci(c['w_vs']['R0.03'])} | "
            f"{c['best'].removeprefix('R').replace('.', ',')} | "
            f"{pct(c['w_vs'][c['best']]['skill'])} | "
            f"{'sobrevive' if c['survives'] else 'não sobrevive'} |"
        )
    leads = h125.product_leads(valid)
    span = f"D+2..D+{leads[-1]}" if leads else "nenhuma antecedência"
    lines += [
        "",
        f"A vitória da H125 sobrevive à referência forte em: **{span}**.",
        f"Dias de emissão {out[2]['from']} a {out[6]['to']} (k = 6).",
        "",
        "### Descritivos",
        "",
        "| k | MAE W | MAE R 1e-3 | viés W | viés R 1e-3 | W × B0 [IC] (p) | "
        "R 1e-3 × P1 [IC] | R 1e-3 × P7 [IC] | R 1e-3 × C [IC] |",
        "|" + "---|" * 9,
    ]
    for k in LEADS:
        c = out[k]
        b0 = c["w_vs"]["B0"]
        lines.append(
            f"| {k} | {num(c['mae']['q50'])} | {num(c['mae'][primary])} | "
            f"{num(c['bias']['q50'])} | {num(c['bias'][primary])} | "
            f"{ci(b0)} ({p3(b0['p'])}) | "
            + " | ".join(ci(c["r_vs"][r]) for r in ("P1", "P7", "C"))
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    start = tuple(round(x, 2) for x in os.getloadavg())
    out = run(args.workers, args.recompute)
    end = tuple(round(x, 2) for x in os.getloadavg())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=1, default=str))
    text = render(out, (list(start), list(end)))
    h57.write_doc(text, doc=DOC)
    print(text)


if __name__ == "__main__":
    main()
