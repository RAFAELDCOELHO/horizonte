#!/usr/bin/env python
"""NE against the ONS on equal terms: the target is the potential generation (H65).

H61 (``ons_compare_ne.py``) won against ``val_previsao`` only because that series is
the potential (no curtailment) and the realized has curtailment. Here the target is
``T = realized + curtailment`` and our q50 gets the curtailment back
(``ours_pot = ours + cut``), same protocol as H61 (7-day blocks, DM-HLN, descriptive
family). Imports H61; nothing there is edited. Pre-registration:
``docs/results/ons_potential_ne.md``.

    PYTHONPATH=src:scripts python scripts/experiments/ons_potential_ne.py
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import ons_compare_ne as h61
import pandas as pd

from data.sources import ons_curtailment as oc
from evaluation.significance import holm_adjust

OUT_DIR = Path("data/processed/ons_potential_ne")
RESULTS = OUT_DIR / "results.json"
CUT_FRAC = h61.CUT_FRAC
VARIANTS = ("ours_pot", "ours_pot_lag2")  # the descriptive family: x (eol, sol)
HOLM_M = 4
LAG = pd.Timedelta("48h")  # the cut of D-1 is public at D 13:00; target is D+1


def potential_frame(bt: pd.DataFrame, cut: pd.Series) -> pd.DataFrame:
    """``bt`` (hourly: ours, prev, y, ...) plus the cut and the potential variants.

    ``T = y + cut`` (realized potential); ``ours_pot = ours + cut`` (ex post cut,
    not deployable); ``ours_pot_lag2 = ours + cut(h - 48 h)`` (deployable). A
    missing cut stays NaN (the day drops out), never zero-filled.
    """
    c = cut.reindex(bt.index)
    lag = pd.Series(cut.reindex(bt.index - LAG).to_numpy(), index=bt.index)
    return bt.assign(
        cut=c,
        T=bt["y"] + c,
        ours_pot=bt["ours"] + c,
        ours_pot_lag2=bt["ours"] + lag,
    )


def pair(f: pd.DataFrame, cand: str) -> pd.DataFrame:
    """The frame ``h61.compare`` expects: target ``y``, candidate ``ours``, ``prev``."""
    return pd.DataFrame({"y": f["T"], "ours": f[cand], "prev": f["prev"]})


def h61_pair(f: pd.DataFrame) -> pd.DataFrame:
    """The H61 comparison on the realized ``y`` (no cut added), same days and hours."""
    return pd.DataFrame({"y": f["y"], "ours": f["ours"], "prev": f["prev"]})


def identity_gap(f: pd.DataFrame) -> float:
    """|RMSE(ours_pot vs T) - RMSE(ours vs y)| in MW (0 by algebra)."""
    a = np.sqrt(((f["ours_pot"] - f["T"]) ** 2).mean())
    b = np.sqrt(((f["ours"] - f["y"]) ** 2).mean())
    return float(abs(a - b))


def scope_ratio(gen_mw: pd.Series, y: pd.Series) -> float:
    """Curtailment-file generation over the ONS hourly one (common hours)."""
    j = gen_mw.rename("g").to_frame().join(y.rename("y"), how="inner").dropna()
    return float(j["g"].sum() / j["y"].sum())


def cut_windows(f: pd.DataFrame, frac: pd.Series) -> dict[str, pd.DataFrame]:
    """Hours without (<= 1 %) and with (> 1 %) curtailment, the H61 mask: an hour
    with no fraction (solar night, potential 0) is in neither."""
    fr = frac.reindex(f.index)
    return {"sem_corte": f[fr <= CUT_FRAC], "com_corte": f[fr > CUT_FRAC]}


def _block(f: pd.DataFrame, frac: pd.Series) -> dict:
    out: dict = {}
    for cand in ("ours_pot", "ours_pot_lag2", "ours"):
        p = pair(f, cand)
        out[cand] = {
            "todo": h61.compare(p, "prev"),
            **{
                k: h61.compare(w, "prev")
                for k, w in h61.windows(p).items()
                if k != "todo"
            },
        }
        for k, w in cut_windows(p, frac).items():
            out[cand][k] = h61.compare(w, "prev")
    return out


def evaluate() -> dict:
    mapping = pd.read_csv(h61.OUT_DIR / "mapping.csv", dtype=str)
    days = h61.read_days(h61.FIRST_XPREV, date.today() + timedelta(days=2))
    real = h61.realized()
    months = pd.period_range("2024-02", "2026-10", freq="M")
    res: dict = {"tech": {}}
    p_dm: dict[str, float] = {}
    for tip in ("eol", "sol"):
        series, y = h61.ne_series(days, mapping, tip), real[f"y_{tip}"]
        hourly = oc.load_hourly(tip, h61.CUT_ROOT, months)
        bt = h61.backtest_frame(tip, series, y)
        f = potential_frame(bt, hourly["cut_mw"])
        f = h61.complete_days(f, ["ours", "prev", "y", "cut", "ours_pot_lag2"])
        frac = hourly["cut_frac"]
        entry: dict = {
            "n_dias": int(f.index.strftime("%Y-%m-%d").nunique()),
            "identidade_gap_mw": identity_gap(f),
            "razao_escopo_gen_corte_sobre_ons": scope_ratio(hourly["gen_mw"], y),
            "medias_mw": {
                c: h61._r(f[c].mean())
                for c in ("y", "cut", "T", "ours", "ours_pot", "prev")
            },
            "viés_vs_T_mw": {
                c: h61._r((f[c] - f["T"]).mean())
                for c in ("ours", "ours_pot", "ours_pot_lag2", "prev")
            },
            "horas_com_corte_pct": h61._r(
                100 * (frac.reindex(f.index) > CUT_FRAC).mean(), 1
            ),
        }
        entry["comparacoes"] = _block(f, frac)
        h = h61_pair(f)
        entry["reproducao_h61_sobre_y"] = {
            "todo": h61.compare(h, "prev"),
            "sem_corte": h61.compare(cut_windows(h, frac)["sem_corte"], "prev"),
        }
        for cand in VARIANTS:
            p_dm[f"{tip}_{cand}"] = entry["comparacoes"][cand]["todo"]["dm_hln_p"]
        res["tech"][tip] = entry
    keys = list(p_dm)
    adj = holm_adjust([p_dm[k] for k in keys], m=HOLM_M)
    res["p_dm_hln"] = {k: float(p_dm[k]) for k in keys}
    res["p_dm_hln_holm_m4"] = {k: float(a) for k, a in zip(keys, adj, strict=True)}
    res["ao_vivo"] = "nao avaliavel: corte so ate 2026-10-12 23:00"
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = evaluate()
    RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
