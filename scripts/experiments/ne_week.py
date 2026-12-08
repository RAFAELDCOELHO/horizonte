#!/usr/bin/env python
"""H125 (docs/results/ne_week.md): the NE aggregate week (D+2..D+6) retrospective.

Pre-registered in 7d4587d before this file existed. Per series (eol, sol) and lead k:
W = production LightGBM on ``build_d1_frame(lead_days=k)`` with BASE_FEATURES + GFS and
IFS at the only offline week point (``cacimbas``, ``<model>_week`` cache, versions
(k, k+1)); B0 = same rows, BASE_FEATURES only. Daily energy (sum of the 24 hourly q0.5)
against P1 (D-1 energy), P7 (mean of D-7..D-1) and C (``ClimatologyD1``); DM-HLN with
Holm m = 30 over k = 2..6 x 2 series x 3 references. Offline only.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_week.py [--recompute]
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from operational_d1 import (
    BASE_FEATURES,
    MAX_DROPPED_SHARE,
    NWP_TRAIN_START,
    ONI_CACHE,
    TEST_START,
    cached_walk_forward,
    load_generation,
)
from plants_week import band_coverage, daily_table

from data.config import Settings
from data.merge import TECH_SITES
from data.operational import (
    NWP_FEATURE_PREFIX,
    NwpSpec,
    assert_point_in_time,
    build_d1_frame,
    clearsky_ghi,
)
from data.plants import load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import WEEK_VERSIONS, load_nwp
from evaluation.metrics import rmse
from evaluation.significance import dm_test, holm_adjust
from models.d1 import ClimatologyD1, block_bootstrap_skill

DOC = Path("docs/results/ne_week.md")
POINT = "cacimbas"
MODELS = ("gfs_global", "ecmwf_ifs025")  # ICON out: its version 7 is all null
LEADS = range(1, 7)  # k = 1 descriptive only
GATE_LEADS = range(2, 7)
REFS = ("P1", "P7", "C")
DESCRIPTIVE = ("B0", "S7")  # S7 added after the first run (post-hoc)
DEV_END = pd.Timestamp("2026-10-12")  # last issue day of the development window
M_HOLM = 2 * len(GATE_LEADS) * len(REFS)
ALPHA = 0.05


def _daily_energy(gen: pd.Series) -> pd.Series:
    """MWh per local day; NaN unless the day has its 24 hours."""
    hourly = gen.copy()
    hourly.index = pd.DatetimeIndex(hourly.index).tz_localize(None)
    daily = hourly.resample("D").sum(min_count=24)
    return daily.where(hourly.resample("D").count() == 24)


def p7_energy(gen: pd.Series, issue_dates: pd.Index) -> pd.Series:
    """Mean daily energy (MWh) of D-7..D-1 for each issue day D; NaN unless all seven
    days have 24 hours. Only days ending by D-1 23:00 are read (no look-ahead)."""
    mean7 = _daily_energy(gen).rolling(7, min_periods=7).mean()  # t-6..t at label t
    issue = pd.DatetimeIndex(issue_dates).normalize()
    return pd.Series(
        mean7.reindex(issue - pd.Timedelta(days=1)).to_numpy(), index=issue_dates
    )


def s7_energy(gen: pd.Series, issue_dates: pd.Index, lead: int) -> pd.Series:
    """POST-HOC, descriptive only (not pre-registered): the energy of the same weekday
    one week before the target, day D+lead-7 (<= D-1 for lead <= 6)."""
    if not 1 <= lead <= 6:
        raise ValueError("D+lead-7 must end by D-1 23:00")
    issue = pd.DatetimeIndex(issue_dates).normalize()
    day = issue + pd.Timedelta(days=lead - 7)
    return pd.Series(_daily_energy(gen).reindex(day).to_numpy(), index=issue_dates)


def product_leads(valid: dict[int, bool]) -> list[int]:
    """Leads 2..K with every cell from 2 to K valid (contiguous from D+2)."""
    out = []
    for k in sorted(valid):
        if not valid[k]:
            break
        out.append(k)
    return out


def frames(
    settings: Settings,
    tech: str,
    nwp: dict[str, pd.DataFrame],
    oni,
    k: int,
    specs: Sequence[NwpSpec] = (),  # H139: the regional point indices
):
    gen = load_generation(settings, tech)
    first = gen.index.min().tz_localize(None).normalize() + pd.Timedelta(days=8)
    last = gen.index.max().tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(first, last, freq="D")
    grid = pd.date_range(
        gen.index.min(), gen.index.max() + pd.Timedelta(days=8), freq="1h"
    )
    frame, prov = build_d1_frame(
        gen,
        days,
        clearsky=clearsky_ghi(TECH_SITES[tech], grid),
        oni=oni,
        nwp=nwp[MODELS[0]],
        nwp_sites=(POINT,),
        lead_days=k,
        extra_nwp={m: nwp[m] for m in MODELS[1:]},
        nwp_specs=specs,
    )
    assert_point_in_time(frame, prov)
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    hole = ~frame[nwp_cols].notna().all(axis=1) & (
        frame["issue_date"] >= NWP_TRAIN_START
    )
    observed = frame["y"].notna() & (frame["issue_date"] >= NWP_TRAIN_START)
    share = float((hole & observed).sum() / observed.sum())
    if share > MAX_DROPPED_SHARE:
        raise RuntimeError(f"{tech} D+{k}: NWP holes in {share:.1%} of observed rows")
    frame = frame[~hole & (frame["issue_date"] <= DEV_END)]
    return gen, frame, [*BASE_FEATURES, *nwp_cols], share


def cell(daily: pd.DataFrame, ref: str, k: int) -> dict:
    rows = daily.dropna(subset=[ref])
    y, w, r = (rows[c].to_numpy() for c in ("y", "q50", ref))
    point, lo, hi = block_bootstrap_skill(y, w, r, rows["target_date"].to_numpy())
    dm = dm_test((y - w) ** 2, (y - r) ** 2, horizon=k)
    return {"n": len(rows), "skill": point, "lo": lo, "hi": hi, "p": dm.p_value}


def run(recompute: bool) -> dict:
    settings = Settings()
    plant = next(p for p in load_plants() if p.id == POINT)
    years = list(range(2024, 2027))
    nwp = {
        m: load_nwp(
            [plant.location],
            years,
            root=settings.raw_dir / "open_meteo" / f"{m}_week",
            versions=WEEK_VERSIONS,
            ahead_days=7,
            model=m,
        )
        for m in MODELS
    }
    oni = fetch_oni(cache_path=ONI_CACHE)
    out: dict = {}
    for tech in ("eol", "sol"):
        for k in LEADS:
            gen, frame, feats, share = frames(settings, tech, nwp, oni, k)
            raws = {
                arm: cached_walk_forward(
                    settings,
                    f"ne_week_{tech}_d{k}_{arm}",
                    frame,
                    f,
                    NWP_TRAIN_START,
                    recompute=recompute,
                )
                for arm, f in (("W", feats), ("B0", list(BASE_FEATURES)))
            }
            tz = frame["target_time"].dt.tz
            clim = ClimatologyD1().fit(
                frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
            )
            dailies = {
                arm: daily_table(raw, clim.predict(raw)) for arm, raw in raws.items()
            }
            daily = dailies["W"].rename(columns={"persist": "P1", "clim": "C"})
            daily["P7"] = p7_energy(gen, daily.index)
            daily["B0"] = dailies["B0"]["q50"].reindex(daily.index)
            daily["S7"] = s7_energy(gen, daily.index, k)
            daily = daily[daily.index >= TEST_START]
            y, w = daily["y"].to_numpy(), daily["q50"].to_numpy()
            out[tech, k] = {
                "hole_share": share,
                "n_days": len(daily),
                "from": daily.index.min(),
                "to": daily.index.max(),
                "mean_mwh": float(y.mean()),
                "rmse": float(rmse(y, w)),
                "mae": float(np.mean(np.abs(y - w))),
                "bias": float(np.mean(w - y)),
                "band_cover": float(band_coverage(dailies["W"], TEST_START)),
                "refs": {ref: cell(daily, ref, k) for ref in (*REFS, *DESCRIPTIVE)},
            }
            skills = {r: round(c["skill"], 3) for r, c in out[tech, k]["refs"].items()}
            print(tech, k, skills, flush=True)
    keys = [(t, k, r) for t in ("eol", "sol") for k in GATE_LEADS for r in REFS]
    adjusted = holm_adjust([out[t, k]["refs"][r]["p"] for t, k, r in keys], m=M_HOLM)
    for (t, k, r), p in zip(keys, adjusted, strict=True):
        out[t, k]["refs"][r]["p_holm"] = float(p)
    return out


def _pct(x: float) -> str:
    return f"{100 * x:+.2f} %".replace(".", ",")


def _num(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def render(out: dict) -> str:
    lines = ["## Resultado", ""]
    lines.append(
        "Gerado por `scripts/experiments/ne_week.py` (sem rede, `NEML_NWP_OFFLINE=1`). "
        "Energia diária em MWh; skill = 1 − RMSE(W)/RMSE(ref), IC 95 % de bloco móvel "
        "de 7 dias; p = DM-HLN bilateral, `horizon = k`; "
        "p Holm com m = 30 (só k = 2..6). "
        "k = 1 e as colunas B0 e S7 são descritivos. **S7 (a energia do mesmo dia "
        "da semana, D+k−7) é pós-hoc**: entrou depois da primeira execução, para "
        "explicar o ganho da solar, e não faz parte do portão."
    )
    for tech in ("eol", "sol"):
        lines += ["", f"### {'Eólica' if tech == 'eol' else 'Solar'} do NE", ""]
        lines.append(
            "| k | dias | energia média | RMSE W | MAE W | viés W | "
            "skill × P1 [IC] (p Holm) | skill × P7 [IC] (p Holm) | "
            "skill × C [IC] (p Holm) | "
            "W × B0 [IC] | skill × S7 [IC] (pós-hoc) | cobertura da faixa | célula |"
        )
        lines.append("|" + "---|" * 13)
        valid = {}
        for k in LEADS:
            c = out[tech, k]
            cells = []
            for ref in (*REFS, *DESCRIPTIVE):
                r = c["refs"][ref]
                txt = f"{_pct(r['skill'])} [{_pct(r['lo'])}; {_pct(r['hi'])}]"
                if ref in REFS and k in GATE_LEADS:
                    txt += f" ({r['p_holm']:.3g})".replace(".", ",")
                cells.append(txt)
            if k in GATE_LEADS:
                valid[k] = all(
                    c["refs"][r]["skill"] > 0 and c["refs"][r]["p_holm"] < ALPHA
                    for r in REFS
                )
                verdict = "vale" if valid[k] else "não vale"
            else:
                verdict = "descritivo"
            lines.append(
                f"| {k} | {c['n_days']} | {_num(c['mean_mwh'])} | {_num(c['rmse'])} | "
                f"{_num(c['mae'])} | {_num(c['bias'])} | "
                + " | ".join(cells)
                + f" | {_num(c['band_cover'], 3)} | {verdict} |"
            )
        leads = product_leads(valid)
        span = f"D+2..D+{leads[-1]}" if leads else "nenhuma antecedência"
        lines += ["", f"Produto pela regra do portão: **{span}**."]
        lines.append(
            f"Dias de emissão {out[tech, 2]['from']:%Y-%m-%d} a "
            f"{out[tech, 6]['to']:%Y-%m-%d} (k = 6); "
            "horas com buraco de NWP descartadas: "
            + ", ".join(
                f"k = {k}: {_pct(out[tech, k]['hole_share']).lstrip('+')}"
                for k in LEADS
            )
            + "."
        )
    return "\n".join(lines) + "\n"


def write_doc(section: str) -> None:
    text = DOC.read_text(encoding="utf-8")
    text = re.sub(r"\n## Resultado\n.*?(?=\n## (?!#)|\Z)", "", text, flags=re.S)
    marker = "\n## Leitura"
    if marker in text:
        head, tail = text.split(marker, 1)
        text = head.rstrip("\n") + "\n\n" + section + marker + tail
    else:
        text = text.rstrip("\n") + "\n\n" + section
    DOC.write_text(text, encoding="utf-8")


def main() -> None:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    write_doc(render(run(args.recompute)))


if __name__ == "__main__":
    main()
