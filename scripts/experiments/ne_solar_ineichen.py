#!/usr/bin/env python
"""H113a: the NE solar with the Ineichen-Linke clear sky per site and the forecast
clearness index per NWP and site as extra FEATURES (target, model and delivery as in
production), against a within-month placebo.

Pre-registered in ``docs/results/ne_solar_ineichen.md`` (section "Pré-registro", sha256
``d0c40239e04a...98ca6e0``, commit aece219, before any code). Development data only.

* K = P + ``ine_cs_<site>`` (pvlib Ineichen, Linke turbidity from pvlib's bundled monthly
  climatology, at the middle of the target hour) + ``ine_kt_<nwp>_<site>`` =
  ``nwp_[tag_]shortwave_radiation_next_<site> / max(ine_cs_<site>, 50)`` (the primary);
* Kp = K with the 12 columns shuffled between issue days of each calendar month
  (``sol_twostage.placebo_days``, seed 0; H90's rule);
* Kh = P + the same 9 ratios over the per-site Haurwitz (descriptive).

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_solar_ineichen.py --stage describe

Nothing in ``src/`` changes.
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ne_solar_kt as kt
import numpy as np
import pandas as pd
from algo_gate import WINDOW, jsonable, num, pct, pt, write_result, yes
from ne_solar_cut import guard
from ne_solar_obs import _dpp, _pp
from sol_twostage import placebo_days

from data.contracts import FORTALEZA_TZ
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES

logger = logging.getLogger("ne_solar_ineichen")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_ineichen.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_ineichen"
PREREG_SHA = "d0c40239e04a"
SERIES = "ne_sol"

SITES = TECH_SITES["sol"]
NWPS = {"gfs": "", "ifs": "ifs_", "icon": "icon_"}  # name -> production column tag
G0 = 50.0  # W/m2, the floor of H95 (fixed in the registration)
CS_COLS = [f"ine_cs_{s}" for s in SITES]
KT_COLS = [f"ine_kt_{m}_{s}" for m in NWPS for s in SITES]
NEW_COLS = [*CS_COLS, *KT_COLS]
HAU_COLS = [f"hau_kt_{m}_{s}" for m in NWPS for s in SITES]
ARMS = ("P", "K", "Kp", "Kh")
PAIRS = {
    "K vs P": ("K", "P"),
    "K vs Kp": ("K", "Kp"),
    "Kp vs P": ("Kp", "P"),
    "Kh vs P": ("Kh", "P"),
    "K vs Kh": ("K", "Kh"),
}
STD_METHODS = ("P", "K", "Kp", "Kh")
STD_PAIRS = [("K", "P"), ("K", "prog"), ("P", "prog"), ("K", "Kh")]
COVER = (0.78, 0.82)  # 0.80 +- 0.02
PIT_SLACK = 0.01


# --------------------------------------------------------------------------- #
# Columns and arms (pure; tests/experiments/test_ne_solar_ineichen.py)
# --------------------------------------------------------------------------- #


def nwp_col(nwp: str, site: str) -> str:
    """The production column of the NWP mean over the target hour ``[t, t+1)``."""
    return f"nwp_{NWPS[nwp]}shortwave_radiation_next_{site}"


def site_clearsky(target_time: Any, site: str, model: str) -> np.ndarray:
    """Clear-sky GHI (W/m2) of ``site`` at the middle of each target hour, pvlib's
    ``Location(lat, lon).get_clearsky`` with its defaults (Ineichen: Linke turbidity of
    the bundled climatology, the site altitude of the bundled map). Computed once per
    distinct instant."""
    import pvlib

    loc = next(x for x in NE_LOCATIONS if x.location_id == site)
    tt = pd.DatetimeIndex(target_time)
    if tt.tz is None:
        raise ValueError("target_time must be UTC-3 aware")
    uniq = tt.unique()
    place = pvlib.location.Location(loc.latitude, loc.longitude)
    mid = uniq + pd.Timedelta(minutes=30)
    ghi = place.get_clearsky(mid, model=model)["ghi"].to_numpy(float)
    return ghi[uniq.get_indexer(tt)]


def ratio(nwp: Any, clearsky: Any, g0: float = G0) -> np.ndarray:
    """``nwp / max(clearsky, g0)``: no clipping, no filling."""
    return np.asarray(nwp, float) / np.maximum(np.asarray(clearsky, float), g0)


def ineichen_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """K's 12 columns, on the frame's index."""
    out = pd.DataFrame(index=frame.index)
    for s in SITES:
        out[f"ine_cs_{s}"] = site_clearsky(frame["target_time"], s, "ineichen")
    for m in NWPS:
        for s in SITES:
            out[f"ine_kt_{m}_{s}"] = ratio(frame[nwp_col(m, s)], out[f"ine_cs_{s}"])
    return out


def haurwitz_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Kh's 9 ratios over the per-site Haurwitz (production's model, site by site)."""
    cs = {s: site_clearsky(frame["target_time"], s, "haurwitz") for s in SITES}
    return pd.DataFrame(
        {
            f"hau_kt_{m}_{s}": ratio(frame[nwp_col(m, s)], cs[s])
            for m in NWPS
            for s in SITES
        },
        index=frame.index,
    )


def check_no_overlap(feats: Sequence[str]) -> None:
    """Production's features must not already carry one of the new columns."""
    clash = sorted(set(feats) & {*NEW_COLS, *HAU_COLS})
    if clash:
        raise SystemExit(f"production already has the new columns: {clash}")


def frames(
    frame: pd.DataFrame, arms: Sequence[str] = ARMS[1:]
) -> dict[str, pd.DataFrame]:
    """Each arm's frame: production's rows, order and index with the extra columns."""
    out: dict[str, pd.DataFrame] = {}
    if "K" in arms or "Kp" in arms:
        k = pd.concat([frame, ineichen_columns(frame)], axis=1)
        if "K" in arms:
            out["K"] = k
        if "Kp" in arms:
            out["Kp"] = placebo_days(k, NEW_COLS)
    if "Kh" in arms:
        out["Kh"] = pd.concat([frame, haurwitz_columns(frame)], axis=1)
    for name, f in out.items():
        if len(f) != len(frame) or not f.index.equals(frame.index):
            raise ValueError(
                f"{name}: the join changed the rows of the production frame"
            )
    return out


def feats(base: Sequence[str], arm: str) -> list[str]:
    extra = {"P": [], "K": NEW_COLS, "Kp": NEW_COLS, "Kh": HAU_COLS}[arm]
    return [*base, *extra]


def run_arms(
    frame: pd.DataFrame, base: Sequence[str], arms: Sequence[str] = ARMS
) -> dict[str, Any]:
    """Raw walk-forward of every arm (``ne_solar_kt.walk_forward_arm`` without a factor,
    which is ``operational_d1.walk_forward`` bit for bit)."""
    fr = frames(frame, [a for a in arms if a != "P"])
    raws: dict[str, pd.DataFrame] = {}
    for a in arms:
        logger.info("arm %s", a)
        raws[a] = kt.walk_forward_arm(frame if a == "P" else fr[a], feats(base, a))
    return {"frames": fr, "raw": raws}


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def gate(r: dict[str, Any]) -> dict[str, Any]:
    """G113, one cell; ``family``: it holds and K beats P in the 2026 cut with CI > 0
    in CRPS and RMSE."""
    c, a = r["cmp"]["K vs P"], r["arms"]
    items = {
        "1_vs_P": c["crps_1"][1] > 0,
        "2_placebo": r["cmp"]["K vs Kp"]["crps_1"][1] > 0,
        "3_2026": c["crps95_2026"][0] >= 0,
        "4_rmse": c["rmse"][0] >= 0,
        "5_calib": COVER[0] <= a["K"]["cover"] <= COVER[1]
        and a["K"]["pit_dev"] <= a["P"]["pit_dev"] + PIT_SLACK,
        "6_equality": bool(r["equality"]["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0),
        "label": "candidata" if holds else "descritiva",
    }


def standard(rows: pd.DataFrame, q50: dict[str, np.ndarray]) -> dict:
    """NMAE / NRMSE % of the SIGA capacity at the time, the arms and the ONS on the
    scored sun hours (``standard_metrics``), all, with cut and without cut."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons("sol")
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], "sol"),
            **{k: q50[k] for k in STD_METHODS},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*STD_METHODS, "prev", "prog"]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, np.nan, pairs=STD_PAIRS)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=STD_PAIRS)
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(frame: pd.DataFrame, fs: list[str]) -> dict[str, Any]:
    """Gain share of the 12 columns in K's last monthly fit (``fit_month_model``)."""
    from operational_d1 import NWP_TRAIN_START, fit_month_model

    last = frame["issue_date"].max().to_period("M").to_timestamp()
    model = fit_month_model(frame, fs, NWP_TRAIN_START, last)
    gain = np.zeros(len(fs))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(fs, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(fs),
        "total": float(sum(share[c] for c in NEW_COLS)),
        "share": {c: share[c] for c in NEW_COLS},
        "rank": {c: 1 + ranked.index(c) for c in NEW_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def column_summary(k: pd.DataFrame) -> dict[str, Any]:
    """Inputs check on the scored window's sun hours (not a skill number): the Ineichen
    over the production Haurwitz mean, and the finite share of the new columns from the
    NWP archive start (the rows production trains on) and in the window."""
    from operational_d1 import NWP_TRAIN_START

    win = k[(k["issue_date"] >= WINDOW[0]) & (k["issue_date"] <= WINDOW[1])]
    sun = win[win["clearsky_ghi"] > 0]
    ine = sun[CS_COLS].mean(axis=1)
    nwp = k[k["issue_date"] >= NWP_TRAIN_START]
    return {
        "finite": float(np.isfinite(nwp[NEW_COLS].to_numpy(float)).mean()),
        "finite_window": float(np.isfinite(win[NEW_COLS].to_numpy(float)).mean()),
        "ine_over_hau_median": float((ine / sun["clearsky_ghi"]).median()),
        "ine_cs_max": float(sun[CS_COLS].to_numpy().max()),
    }


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def provenance() -> dict[str, Any]:
    import lightgbm
    import pvlib

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    data = Path(pvlib.__file__).parent / "data"
    script = str(Path(__file__).resolve().relative_to(ROOT))
    return {
        "git_head": git("rev-parse", "HEAD"),
        "script_dirty": bool(git("status", "--porcelain", "--", script)),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pvlib": pvlib.__version__,
        "pvlib_h5": {
            f: hashlib.sha256((data / f).read_bytes()).hexdigest()
            for f in ("LinkeTurbidities.h5", "Altitude.h5")
        },
        "altitude_m": {
            s: float(pvlib.location.Location(loc.latitude, loc.longitude).altitude)
            for s in SITES
            for loc in NE_LOCATIONS
            if loc.location_id == s
        },
        "g0": G0,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def run() -> dict[str, Any]:
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    load = {"start": os.getloadavg()}
    world = ne_world("sol")
    frame, base = world["frame"], world["feats"]
    check_no_overlap(base)
    snapshot = frame.copy()
    out = run_arms(frame, base, ("P",))
    eq = equality_ne(out["raw"]["P"], "sol")
    logger.info("equality %s", eq)
    if not eq["ok"]:
        raise SystemExit(f"P does not reproduce the production cache: {eq}")
    rest = run_arms(frame, base, ARMS[1:])
    raws = {**out["raw"], **rest["raw"]}
    load["end"] = os.getloadavg()
    if not frame.equals(snapshot):
        raise RuntimeError("the production frame changed during the study")
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
        assert r["y"].equals(raws["P"]["y"]), k
    delivered = {k: deliver_ne(raws[k], world["capacity"], "sol") for k in ARMS}
    spec = next(s for s in specs() if s.id == SERIES)
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    w = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in ARMS}
    cmp = {k: kt.compare(d[a], d[b]) for k, (a, b) in PAIRS.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *kt.Q]].to_parquet(OUT_DIR / f"raw_{k}.parquet")
        np.save(OUT_DIR / f"dense_{k}.npy", grids[k])
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": len(base),
        "equality": eq,
        "arms": {
            n: {
                k: v
                for k, v in a.items()
                if k
                in ("crps", "rmse", "p_le", "cover", "cover_grid", "width", "pit_dev")
            }
            for n, a in d.items()
        },
        "cmp": cmp,
        "importance": importance(rest["frames"]["K"], feats(base, "K")),
        "columns": column_summary(rest["frames"]["K"]),
        "load": load,
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in ARMS}),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_vs_P": "1 K contra P com IC 95 % > 0",
    "2_placebo": "2 K contra Kp (placebo do mês) com IC 95 % > 0",
    "3_2026": "3 item 6: ganho de K contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE do q50 de K contra P ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01",
    "6_equality": "6 P bit a bit com o cache",
}


def render(r: dict[str, Any], g: dict[str, Any], prov: dict, today: str) -> str:
    e, imp, col = r["equality"], r["importance"], r["columns"]
    alt = ", ".join(f"{s} {v:.0f} m" for s, v in prov["altitude_m"].items())
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_solar_ineichen.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se K vira candidata a sombra (portão G113), "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro "
        "(`tests/experiments/test_ne_solar_ineichen.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, "
        "antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.",
        "",
        "### Insumos e verificações",
        "",
        f"- pvlib {prov['pvlib']}, `LinkeTurbidities.h5` sha256 `{prov['pvlib_h5']['LinkeTurbidities.h5'][:12]}…`, `Altitude.h5` sha256 `{prov['pvlib_h5']['Altitude.h5'][:12]}…`; altitude dos sítios {alt}; piso g0 = {prov['g0']:.0f} W/m².",
        f"- As 12 colunas: {100 * col['finite']:.2f} % finitas desde o início do arquivo de NWP (2024-03-01, as linhas do treino) e {100 * col['finite_window']:.2f} % na janela; nas horas de sol da janela, a mediana do Ineichen médio dos sítios sobre o Haurwitz de produção é {num(col['ine_over_hau_median'])}, o máximo do Ineichen {col['ine_cs_max']:.0f} W/m².",
        f"- P contra o cache de produção: {e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e} → {'reproduz' if e['ok'] else 'NÃO reproduz'}. Nenhuma coluna nova já estava em P.",
        f"- {r['n_rows']} horas pontuadas (`clearsky_ghi` > 0) em {r['n_days']} dias de emissão; {r['n_feats']} features em P, {r['n_feats'] + 12} em K e Kp, {r['n_feats'] + 9} em Kh.",
        f"- Proveniência: código `{prov['git_head'][:12]}` (script sem alteração local: {yes(not prov['script_dirty'])}), lightgbm {prov['lightgbm']}, pandas {prov['pandas']}, numpy {prov['numpy']}, `OMP_NUM_THREADS` = {prov['omp_threads']}.",
        f"- Carga média (1, 5, 15 min) no início {', '.join(f'{x:.1f}' for x in r['load']['start'])} e no fim {', '.join(f'{x:.1f}' for x in r['load']['end'])}.",
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
        "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in ARMS:
        a = r["arms"][n]
        out.append(
            f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
        )
    out += [
        "",
        "| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 (IC 95 %) | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |",
        "|---|---|---|---|---|---|",
    ]
    for label, c in r["cmp"].items():
        out.append(
            f"| {label} | {pct(c['crps_1'])} | {pct(c['rmse'])} | {pct(c['crps95_2025'])} | {pct(c['crps95_2026'])} | {pct(c['rmse_2026'])} |"
        )
    out += ["", "### Portão G113", ""]
    out += [f"- {label}: {yes(g['items'][k])}" for k, label in NAMES.items()]
    out += [
        "",
        f"**Resultado de G113:** **{yes(g['holds'])}** → {'candidata a sombra `sol_ineichen` (rótulo máximo; declarar é decisão do Tier 1)' if g['holds'] else 'descritiva'}. Nada é declarado por este estudo.",
        "",
        f"<!-- G113 {json.dumps(jsonable(g), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a produção, P)",
        "",
        f"Recorte 2026-01-01..2026-10-12: K contra P CRPS {pct(r['cmp']['K vs P']['crps95_2026'])}, RMSE {pct(r['cmp']['K vs P']['rmse_2026'])}. Entraria na família: {'sim' if g['family'] else 'não'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.",
        "",
        "| horas | dias | métrica | P | K | Kp | Kh | ONS prev | ONS prog | K − P | K − prog | P − prog | K − Kh |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = r["standard"]
    for state, name in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = st[state]
        if not b:
            continue
        for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
            cells = [_pp(b, m, k) for m in (*STD_METHODS, "prev", "prog")]
            diffs = [_dpp(b, f"{a}-{c}", k) for a, c in STD_PAIRS]
            out.append(
                f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells + diffs) + " |"
            )
    hs = st["horas"]
    top = ", ".join(f"`{c}` {100 * s:.1f} %" for c, s in imp["top"])
    cols = ", ".join(
        f"`{c}` {100 * imp['share'][c]:.1f} % ({imp['rank'][c]}ª)" for c in NEW_COLS
    )
    out += [
        "",
        f"Horas por estado de corte: com {hs['com']}, sem {hs['sem']}, sem dado {hs['desconhecido']}.",
        "",
        "### Descritivas (não decidem)",
        "",
        f"Importância (ganho, três quantis) no último ajuste de K (mês {imp['month']}, {imp['n']} colunas): as 12 novas somam {100 * imp['total']:.1f} %; {cols}. As oito maiores: {top}.",
        "",
        f"Ganho pontual de K contra P por ano: 2025 {pt(r['cmp']['K vs P']['crps95_2025'][0])}, 2026 {pt(r['cmp']['K vs P']['crps95_2026'][0])}.",
        "",
    ]
    return "\n".join(out)


def describe() -> int:
    guard()
    prov = provenance()
    r = run()
    g = gate(r)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": r, "gate": g, "provenance": prov}),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(r, g, prov, pd.Timestamp.now(FORTALEZA_TZ).date().isoformat()),
    )
    logger.info("G113: %s", g)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
