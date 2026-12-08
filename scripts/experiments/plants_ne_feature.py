#!/usr/bin/env python
"""H114a: the plants (Cacimbas; Malhadinha the control) with the NE wind forecast of
the same issue (q0.1/q0.5/q0.9 of the target hour / NE wind capacity) in the LightGBM.

Pre-registered in ``docs/results/plants_ne_feature.md`` (section "Pré-registro", sha256
``0a376d58a7b4...b26dbe``, commit 0e94647, before any code). Development data only: the
gate G114 decides whether the variant becomes a shadow candidate, never a promotion.

* the NE columns are the raw quantiles of production's NE wind LightGBM walk-forward
  (``operational_d1_preds_eol_b_mnwp.parquet``, monthly refit, out of sample) of the
  same issue day and hour, over the ANEEL SIGA NE wind capacity of the issue day; never
  the NE realised;
* dilution (H86/H99/H106/H110), decided before: the columns go only into the LightGBM,
  the production mixture is unchanged (w = 0.8), no weight is chosen on data and there
  is no step after the mixture; the delivered output is the primary, the LightGBM alone
  descriptive;
* arms: P = production, N = P + the 3 NE columns, Np = N with the columns of another
  issue day of the same month (``placebo_days``); descriptive P_L, N_L, Np_L.

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/plants_ne_feature.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import plants_d1
import plants_ens_mos as h99
import plants_ifs_ens as h86
import plants_obs_wind as pw
import plants_points as h106
from algo_gate import jsonable, write_result
from sol_twostage import placebo_days

logger = logging.getLogger("plants_ne_feature")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_ne_feature.md"
OUT_DIR = ROOT / "data" / "processed" / "plants_ne_feature"
NE_CACHE = ROOT / "data" / "processed" / "operational_d1_preds_eol_b_mnwp.parquet"
PREREG_SHA = "0a376d58a7b4"

PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = "cacimbas", "malhadinha"
WINDOW = pw.WINDOW
NE_Q = {"ne_q10": "q0.1", "ne_q50": "q0.5", "ne_q90": "q0.9"}
NE_COLS = list(NE_Q)
W_PROD = h99.W_PROD
COVER = (0.77, 0.83)
CONTROL_LO = -0.005
NAN_MAX = 0.03
COMPARISONS = {
    "N vs P": ("N", "P"),
    "N vs Np": ("N", "Np"),
    "Np vs P": ("Np", "P"),
    "N_L vs P_L": ("N_L", "P_L"),
    "N_L vs Np_L": ("N_L", "Np_L"),
}
STD_METHODS = ("P", "N", "Np", "prev", "prog")
STD_PAIRS = [("N", "P"), ("N", "prev"), ("N", "prog"), ("P", "prog")]


# --------------------------------------------------------------------------- #
# The NE columns
# --------------------------------------------------------------------------- #


def siga_eol(issue_date: pd.Series) -> np.ndarray:
    """ANEEL SIGA NE wind capacity (MW) in operation on the issue day."""
    import standard_metrics as sm

    return sm.siga_capacity(issue_date, "eol")


def ne_columns(
    ne: pd.DataFrame, capacity: Callable[[pd.Series], np.ndarray] = siga_eol
) -> pd.DataFrame:
    """``(issue_date, hour, target_time, *NE_COLS)``: each NE row's q0.1/q0.5/q0.9 over
    the NE capacity of its own issue day (nothing crosses issue days)."""
    if ne.duplicated(["issue_date", "hour"]).any():
        raise ValueError("duplicated (issue_date, hour) in the NE forecasts")
    cap = np.asarray(capacity(ne["issue_date"]), float)
    if not (np.isfinite(cap) & (cap > 0)).all():
        raise ValueError("NE capacity missing or not positive")
    out = ne[["issue_date", "hour", "target_time"]].copy()
    for c, q in NE_Q.items():
        out[c] = ne[q].to_numpy(float) / cap
    return out.reset_index(drop=True)


def attach(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    """The production frame (its rows, unchanged) with the NE columns of the same
    (issue day, hour); a missing NE row stays NaN; a joined NE row whose target time is
    not the plant row's stops the study."""
    got = frame[["issue_date", "hour", "target_time"]].merge(
        cols.rename(columns={"target_time": "ne_target"}),
        on=["issue_date", "hour"],
        how="left",
        validate="one_to_one",
    )
    hit = got["ne_target"].notna().to_numpy()
    same = (
        pd.DatetimeIndex(got.loc[hit, "target_time"])
        == pd.DatetimeIndex(got.loc[hit, "ne_target"])
    ).all()
    if not same:
        raise RuntimeError("an NE row has another target time than the plant row")
    out = frame.copy()
    out[NE_COLS] = got[NE_COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def walk_forward(frame: pd.DataFrame, feats: list[str], plant: Any) -> pd.DataFrame:
    """``plants_obs_wind.walk_forward`` (the production plant walk-forward); the NE
    columns may be NaN (no NWP-gap check on them)."""
    with mock.patch.object(pw, "OBS_COLS", NE_COLS):
        return pw.walk_forward(frame, feats, plant)


def raw_arms(
    frame: pd.DataFrame,
    feats: list[str],
    plant: Any,
    cols: pd.DataFrame,
    arms: Sequence[str] = ("P", "N", "Np"),
) -> dict[str, pd.DataFrame]:
    """LightGBM walk-forward of each arm (before bias and mixture)."""
    fn = attach(frame, cols)
    out: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        out["P"] = walk_forward(frame, feats, plant)
    if "N" in arms:
        out["N"] = walk_forward(fn, [*feats, *NE_COLS], plant)
    if "Np" in arms:
        out["Np"] = walk_forward(placebo_days(fn, NE_COLS), [*feats, *NE_COLS], plant)
    return out


def deliver_all(
    raws: dict[str, pd.DataFrame], plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every arm delivered by ``plants_ens_mos.deliver``: with the production mixture
    (w = 0.8) and, ``_L``, the LightGBM alone (no members)."""
    out = {k: h99.deliver(r, plant, members, W_PROD) for k, r in raws.items()}
    out.update({f"{k}_L": h99.deliver(r, plant, {}, W_PROD) for k, r in raws.items()})
    return out


# --------------------------------------------------------------------------- #
# Scoring, standard metrics, gate
# --------------------------------------------------------------------------- #


def score(delivered: dict[str, pd.DataFrame], spec: Any) -> dict[str, Any]:
    """``plants_ens_mos.score`` with this study's comparisons."""
    with mock.patch.object(h99, "COMPARISONS", COMPARISONS):
        return h99.score(delivered, spec)


def nan_share(fn: pd.DataFrame, rows: pd.Index) -> dict[str, float]:
    return {c: float(fn.loc[rows, c].isna().mean()) for c in NE_COLS}


def standard(
    delivered: dict[str, pd.DataFrame], ok: np.ndarray, plant: Any
) -> dict[str, Any]:
    """``plants_points.standard`` (NMAE / NRMSE in % of the capacity of P, N, Np and the
    ONS ``prev``/``prog``; all hours, with and without cut), which names N and Np Q and
    Qp; the names are put back here."""
    renamed = {"P": delivered["P"], "Q": delivered["N"], "Qp": delivered["Np"]}
    return _rename_std(h106.standard(renamed, ok, plant))


def _rename_std(out: dict[str, Any]) -> dict[str, Any]:
    """h106.standard names the arms P/Q/Qp; here they are P/N/Np."""
    ren = {"Q": "N", "Qp": "Np"}

    def fix(k: str) -> str:
        return "-".join(ren.get(p, p) for p in k.split("-"))

    def walk(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        return {fix(k) if isinstance(k, str) else k: walk(v) for k, v in block.items()}

    return {k: (v if k == "info" else walk(v)) for k, v in out.items()}


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G114 items 1-7: the Cacimbas cell, the Malhadinha control, equality and input."""
    c = results[CELL]
    np_, npl = c["cmp"]["N vs P"], c["cmp"]["N vs Np"]
    m = results[CONTROL]["cmp"]["N vs P"]
    items = {
        "1_crps": bool(np_["crps95"][1] > 0),
        "2_placebo": bool(npl["crps95"][1] > 0),
        "3_2026": bool(np_["crps95_2026"][0] >= 0),
        "4_rmse": bool(np_["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= c["arms"]["N"]["cover"] <= COVER[1]),
        "6_control": bool(
            m["crps95"][0] >= 0
            and m["rmse"][0] >= 0
            and m["crps95"][1] >= CONTROL_LO
            and m["rmse"][1] >= CONTROL_LO
        ),
        "7_equality": bool(
            all(v["ok"] for v in equality.values())
            and all(max(r["nan"].values()) <= NAN_MAX for r in results.values())
        ),
    }
    holds = all(items.values())
    holm = bool(np_["crps95_2026"][1] > 0 and np_["rmse_2026"][1] > 0)
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


def importance(model: Any) -> dict[str, Any]:
    with mock.patch.object(h106, "IDX", NE_COLS):
        return h106.importance(model)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


_pct, _pc, _pp, _yes = h106._pct, h106._pc, h106._pp, h106._yes

ITEMS = {
    "1_crps": "1 CRPS de N contra P com IC > 0 (Cacimbas)",
    "2_placebo": "2 N contra Np com IC > 0",
    "3_2026": "3 item 6: N contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana de N contra P ≥ 0",
    "5_cover": "5 cobertura de N 0,80 ± 0,03",
    "6_control": "6 controle Malhadinha (N contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE)",
    "7_equality": "7 igualdade e insumo (P = caches de produção, `target_time` do NE = da usina, NaN ≤ 3 %)",
}
ARM_ORDER = ("P", "N", "Np", "P_L", "N_L", "Np_L")
STD_LABEL = {"todas": "todas as horas", "com": "com corte", "sem": "sem corte"}


def _std_table(block: dict | None) -> list[str]:
    with (
        mock.patch.object(h106, "STD_METHODS", STD_METHODS),
        mock.patch.object(h106, "STD_PAIRS", STD_PAIRS),
    ):
        return h106._std_table(block)


def render(results: dict, equality: dict, verdict: dict, meta: dict, today: str) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plants_ne_feature.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G114), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_plants_ne_feature.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        f"Insumos: a previsão crua da eólica do NE `{NE_CACHE.relative_to(ROOT)}` (sha256 `{meta['ne_sha256']}`, dias de "
        f"emissão {meta['ne_days'][0]}..{meta['ne_days'][1]}), a capacidade eólica do NE da ANEEL SIGA "
        f"(`data/operational/aneel_siga_ne.parquet`, {meta['siga'][0]:.0f} a {meta['siga'][1]:.0f} MW nos dias de emissão do cache), "
        "o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção "
        "(`plants_obs_wind.cached_members`), o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas "
        "padrão). Versões: "
        + ", ".join(f"{k} {v}" for k, v in results[CELL]["versions"].items())
        + f". Load médio no início e no fim: {meta['load']}.",
        "",
        "### Verificações",
        "",
    ]
    for pid in PLANTS:
        r, eq = results[pid], equality[pid]
        lines.append(
            f"- {pid.capitalize()}: {r['n_rows']} horas pontuadas em {r['n_days']} dias, as mesmas em todos os braços; P contra os "
            f"caches de produção → {'reproduz' if eq['caches']['ok'] else '**defeito**'} "
            f"({json.dumps({k: v for k, v in eq['caches'].items() if k != 'ok'}, default=float)}); `target_time` das linhas do NE "
            f"juntadas = a da usina; NaN das colunas do NE nas linhas pontuadas: {json.dumps({k: round(100 * v, 2) for k, v in r['nan'].items()})} %."
        )
    for pid in PLANTS:
        r = results[pid]
        lines += [
            "",
            f"**{pid.capitalize()}** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in ARM_ORDER:
            a = r["arms"][k]
            lines.append(
                f"| {k} | {a['crps']:.3f} | {a['rmse']:.3f} | {a['p_le']:.3f} | {a['cover']:.3f} | {a['width']:.1f} | {a['pit_dev']:.4f} |"
            )
        lines += [
            "",
            "| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |",
            "|---|---|---|---|---|---|",
        ]
        for name, c in r["cmp"].items():
            lines.append(
                f"| {name} | {_pct(c['crps95'])} | {_pct(c['crps95_2025'])} | {_pct(c['crps95_2026'])} | {_pct(c['rmse'])} | {_pct(c['rmse_2026'])} |"
            )
        imp = r["importance"]
        lines += [
            "",
            f"Importância (ganho) no último ajuste de N ({imp['n']} colunas): "
            + ", ".join(
                f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
                for c in NE_COLS
            )
            + ".",
            "",
            f"Métricas padrão, {pid.capitalize()} (q50 = mediana da grade entregue; capacidade {r['capacity']:.1f} MW; IC de bloco de 7 dias):",
        ]
        for state in ("todas", "com", "sem"):
            lines += [
                "",
                f"*{STD_LABEL[state]}*",
                "",
                *_std_table(r["standard"][state]),
            ]
    lines += ["", "### Portão G114", "", "| item | vale? |", "|---|---|"]
    lines += [f"| {ITEMS[k]} | {_yes(v)} |" for k, v in verdict["items"].items()]
    c26 = results[CELL]["cmp"]["N vs P"]
    lines += [
        "",
        "**Resultado de G114:** "
        + (
            "**vale**: a variante N é **candidata a sombra** na Cacimbas (nada é declarado por este estudo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G114 {json.dumps(verdict, sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte 2026, Cacimbas, N contra P: CRPS {_pct(c26['crps95_2026'])}, RMSE {_pct(c26['rmse_2026'])} → "
        + ("entraria na família." if verdict["family"] else "não entra na família."),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def run_plant(
    plant: Any, cols: pd.DataFrame, settings: Any, oni: Any, reuse: bool = False
) -> tuple[dict, dict]:
    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    # item 7 first: P against the production caches; stop before any NE arm
    p_raw = walk_forward(frame, feats, plant)
    eq = {
        "caches": pw.reproduces_caches(
            plant, h99.deliver(p_raw, plant, members, W_PROD)
        )
    }
    eq["ok"] = bool(eq["caches"]["ok"])
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(f"{plant.id}: P does not reproduce production: {eq}")
    fn = attach(frame, cols)  # raises if a target time differs
    saved = OUT_DIR / f"{plant.id}_raws.pkl"  # the walk-forwards, for a re-render
    if reuse and saved.exists():
        raws = pd.read_pickle(saved)
        pd.testing.assert_frame_equal(raws["P"], p_raw)
    else:
        raws = {"P": p_raw, **raw_arms(frame, feats, plant, cols, ("N", "Np"))}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(raws, saved)
    delivered = deliver_all(raws, plant, members)
    spec = next(s for s in specs() if s.id == plant.id)
    res = score(delivered, spec)
    ok = h106.scored_mask(delivered, spec)
    res["nan"] = nan_share(fn, delivered["P"].index[ok])
    if max(res["nan"].values()) > NAN_MAX:
        raise SystemExit(
            f"{plant.id}: an NE column is NaN in > 3 % of rows: {res['nan']}"
        )
    res["importance"] = importance(raws["N"].attrs["model"])
    res["standard"] = standard(delivered, ok, plant)
    res["capacity"] = float(plant.capacity_mw)
    res["versions"] = h106.versions()
    return res, eq


def describe(reuse: bool = False) -> int:
    from operational_d1 import ONI_CACHE

    h86.offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    load0 = [round(x, 2) for x in os.getloadavg()]
    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    ne = pd.read_parquet(NE_CACHE)
    cols = ne_columns(ne)
    cap = siga_eol(ne["issue_date"])
    meta = {
        "ne_sha256": hashlib.sha256(NE_CACHE.read_bytes()).hexdigest(),
        "ne_days": [
            str(ne["issue_date"].min().date()),
            str(ne["issue_date"].max().date()),
        ],
        "siga": [float(cap.min()), float(cap.max())],
    }
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(plants[pid], cols, settings, oni, reuse)
        logger.info("%s done", pid)
    meta["load"] = [load0, [round(x, 2) for x in os.getloadavg()]]
    v = gate(results, equality)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {"results": results, "equality": equality, "verdict": v, "meta": meta}
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(
            results, equality, v, meta, pd.Timestamp.now("UTC-03:00").date().isoformat()
        ),
    )
    logger.info("G114: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.add_argument(
        "--reuse", action="store_true", help="re-render from the saved walk-forwards"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe(args.reuse)


if __name__ == "__main__":
    raise SystemExit(main())
