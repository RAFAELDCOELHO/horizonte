#!/usr/bin/env python
"""D+1 constrained-off (curtailment) risk per plant: backtest and daily issue.

    PYTHONPATH=src:scripts python scripts/curtailment_risk.py --stage evaluate
    PYTHONPATH=src:scripts python scripts/curtailment_risk.py --stage issue

``evaluate``  monthly walk-forward 2025-01 -> now, logistic and LightGBM vs the
              climatology (month x dow) and "tomorrow = today" (persistence);
              writes ``docs/results/curtailment_risk.md``, the per-plant verdict
              ``data/operational/curtailment_risk_verdict.json`` (a plant uses the
              model only if its Brier-skill-score CI vs climatology is above 0;
              otherwise the climatology is issued) and the backtest rows.
``issue``     at D 13:00 BRT, writes ``data/forecasts/curtailment/D+1_<D>.json``
              (idempotent, append-only per plant). Training uses only labels
              published at issue (target day <= D - lag).

Rules, thresholds and the point-in-time contract: ``src/models/curtailment_risk.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.io import write_parquet_atomic, write_text_atomic
from data.operational import issue_time, obs_cutoff
from data.plants import Plant, load_plant_series, load_plants
from data.sources import ons_curtailment as oc
from data.sources.enso import fetch_oni
from data.sources.open_meteo import live_nwp_for_issue
from models import curtailment_risk as cr

logger = logging.getLogger("curtailment_risk")

RAW_DIR = Path("data/raw/ons_curtailment")
PREDS = "data/processed/operational_d1_preds_plant_{}_b.parquet"
FIRST_MONTH = "2024-02"
FORECAST_DIR = Path("data/forecasts/curtailment")
PLANT_LOG_DIR = Path("data/forecasts/plants")
CACHE_DIR = Path("data/operational/plants")  # committable: CI has no data/raw history
VERDICT = Path("data/operational/curtailment_risk_verdict.json")  # committable
BACKTEST = Path("data/processed/curtailment_risk_backtest.parquet")
REPORT = Path("docs/results/curtailment_risk.md")
ONI_CACHE = Path("data/operational/oni.parquet")
SENSITIVITY_THRESHOLD = 0.10


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=FORTALEZA_TZ)


def cache_path(plant_id: str, cache_dir: Path | None = None) -> Path:
    return (cache_dir or CACHE_DIR) / f"curtailment_daily_{plant_id}.parquet"


def load_daily(
    plants: list[Plant],
    through: pd.Timestamp,
    threshold: float,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """(plant_id, day) daily curtailment history, labelled at ``threshold``.

    Whatever monthly CSVs exist under ``data/raw`` are folded into the compact
    per-plant cache ``curtailment_daily_<id>.parquet`` (upsert, history kept), so
    a CI runner that only downloaded the current month still sees every day.
    """
    months = pd.period_range(FIRST_MONTH, through, freq="M")
    hh = oc.load_plant_halfhourly(plants, RAW_DIR, months)
    fresh = cr.daily_table(hh) if len(hh) else None
    parts = {}
    for plant in plants:
        path = cache_path(plant.id, cache_dir)
        old = pd.read_parquet(path) if path.exists() else None
        if old is not None:
            old.index = pd.DatetimeIndex(old.pop("day"), name="day")
        new = (
            fresh.loc[plant.id]
            if fresh is not None and plant.id in fresh.index
            else None
        )
        merged = old if new is None else cr.merge_daily(old, new)
        if merged is None:
            raise SystemExit(
                f"no curtailment history for {plant.id}: run with data/raw"
            )
        if new is not None:
            out = cr.add_label(merged, cr.THRESHOLD_FRAC).rename_axis("day")
            path.parent.mkdir(parents=True, exist_ok=True)
            write_parquet_atomic(out.reset_index(), path)
        parts[plant.id] = merged
    daily = pd.concat(parts, names=["plant_id"])
    return cr.add_label(daily, threshold)


def plant_dataset(plant: Plant, daily: pd.DataFrame, lag: int) -> pd.DataFrame:
    preds = pd.read_parquet(PREDS.format(plant.id))
    issue = pd.DatetimeIndex(sorted(preds["issue_date"].unique()))
    feat, _ = cr.plant_features(
        daily.loc[plant.id], preds, issue,
        plant_id=plant.id, capacity_mw=plant.capacity_mw, lag_days=lag, uf=plant.uf,
    )  # fmt: skip
    return feat


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #


def _summary(wf: pd.DataFrame, kind: str, ref_kind: str = "clim") -> dict:
    y = wf["y"].to_numpy()
    days = pd.DatetimeIndex(wf["target_date"])
    p, ref = wf[f"p_{kind}"].to_numpy(), wf[f"p_{ref_kind}"].to_numpy()
    out = {
        "n": len(wf),
        "base": float(y.mean()),
        "brier": cr.brier(y, p),
        "brier_clim": cr.brier(y, ref),
        "auc": cr.auc(y, p),
        "mae": float(np.mean(np.abs(wf[f"mwh_{kind}"] - wf["cut_mwh"])))
        if f"mwh_{kind}" in wf
        else float("nan"),
        "mae_clim": float(np.mean(np.abs(wf["mwh_clim"] - wf["cut_mwh"]))),
    }
    out.update(cr.bss_ci(y, p, ref, days))
    return out


def run_backtest(
    plants: list[Plant], lag: int, threshold: float, kinds
) -> pd.DataFrame:
    daily = load_daily(plants, _now().tz_localize(None), threshold)
    parts = []
    for plant in plants:
        d = daily.loc[plant.id]
        wf = cr.walk_forward(
            plant_dataset(plant, daily, lag), d, capacity_mw=plant.capacity_mw,
            lag_days=lag, kinds=kinds,
        )  # fmt: skip
        parts.append(wf.assign(plant_id=plant.id))
    return pd.concat(parts, ignore_index=True)


def _row(name: str, s: dict) -> str:
    mae = "—" if np.isnan(s["mae"]) else f"{s['mae']:.1f}"
    return (
        f"| {name} | {s['n']} | {s['base']:.2f} | {s['brier']:.3f} | "
        f"{s['bss']:+.3f} ({s['lo']:+.3f}, {s['hi']:+.3f}) | {s['auc']:.3f} | "
        f"{mae} / {s['mae_clim']:.1f} |"
    )


def render(wf: pd.DataFrame, wf10: pd.DataFrame, verdicts: dict, lag: int) -> str:
    head = (
        "| plant / method | days | base rate | Brier | BSS vs clim. (95% CI) | AUC |"
        " MAE MWh / clim. |\n|---|---|---|---|---|---|---|\n"
    )
    lines = []
    scopes = [*sorted(wf["plant_id"].unique()), "pooled"]
    for scope in scopes:
        sub = wf if scope == "pooled" else wf[wf["plant_id"] == scope]
        for kind, name in (("logit", "logistic"), ("lgbm", "LightGBM"),
                           ("persist", "persistence"),
                           ("trail30", "taxa 30 d")):  # fmt: skip
            lines.append(_row(f"{scope} / {name}", _summary(sub, kind)))
    strong = []
    for scope in scopes:
        sub = wf if scope == "pooled" else wf[wf["plant_id"] == scope]
        s = _summary(sub, "logit", "trail30")
        strong.append(f"| {scope} | {s['brier_clim']:.3f} | {s['bss']:+.3f} "
                      f"({s['lo']:+.3f}, {s['hi']:+.3f}) |")  # fmt: skip
    pooled = wf
    rel = cr.reliability(pooled["y"], pooled["p_logit"])
    rel_lines = "\n".join(
        f"| {i + 1} | {r.pred:.3f} | {r.obs:.3f} | {int(r.n)} |"
        for i, r in rel.iterrows()
    )
    sens = []
    for scope in scopes:
        sub = wf10 if scope == "pooled" else wf10[wf10["plant_id"] == scope]
        s = _summary(sub, "logit")
        sens.append(f"| {scope} | {s['base']:.2f} | {s['bss']:+.3f} "
                    f"({s['lo']:+.3f}, {s['hi']:+.3f}) |")  # fmt: skip
    useful = [p for p, v in verdicts.items() if v["use_model"]]
    if useful:
        one = (
            "O modelo logistico supera a climatologia (IC do BSS acima de 0) em: "
            f"{', '.join(useful)}."
        )
    else:
        one = (
            "Nenhum modelo supera a climatologia com IC do BSS acima de 0: "
            'a emissao entrega a climatologia como "risco tipico para este dia".'
        )
    others = [p for p in verdicts if p not in useful]
    if useful and others:
        one += f" Em {', '.join(others)} fica a climatologia."
    pool30 = _summary(wf, "logit", "trail30")
    if useful:
        edge = "com" if pool30["lo"] > 0 else "sem"
        one += (
            f" Ressalva: contra a taxa movel de 30 dias (baseline mais forte) o ganho "
            f"e {edge} significancia (BSS {pool30['bss']:+.3f}, IC {pool30['lo']:+.3f} "
            f"a {pool30['hi']:+.3f}); parte do ganho sobre a climatologia e deriva da "
            "taxa base, nao previsao do dia."
        )
    first, last = wf["target_date"].min(), wf["target_date"].max()
    return f"""# Risco de corte (constrained-off) D+1 por usina

**Veredito:** {one}

Emissao D 13:00 (UTC-3) para o dia D+1; alvo = ha corte *relevante* no dia
(MWh cortados, todos os motivos ONS, > {cr.THRESHOLD_FRAC:.0%} da energia potencial
= gerado + cortado) e MWh esperados. Backtest walk-forward mensal, alvos
{first:%Y-%m-%d} a {last:%Y-%m-%d}, refit no inicio de cada mes so com rotulos ja
publicados (dia-alvo <= inicio do mes - {lag} dia).

## Regra de ouro (point-in-time)
- Corte historico: o CSV mensal do ONS e reescrito ~12:07 BRT com D-1 completo;
  lag {lag} => ultimo dia usado = D-{lag}. Gate fail-closed
  (`assert_curtailment_point_in_time`); teste que envenena todos os dados apos o
  corte de publicacao e exige features identicas
  (`tests/models/test_curtailment_risk.py`).
- Geracao prevista (q50 do dia-alvo) e vento NWP (100 m) vem do mesmo quadro D+1
  da previsao da usina (obs <= D-1 23:00, NWP disponivel ate D 13:00); as linhas
  precisam mirar exatamente D+1 (`LeakageError` caso contrario).
- Calendario do dia-alvo (sab, dom, feriado nacional, vespera, pos, ponte, mes).
- Limite da retroativa: meses antigos do CSV foram reprocessados pelo ONS (versao
  consolidada, nao a 1a publicacao): pequeno look-ahead nao removivel sem arquivo
  de versoes. Um estudo previo mostrou lag 2 rendendo igual ao lag 1.

## Backtest (BSS vs climatologia mes x dow; IC 95% bootstrap por blocos de 7 dias)
{head}{chr(10).join(lines)}

MAE MWh: modelo (hurdle: P x parcela cortada | corte x geracao prevista) / climatologia.
"persistence" = "amanha igual a hoje" (corte relevante em D-{lag} => 1, senao 0);
seu MAE de MWh e o corte em D-{lag} (veja `mwh_persist` no parquet do backtest).
Climatologia = taxa por mes x dow com encolhimento para a taxa do dow e a global
(K=4 pseudo-obs.), ajustada so com dias ja publicados desde {FIRST_MONTH}.

## Contra um baseline mais forte: taxa dos ultimos 30 dias
A climatologia mes x dow tem pouca historia (2024-02 em diante: o mes de 2025 quase
nunca tem um ano anterior) e a taxa base subiu no periodo; a taxa movel de 30 dias
(clipada em [0,02, 0,98]) acompanha essa deriva. BSS da logistica contra ela:

| escopo | Brier da taxa 30 d | BSS logistica vs taxa 30 d (IC 95%) |
|---|---|---|
{chr(10).join(strong)}

## Confiabilidade (logistica, pooled, decis)
| decil | prob. media | freq. observada | n |
|---|---|---|---|
{rel_lines}

## Sensibilidade ao limiar ({SENSITIVITY_THRESHOLD:.0%} da energia potencial), logistica
| escopo | base | BSS (IC 95%) |
|---|---|---|
{chr(10).join(sens)}

## Emissao
Niveis: baixo p < {cr.LEVEL_CUTS[0]}, medio p < {cr.LEVEL_CUTS[1]}, alto acima (a taxa
base do periodo e 0,5 a 0,7, entao os cortes ficam em torno dela).
Fatores: "feriado"/"domingo"
(calendario), "corte alto nos ultimos dias" (corte 7 d no top quartil do treino),
"vento forte previsto" (vento NWP medio do dia no top quartil do treino); so listados
quando a fonte e o modelo. `source`: `modelo` se o IC do BSS da usina > 0, senao
`climatologia`.

Comando do workflow diario (depois de `forecast_plants.py`, que grava o log D+1):

    PYTHONPATH=src:scripts python scripts/curtailment_risk.py --stage issue
"""


def evidence_text(beats_clim: bool, beats_recent: bool) -> str:
    """Honest one-liner shown next to the risk (what the backtest supports)."""
    if not beats_clim:
        return "sem ganho comprovado sobre a média do mês: mostra o risco típico do dia"
    if beats_recent:
        return (
            "melhor que a média do mês e que o padrão das últimas semanas "
            "(teste com dados passados)"
        )
    return (
        "melhor que a média do mês; ainda não comprovadamente melhor que o "
        "padrão das últimas semanas"
    )


NO_VERDICT = "sem teste com dados passados: mostra o risco típico do dia"


def skill_text(m: dict, v: dict | None = None) -> str:
    """The page's one line on where the skill comes from (``cr.murphy`` numbers) and,
    with the verdict ``v``, the BSS against the last-30-days rate (``bss_vs_recent``,
    the evaluation's own, CI by ``cr.bss_ci``): a CI across 0 says no proven gain."""

    def f(x: float) -> str:
        return f"{x:.3f}".replace(".", ",")

    def s(x: float) -> str:
        return f"{'+' if x >= 0 else '−'}{f(abs(x))}"

    text = (
        "De onde vem a habilidade (Brier do teste com dados passados, em 10 faixas "
        f"fixas de probabilidade): resolução {f(m['resolution'])} (separa dias com e "
        f"sem corte) contra confiabilidade {f(m['reliability'])} (erro de calibração; "
        f"menor é melhor); incerteza {f(m['uncertainty'])}"
    )
    if v is None or "bss_vs_recent" not in v:
        return text + "."
    lo, hi = v["bss_vs_recent_ci"]
    verdict = (
        "" if lo > 0 else ", pior que essa taxa" if hi < 0 else ", sem ganho comprovado"
    )
    return (
        f"{text}; contra a taxa dos últimos 30 dias: {s(v['bss_vs_recent'])} "
        f"[{s(lo)}; {s(hi)}]{verdict}."
    )


def skill_block(v: dict) -> dict | None:
    """``skill`` of an issue row from the plant's verdict; None without ``murphy``."""
    m = v.get("murphy")
    if not m:
        return None
    out: dict = {"murphy": m}
    if "bss_vs_recent" in v:
        out["bss_vs_trail30"] = {
            "point": v["bss_vs_recent"],
            "ci95": v["bss_vs_recent_ci"],
        }
    return out | {"text": skill_text(m, v)}


def stage_murphy(backtest: Path = BACKTEST) -> dict:
    """Add ``murphy`` to the committed verdict from the backtest rows that produced it,
    without re-running the evaluation: ``use_model``, BSS and evidence stay as they
    are. Each plant's BSS recomputed from ``backtest`` must equal the verdict's
    exactly, and so must its BSS and CI against trail30 (``bss_vs_recent``, which the
    page's skill line shows), else nothing is written (another evaluation's rows)."""
    wf = pd.read_parquet(backtest)
    verdicts = json.loads(VERDICT.read_text())
    subs = {pid: wf[wf["plant_id"] == pid] for pid in verdicts}
    for pid, s in subs.items():
        v, days = verdicts[pid], pd.DatetimeIndex(s["target_date"])
        bss = cr.bss_ci(s["y"], s["p_logit"], s["p_clim"], days)["bss"]
        if bss != v["bss"]:
            raise SystemExit(f"{pid}: BSS {bss} of {backtest} != verdict's")
        if "bss_vs_recent" in v:
            r = cr.bss_ci(s["y"], s["p_logit"], s["p_trail30"], days)
            want = [v["bss_vs_recent"], *v["bss_vs_recent_ci"]]
            if [r["bss"], r["lo"], r["hi"]] != want:
                raise SystemExit(f"{pid}: BSS vs trail30 of {backtest} != verdict's")
    sha = hashlib.sha256(Path(backtest).read_bytes()).hexdigest()
    for pid, s in subs.items():
        verdicts[pid]["murphy"] = cr.murphy(s["y"], s["p_logit"])
        verdicts[pid]["murphy_source"] = (
            f"{Path(backtest).name} sha256 {sha}: the rows of this evaluation "
            "(BSS recomputed equal), p_logit, "
            "scripts/curtailment_risk.py --stage murphy"
        )
    write_text_atomic(VERDICT, json.dumps(verdicts, indent=1) + "\n")
    return verdicts


def stage_evaluate(plants: list[Plant], lag: int) -> str:
    wf = run_backtest(plants, lag, cr.THRESHOLD_FRAC, ("logit", "lgbm"))
    wf10 = run_backtest(plants, lag, SENSITIVITY_THRESHOLD, ("logit",))
    verdicts = {}
    for plant in plants:
        sub = wf[wf["plant_id"] == plant.id]
        s, r = _summary(sub, "logit"), _summary(sub, "logit", "trail30")
        verdicts[plant.id] = {
            "use_model": bool(s["lo"] > 0),
            "model": "logit",
            "bss": s["bss"], "bss_ci": [s["lo"], s["hi"]],
            "bss_vs_recent": r["bss"], "bss_vs_recent_ci": [r["lo"], r["hi"]],
            "evidence": evidence_text(s["lo"] > 0, r["lo"] > 0),
            "murphy": cr.murphy(sub["y"], sub["p_logit"]),
            "threshold": cr.THRESHOLD_FRAC, "lag_days": lag,
            "evaluated_at": _now().isoformat(),
        }  # fmt: skip
    VERDICT.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(VERDICT, json.dumps(verdicts, indent=1) + "\n")
    wf.to_parquet(BACKTEST, index=False)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    text = render(wf, wf10, verdicts, lag)
    REPORT.write_text(text)
    return text


# --------------------------------------------------------------------------- #
# issue
# --------------------------------------------------------------------------- #


def _live_preds(plant: Plant, day: pd.Timestamp, use_log: bool) -> pd.DataFrame:
    """D+1 rows (q50 from the locked log, wind from the live NWP) or NaN stubs."""
    target = pd.date_range(day + pd.Timedelta(days=1), periods=24, freq="h",
                           tz=FORTALEZA_TZ)  # fmt: skip
    nan = np.full(24, np.nan)
    stub = pd.DataFrame({"issue_date": day, "target_time": target, "q0.5": nan,
                         f"nwp_wind_speed_100m_{plant.id}": nan})  # fmt: skip
    if not use_log:
        return stub
    from plants_d1 import plant_frame  # scripts/ is on the path

    log = PLANT_LOG_DIR / f"D+1_{day:%Y-%m-%d}.parquet"
    if not log.exists():
        logger.warning("%s missing: %s falls back to climatology", log, plant.id)
        return stub
    q = pd.read_parquet(log)
    q = q[q["plant_id"] == plant.id].set_index("target_time")["q50"]
    if len(q) != 24:
        logger.warning(
            "%s: %d q50 rows in the log (expected 24) -- no live prediction, "
            "falls back to climatology",
            plant.id,
            len(q),
        )
        return stub
    nwp = live_nwp_for_issue([plant.location], issue_time(day))
    gen = load_plant_series(plant)
    gen = gen[gen.index <= obs_cutoff(day)]
    oni = fetch_oni(cache_path=ONI_CACHE)
    frame, _ = plant_frame(plant, gen, nwp, oni, issue_dates=pd.DatetimeIndex([day]))
    out = frame[["issue_date", "target_time"]].copy()
    out["q0.5"] = q.reindex(pd.DatetimeIndex(out["target_time"])).to_numpy()
    col = f"nwp_wind_speed_100m_{plant.id}"
    out[col] = frame[col].to_numpy()
    return out


def months_to_refresh(
    daily: pd.DataFrame, plants: list[Plant], through: pd.Timestamp
) -> list[pd.Period]:
    """Months of the ONS files holding every day missing from the history up to
    ``through``, oldest first.

    The days decide, never the month of the issue: on the 1st the missing day is in the
    previous month's file and the new month's file does not exist yet (2026-11-01: 404,
    no P(corte) that day). A hole, however old, asks for its month again, because one
    missing day blanks the 7-day features and sends the next 6 issues to climatology.
    """
    missing: set[pd.Timestamp] = set()
    for plant in plants:
        have = daily.loc[plant.id].index
        missing.update(pd.date_range(have.min(), through).difference(have))
    return sorted({d.to_period("M") for d in missing})


def stage_issue(plants: list[Plant], day: pd.Timestamp, lag: int, directory: Path):
    path = directory / f"D+1_{day:%Y-%m-%d}.json"
    done = (
        {p["plant_id"] for p in json.loads(path.read_text())["plants"]}
        if path.exists()
        else set()
    )
    plants = [p for p in plants if p.id not in done]
    if not plants:
        logger.info("%s already issued — not re-issuing", path)
        return json.loads(path.read_text())
    target_start = (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    # First write too: the plants_cutband shadow reads each JSON as known at issue.
    if directory.resolve() == FORECAST_DIR.resolve() and _now() >= target_start:
        raise SystemExit("target day started: a late forecast is not prospective")
    verdict = json.loads(VERDICT.read_text()) if VERDICT.exists() else {}
    daily = load_daily(plants, day, cr.THRESHOLD_FRAC)
    stale = months_to_refresh(daily, plants, day - pd.Timedelta(days=lag))
    if stale:
        for tech in {p.tech for p in plants}:
            for month in stale:
                oc.download_month(tech, month, RAW_DIR, force=True)
        daily = load_daily(plants, day, cr.THRESHOLD_FRAC)
        newest = daily.reset_index().groupby("plant_id")["day"].max()
        if (newest < day - pd.Timedelta(days=lag)).any():
            raise SystemExit(
                f"ONS curtailment not out through D-{lag}: {newest.to_dict()}"
            )
    rows = []
    for plant in plants:
        use = bool(verdict.get(plant.id, {}).get("use_model", False))
        d = daily.loc[plant.id]
        preds = _live_preds(plant, day, use)
        feat, _ = cr.plant_features(
            d, preds, pd.DatetimeIndex([day]), plant_id=plant.id,
            capacity_mw=plant.capacity_mw, lag_days=lag, uf=plant.uf,
        )  # fmt: skip
        nan_feats = feat.iloc[0][list(cr.FEATURES)].isna()
        if use and nan_feats.any():
            logger.warning(
                "%s: model features have NaN (%s) -- issuing climatology",
                plant.id,
                list(nan_feats.index[nan_feats]),
            )
        train = cr.attach_targets(plant_dataset(plant, daily, lag), d)
        train = train[train["target_date"] <= day - pd.Timedelta(days=lag)]
        train = train.dropna(subset=[*cr.FEATURES, "y"])
        v = verdict.get(plant.id, {})
        rec = cr.issue_row(
            plant.id, feat.iloc[0], train, d, capacity_mw=plant.capacity_mw,
            lag_days=lag, use_model=use,
            evidence=v.get("evidence", NO_VERDICT),
        )  # fmt: skip
        rec["plant_name"] = plant.name
        if rec["source"] == "modelo" and (skill := skill_block(v)) is not None:
            rec["skill"] = skill  # the served model's evaluation, never the climatology
        rec["issued_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        rows.append(rec)
    head = {
        "issue_date": f"{day:%Y-%m-%d}",
        "target_date": f"{day + pd.Timedelta(days=1):%Y-%m-%d}",
        "lag_days": lag,
        "relevant_cut_threshold": cr.THRESHOLD_FRAC,
        "level_cuts": list(cr.LEVEL_CUTS),
        "relative_band": cr.RELATIVE_BAND,
        "recent_days": cr.RECENT_DAYS,
    }
    cr.emit(path, head, rows)
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["evaluate", "issue", "murphy"], required=True)
    ap.add_argument("--backtest", type=Path, default=BACKTEST, help="--stage murphy")
    ap.add_argument("--day", help="issue day D (default: today, UTC-3)")
    ap.add_argument("--lag-days", type=int, default=oc.PUBLICATION_LAG_DAYS)
    ap.add_argument("--plant", action="append", help="plant id (repeatable)")
    ap.add_argument("--out", type=Path, default=FORECAST_DIR, help="issue directory")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.stage == "murphy":
        print(json.dumps(stage_murphy(args.backtest), indent=1))
        return 0
    plants = load_plants(ids=args.plant)
    if args.stage == "evaluate":
        print(stage_evaluate(plants, args.lag_days))
        return 0
    day = pd.Timestamp(args.day) if args.day else _now().tz_localize(None).normalize()
    print(json.dumps(stage_issue(plants, day, args.lag_days, args.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
