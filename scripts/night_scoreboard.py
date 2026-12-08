#!/usr/bin/env python
"""Scoreboard of the night update (H68, docs/results/ons_night_blend.md).

    PYTHONPATH=src:scripts python scripts/night_scoreboard.py [--root .]

Separate from the variants scoreboard: the night update is not a variant of the 13:00 model, it
has its own Holm family of product (``[family] members`` of ``config/night_blend.toml``,
m = 2: NE wind and NE solar; Cacimbas and Malhadinha are DESCRIPTIVE, shown without a
p-value). Reads the night logs (``data/forecasts/night``), the 13:00 production history
(logs plus seed) and the realized generation; writes ``data/forecasts/night/scoreboard.md``.

Per series, over the issue days from ``[emission] start`` with a night log written before its
first target hour, the ONS copy dated before it, all hours realized: P (13:00), O, G and C.
The cell's p is the MAXIMUM of three two-sided DM-HLN p-values (intersection-union) and only
counts if the mean loss difference is < 0 in all three: C against P on the full CRPS, C
against O and against G on the squared error of the q50. Holm over the family. Below 90 days
the reading is "acumulando N de 90" and nothing is labelled.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import night_blend as nb
import numpy as np
import pandas as pd

from evaluation.probabilistic import coverage_rate, crps_dense_per_obs
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import block_bootstrap_skill

ROOT = Path(__file__).resolve().parents[1]
FAR = pd.Timestamp("2100-01-01")
KEY = ["issue_date", "hour"]
LABELS = {
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
    "ne_eol": "NE eólica",
    "ne_sol": "NE solar",
}
MIN_DAYS = 90
MIN_DAYS_FOR_DM = 10  # as eval_report: below this the HAC variance has no support
COVERAGE_BAND = 0.03
BIAS_BAND = 0.05


def replay_frame(raw: pd.DataFrame, tech: str) -> tuple[pd.DataFrame, np.ndarray]:
    """The production conformal replayed over ``raw`` rows (with ``y``): the frame with
    ``conf_lo``/``conf_hi`` and the aligned dense quantiles, same row order."""
    from operational_d1 import CALIBRATOR, make_calibrator

    from evaluation.probabilistic import dense_walk_forward

    raw = raw.reset_index(drop=True).copy()
    raw["issue_date"] = pd.to_datetime(raw["issue_date"]).astype("datetime64[ns]")
    conf, aligned, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR[tech]))
    raw["conf_lo"], raw["conf_hi"] = conf["conf_lo"], conf["conf_hi"]
    return raw, aligned.to_numpy()


def night_logs(out_dir: Path, series: str, start: pd.Timestamp) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(Path(out_dir).glob("D+1_*.parquet"))]
    if not parts:
        return pd.DataFrame()
    log = pd.concat(parts, ignore_index=True)
    log = log[
        (log["series"] == series) & (pd.to_datetime(log["issue_date"]) >= start)
    ].copy()
    log["issue_date"] = pd.to_datetime(log["issue_date"]).astype("datetime64[ns]")
    return log


def locked(log: pd.DataFrame) -> pd.Series:
    """Written before the issue's first target hour, with an ONS copy dated before it."""
    first = log.groupby("issue_date")["target_time"].transform("min")
    modified = pd.to_datetime(log["ons_last_modified"], utc=True, errors="coerce")
    return (log["issued_at"] < first) & (modified <= log["issued_at"])


def c_history(seed: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """C's calibration history: the seed plus the night log's rows as emitted (a stopped
    machine's hours stay out, as in production)."""
    cols = nb_cols()
    mine = log if not log.empty else pd.DataFrame(columns=cols)  # no night log yet
    if "outage_mw" in mine:
        mine = mine[mine["outage_mw"].fillna(0) == 0]
    mine = mine.rename(columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"})[
        cols
    ]
    hist = pd.concat([seed[cols], mine], ignore_index=True)
    hist["issue_date"] = pd.to_datetime(hist["issue_date"]).astype("datetime64[ns]")
    return hist.drop_duplicates(KEY, keep="last")


def nb_cols() -> list[str]:
    return ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


def _dm(
    loss_c: np.ndarray, loss_ref: np.ndarray, days: np.ndarray, metric: Mapping
) -> dict:
    res = dm_test_by_day(
        loss_c,
        loss_ref,
        days,
        lag=int(metric["dm_hac_lag_days"]),
        horizon=int(metric["dm_horizon"]),
    )
    return {"mean": float(res.mean_diff), "p": float(res.p_value), "n": int(res.n)}


def score_series(  # noqa: PLR0913
    spec_cap: float,
    tech: str,
    log: pd.DataFrame,
    p_hist: pd.DataFrame,
    c_hist_rows: pd.DataFrame,
    gen: pd.Series,
    metric: Mapping,
    frame_fn: Callable[[pd.DataFrame, str], tuple[pd.DataFrame, np.ndarray]],
    clim_days: frozenset = frozenset(),
) -> dict:
    """One series' cell from its night log and the two calibration histories.

    ``clim_days``: issue days whose 13:00 log was the last-resort climatology. They are
    scored like any other day (H68 has no rule that drops them); ``n_clim`` counts how
    many of the scored days they are, so the reader sees it."""
    cell: dict = {"n_days": 0, "n_late": 0, "n_clim": 0, "ok": False}
    if log.empty:
        return cell
    cell["n_late"] = int(
        log["issue_date"].nunique() - log[locked(log)]["issue_date"].nunique()
    )
    log = log[locked(log)]
    if log.empty:
        return cell
    p_hist = p_hist.copy()
    c_hist_rows = c_hist_rows.copy()
    for h in (p_hist, c_hist_rows):
        h["y"] = gen.reindex(pd.DatetimeIndex(h["target_time"])).to_numpy()
    p_frame, p_dense = frame_fn(p_hist.sort_values(KEY).reset_index(drop=True), tech)
    c_frame, c_dense = frame_fn(
        c_hist_rows.sort_values(KEY).reset_index(drop=True), tech
    )
    p_frame = p_frame.assign(_i=np.arange(len(p_frame)))
    c_frame = c_frame.assign(_j=np.arange(len(c_frame)))
    rows = log.merge(p_frame[[*KEY, "_i"]], on=KEY).merge(c_frame[[*KEY, "_j"]], on=KEY)
    rows["y"] = gen.reindex(pd.DatetimeIndex(rows["target_time"])).to_numpy()
    rows = rows[rows["y"].notna()]
    rows = rows[
        np.isfinite(p_dense[rows["_i"].to_numpy()]).all(axis=1)
        & np.isfinite(c_dense[rows["_j"].to_numpy()]).all(axis=1)
    ]
    if tech == "sol":
        rows = rows[rows["clearsky_ghi"] > 0]
        want = log[log["clearsky_ghi"] > 0].groupby("issue_date")["hour"].count()
    else:
        want = log.groupby("issue_date")["hour"].count()
    full = (
        rows.groupby("issue_date")["hour"].count().reindex(want.index).fillna(0) == want
    )
    rows = rows[rows["issue_date"].isin(full[full].index)]
    if rows.empty:
        return cell
    y = rows["y"].to_numpy(float)
    days = rows["issue_date"].to_numpy()
    q = {
        "P": rows["p_q50"].to_numpy(float),
        "O": rows["o_mw"].to_numpy(float),
        "G": rows["g_mw"].to_numpy(float),
        "C": rows["q50"].to_numpy(float),
    }
    crps = {
        "P": crps_dense_per_obs(y, p_dense[rows["_i"].to_numpy()]),
        "C": crps_dense_per_obs(y, c_dense[rows["_j"].to_numpy()]),
        "O": np.abs(y - q["O"]),
        "G": np.abs(y - q["G"]),
    }
    rmse = {a: float(np.sqrt(np.mean((y - q[a]) ** 2))) for a in q}
    cell.update(
        ok=True,
        n_days=int(rows["issue_date"].nunique()),
        n_clim=sum(pd.Timestamp(d) in clim_days for d in rows["issue_date"].unique()),
        n_hours=len(rows),
        rmse=rmse,
        crps={a: float(v.mean()) for a, v in crps.items()},
        bias={a: 100.0 * float((q[a] - y).sum() / y.sum()) for a in q},
        p_le={a: float(np.mean(y <= q[a])) for a in ("P", "C")},
        cov_p=coverage_rate(y, rows["p_q10"], rows["p_q90"]),
        cov_c=coverage_rate(y, rows["q10"], rows["q90"]),
        cap=spec_cap,
    )
    cell["skill_rmse"] = {
        r: block_bootstrap_skill(y, q["C"], q[r], days) for r in ("P", "O", "G")
    }
    cell["skill_crps"] = {
        r: nb.crps_block_skill(crps["C"], crps[r], days) for r in ("P", "O", "G")
    }
    if cell["n_days"] >= MIN_DAYS_FOR_DM:
        cell["dm"] = {
            "P": _dm(crps["C"], crps["P"], days, metric),
            "O": _dm((y - q["C"]) ** 2, (y - q["O"]) ** 2, days, metric),
            "G": _dm((y - q["C"]) ** 2, (y - q["G"]) ** 2, days, metric),
        }
        better = all(d["mean"] < 0 for d in cell["dm"].values())
        cell["p_cell"] = max(d["p"] for d in cell["dm"].values()) if better else 1.0
    return cell


def climatology_days(
    forecasts: Path, *, plant_id: str | None = None, tech: str | None = None
) -> frozenset:
    """Issue days whose 13:00 log (``forecasts``/[plants/]D+1_<day>.parquet) served the
    series by the last-resort climatology (``served_by == "climatology"``)."""
    folder, col, key = (
        (forecasts / "plants", "plant_id", plant_id)
        if plant_id
        else (forecasts, "tech", tech)
    )
    out = set()
    for path in sorted(folder.glob("D+1_*.parquet")):
        log = pd.read_parquet(path)
        if (
            "served_by" in log
            and (log.loc[log[col] == key, "served_by"] == "climatology").any()
        ):
            out.add(pd.Timestamp(path.stem.removeprefix("D+1_")))
    return frozenset(out)


def verdict(
    cell: dict, in_family: bool, p_holm: float, alpha: float, stop: date | None = None
) -> str:
    """The pre-registered reading (docs/results/ons_night_blend.md, criterion and labels);
    from ``stop`` (``[emission] stop``) on: "abandonada", whatever n."""
    n = cell["n_days"]
    if stop is not None:
        return f"abandonada em {stop} (critério de abandono); {n} dias, sem veredito"
    if not cell["ok"] or n < MIN_DAYS:
        return f"acumulando {n} de {MIN_DAYS}"
    if not in_family:
        return f"descritiva, fora do Holm (n = {n})"
    sk_r, sk_c = cell["skill_rmse"], cell["skill_crps"]
    if "dm" not in cell:
        return f"acumulando {n} de {MIN_DAYS}"
    if cell["dm"]["P"]["mean"] > 0 and p_holm < alpha and sk_r["P"][2] < 0:
        return "rejeitada: C é significativamente pior que a nossa D+1"
    ok = [
        p_holm < alpha,
        all(sk_r[r][1] > 0 for r in ("P", "O", "G")),
        sk_c["P"][1] > 0,
        abs(cell["cov_c"] - 0.80) <= COVERAGE_BAND + 1e-9,
        abs(cell["p_le"]["C"] - 0.50) <= BIAS_BAND + 1e-9,
    ]
    if all(ok):
        return "candidata a produto"
    if sk_r["P"][1] > 0 and sk_r["G"][1] <= 0:
        return "o programado do ONS basta"
    if sk_r["P"][1] <= 0:
        return "a nossa D+1 basta"
    return "inconclusiva"


def f(x: float, d: int = 3) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")


def render(result: Mapping, today: str) -> str:
    cfg = result["config"]
    lines = [
        "# Placar da atualização da noite (H68)",
        "",
        f"Gerado em {today} por `scripts/night_scoreboard.py`. Pré-registro: `docs/results/ons_night_blend.md`. "
        f"Dias de emissão a partir de {cfg['start']}; leitura só com n ≥ {MIN_DAYS} dias por série. "
        + (
            f"**Parada em {cfg['stop']}** por um critério de abandono do pré-registro: nenhuma "
            "reemissão nova, os dias emitidos continuam pontuados, sem veredito. "
            if cfg.get("stop")
            else ""
        )
        + f"Família de Holm de produto (própria, fora da promoção, m = 11 intacto): **m = {len(cfg['family'])}** "
        f"({', '.join(LABELS[s] for s in cfg['family'])}); as demais séries são **descritivas**, sem p. "
        "Nada aqui promove o modelo das 13h nem aparece no site ou no digest.",
        "",
        "| série | dias | RMSE P / O / G / C (MW) | CRPS P / C (MW) | cobertura P / C | P(y≤q50) C | ganho RMSE de C sobre P / O / G | p da célula (Holm) | leitura |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in nb.SERIES:
        c = result["cells"][s]
        if not c["ok"]:
            lines.append(
                f"| {LABELS[s]} | {c['n_days']} | n/d | n/d | n/d | n/d | n/d | n/d | {result['verdict'][s]} |"
            )
            continue
        r, sk = c["rmse"], c["skill_rmse"]
        gains = " / ".join(
            f"{100 * sk[k][0]:+.2f} % [{100 * sk[k][1]:+.2f}; {100 * sk[k][2]:+.2f}]".replace(
                ".", ","
            )
            for k in ("P", "O", "G")
        )
        ph = result["p_holm"].get(s)
        pc = c.get("p_cell")
        lines.append(
            f"| {LABELS[s]} | {c['n_days']} | {f(r['P'], 2)} / {f(r['O'], 2)} / {f(r['G'], 2)} / {f(r['C'], 2)} "
            f"| {f(c['crps']['P'], 2)} / {f(c['crps']['C'], 2)} | {f(c['cov_p'], 3)} / {f(c['cov_c'], 3)} | {f(c['p_le']['C'], 3)} "
            f"| {gains} | {f(pc, 4) if pc is not None else 'n/d'} ({f(ph, 4) if ph is not None else 'descritiva'}) | {result['verdict'][s]} |"
        )
    lines += [
        "",
        "P = nossa D+1 das 13h da receita de produção (na eólica do NE, a partir da previsão emitida em 04/11/2026, "
        "a servida é a `ne_points` com prova retroativa e P continua a receita anterior, lida de `shadow/prod_legacy`, "
        "como a H68 registrou); O = `val_previsao`; G = `val_programado`; C = a combinação com os pesos congelados. "
        "O CRPS de O e G é `|y − x|` e favorece C; o RMSE do q50 é a comparação justa. "
        "Dias atrasados (log da noite escrito depois da primeira hora-alvo ou cópia do ONS datada depois): "
        + ", ".join(f"{LABELS[s]} {result['cells'][s]['n_late']}" for s in nb.SERIES)
        + ". Dias contados com o P das 13h pela climatologia do último recurso (`served_by = climatology`; "
        "contam como os outros, porque o pré-registro não tem regra que os tire): "
        + ", ".join(
            f"{LABELS[s]} {result['cells'][s].get('n_clim', 0)}" for s in nb.SERIES
        )
        + ".",
        "",
    ]
    return "\n".join(lines)


def scoreboard(
    root: Path,
    protocol: Mapping,
    config: Mapping,
    gens: Mapping[str, pd.Series],
    cells_fn: Callable[[str], dict],
) -> dict:
    """Cells of every series, the Holm adjustment of the family and the readings."""
    cells = {s: cells_fn(s) for s in nb.SERIES}
    members = list(config["family"])
    adjusted = (
        holm_adjust([cells[s].get("p_cell", 1.0) for s in members], m=len(members))
        if members
        else []
    )
    p_holm = dict(zip(members, (float(x) for x in adjusted), strict=True))
    alpha = float(protocol["promotion"]["alpha"])
    verdicts = {
        s: verdict(
            cells[s],
            s in config["family"],
            p_holm.get(s, 1.0),
            alpha,
            config.get("stop"),
        )
        for s in nb.SERIES
    }
    return {
        "cells": cells,
        "p_holm": p_holm,
        "verdict": verdicts,
        "config": {
            "start": config["start"],
            "stop": config.get("stop"),
            "family": config["family"],
        },
    }


def build(root: Path) -> dict:
    """The scoreboard of the repo at ``root`` (reads the real logs, histories and series)."""
    import forecast_daily as fd
    import forecast_night as fn
    import forecast_plants as fp

    from data.plants import load_plants

    protocol = load_protocol()
    config = nb.load_config(root / "config/night_blend.toml")
    start = pd.Timestamp(config["start"])
    specs = {s.id: s for s in fn.series_specs(root)}
    gens = fn.realized(list(specs.values()), root)
    plants = {p.id: p for p in load_plants(root / "config/plants.toml")}
    out_dir = root / fn.OUT_SUBDIR

    def cell(sid: str) -> dict:
        spec = specs[sid]
        log = night_logs(out_dir, sid, start)
        seed = pd.read_parquet(root / f"data/operational/night/seed_{sid}.parquet")
        if spec.plant_id:
            p_hist = fp._calibration_history(
                plants[spec.plant_id],
                FAR,
                root / "data/operational/plants",
                root / "data/forecasts/plants",
            )  # noqa: SLF001
        else:
            p_hist = fd._calibration_history(spec.tech, FAR, root / "data/forecasts")  # noqa: SLF001
        return score_series(
            spec.cap,
            spec.tech,
            log,
            p_hist,
            c_history(seed, log),
            gens[sid],
            protocol["metric"],
            replay_frame,
            clim_days=climatology_days(
                root / "data/forecasts", plant_id=spec.plant_id, tech=spec.tech
            ),
        )

    return scoreboard(root, protocol, config, gens, cell)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = build(args.root)
    text = render(result, pd.Timestamp.now(tz=nb.TZ).date().isoformat())
    out = args.out or args.root / "data/forecasts/night/scoreboard.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
