#!/usr/bin/env python
"""Our NE aggregate D+1 against the ONS official forecast, wind and solar (H61).

``scripts/ons_compare.py`` compares only two plants with the ONS "Previsao versus
Programado" (``programacao_x_previsao``: ``val_previsao`` and ``val_programado`` per
dispatch point ``cod_usinapdp``, 48 half-hour patamares). This applies the same
protocol to the NE aggregate, built two ways:

* **PDP sum (primary).** The file has ~540 dispatch points of the whole SIN and no
  subsystem column. The subsystem comes from ``programacao_diaria`` (it has
  ``cod_exibicaousina``, ``id_subsistema`` and ``tip_geracao``): a PDP point is
  matched to the entity whose 48 programmed values (``val_geracaoprogramada``) are
  identical to the point's ``val_programado``, on every day of a fixed set of
  fingerprint days. Ties are broken by the code tail. The mapping is judged by the
  MW it covers (``fator_capacidade_2_di``, installed capacity of the NE entities)
  and by the programmed energy it covers.
* **DESSEM balance (secondary).** ``balanco_dessem_detalhe`` is the ONS day-ahead
  program at subsystem level (``val_ger_eolica``, ``val_ger_fotovoltaica`` for
  ``cod_subsistema == "NE"``), published ~16 h BRT of D-1, since 2025-05-23.

Hypothesis, windows, metrics, the decision rule and the mapping rule were frozen
BEFORE any accuracy number of ours against the ONS existed:
``docs/results/ons_compare_ne.md``, section "Pre-registro" (H61). This script only
applies them. Development evidence (the backtest is not locked).

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_compare_ne.py \
        --stage {fetch,map,evaluate,all}
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.sources import ons_curtailment as oc
from data.sources.ons import fetch_prog_prev_day
from evaluation.significance import block_bootstrap_skill as skill_of_means
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import block_bootstrap_skill as skill_of_rmse

logger = logging.getLogger("ons_compare_ne")

CACHE = Path("data/raw/ons_programacao")
XPREV = CACHE / "xprev"  # AAAA_MM_DD.csv.gz, the file as published, gzipped
DESSEM = CACHE / "dessem"  # AAAA_MM_DD.csv
OUT_DIR = Path("data/processed/ons_compare_ne")
RESULTS = OUT_DIR / "results.json"
S3 = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
FIRST_XPREV = date(2024, 10, 1)
FIRST_DESSEM = date(2025, 5, 23)
# Fixed before looking at any accuracy number; spread over seasons and years.
FP_DAYS = (
    date(2024, 12, 10),
    date(2025, 3, 12),
    date(2025, 4, 15),
    date(2025, 6, 10),
    date(2025, 9, 17),
    date(2025, 12, 3),
    date(2026, 1, 21),
    date(2026, 3, 11),
    date(2026, 5, 20),
    date(2026, 7, 15),
    date(2026, 9, 30),
)
FC_MONTHS = ("2025_06", "2026_09")  # fator_capacidade_2_di, capacity of the entities
COVER_MIN = 0.90  # the comparison is made only for a tech whose MW coverage >= this
BACKTEST_START = pd.Timestamp("2025-01-01", tz=FORTALEZA_TZ)
BACKTEST_END = pd.Timestamp("2026-10-12 23:00", tz=FORTALEZA_TZ)
CUT_FRAC = 0.01  # "sem corte": hours with NE cut <= 1 % of the potential
TIPS = {"EÓLICA": "eol", "SOLAR": "sol"}
REFS = ("prev", "prog")
HOLM_M = 4  # (eol, sol) x (prev, prog), descriptive family
PRED = "data/processed/operational_d1_preds_{t}_b_mnwp.parquet"
LIVE_GLOB = "D+1_*.parquet"
LIVE_DIR = Path("data/forecasts")
HOURLY = Path("data/operational/ons_hourly.parquet")
CUT_ROOT = Path("data/raw/ons_curtailment")


# --------------------------------------------------------------------------- #
# Fetch (cache outside git)
# --------------------------------------------------------------------------- #


def _get(url: str) -> bytes | None:
    for attempt in range(3):
        try:
            r = httpx.get(url, timeout=120.0)
        except httpx.HTTPError:
            if attempt == 2:
                raise
            continue
        if r.status_code == 404:
            return None
        if r.status_code < 400:
            return r.content
    raise RuntimeError(f"{url}: HTTP {r.status_code}")


def _write(path: Path, data: bytes) -> None:
    """Atomic: a killed fetch never leaves a half file that looks cached."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_xprev(day: date, force: bool = False) -> bool:
    path = XPREV / f"{day:%Y_%m_%d}.csv.gz"
    if path.exists() and not force:
        return True
    text = fetch_prog_prev_day(day)
    if text is None:
        return False
    _write(path, gzip.compress(text.encode(), compresslevel=6))
    return True


def fetch_dessem(day: date, force: bool = False) -> bool:
    path = DESSEM / f"{day:%Y_%m_%d}.csv"
    if path.exists() and not force:
        return True
    raw = _get(f"{S3}/balanco_dessem_detalhe/BALANCO_DESSEM_DETALHE_{day:%Y_%m_%d}.csv")
    if raw is None:
        return False
    _write(path, raw)
    return True


def fetch_aux() -> None:
    """Fingerprint days of ``programacao_diaria`` and the capacity months."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for d in FP_DAYS:
        p = CACHE / f"PROGRAMACAO_DIARIA_{d:%Y_%m_%d}.csv"
        if not p.exists() and (raw := _get(f"{S3}/programacao_diaria/{p.name}")):
            p.write_bytes(raw)
    for m in FC_MONTHS:
        p = CACHE / f"FC_{m}.csv"
        name = f"FATOR_CAPACIDADE-2_{m}.csv"
        if not p.exists() and (raw := _get(f"{S3}/fator_capacidade_2_di/{name}")):
            p.write_bytes(raw)


def stage_fetch(through: date, workers: int = 16) -> None:
    XPREV.mkdir(parents=True, exist_ok=True)
    DESSEM.mkdir(parents=True, exist_ok=True)
    fetch_aux()
    span = lambda a: [a + timedelta(days=i) for i in range((through - a).days + 1)]  # noqa: E731
    recent = through - timedelta(days=3)
    with ThreadPoolExecutor(workers) as pool:
        x = list(pool.map(lambda d: fetch_xprev(d, d >= recent), span(FIRST_XPREV)))
        e = list(pool.map(lambda d: fetch_dessem(d, d >= recent), span(FIRST_DESSEM)))
    logger.info("xprev: %d/%d days, dessem: %d/%d days", sum(x), len(x), sum(e), len(e))


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #


def read_xprev(raw: str | bytes) -> pd.DataFrame:
    """``cod`` (stripped), ``patamar`` (1..48), ``prev``, ``prog`` (MW)."""
    f = pd.read_csv(
        io.BytesIO(raw if isinstance(raw, bytes) else raw.encode()), sep=";"
    )
    f["cod"] = f["cod_usinapdp"].astype(str).str.strip()
    return f.rename(
        columns={
            "num_patamar": "patamar",
            "val_previsao": "prev",
            "val_programado": "prog",
        }
    )[["cod", "patamar", "prev", "prog"]]


def read_diaria(path: Path) -> pd.DataFrame:
    """Wind and solar entities of ``programacao_diaria``: cod, nom, tip, sub, prog."""
    f = pd.read_csv(path, sep=";", dtype=str)
    f = f[f["tip_geracao"].isin(TIPS)].copy()
    # distributed solar ("MMGD ... Totalizada na Barra") is not a PDP point nor in the
    # dispatched ONS series; it would inflate the energy denominator
    f = f[~f["nom_usina"].str.contains("MMGD", na=False)]
    return pd.DataFrame(
        {
            "cod": f["cod_exibicaousina"].str.strip(),
            "nom": f["nom_usina"].str.strip(),
            "tip": f["tip_geracao"].map(TIPS),
            "sub": f["id_subsistema"].str.strip(),
            "patamar": f["num_patamar"].astype(int),
            "prog": f["val_geracaoprogramada"].astype(float),
        }
    )


def read_day_xprev(day: date) -> pd.DataFrame | None:
    path = XPREV / f"{day:%Y_%m_%d}.csv.gz"
    return read_xprev(path.read_bytes()) if path.exists() else None


def _read_xprev_gz(path: Path) -> pd.DataFrame:
    return read_xprev(gzip.decompress(path.read_bytes()))


# --------------------------------------------------------------------------- #
# Mapping cod_usinapdp -> (subsystem, tech)
# --------------------------------------------------------------------------- #


def _vectors(f: pd.DataFrame, col: str) -> dict[str, tuple[float, ...]]:
    """code -> its 48 values rounded to 2 decimals; only complete vectors."""
    wide = f.pivot_table(index="cod", columns="patamar", values=col, aggfunc="first")
    wide = wide.dropna().round(2)
    return {c: tuple(r) for c, r in zip(wide.index, wide.to_numpy(), strict=True)}


def fingerprint(xp: pd.DataFrame, dia: pd.DataFrame) -> dict[str, list[str]]:
    """PDP code -> entities with the same 48 programmed values (nonzero days only)."""
    by_vec: dict[tuple[float, ...], list[str]] = defaultdict(list)
    for c, v in _vectors(dia, "prog").items():
        by_vec[v].append(c)
    return {
        c: by_vec[v] for c, v in _vectors(xp, "prog").items() if any(v) and v in by_vec
    }


def tail(code: str) -> str:
    """The PDP code and the entity code differ only in the 2-char prefix."""
    return code[2:]


def build_mapping(
    xps: Mapping[date, pd.DataFrame], dias: Mapping[date, pd.DataFrame]
) -> pd.DataFrame:
    """Rule frozen in the pre-registration. Columns: pdp, exib, sub, tip, method.

    1. ``fingerprint``: the entity with the most fingerprint days of identical
       programmed vectors; a tie is broken by equal code tail; a tie that remains
       but whose candidates share subsystem and tech keeps sub/tech with no entity.
    2. ``tail``: a point with no fingerprint hit (zero on all fingerprint days) takes
       the one wind/solar entity with the same code tail, if it is unique.
    3. otherwise ``unmapped``.
    """
    votes: dict[str, Counter] = defaultdict(Counter)
    for d, xp in xps.items():
        for c, cands in fingerprint(xp, dias[d]).items():
            votes[c].update(cands)
    ents = pd.concat(dias.values()).drop_duplicates("cod").set_index("cod")
    by_tail: dict[str, list[str]] = defaultdict(list)
    for e in ents.index:
        by_tail[tail(e)].append(e)
    all_pdp = sorted({c for xp in xps.values() for c in xp["cod"]})
    rows = []
    for c in all_pdp:
        method, exib = "unmapped", None
        if votes[c]:
            top = max(votes[c].values())
            best = sorted(e for e, n in votes[c].items() if n == top)
            if len(best) > 1:
                best = [e for e in best if tail(e) == tail(c)] or best
            if len(best) == 1:
                method, exib = "fingerprint", best[0]
            elif len({(ents.at[e, "sub"], ents.at[e, "tip"]) for e in best}) == 1:
                method, exib = "fingerprint_ambiguous", best[0]
        elif len(by_tail.get(tail(c), [])) == 1:
            method, exib = "tail", by_tail[tail(c)][0]
        if exib is None:
            rows.append((c, None, None, None, method))
        else:
            rows.append((c, exib, ents.at[exib, "sub"], ents.at[exib, "tip"], method))
    return pd.DataFrame(rows, columns=["pdp", "exib", "sub", "tip", "method"])


def read_capacity(path: Path) -> pd.DataFrame:
    """NE entities of ``fator_capacidade_2_di``: id_ons, tip, cap (max MW in month)."""
    f = pd.read_csv(
        path,
        sep=";",
        usecols=["id_subsistema", "nom_tipousina", "id_ons", "val_capacidadeinstalada"],
    )
    f = f[f["id_subsistema"] == "NE"]
    tip = f["nom_tipousina"].map({"Eólica": "eol", "Solar": "sol"})
    cap = f.assign(tip=tip).groupby(["id_ons", "tip"])["val_capacidadeinstalada"].max()
    return cap.rename("cap").reset_index()


def capacity_coverage(mapping: pd.DataFrame, cap: pd.DataFrame) -> dict:
    """MW of NE entities (by tech) that a mapped NE point reaches / all NE MW."""
    ne = mapping[mapping["sub"] == "NE"]
    codes = set(ne["exib"].dropna())
    reach = cap["id_ons"].isin(codes) | cap["id_ons"].isin({"CJU_" + c for c in codes})
    out = {}
    for tip, part in cap.groupby("tip"):
        hit = reach[part.index]
        out[tip] = {
            "mw_ne": round(float(part["cap"].sum()), 1),
            "mw_cobertos": round(float(part["cap"][hit].sum()), 1),
            "cobertura": round(float(part["cap"][hit].sum() / part["cap"].sum()), 4),
            "entidades_ne": len(part),
            "entidades_cobertas": int(hit.sum()),
        }
    return out


def energy_coverage(mapping: pd.DataFrame, xp: pd.DataFrame, dia: pd.DataFrame) -> dict:
    """On one day: programmed MWh of mapped NE points / programmed MWh of all NE
    entities of ``programacao_diaria`` (the complete list), by tech."""
    ne = mapping[mapping["sub"] == "NE"].set_index("pdp")["tip"]
    prog = xp.assign(tip=xp["cod"].map(ne)).dropna(subset=["tip"])
    pdp = prog.groupby("tip")["prog"].sum() * 0.5
    ref = dia[dia["sub"] == "NE"].groupby("tip")["prog"].sum() * 0.5
    return {t: round(float(pdp.get(t, 0.0) / ref[t]), 4) for t in ref.index}


# --------------------------------------------------------------------------- #
# Hourly series
# --------------------------------------------------------------------------- #


def to_hourly(half: pd.DataFrame, value_cols: Sequence[str]) -> pd.DataFrame:
    """``day``, ``patamar`` rows -> hourly BRT mean of the two patamares.

    Patamar 1 is 00:00-00:30 (checked for PDP in ``docs/results/ons_compare.md``;
    for DESSEM by the solar profile being zero at night). An hour missing one of the
    two patamares is dropped, never extrapolated.
    """
    start = pd.to_datetime(half["day"]) + pd.to_timedelta(
        (half["patamar"] - 1) * 30, unit="min"
    )
    h = half.assign(timestamp=start.dt.floor("1h").dt.tz_localize(FORTALEZA_TZ))
    g = h.groupby("timestamp")
    out = g[list(value_cols)].mean()
    return out[g.size() == 2]


def ne_series(
    days: Mapping[date, pd.DataFrame], mapping: pd.DataFrame, tip: str
) -> pd.DataFrame:
    """Hourly NE sum of ``prev``/``prog`` over the mapped NE points of one tech."""
    codes = set(mapping.loc[(mapping["sub"] == "NE") & (mapping["tip"] == tip), "pdp"])
    parts = []
    for d, xp in days.items():
        s = xp[xp["cod"].isin(codes)].groupby("patamar")[["prev", "prog"]].sum()
        parts.append(s.reset_index().assign(day=d.isoformat(), n=len(s)))
    half = pd.concat(parts, ignore_index=True)
    return to_hourly(half, ["prev", "prog"])


def dessem_series(tip: str) -> pd.DataFrame:
    col = {"eol": "val_ger_eolica", "sol": "val_ger_fotovoltaica"}[tip]
    parts = []
    for p in sorted(DESSEM.glob("*.csv")):
        f = pd.read_csv(
            p,
            sep=";",
            usecols=["din_programacaodia", "num_patamar"] + ["cod_subsistema", col],
        )
        f = f[f["cod_subsistema"] == "NE"]
        parts.append(
            pd.DataFrame(
                {
                    "day": f["din_programacaodia"],
                    "patamar": f["num_patamar"],
                    "dessem": f[col],
                }
            )
        )
    return to_hourly(pd.concat(parts, ignore_index=True), ["dessem"])


def read_days(first: date, last: date) -> dict[date, pd.DataFrame]:
    days = {}
    for i in range((last - first).days + 1):
        d = first + timedelta(days=i)
        path = XPREV / f"{d:%Y_%m_%d}.csv.gz"
        if path.exists():
            days[d] = _read_xprev_gz(path)
    return days


# --------------------------------------------------------------------------- #
# Metrics (pure)
# --------------------------------------------------------------------------- #


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def complete_days(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Only days with 24 hours and every column present (a fair comparison)."""
    ok = df.dropna(subset=list(cols))
    day = ok.index.strftime("%Y-%m-%d")
    full = ok.groupby(day).size() == 24
    return ok[full.reindex(day).to_numpy()]


def compare(df: pd.DataFrame, ref: str, *, ci_min_days: int = 30) -> dict:
    """RMSE/MAE of ``ours`` and ``ref``, skills with 7-day block CIs and DM-HLN.

    ``df``: hourly, columns ``y``, ``ours``, ``ref`` (complete days). Skill is
    ``1 - ours/ref`` (positive = we err less). The DM test is on the per-day mean of
    the squared-error difference (HLN, two-sided, lag 7 days).
    """
    if df.empty:
        return {"n_dias": 0, "leitura": "sem dados"}
    day = pd.Series(df.index.strftime("%Y-%m-%d"), index=df.index)
    e_o, e_r = df["ours"] - df["y"], df[ref] - df["y"]
    n_days = int(day.nunique())
    out: dict = {
        "n_dias": n_days,
        "n_horas": len(df),
        "rmse_mw": {
            "nossa": _r(np.sqrt((e_o**2).mean())),
            ref: _r(np.sqrt((e_r**2).mean())),
        },
        "mae_mw": {"nossa": _r(e_o.abs().mean()), ref: _r(e_r.abs().mean())},
        "vies_mw": {"nossa": _r(e_o.mean()), ref: _r(e_r.mean())},
    }
    if n_days < ci_min_days:
        out["skill_rmse"] = {
            "valor": _r(1 - out["rmse_mw"]["nossa"] / out["rmse_mw"][ref]),
            "ic95": None,
        }
        out["skill_mae"] = {
            "valor": _r(1 - out["mae_mw"]["nossa"] / out["mae_mw"][ref]),
            "ic95": None,
        }
        out["dm_hln_p"] = None
        out["leitura"] = "sem IC (< 30 dias)"
        return out
    p, lo, hi = skill_of_rmse(df["y"], df["ours"], df[ref], day)
    out["skill_rmse"] = {"valor": _r(p), "ic95": [_r(lo), _r(hi)]}
    p, lo, hi = skill_of_means(e_o.abs(), e_r.abs(), day)
    out["skill_mae"] = {"valor": _r(p), "ic95": [_r(lo), _r(hi)]}
    dm = dm_test_by_day(e_o**2, e_r**2, day.to_numpy(), lag=7)
    out["dm_hln_p"] = float(dm.p_value)
    out["dm_hln_dif_media_mw2"] = _r(dm.mean_diff, 1)
    sq = pd.DataFrame({"o": e_o**2, "r": e_r**2}).groupby(day.to_numpy()).mean()
    out["pct_dias_vencidos"] = _r(100 * (sq["o"] < sq["r"]).mean(), 1)
    lo_, hi_ = out["skill_rmse"]["ic95"]
    out["leitura"] = "ganhamos" if lo_ > 0 else "perdemos" if hi_ < 0 else "empate"
    return out


def windows(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    days = sorted(set(df.index.strftime("%Y-%m-%d")))
    year = df.index.year
    return {
        "todo": df,
        "2025": df[year == 2025],
        "2026": df[year == 2026],
        "ultimos_90_dias": df[df.index.strftime("%Y-%m-%d").isin(days[-90:])],
    }


# --------------------------------------------------------------------------- #
# Evaluate
# --------------------------------------------------------------------------- #


def realized() -> pd.DataFrame:
    h = pd.read_parquet(HOURLY).set_index("timestamp")
    return h.rename(columns={"ne_eol": "y_eol", "ne_sol": "y_sol"})


def ne_cut(tip: str) -> pd.Series:
    """NE hourly curtailed share of the potential (``cut_frac``), 2024-02 on."""
    months = pd.period_range("2024-02", "2026-10", freq="M")
    return oc.load_hourly(tip, CUT_ROOT, months)["cut_frac"]


def backtest_frame(tip: str, series: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Production walk-forward q50 (``ours``), D-1 same hour (``pers``), the ONS
    series and the realized ``y``, hourly, inside the scored window."""
    p = pd.read_parquet(PRED.format(t=tip))
    idx = pd.DatetimeIndex(p["target_time"], name="timestamp")
    ours = pd.DataFrame(
        {"ours": p["q0.5"].to_numpy(), "pers": p["same_hour_d1"].to_numpy()}, index=idx
    )
    df = ours.join(series).join(y.rename("y"))
    return df[(df.index >= BACKTEST_START) & (df.index <= BACKTEST_END)]


def live_frame(tip: str, series: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Locked issues (``data/forecasts/D+1_*.parquet``) against the same series."""
    logs = pd.concat(
        (pd.read_parquet(f) for f in sorted(LIVE_DIR.glob(LIVE_GLOB))),
        ignore_index=True,
    )
    logs = logs[logs["tech"] == tip].drop_duplicates("target_time", keep="last")
    idx = pd.DatetimeIndex(logs["target_time"], name="timestamp")
    ours = pd.DataFrame({"ours": logs["q50"].to_numpy(dtype=float)}, index=idx)
    return ours.join(series).join(y.rename("y"))


def fc_programmed(path: Path, tip: str) -> pd.Series:
    """NE hourly programmed MW of the ``fator_capacidade_2_di`` file (all entities)."""
    f = pd.read_csv(
        path,
        sep=";",
        usecols=[
            "id_subsistema",
            "nom_tipousina",
            "din_instante",
            "val_geracaoprogramada",
        ],
    )
    name = {"eol": "Eólica", "sol": "Solar"}[tip]
    f = f[(f["id_subsistema"] == "NE") & (f["nom_tipousina"] == name)]
    ts = pd.to_datetime(f["din_instante"], format="ISO8601").dt.tz_localize(
        FORTALEZA_TZ
    )
    return f.groupby(ts)["val_geracaoprogramada"].sum().rename("fc_prog")


def month_energy_check(series: pd.DataFrame, tip: str) -> dict:
    """Mapped PDP ``prog`` against the official NE programmed MW, per FC month."""
    out = {}
    for m in FC_MONTHS:
        fc = fc_programmed(CACHE / f"FC_{m}.csv", tip)
        j = series[["prog"]].join(fc, how="inner").dropna()
        out[m] = {
            "horas": len(j),
            "soma_pdp_sobre_soma_fc": _r(j["prog"].sum() / j["fc_prog"].sum(), 4),
            "rmse_mw": _r(np.sqrt(((j["prog"] - j["fc_prog"]) ** 2).mean())),
            "media_fc_mw": _r(j["fc_prog"].mean()),
        }
    return out


def unmapped_share(days: Mapping[date, pd.DataFrame], mapping: pd.DataFrame) -> dict:
    """Share of the SIN-wide ``val_previsao`` energy in points with no mapping, and the
    NE share that rests on the tail rule (the weakest link), over the whole cache."""
    method = mapping.set_index("pdp")["method"]
    sub_tip = mapping.set_index("pdp")[["sub", "tip"]]
    tot: Counter = Counter()
    for xp in days.values():
        e = xp.groupby("cod")["prev"].sum() * 0.5
        m = method.reindex(e.index).fillna("unmapped")
        tot["all"] += e.sum()
        tot["unmapped"] += e[m == "unmapped"].sum()
        ne = sub_tip.reindex(e.index)["sub"] == "NE"
        tot["ne"] += e[ne].sum()
        tot["ne_tail"] += e[ne & (m == "tail")].sum()
    return {
        "unmapped_sobre_sin": _r(tot["unmapped"] / tot["all"], 4),
        "tail_sobre_ne": _r(tot["ne_tail"] / tot["ne"], 4),
    }


def tech_block(bt: pd.DataFrame, cut: pd.Series) -> dict:
    """Both references in every window, plus the no-curtailment hours."""
    out = {}
    for ref in REFS:
        wins = {k: compare(w, ref) for k, w in windows(bt).items() if len(w)}
        wins["sem_corte"] = compare(bt[cut.reindex(bt.index) <= CUT_FRAC], ref)
        out[ref] = wins
    return out


def evaluate() -> dict:
    mapping = pd.read_csv(OUT_DIR / "mapping.csv", dtype=str)
    cover = json.loads((OUT_DIR / "coverage.json").read_text())
    days = read_days(FIRST_XPREV, date.today() + timedelta(days=2))
    real = realized()
    fp_only = mapping[mapping["method"].str.startswith("fingerprint")]
    res: dict = {
        "cobertura": cover,
        "ultimo_dia_xprev": max(days).isoformat(),
        "pontos_nao_mapeados": unmapped_share(days, mapping),
        "tech": {},
    }
    p_dm: dict[str, float] = {}
    for tip in ("eol", "sol"):
        floor = min(c[tip]["cobertura"] for c in cover["capacidade"].values())
        entry: dict = {
            "cobertura_mw_minima": floor,
            "gate_ok": bool(floor >= COVER_MIN),
        }
        res["tech"][tip] = entry
        if not entry["gate_ok"]:
            continue
        series, y = ne_series(days, mapping, tip), real[f"y_{tip}"]
        need = ["ours", "pers", "prev", "prog", "y"]
        bt = complete_days(backtest_frame(tip, series, y), need)
        entry["checagem_energia_mensal"] = month_energy_check(series, tip)
        entry["medias_mw"] = {
            c: _r(bt[c].mean()) for c in ("y", "ours", "prev", "prog")
        }
        entry["rmse_persistencia_mw"] = _r(
            np.sqrt(((bt["pers"] - bt["y"]) ** 2).mean())
        )
        cut = ne_cut(tip)
        entry["horas_com_corte_pct"] = _r(
            100 * (cut.reindex(bt.index) > CUT_FRAC).mean(), 1
        )
        entry.update(tech_block(bt, cut))
        for ref in REFS:
            p_dm[f"{tip}_{ref}"] = entry[ref]["todo"]["dm_hln_p"]
        fp = complete_days(backtest_frame(tip, ne_series(days, fp_only, tip), y), need)
        entry["sensibilidade_so_fingerprint"] = {r: compare(fp, r) for r in REFS}
        live = complete_days(live_frame(tip, series, y), ["ours", "prev", "prog", "y"])
        entry["ao_vivo"] = {r: compare(live, r) for r in REFS} if len(live) else None
        ds = dessem_series(tip)
        sec = complete_days(backtest_frame(tip, ds, y), ["ours", "dessem", "y"])
        sec = sec[sec.index >= pd.Timestamp(FIRST_DESSEM, tz=FORTALEZA_TZ)]
        like = complete_days(backtest_frame(tip, series.join(ds), y), [*need, "dessem"])
        like = like[like.index >= pd.Timestamp(FIRST_DESSEM, tz=FORTALEZA_TZ)]
        entry["dessem"] = {
            "media_dessem_mw": _r(sec["dessem"].mean()),
            "media_realizado_mw": _r(sec["y"].mean()),
            "dessem": compare(sec, "dessem"),
            "mesmos_dias_pdp_prev": compare(like, "prev"),
            "mesmos_dias_dessem": compare(like, "dessem"),
        }
    keys = list(p_dm)
    adj = holm_adjust([p_dm[k] for k in keys], m=HOLM_M) if keys else []
    res["p_dm_hln"] = {k: float(p_dm[k]) for k in keys}
    res["p_dm_hln_holm_m4"] = {k: float(a) for k, a in zip(keys, adj, strict=True)}
    return res


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def stage_map() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xps = {d: _read_xprev_gz(XPREV / f"{d:%Y_%m_%d}.csv.gz") for d in FP_DAYS}
    dias = {
        d: read_diaria(CACHE / f"PROGRAMACAO_DIARIA_{d:%Y_%m_%d}.csv") for d in FP_DAYS
    }
    mapping = build_mapping(xps, dias)
    mapping.to_csv(OUT_DIR / "mapping.csv", index=False)
    cover = {
        "pontos_pdp": len(mapping),
        "metodo": mapping["method"].value_counts().to_dict(),
        "capacidade": {
            m: capacity_coverage(mapping, read_capacity(CACHE / f"FC_{m}.csv"))
            for m in FC_MONTHS
        },
        "energia_programada_ne": {
            d.isoformat(): energy_coverage(mapping, xps[d], dias[d]) for d in FP_DAYS
        },
    }
    (OUT_DIR / "coverage.json").write_text(
        json.dumps(cover, indent=1, ensure_ascii=False)
    )
    return cover


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage", choices=("fetch", "map", "evaluate", "all"), default="all"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.stage in ("fetch", "all"):
        stage_fetch((pd.Timestamp.now(tz=FORTALEZA_TZ) + timedelta(days=1)).date())
    if args.stage in ("map", "all"):
        print(json.dumps(stage_map(), indent=1, ensure_ascii=False))
    if args.stage in ("evaluate", "all"):
        res = evaluate()
        RESULTS.write_text(
            json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False)
        )
        print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
