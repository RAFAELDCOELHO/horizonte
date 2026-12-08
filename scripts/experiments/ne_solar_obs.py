#!/usr/bin/env python
"""H104a: the ONS measured plant irradiance of D-1 in the NE solar D+1.

Pre-registered in ``docs/results/ne_solar_obs.md`` (section "Pré-registro", commit
77a2a99, before any code). Development data only: the gate G104 decides whether S
becomes a candidate shadow, never a promotion.

* ``--stage fetch``: the monthly ``RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_AAAA_MM.parquet``
  (2024-04..2026-10) of the ONS bucket into ``data/raw/ons_detail_sol/`` (one GET per
  missing month, schema checked, sha256 / Last-Modified in a manifest); only the two
  ONS hosts resolve.
* ``--stage parity``: the 12:07 BRT copies of ``data/ons_detail/fotovoltaica/`` against
  the consolidated month, the share of post-operation rows, the publication times;
  written to the doc before any gate number. No network.
* ``--stage describe``: arms P (production, bit for bit against the cache), S = P + the
  five columns and Sp (the columns of a donor day of the same month); gate G104, the
  descriptives and the standard metrics against the ONS. No network.

    PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python \\
        scripts/experiments/ne_solar_obs.py --stage fetch
    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_solar_obs.py --stage describe

Nothing in ``src/`` changes.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from algo_gate import block_skill_ci, jsonable, num, pct, pt, write_result, yes

from data.contracts import FORTALEZA_TZ
from data.operational import clearsky_ghi, obs_cutoff
from models.forecasting import LeakageError

logger = logging.getLogger("ne_solar_obs")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_obs.md"
RAW = ROOT / "data" / "raw" / "ons_detail_sol"
MANIFEST = RAW / "manifest.json"
ARCHIVE = ROOT / "data" / "ons_detail" / "fotovoltaica"
SIGA_CSV = ROOT / "data" / "raw" / "aneel_siga" / "siga-empreendimentos-geracao.csv"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_obs"
PREREG_SHA = "c7ddcc6115ae"
SERIES = "ne_sol"
TECH = "fotovoltaica"
MONTHS = pd.period_range("2024-04", "2026-10", freq="M")
IRR_MAX = 1500.0  # W/m2
VALID_SHARE = 0.5  # valid weight / matched weight of a half hour
SUN_G = 50.0  # W/m2, clear-sky threshold of a sun hour (H95's g0)
DAY_SHARE = 0.5  # sun hours of D-1 with a measured value
MODELS = {"gfs": "nwp_", "ifs": "nwp_ifs_", "icon": "nwp_icon_"}
OBS_COLS = ["obs_irr_d1", "obs_kt_d1", *(f"obs_err_{m}_d1" for m in MODELS)]
ARMS = ("P", "S", "Sp")
PAIRS = {"S vs P": ("S", "P"), "S vs Sp": ("S", "Sp"), "Sp vs P": ("Sp", "P")}
COVER = (0.78, 0.82)  # 0.80 +- 0.02
PIT_SLACK = 0.01
READ_COLS = [
    "id_subsistema",
    "id_ons",
    "ceg",
    "din_instante",
    "val_irradianciaverificado",
    "flg_dadoirradianciainvalido",
    "flg_dadoirradianciasupervisaoinvalido",
    "nom_origemirradiancia",
]


# --------------------------------------------------------------------------- #
# Plant rows -> NE half hours -> hours -> the five columns (pure; tested)
# --------------------------------------------------------------------------- #


def ceg_core(ceg: pd.Series) -> pd.Series:
    """The 6 digits between the third dot and the hyphen (``UFV.RS.BA.049939-0.01``)."""
    return ceg.astype("string").str.extract(
        r"^[^.]+\.[^.]+\.[^.]+\.(\d{6})-", expand=False
    )


def siga_weights(path: Path = SIGA_CSV) -> pd.Series:
    """SIGA ``MdaPotenciaFiscalizadaKw`` / 1000 (MW) of the UFV rows by ``IdeNucleoCEG``
    (the latest ``DatInicioVigencia`` if a core repeats)."""
    t = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8")
    t = t[t["SigTipoGeracao"] == "UFV"].sort_values("DatInicioVigencia", kind="stable")
    t = t.drop_duplicates("IdeNucleoCEG", keep="last")
    kw = t["MdaPotenciaFiscalizadaKw"].str.replace(",", ".").astype(float)
    return pd.Series(kw.to_numpy() / 1000.0, index=t["IdeNucleoCEG"].to_numpy())


def valid_rows(rows: pd.DataFrame) -> np.ndarray:
    """Neither flag = 1 and the irradiance present, >= 0 and <= 1500 W/m2."""
    irr = rows["val_irradianciaverificado"]
    return (
        (rows["flg_dadoirradianciainvalido"] != 1)
        & (rows["flg_dadoirradianciasupervisaoinvalido"] != 1)
        & irr.notna()
        & (irr >= 0)
        & (irr <= IRR_MAX)
    ).to_numpy()


def halfhourly(rows: pd.DataFrame, weights: pd.Series) -> tuple[pd.Series, dict]:
    """NE weighted mean of the valid plants per ``din_instante`` (naive BRT, interval
    start); NaN where the valid weight is < 50 % of the matched plants' weight. Also
    the counts of rows, matched rows and unmatched plants."""
    r = rows.drop_duplicates(["id_ons", "din_instante"], keep="last")
    w = ceg_core(r["ceg"]).map(weights).to_numpy(float)
    matched = np.isfinite(w)
    stats = {
        "rows": len(r),
        "matched": int(matched.sum()),
        "plants": int(r["id_ons"].nunique()),
        "unmatched_plants": sorted(set(r.loc[~matched, "id_ons"].astype(str))),
    }
    r, w = r[matched], w[matched]
    ok = valid_rows(r)
    wv = np.where(ok, w, 0.0)
    x = np.where(ok, r["val_irradianciaverificado"].to_numpy(float), 0.0)
    g = (
        pd.DataFrame(
            {"ts": r["din_instante"].to_numpy(), "w": w, "wv": wv, "wx": wv * x}
        )
        .groupby("ts")
        .sum()
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        hh = (g["wx"] / g["wv"]).where(g["wv"] >= VALID_SHARE * g["w"])
    hh = hh.where(g["wv"] > 0)
    hh.index = pd.DatetimeIndex(hh.index)
    stats["valid"] = int(ok.sum())
    return hh.sort_index(), stats


def hourly(hh: pd.Series) -> pd.Series:
    """Hour h (start) = mean of the valid half hours h:00 and h:30."""
    return hh.groupby(pd.DatetimeIndex(hh.index).floor("h")).mean()


def nwp_table(frame: pd.DataFrame, sites: Sequence[str]) -> pd.DataFrame:
    """Per target hour (naive BRT): the three-site mean of each model's
    ``shortwave_radiation_next`` (the mean of [h, h + 1)) and the row's issue day."""
    tt = (
        pd.DatetimeIndex(frame["target_time"])
        .tz_convert(FORTALEZA_TZ)
        .tz_localize(None)
    )
    out = pd.DataFrame({"issue": pd.DatetimeIndex(frame["issue_date"])}, index=tt)
    for m, pre in MODELS.items():
        cols = [f"{pre}shortwave_radiation_next_{s}" for s in sites]
        out[m] = frame[cols].mean(axis=1, skipna=False).to_numpy(float)
    if out.index.duplicated().any():
        raise ValueError("a target hour appears in more than one issue day")
    return out


def obs_features(
    irr_h: pd.Series,
    days: Sequence[Any],
    nwp: pd.DataFrame | None,
    sites: Sequence[str],
) -> pd.DataFrame:
    """The five columns per issue day D, from the hours of D-1 only (and the NWP of the
    issue D-2 for D-1). Raises LeakageError if an NWP row of another issue enters."""
    days = pd.DatetimeIndex(days)
    issue = np.repeat(days.to_numpy(), 24)
    hours = pd.DatetimeIndex(
        np.repeat((days - pd.Timedelta(days=1)).to_numpy(), 24)
    ) + pd.to_timedelta(np.tile(np.arange(24), len(days)), "h")
    cs = clearsky_ghi(list(sites), hours.tz_localize(FORTALEZA_TZ)).to_numpy(float)
    irr = irr_h.reindex(hours).to_numpy(float)
    sun = cs >= SUN_G
    has = sun & np.isfinite(irr)
    long = pd.DataFrame(
        {
            "issue": issue,
            "sun": sun,
            "has": has,
            "irr": np.where(has, irr, np.nan),
            "cs": np.where(has, cs, np.nan),
        }
    )
    for m in MODELS:
        if nwp is None:
            long[m] = np.nan
            continue
        sel = nwp.reindex(hours)
        from_issue = pd.DatetimeIndex(sel["issue"])
        bad = from_issue.notna() & (
            from_issue != pd.DatetimeIndex(issue) - pd.Timedelta(days=2)
        )
        if bad.any():
            raise LeakageError(
                f"H104: NWP of another issue than D-2 on {int(bad.sum())} hour(s)"
            )
        v = sel[m].to_numpy(float)
        long[m] = np.where(has & np.isfinite(v), v - irr, np.nan)
    g = long.groupby("issue")
    n_sun, n_has = g["sun"].sum(), g["has"].sum()
    ok = (n_has > 0) & (n_has >= DAY_SHARE * n_sun)
    feat = pd.DataFrame(index=days)
    feat["obs_irr_d1"] = g["irr"].mean().where(ok)
    feat["obs_kt_d1"] = (g["irr"].sum() / g["cs"].sum()).where(ok)
    for m in MODELS:
        feat[f"obs_err_{m}_d1"] = g[m].mean().where(ok)
    feat.index.name = "issue_date"
    return feat[OBS_COLS]


def with_obs(frame: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """The frame with the five columns of its issue day (index and rows kept)."""
    return frame.drop(columns=OBS_COLS, errors="ignore").join(feat, on="issue_date")


def placebo(fs: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Sp: the five columns of a donor issue day of the same month (H90's rule)."""
    from sol_twostage import placebo_days

    return placebo_days(fs, OBS_COLS, seed)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def month_path(month: pd.Period) -> Path:
    return (
        RAW
        / f"RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_{month.year}_{month.month:02d}.parquet"
    )


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_schema(raw: bytes) -> None:
    import archive_ons_detail as aod

    from data.exceptions import SourceError

    got = pq.read_table(io.BytesIO(raw)).schema.remove_metadata()
    if not got.equals(aod.SCHEMAS[TECH]):
        raise SourceError(f"{TECH}: schema changed: {got}")


def fetch() -> dict[str, Any]:
    """One GET per missing month (the archiver's URL and client); ONS hosts only."""
    import archive_ons_detail as aod

    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    with aod.make_client() as client:
        for m in MONTHS:
            path = month_path(m)
            if path.exists() and path.name in manifest:
                continue
            url = aod.url_for(TECH, date(m.year, m.month, 1))
            response = aod._get(client, url)
            response.raise_for_status()
            check_schema(response.content)
            part = path.with_suffix(".part")
            part.write_bytes(response.content)
            part.replace(path)
            manifest[path.name] = {
                "url": url,
                "sha256": _sha(path),
                "bytes": path.stat().st_size,
                "last_modified": response.headers.get("Last-Modified", ""),
                "fetched_utc": pd.Timestamp.now("UTC").floor("s").isoformat(),
            }
            MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            logger.info("fetched %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    return manifest


def read_month(month: pd.Period) -> pd.DataFrame:
    path = month_path(month)
    if not path.exists():
        raise SystemExit(f"{path} missing: run --stage fetch")
    t = pq.read_table(path, columns=READ_COLS).to_pandas()
    return t[t["id_subsistema"] == "NE"]


def load_history(weights: pd.Series) -> tuple[pd.Series, dict]:
    """NE half hours of every month (consolidated history), and what was found."""
    parts, stats = [], {}
    for m in MONTHS:
        hh, s = halfhourly(read_month(m), weights)
        parts.append(hh)
        stats[str(m)] = s
    hh = pd.concat(parts)
    return hh[~hh.index.duplicated(keep="last")].sort_index(), stats


# --------------------------------------------------------------------------- #
# Parity (no network; before any gate number)
# --------------------------------------------------------------------------- #


def row_diff(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    """Plant x half-hour rows of two copies: counts, rows whose irradiance or flags
    differ, max |difference| of the irradiance (W/m2)."""
    keys = ["id_ons", "din_instante"]
    cols = [
        "val_irradianciaverificado",
        "flg_dadoirradianciainvalido",
        "flg_dadoirradianciasupervisaoinvalido",
    ]
    m = a[[*keys, *cols]].merge(
        b[[*keys, *cols]], on=keys, how="outer", suffixes=("_a", "_b"), indicator=True
    )
    both = m["_merge"] == "both"
    ia, ib = m["val_irradianciaverificado_a"], m["val_irradianciaverificado_b"]
    irr_diff = both & ~((ia == ib) | (ia.isna() & ib.isna()))
    flag_diff = both & (
        (m["flg_dadoirradianciainvalido_a"] != m["flg_dadoirradianciainvalido_b"])
        | (
            m["flg_dadoirradianciasupervisaoinvalido_a"]
            != m["flg_dadoirradianciasupervisaoinvalido_b"]
        )
    )
    d = (ia - ib).abs()[both]
    return {
        "rows_a": int(len(a)),
        "rows_b": int(len(b)),
        "both": int(both.sum()),
        "irr_diff": int(irr_diff.sum()),
        "flag_diff": int(flag_diff.sum()),
        "max_abs": float(d.max()) if d.notna().any() else 0.0,
    }


def parity() -> dict[str, Any]:
    from archive_ons_detail import read_meta

    from data.merge import TECH_SITES

    sites = TECH_SITES["sol"]
    weights = siga_weights()
    month = read_month(pd.Period("2026-10", "M"))
    copies = []
    for path in sorted(ARCHIVE.glob("*.parquet")):
        day = pd.Timestamp(path.name.split(".")[0])
        copy = pq.read_table(path).to_pandas()
        cons = month[
            (month["din_instante"] >= day)
            & (month["din_instante"] < day + pd.Timedelta(days=1))
        ]
        feats = {}
        for label, rows in (("copia", copy), ("consolidado", cons)):
            hh, _ = halfhourly(rows, weights)
            feats[label] = (
                obs_features(hourly(hh), [day + pd.Timedelta(days=1)], None, sites)
                .iloc[0]
                .to_dict()
            )
        meta = read_meta(path)
        copies.append(
            {
                "file": path.name,
                "day": str(day.date()),
                "version": meta.get("version"),
                "last_modified": meta.get("last_modified"),
                "fetched_utc": meta.get("fetched_utc"),
                "diff": row_diff(copy, cons),
                "feat": feats,
            }
        )
    origin = {}
    for m in MONTHS[MONTHS >= pd.Period("2025-01", "M")]:
        t = read_month(m)
        origin[str(m)] = {
            "rows": int(len(t)),
            "not_supervisao": int((t["nom_origemirradiancia"] != "Supervisão").sum()),
        }
    manifest = json.loads(MANIFEST.read_text())
    return {"copies": copies, "origin": origin, "manifest": manifest}


def _brt(http_date: str) -> str:
    if not http_date:
        return "—"
    return (
        pd.Timestamp(http_date).tz_convert(FORTALEZA_TZ).strftime("%Y-%m-%d %H:%M:%S")
    )


def _n(v: int) -> str:
    """Thousands with a space (a bare 7+ digit run reads as a commit hash)."""
    return f"{v:,}".replace(",", " ")


def _f(v: Any, digits: int = 2) -> str:
    return "NaN" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def render_parity(p: dict[str, Any]) -> str:
    out = [
        "### Paridade e hora de publicação (medidas antes de qualquer número do portão)",
        "",
        "Gerado por `--stage parity` (sem rede) a partir do que `--stage fetch` baixou (só hosts do ONS).",
        "",
        "**1. Cópia das 12:07 (e a das 19h) contra o histórico consolidado.** Cada cópia de `data/ons_detail/fotovoltaica/` (dia D−1, só o NE) contra as linhas do mesmo dia no mês 2026-10 baixado pelo `fetch`; linhas = usina × meia hora; as colunas da emissão D calculadas com cada lado (os erros do NWP ficam fora: as emissões D−2 dessas datas não estão no quadro de produção).",
        "",
        "| arquivo | versão | Last-Modified (BRT) | linhas cópia / consolidado / em ambos | irradiância diferente | flag diferente | \\|Δ\\| máx. (W/m²) | `obs_irr_d1` cópia / consolidado | `obs_kt_d1` cópia / consolidado |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in p["copies"]:
        d, fc, fk = c["diff"], c["feat"]["copia"], c["feat"]["consolidado"]
        share = d["irr_diff"] / d["both"] if d["both"] else float("nan")
        out.append(
            f"| `{c['file']}` | {c['version']} | {_brt(c['last_modified'])} | {d['rows_a']} / {d['rows_b']} / {d['both']} | {d['irr_diff']} ({100 * share:.2f} %) | {d['flag_diff']} | {d['max_abs']:.2f} | {_f(fc['obs_irr_d1'])} / {_f(fk['obs_irr_d1'])} | {_f(fc['obs_kt_d1'], 4)} / {_f(fk['obs_kt_d1'], 4)} |"
        )
    out += [
        "",
        '**2. Revisão no histórico.** Linhas do NE (usina × meia hora) com `nom_origemirradiancia` diferente de "Supervisão" (dado do agente na pós-operação), por mês:',
        "",
        "| mês | linhas | não Supervisão | fração |",
        "|---|---|---|---|",
    ]
    for m, o in p["origin"].items():
        out.append(
            f"| {m} | {_n(o['rows'])} | {_n(o['not_supervisao'])} | {100 * o['not_supervisao'] / max(o['rows'], 1):.3f} % |"
        )
    out += [
        "",
        "**3. Hora de publicação.** As cópias arquivadas acima têm `Last-Modified` de D às horas da tabela 1 (BRT). Os arquivos mensais do `fetch` (só a última gravação; não dão a hora da primeira publicação de cada dia):",
        "",
        "| arquivo | Last-Modified (BRT) | baixado (UTC) | tamanho | sha256 |",
        "|---|---|---|---|---|",
    ]
    for name, e in sorted(p["manifest"].items()):
        out.append(
            f"| `{name}` | {_brt(e['last_modified'])} | {e['fetched_utc']} | {e['bytes'] / 1e6:.2f} MB | `{e['sha256']}` |"
        )
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# The arms (real data)
# --------------------------------------------------------------------------- #


def provenance() -> dict[str, Any]:
    import lightgbm

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    script = str(Path(__file__).resolve().relative_to(ROOT))
    return {
        "git_head": git("rev-parse", "HEAD"),
        "script_dirty": bool(git("status", "--porcelain", "--", script)),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "siga_sha256": _sha(SIGA_CSV),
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
            **q50,
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*ARMS, "prev", "prog"]
    pairs = [("S", "P"), ("S", "prog"), ("P", "prog"), ("Sp", "P")]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, np.nan, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=pairs)
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(fs: pd.DataFrame, feats: list[str]) -> dict[str, Any]:
    """Gain share of the five columns in S's last monthly fit (the three quantiles)."""
    from operational_d1 import NWP_TRAIN_START

    from models.d1 import D1QuantileModel

    last = fs["issue_date"].max().to_period("M").to_timestamp()
    train = fs[
        (fs["issue_date"] >= NWP_TRAIN_START) & (fs["target_time"] <= obs_cutoff(last))
    ]
    model = D1QuantileModel(feats).fit(train)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    nan_train = {c: int(train[c].isna().sum()) for c in OBS_COLS}
    return {
        "month": str(last.date()),
        "n": len(feats),
        "share": {c: share[c] for c in OBS_COLS},
        "rank": {c: 1 + ranked.index(c) for c in OBS_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
        "train_rows": len(train),
        "nan_train": nan_train,
    }


def run() -> dict[str, Any]:  # noqa: PLR0915
    import ne_solar_kt as kt
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    from data.merge import TECH_SITES

    sites = TECH_SITES["sol"]
    world = ne_world("sol")
    frame, feats = world["frame"], world["feats"]
    snapshot = frame.copy()
    weights = siga_weights()
    hh, load_stats = load_history(weights)
    days = pd.DatetimeIndex(sorted(frame["issue_date"].unique()))
    feat = obs_features(hourly(hh), days, nwp_table(frame, sites), sites)
    fs = with_obs(frame, feat)
    fsp = placebo(fs)
    feats_s = [*feats, *OBS_COLS]
    load = {"start": os.getloadavg()}
    raws = {"P": kt.walk_forward_arm(frame, feats)}
    logger.info("arm S")
    raws["S"] = kt.walk_forward_arm(fs, feats_s)
    logger.info("arm Sp")
    raws["Sp"] = kt.walk_forward_arm(fsp, feats_s)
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
    # S vs P by tercile of obs_kt_d1 (terciles over the scored days with a value)
    kt_row = rows["issue_date"].map(feat["obs_kt_d1"]).to_numpy(float)[ok]
    day_kt = pd.Series(kt_row, index=d["P"]["days"]).groupby(level=0).first().dropna()
    cuts = np.quantile(day_kt.to_numpy(), [1 / 3, 2 / 3])
    groups = {
        "baixo": np.isfinite(kt_row) & (kt_row < cuts[0]),
        "médio": np.isfinite(kt_row) & (kt_row >= cuts[0]) & (kt_row < cuts[1]),
        "alto": np.isfinite(kt_row) & (kt_row >= cuts[1]),
        "sem valor": ~np.isfinite(kt_row),
    }
    terciles = {}
    for name, sel in groups.items():
        if sel.any():
            terciles[name] = {
                "days": int(len(np.unique(d["S"]["days"][sel]))),
                "crps": list(
                    block_skill_ci(
                        d["S"]["crps_row"][sel],
                        d["P"]["crps_row"][sel],
                        d["S"]["days"][sel],
                    )
                ),
            }
    window = fs[
        (fs["issue_date"] >= pd.Timestamp("2025-01-01"))
        & (fs["issue_date"] <= pd.Timestamp("2026-10-12"))
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *kt.Q]].to_parquet(OUT_DIR / f"raw_{k}.parquet")
    feat.to_parquet(OUT_DIR / "obs_features.parquet")
    unmatched = sorted({p for s in load_stats.values() for p in s["unmatched_plants"]})
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": len(feats),
        "equality": equality_ne(raws["P"], "sol"),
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
        "terciles": terciles,
        "kt_cuts": cuts.tolist(),
        "nan_window": {c: float(window[c].isna().mean()) for c in OBS_COLS},
        "importance": importance(fs, feats_s),
        "load": load,
        "history": {
            "rows": int(sum(s["rows"] for s in load_stats.values())),
            "matched": int(sum(s["matched"] for s in load_stats.values())),
            "valid": int(sum(s["valid"] for s in load_stats.values())),
            "unmatched_plants": unmatched,
            "halfhours": int(len(hh)),
            "halfhours_nan": int(hh.isna().sum()),
            "first": str(hh.index.min()),
            "last": str(hh.index.max()),
            "weights_mw": float(weights.sum()),
        },
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in ARMS}),
    }


def gate(r: dict[str, Any]) -> dict[str, Any]:
    """G104, one cell; ``family``: it holds and S beats P in the 2026 cut with CI > 0 in
    CRPS and RMSE."""
    c, a = r["cmp"]["S vs P"], r["arms"]
    items = {
        "1_vs_P": bool(c["crps_1"][1] > 0),
        "2_placebo": bool(r["cmp"]["S vs Sp"]["crps_1"][1] > 0),
        "3_item6": bool(c["crps95_2026"][0] >= 0),
        "4_rmse": bool(c["rmse"][0] >= 0),
        "5_calib": bool(
            COVER[0] <= a["S"]["cover"] <= COVER[1]
            and a["S"]["pit_dev"] <= a["P"]["pit_dev"] + PIT_SLACK
        ),
        "6_equality": bool(r["equality"]["ok"]),
    }
    holds = all(items.values())
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0),
        "label": "candidata" if holds else "descritiva",
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_vs_P": "1 S contra P com IC 95 % > 0",
    "2_placebo": "2 S contra Sp com IC 95 % > 0",
    "3_item6": "3 item 6: ganho de S contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE do q50 de S contra P ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01",
    "6_equality": "6 P bit a bit com o cache",
}


def _pp(block: dict | None, m: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][m][k]
    return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}; {100 * v[2]:.2f}]".replace(".", ",")


def _dpp(block: dict | None, pair: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][pair][k]
    return f"{100 * v[0]:+.2f} [{100 * v[1]:+.2f}; {100 * v[2]:+.2f}]".replace(".", ",")


def render(
    r: dict[str, Any], g: dict[str, Any], prov: dict, par: dict, today: str
) -> str:  # noqa: PLR0915
    e, h, imp = r["equality"], r["history"], r["importance"]
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_solar_obs.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se S vira candidata a sombra (portão G104), "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro "
        "(`tests/experiments/test_ne_solar_obs.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de "
        "qualquer número; a paridade abaixo foi gravada por commit antes do portão. Caches de NWP lidos como estão "
        "(`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.",
        "",
        render_parity(par),
        "### Insumos e verificações",
        "",
        f"- Histórico consolidado (`data/raw/ons_detail_sol/`, sha256 na tabela 3 acima): {_n(h['rows'])} linhas de usina × meia hora do NE, {_n(h['matched'])} casadas com o SIGA ({100 * h['matched'] / h['rows']:.2f} %), {_n(h['valid'])} válidas; usinas sem casamento: {len(h['unmatched_plants'])} ({', '.join(h['unmatched_plants'][:12])}{'…' if len(h['unmatched_plants']) > 12 else ''}); peso total do SIGA casável {h['weights_mw']:.0f} MW (todas as UFV do Brasil no SIGA, não só as do NE no ONS). Meias horas do NE {_n(h['halfhours'])} ({h['first']}..{h['last']}), {h['halfhours_nan']} NaN pela regra dos 50 %.",
        f"- SIGA local sha256 `{prov['siga_sha256']}`.",
        f"- P contra o cache de produção: {e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e} → {'reproduz' if e['ok'] else 'NÃO reproduz'}.",
        f"- {r['n_rows']} horas pontuadas (`clearsky_ghi` > 0) em {r['n_days']} dias de emissão; {r['n_feats']} features em P e {r['n_feats'] + len(OBS_COLS)} em S e Sp.",
        "- Fração NaN das colunas na janela: "
        + ", ".join(f"`{c}` {100 * v:.2f} %" for c, v in r["nan_window"].items())
        + f"; no treino do último ajuste de S ({imp['train_rows']} linhas): "
        + ", ".join(f"`{c}` {v}" for c, v in imp["nan_train"].items())
        + ".",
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
        "| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |",
        "|---|---|---|---|---|---|",
    ]
    for label, c in r["cmp"].items():
        out.append(
            f"| {label} | {pct(c['crps_1'])} | {pct(c['rmse'])} | {pt(c['crps95_2025'][0])} | {pct(c['crps95_2026'])} | {pct(c['rmse_2026'])} |"
        )
    out += ["", "### Portão G104", ""]
    out += [f"- {label}: {yes(g['items'][k])}" for k, label in NAMES.items()]
    out += [
        "",
        f"**Resultado de G104:** **{yes(g['holds'])}** → {'candidata a sombra `ne_solar_obs` (rótulo máximo; nada declarado)' if g['holds'] else 'descritiva'}. Nada é declarado por este estudo; nenhuma sombra antes de ≥ 30 dias de paridade da cópia das 12:07 com o histórico e de o arquivo diário rodar antes das 13:00.",
        "",
        f"<!-- G104 {json.dumps(jsonable(g), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a produção, P)",
        "",
        f"Recorte 2026-01-01..2026-10-12: S contra P CRPS {pct(r['cmp']['S vs P']['crps95_2026'])}, RMSE {pct(r['cmp']['S vs P']['rmse_2026'])}. Entraria na família: {'sim' if g['family'] else 'não'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.",
        "",
        "| horas | dias | métrica | P | S | Sp | ONS prev | ONS prog | S − P | S − prog | P − prog |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = r["standard"]
    for state, name in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = st[state]
        if not b:
            continue
        for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
            cells = [_pp(b, m, k) for m in ("P", "S", "Sp", "prev", "prog")]
            diffs = [_dpp(b, p, k) for p in ("S-P", "S-prog", "P-prog")]
            out.append(
                f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells + diffs) + " |"
            )
    hs = st["horas"]
    out += [
        "",
        f"Horas por estado de corte: com {hs['com']}, sem {hs['sem']}, sem dado {hs['desconhecido']}.",
        "",
        "### Descritivas (não decidem)",
        "",
        f"S contra P por tercil de `obs_kt_d1` (cortes {r['kt_cuts'][0]:.3f} e {r['kt_cuts'][1]:.3f}):",
        "",
    ]
    out += [
        f"- {n} ({t['days']} dias): CRPS {pct(t['crps'])}."
        for n, t in r["terciles"].items()
    ]
    top = ", ".join(f"`{c}` {100 * s:.1f} %" for c, s in imp["top"])
    cols = ", ".join(
        f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
        for c in OBS_COLS
    )
    out += [
        "",
        f"Importância (ganho, três quantis) no último ajuste de S (mês {imp['month']}, {imp['n']} colunas): {cols}; as oito maiores: {top}.",
        "",
    ]
    return "\n".join(out)


def _parity_json() -> dict[str, Any]:
    path = OUT_DIR / "parity.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run --stage parity first")
    return json.loads(path.read_text())


def guard(stage: str) -> None:
    """``fetch``: only the two ONS hosts resolve; every other stage: no connection."""
    if stage == "fetch":
        from ne_bottom_up import ONS_HOSTS, allow_only

        allow_only(ONS_HOSTS)
    else:
        import standard_metrics as sm

        sm._forbid_network()


def stage_parity() -> int:
    p = parity()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "parity.json").write_text(
        json.dumps(jsonable(p), indent=1, default=float)
    )
    write_result(DOC, PREREG_SHA, "## Resultado\n\n" + render_parity(p))
    return 0


def describe() -> int:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    par = _parity_json()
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
        render(r, g, prov, par, pd.Timestamp.now(FORTALEZA_TZ).date().isoformat()),
    )
    logger.info("G104: %s", g)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--stage", choices=("fetch", "parity", "describe"), required=True
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    guard(args.stage)
    if args.stage == "fetch":
        fetch()
        return 0
    if args.stage == "parity":
        return stage_parity()
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
