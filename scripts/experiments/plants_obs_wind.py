#!/usr/bin/env python
"""H75a: the ONS measured wind of D-1 per plant as D+1 information (shadow ``plants_obs``).

Pre-registered in ``docs/results/plants_obs_wind.md`` (section "Pré-registro", sha256
``5743f1c45c12...64d3``, commit 7d76bbe, before any code). Development data only: the
gate G75 decides whether the variant becomes a shadow, never a promotion.

* ``--stage fetch``: the monthly ``RESTRICAO_COFF_EOLICA_DETAIL_AAAA_MM.parquet`` of the
  ONS bucket into ``data/raw/ons_detail/`` (one GET per missing month; cached).
* ``--stage describe`` (alias ``gate``): the arms P (production, recomputed and checked
  against the production caches), V = P + W + E + R, Vw = P + W + E and Vp (V with the
  five columns shuffled between issue days within each calendar month, seed 0) on the
  issue days 2025-01-01..2026-10-12, gate G75 and the descriptive secondaries, written
  to the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/plants_obs_wind.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/plants_obs_wind.py --stage describe

Fixed before any number (the registration leaves these to the code):

* unit mapping by ``nom_usina`` (``UNITS``; the ``id_ons`` is checked too): Cacimbas =
  "Bons Ventos Cacimbas 2/3/4/5/7" of ``CJU_CECBS`` (all five are in the file; "Cacimbas
  1" of Conj. Trairí is another plant), Malhadinha = "Malhadinha 1" (``CEEMAU``); the
  ANEEL SIGA unit capacities sum to the plant's ``capacity_mw``;
* the invalid-wind and range rules drop a unit's *wind* only; the generations are the
  sums of all mapped units (R over the unit rows with both generations present); a half
  hour whose summed ``val_geracaoverificada`` exceeds 1.05 x capacity drops the whole
  half hour;
* E uses the same minimum of valid half hours as W in the same window, and the hours with
  the three-NWP mean and at least one valid half hour;
* R's floor "1 % da capacidade x 24 h" is energy: sum(verified MW) x 0.5 h >= 0.24 x cap;
* the five columns enter the LightGBM; the ensemble members (AnEn, N-HiTS, TFT) take the
  production feature list only as a training-row filter and never read these columns,
  so V keeps production's members (the same cached walk-forward) and the same mixture.
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pyarrow.parquet as pq
from night_blend import crps_block_skill
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    ONI_CACHE,
    WARMUP_START,
    assert_nwp_complete,
    make_calibrator,
)

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward
from models import d1_ensemble as de
from models.d1 import D1QuantileModel, block_bootstrap_skill
from models.forecasting import LeakageError

logger = logging.getLogger("plants_obs_wind")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_obs_wind.md"
RAW_DIR = ROOT / "data" / "raw" / "ons_detail"
RESULT_JSON = ROOT / "data" / "processed" / "plants_obs_wind_gate.json"
PREREG_SHA = "5743f1c45c12"
HEADER = "## Resultado"
PLANTS = ("cacimbas", "malhadinha")  # priority, control
LABELS = {"cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
# The plant series of the production caches (calib_seed / b_adv of 2026-10-14): commit
# 04d5e55 reproduces their y on every row; the live file has later ONS revisions.
SERIES_VINTAGE = "04d5e55"
FIRST_MONTH = pd.Period(
    "2024-02", "M"
)  # D-1 of the first training issue day (2024-03-01)

# nom_usina -> ANEEL SIGA MW (config/plants.toml comments); id_ons checked alongside
UNITS: dict[str, dict[str, float]] = {
    "cacimbas": {
        "Bons Ventos Cacimbas 2": 23.1,
        "Bons Ventos Cacimbas 3": 14.7,
        "Bons Ventos Cacimbas 4": 10.5,
        "Bons Ventos Cacimbas 5": 21.0,
        "Bons Ventos Cacimbas 7": 16.8,
    },
    "malhadinha": {"Malhadinha 1": 23.1},
}
UNIT_IDS = {
    "Bons Ventos Cacimbas 2": "CEEBC2",
    "Bons Ventos Cacimbas 3": "CEEBC3",
    "Bons Ventos Cacimbas 4": "CEEBC4",
    "Bons Ventos Cacimbas 5": "CEEBC5",
    "Bons Ventos Cacimbas 7": "CEEBC7",
    "Malhadinha 1": "CEEMAU",
}
W_COLS = ["obs_ws_6h", "obs_ws_24h"]
E_COLS = ["nwp_err_6h", "nwp_err_24h"]
R_COLS = ["est_ver_24h"]
OBS_COLS = [*W_COLS, *E_COLS, *R_COLS]
ARM_COLS = {"P": [], "V": OBS_COLS, "Vw": [*W_COLS, *E_COLS], "Vp": OBS_COLS}
ARMS = tuple(ARM_COLS)
WS_MAX = 40.0  # m/s
CAP_TOL = 1.05
MIN_VALID = {"6h": 6, "24h": 24}  # half of 12 and of 48 half hours
R_FLOOR = 0.01  # of capacity x 24 h
FILE_COLS = [
    "nom_usina",
    "id_ons",
    "din_instante",
    "val_ventoverificado",
    "flg_dadoventoinvalido",
    "val_geracaoestimada",
    "val_geracaoverificada",
]


# --------------------------------------------------------------------------- #
# File -> unit rows -> plant half hours
# --------------------------------------------------------------------------- #


def month_path(month: pd.Period) -> Path:
    return (
        RAW_DIR / f"RESTRICAO_COFF_EOLICA_DETAIL_{month.year}_{month.month:02d}.parquet"
    )


def fetch(months: list[pd.Period]) -> list[Path]:
    """One GET per month not yet in ``RAW_DIR`` (the archiver's URL and client)."""
    import archive_ons_detail as aod

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    with aod.make_client() as client:
        for m in months:
            path = month_path(m)
            if not path.exists():
                url = aod.url_for("eolica", date(m.year, m.month, 1))
                response = aod._get(client, url)
                response.raise_for_status()
                part = path.with_suffix(".part")
                part.write_bytes(response.content)
                part.replace(path)
                logger.info(
                    "fetched %s (%.1f MB)", path.name, path.stat().st_size / 1e6
                )
            out.append(path)
    return out


def unit_rows(table: pd.DataFrame, plant_id: str) -> pd.DataFrame:
    """The plant's unit rows by name: ``ts`` (UTC-3 naive, as published), ``unit``,
    ``ws``, ``flag``, ``est``, ``ver``. A listed ``id_ons`` under another name fails."""
    names = UNITS[plant_id]
    ids = {UNIT_IDS[n] for n in names}
    rows = table[table["nom_usina"].isin(names)]
    renamed = table[table["id_ons"].isin(ids) & ~table["nom_usina"].isin(names)]
    if len(renamed):
        raise ValueError(
            f"{plant_id}: id_ons {sorted(set(renamed['id_ons']))} under other names "
            f"{sorted(set(renamed['nom_usina']))}"
        )
    wrong = rows[rows["id_ons"] != rows["nom_usina"].map(UNIT_IDS)]
    if len(wrong):
        raise ValueError(f"{plant_id}: unit name/id mismatch {wrong.head(3)}")
    return (
        pd.DataFrame(
            {
                "ts": pd.to_datetime(rows["din_instante"]),
                "unit": rows["nom_usina"],
                "ws": rows["val_ventoverificado"].astype(float),
                "flag": rows["flg_dadoventoinvalido"],
                "est": rows["val_geracaoestimada"].astype(float),
                "ver": rows["val_geracaoverificada"].astype(float),
            }
        )
        .drop_duplicates(["unit", "ts"], keep="last")
        .reset_index(drop=True)
    )


def load_units(plant_id: str, months: list[pd.Period]) -> tuple[pd.DataFrame, dict]:
    """Unit rows of the local month files, plus what was found (for the log)."""
    parts, seen = [], {}
    for m in months:
        path = month_path(m)
        if not path.exists():
            raise SystemExit(f"{path} missing: run --stage fetch")
        table = pq.read_table(path, columns=FILE_COLS).to_pandas()
        rows = unit_rows(table, plant_id)
        seen[str(m)] = sorted(set(rows["unit"]))
        parts.append(rows)
    units = pd.concat(parts, ignore_index=True).drop_duplicates(
        ["unit", "ts"], keep="last"
    )
    return units.sort_values(["ts", "unit"], ignore_index=True), seen


def _invalid_flag(flag: pd.Series) -> np.ndarray:
    """True = "verdadeiro": any value other than 0, false or empty."""
    f = flag.astype(object)
    empty = f.isna() | f.astype(str).str.strip().str.lower().isin(
        ["", "0", "false", "0.0"]
    )
    return ~empty.to_numpy()


def halfhourly(units: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Per half hour (UTC-3 aware index): ``ws`` (simple mean of the valid units),
    ``n_ws``, ``est`` and ``ver`` (sums over the unit rows with both present). A half
    hour whose summed verified generation exceeds 1.05 x capacity is dropped."""
    u = units.copy()
    ver_all = u.groupby("ts")["ver"].sum(min_count=1)
    bad = ver_all.index[ver_all > CAP_TOL * cap]
    u = u[~u["ts"].isin(bad)]
    ok_ws = (
        ~_invalid_flag(u["flag"])
        & u["ws"].notna().to_numpy()
        & (u["ws"] >= 0).to_numpy()
        & (u["ws"] <= WS_MAX).to_numpy()
    )
    both = u["est"].notna() & u["ver"].notna()
    g = u.assign(
        ws=u["ws"].where(ok_ws),
        est=u["est"].where(both),
        ver=u["ver"].where(both),
    ).groupby("ts")
    out = pd.DataFrame(
        {
            "ws": g["ws"].mean(),
            "n_ws": g["ws"].count(),
            "est": g["est"].sum(min_count=1),
            "ver": g["ver"].sum(min_count=1),
        }
    )
    out.index = pd.DatetimeIndex(out.index).tz_localize(FORTALEZA_TZ)
    return out.sort_index()


# --------------------------------------------------------------------------- #
# The five features (W, E, R) and their provenance
# --------------------------------------------------------------------------- #


def obs_features(
    hh: pd.DataFrame, frame: pd.DataFrame, plant_id: str, cap: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The five columns per issue day of ``frame`` and their provenance.

    Each half hour belongs to the issue day after its own day (so issue day D reads
    D-1 00:00..23:30 and nothing of D); the NWP of each hour of D-1 is the mean of the
    plant's three 100 m wind columns in the frame rows issued on D-2."""
    days = pd.DatetimeIndex(sorted(frame["issue_date"].unique()))
    local = hh.index.tz_convert(FORTALEZA_TZ).tz_localize(None)
    h = hh.assign(
        issue=local.normalize() + pd.Timedelta(days=1),
        late=local.hour >= 18,
        hour=local.floor("h"),
        ts=hh.index,
    )
    h = h[h["issue"].isin(days)]
    valid = h["ws"].notna()
    g24 = h[valid].groupby("issue")["ws"]
    g6 = h[valid & h["late"]].groupby("issue")["ws"]
    n24, n6 = (
        g24.count().reindex(days, fill_value=0),
        g6.count().reindex(days, fill_value=0),
    )
    feat = pd.DataFrame(index=days)
    feat["obs_ws_6h"] = g6.mean().reindex(days).where(n6 >= MIN_VALID["6h"])
    feat["obs_ws_24h"] = g24.mean().reindex(days).where(n24 >= MIN_VALID["24h"])
    # E: NWP (frame issued on D-2) minus the hourly mean of the valid half hours
    obs_h = h[valid].groupby("hour")["ws"].mean()
    nwp = frame[["issue_date", "target_time", *de.ws_cols(plant_id)]]
    nwp_h = nwp[de.ws_cols(plant_id)].mean(axis=1, skipna=False)
    hour_local = (
        pd.DatetimeIndex(nwp["target_time"]).tz_convert(FORTALEZA_TZ).tz_localize(None)
    )
    err = pd.DataFrame(
        {
            "issue": nwp["issue_date"].to_numpy() + np.timedelta64(2, "D"),
            "late": hour_local.hour >= 18,
            "err": nwp_h.to_numpy() - obs_h.reindex(hour_local).to_numpy(),
        }
    ).dropna()
    feat["nwp_err_24h"] = (
        err.groupby("issue")["err"]
        .mean()
        .reindex(days)
        .where(feat["obs_ws_24h"].notna())
    )
    feat["nwp_err_6h"] = (
        err[err["late"]]
        .groupby("issue")["err"]
        .mean()
        .reindex(days)
        .where(feat["obs_ws_6h"].notna())
    )
    # R
    both = h[h["est"].notna() & h["ver"].notna()].groupby("issue")[["est", "ver"]].sum()
    both = both.reindex(days)
    ratio = both["est"] / both["ver"]
    feat["est_ver_24h"] = ratio.where(both["ver"] * 0.5 >= R_FLOOR * cap * 24)
    feat = feat[OBS_COLS]
    prov = pd.DataFrame(index=days)
    prov["obs_first"] = h.groupby("issue")["ts"].min().reindex(days)
    prov["obs_last"] = h.groupby("issue")["ts"].max().reindex(days)
    used = frame.loc[
        frame["issue_date"].isin(days - pd.Timedelta(days=2)), "issue_date"
    ]
    nwp_issue = pd.Series(
        pd.DatetimeIndex(used.unique()),
        index=pd.DatetimeIndex(used.unique()) + pd.Timedelta(days=2),
    )
    prov["nwp_issue"] = nwp_issue.reindex(days)
    return feat, prov


def assert_obs_point_in_time(prov: pd.DataFrame) -> None:
    """LeakageError if any issue day D read a half hour after D-1 23:30 (or before D-1)
    or an NWP frame issued after D-2."""
    days = pd.DatetimeIndex(prov.index)
    last = (days - pd.Timedelta(minutes=30)).tz_localize(FORTALEZA_TZ)
    first = (days - pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    late = prov["obs_last"].notna() & (prov["obs_last"] > last)
    early = prov["obs_first"].notna() & (prov["obs_first"] < first)
    nwp = prov["nwp_issue"].notna() & (prov["nwp_issue"] > days - pd.Timedelta(days=2))
    if late.any() or early.any() or nwp.any():
        raise LeakageError(
            f"H75 features read past the cut on {int(late.sum())} day(s) (obs), "
            f"{int(early.sum())} (before D-1), {int(nwp.sum())} (NWP after D-2)"
        )


def placebo(feat: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Vp: whole rows (the five columns together, so the 24 hours of a day too)
    shuffled between the issue days of each calendar month; one generator, seed 0,
    months in order."""
    rng = np.random.default_rng(seed)
    out = feat.copy()
    month = pd.DatetimeIndex(feat.index).to_period("M")
    for m in month.unique():
        sel = np.flatnonzero(month == m)
        out.iloc[sel] = feat.to_numpy()[rng.permutation(sel)]
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def walk_forward(frame: pd.DataFrame, feats: list[str], plant: Plant) -> pd.DataFrame:
    """``plants_d1.plant_walk_forward`` with the NWP-gap check on the production
    columns only (``nwp_err_*`` carry the NWP prefix but are allowed to be NaN, which
    the LightGBM takes natively). The last month's model is kept in ``attrs``."""
    rec = plants_d1.recipe(plant)
    if rec is None:
        raise ValueError(f"{plant.id}: not a wind plant")
    base = [f for f in feats if f not in OBS_COLS]
    out, model = [], None
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        assert_nwp_complete(train, base)
        model = D1QuantileModel(feats, params=rec["params"]).fit(
            train, early_stopping=rec["early_stopping"]
        )
        out.append(pd.concat([test, model.predict(test)], axis=1))
    res = pd.concat(out)
    res.attrs["model"] = model
    return res


def arm(
    frame: pd.DataFrame,
    feats: list[str],
    hh: pd.DataFrame,
    plant: Plant,
    kind: str,
    members: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Walk-forward of one arm, as production delivers it: LightGBM -> 14-day bias ->
    mixture with the (unchanged) members -> ``mondrian_median_aci``. Returns the final
    q0.1/q0.5/q0.9, ``conf_lo``/``conf_hi`` in [0, capacity], the arm's columns and
    ``attrs["dense"]`` (the aligned 99-level grid, rows as returned)."""
    cols = ARM_COLS[kind]
    data = frame
    if cols:
        feat, prov = obs_features(hh, frame, plant.id, plant.capacity_mw)
        assert_obs_point_in_time(prov)
        if kind == "Vp":
            feat = placebo(feat)
        data = frame.join(feat[cols], on="issue_date")
    raw = walk_forward(data, [*feats, *cols], plant)
    bias = plants_d1.recipe(plant)["bias"]
    final = plants_d1.apply_bias(plant, raw, bias)
    if members is not None:
        final = plants_d1.mix_with_members(
            plant, final, members, bias, None, write_history=False
        )
    cal = make_calibrator(CALIBRATOR[plant.tech])
    out, grid, _ = dense_walk_forward(final, cal)
    cap = plant.capacity_mw
    res = final[
        ["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9", *cols]
    ].copy()
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {
        "dense": grid.reindex(res.index).to_numpy(),
        "raw": raw,
        "model": raw.attrs.get("model"),
    }
    return res


# --------------------------------------------------------------------------- #
# Real data: production frame, members, caches
# --------------------------------------------------------------------------- #


def vintage_series(plant: Plant) -> pd.Series:
    """The plant series as committed in ``SERIES_VINTAGE`` (the vintage the production
    caches were computed with; the live file has ONS revisions of 2026-10 since)."""
    import subprocess
    import tempfile

    rel = plants_d1.PLANT_CACHE_DIR / f"{plant.id}.parquet"
    blob = subprocess.run(
        ["git", "show", f"{SERIES_VINTAGE}:{rel}"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f"{plant.id}.parquet").write_bytes(blob)
        return plants_d1.load_plant_series(plant, Path(tmp))


def production_frame(
    plant: Plant, settings, nwp, extra, oni
) -> tuple[pd.DataFrame, list[str], pd.Series]:  # noqa: ANN001
    """The production frame of ``evaluate_plant`` (GFS + IFS + ICON, gaps dropped),
    cut at the window's last issue day (the production caches end there)."""
    gen = vintage_series(plant)
    frame, feats = plants_d1.plant_frame(plant, gen, nwp, oni, extra_nwp=extra)
    frame = plants_d1.complete_rows(frame, feats)
    return frame[frame["issue_date"] <= WINDOW[1]], feats, gen


def cached_members(
    settings, plant: Plant, frame, feats, gen
) -> dict[str, pd.DataFrame]:  # noqa: ANN001
    """Production's member walk-forward from its cache; refuses to train anything."""
    path = (
        settings.processed_dir
        / f"operational_d1_preds_plant_{plant.id}_ensemble.parquet"
    )
    key = hashlib.sha256(
        json.dumps([feats, de.CONFIGS, de.SCHEMA], sort_keys=True).encode()
    ).hexdigest()[:16]
    cache = pd.read_parquet(path)
    rows = set(cache.loc[cache["key"] == key, "row"])
    test = frame[frame["issue_date"] >= WARMUP_START]
    if not set(test.index) <= rows:
        raise SystemExit(
            f"{plant.id}: the members' cache does not cover the frame (key {key})"
        )
    return plants_d1.ensemble_walk_forward(settings, plant, frame, feats, gen)


def reproduces_caches(plant: Plant, p: pd.DataFrame) -> dict:
    """Item 6: P against the LightGBM cache and the calibration seed (max |dq50|)."""
    out = {}
    raw = p.attrs["raw"]
    for name, path, mine in (
        (
            "lgbm",
            ROOT
            / "data"
            / "processed"
            / f"operational_d1_preds_plant_{plant.id}_b_adv.parquet",
            raw,
        ),
        (
            "seed",
            ROOT / plants_d1.PLANT_CACHE_DIR / f"calib_seed_{plant.id}.parquet",
            p,
        ),
    ):
        cached = pd.read_parquet(path)
        key = ["issue_date", "hour"]
        m = mine[[*key, "q0.5"]].merge(
            cached[[*key, "q0.5"]], on=key, how="outer", suffixes=("", "_c")
        )
        diff = (m["q0.5"] - m["q0.5_c"]).abs()
        out[name] = {
            "rows": int(len(m)),
            "missing": int(diff.isna().sum()),
            "max_abs": float(diff.max()),
        }
    out["ok"] = all(v["missing"] == 0 and v["max_abs"] <= 1e-6 for v in out.values())
    return out


def outage_free(plant: Plant, rows: pd.DataFrame) -> np.ndarray:
    from data.outages import load_outages

    keep = np.ones(len(rows), bool)
    tt = pd.DatetimeIndex(rows["target_time"])
    for o in load_outages([plant]):
        if o.usina == plant.id:
            lo, hi = pd.Timestamp(o.inicio), pd.Timestamp(o.fim)
            keep &= ~((tt + pd.Timedelta(hours=1) > lo) & (tt < hi))
    return keep


def strong_reference(plant: Plant) -> pd.DataFrame | None:
    """H57's R (``strong_baseline``, primary alpha) from its cache, if there is one."""
    try:
        from strong_baseline import ALPHA_PRIMARY, OUT_DIR
    except Exception:  # noqa: BLE001 -- descriptive only
        return None
    hits = sorted(OUT_DIR.glob(f"{plant.id}_a{ALPHA_PRIMARY:g}_*.parquet"))
    return pd.read_parquet(hits[-1]) if hits else None


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _rmse_gain(y, a, ref, days) -> tuple[float, float, float]:  # noqa: ANN001
    return block_bootstrap_skill(y, a, ref, days)


def _crps_gain(ca, cr, days) -> tuple[float, float, float]:  # noqa: ANN001
    return crps_block_skill(ca, cr, days)


def evaluate(
    plant: Plant, runs: dict[str, pd.DataFrame], feat: pd.DataFrame, train_nan: dict
) -> dict:  # noqa: PLR0915
    cap = plant.capacity_mw
    p = runs["P"]
    in_win = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy()
    ok = in_win & p["y"].notna().to_numpy() & outage_free(plant, p)
    for r in runs.values():
        assert r.index.equals(p.index)
        ok &= np.isfinite(r["q0.5"].to_numpy(float))
        ok &= np.isfinite(r.attrs["dense"]).all(axis=1)
    y = p["y"].to_numpy(float)[ok]
    days = p["issue_date"].to_numpy()[ok]
    q50 = {k: r["q0.5"].to_numpy(float)[ok] for k, r in runs.items()}
    crps = {
        k: crps_dense_per_obs(y, r.attrs["dense"][ok]) / cap for k, r in runs.items()
    }
    res: dict = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(ok.sum()),
        "window_days": int(len(np.unique(p["issue_date"].to_numpy()[in_win]))),
        "rmse": {k: float(np.sqrt(np.mean((y - q) ** 2))) for k, q in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "rmse_gain": {
            f"{k}_P": _rmse_gain(y, q50[k], q50["P"], days) for k in ("V", "Vw", "Vp")
        },
        "crps_gain": {
            f"{k}_P": _crps_gain(crps[k], crps["P"], days) for k in ("V", "Vw", "Vp")
        },
    }
    res["rmse_gain"]["V_Vp"] = _rmse_gain(y, q50["V"], q50["Vp"], days)
    res["crps_gain"]["V_Vp"] = _crps_gain(crps["V"], crps["Vp"], days)
    res["rmse_gain"]["Vw_Vp"] = _rmse_gain(y, q50["Vw"], q50["Vp"], days)
    year = pd.DatetimeIndex(days).year
    res["by_year"] = {}
    for yr in (2025, 2026):
        s = year == yr
        res["by_year"][str(yr)] = {
            "days": int(len(np.unique(days[s]))),
            **{
                f"rmse_{k}_P": _rmse_gain(y[s], q50[k][s], q50["P"][s], days[s])
                for k in ("V", "Vw", "Vp")
            },
            **{
                f"crps_{k}_P": _crps_gain(crps[k][s], crps["P"][s], days[s])
                for k in ("V", "Vw")
            },
        }
    # coverage and P(y <= q50) per 6-h target block
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["coverage"], res["below"] = {}, {}
    for k, r in runs.items():
        lo, hi = r["conf_lo"].to_numpy(float)[ok], r["conf_hi"].to_numpy(float)[ok]
        cov = (y >= lo) & (y <= hi)
        below = y <= q50[k]
        res["coverage"][k] = [float(cov.mean())] + [
            float(cov[blk == b].mean()) for b in range(4)
        ]
        res["below"][k] = [float(below.mean())] + [
            float(below[blk == b].mean()) for b in range(4)
        ]
    # gain by realised cut state at the target hour (H71)
    from plants_cutband import realised_cut

    cut = realised_cut(plant)
    if cut is not None:
        flag = cut.reindex(pd.DatetimeIndex(p["target_time"].to_numpy()[ok])).to_numpy()
        res["by_cut"] = {}
        for name, f in (("sem", False), ("com", True)):
            s = pd.notna(flag) & (flag == f)
            if s.sum() > 0:
                res["by_cut"][name] = {
                    "hours": int(s.sum()),
                    "rmse_V_P": _rmse_gain(y[s], q50["V"][s], q50["P"][s], days[s]),
                    "crps_V_P": _crps_gain(crps["V"][s], crps["P"][s], days[s]),
                }
    # missing groups (issue days of the window) and NaN training rows
    fw = feat.loc[(feat.index >= WINDOW[0]) & (feat.index <= WINDOW[1])]
    res["missing"] = {
        "W": float(fw[W_COLS].isna().any(axis=1).mean()),
        "E": float(fw[E_COLS].isna().any(axis=1).mean()),
        "R": float(fw[R_COLS].isna().any(axis=1).mean()),
        **{c: float(fw[c].isna().mean()) for c in OBS_COLS},
    }
    res["train_nan"] = train_nan
    # importance (gain) of the five columns in V's last fit (q0.5)
    model = runs["V"].attrs["model"]
    booster = model._models[0.5].booster_
    gain = dict(
        zip(booster.feature_name(), booster.feature_importance("gain"), strict=True)
    )
    total = sum(gain.values())
    res["importance"] = {c: float(gain.get(c, 0.0) / total) for c in OBS_COLS}
    res["importance_rank"] = {
        c: int(sorted(gain, key=gain.get, reverse=True).index(c) + 1) for c in OBS_COLS
    }
    res["n_features"] = len(gain)
    # skill against H57's strong reference R, if cached
    ref = strong_reference(plant)
    if ref is not None:
        keyed = p[["issue_date", "hour", "target_time", "y"]].merge(
            ref[["issue_date", "hour", "q0.1", "q0.5", "q0.9"]],
            on=["issue_date", "hour"],
            how="left",
        )
        keyed.index = p.index
        if keyed[["q0.1", "q0.5", "q0.9"]].notna().all(axis=1)[ok].all():
            _, grid, _ = dense_walk_forward(
                keyed, make_calibrator(CALIBRATOR[plant.tech])
            )
            g = grid.reindex(p.index).to_numpy()[ok]
            if np.isfinite(g).all():
                cr = crps_dense_per_obs(y, g) / cap
                rq = keyed["q0.5"].to_numpy(float)[ok]
                res["vs_R"] = {
                    k: {
                        "rmse": _rmse_gain(y, q50[k], rq, days),
                        "crps": _crps_gain(crps[k], cr, days),
                    }
                    for k in ("P", "V")
                }
    return res


def gate(results: dict, equality: dict) -> dict:
    """G75 items 1-6 on the Cacimbas, the Malhadinha control; the Vw note."""

    def checks(r: dict, arm_: str) -> dict:
        g, y = r["rmse_gain"], r["by_year"]
        return {
            "1_rmse": g[f"{arm_}_P"][0] >= 0.02 and g[f"{arm_}_P"][1] > 0,
            "2_years": all(y[k][f"rmse_{arm_}_P"][0] > 0 for k in ("2025", "2026")),
            "3_placebo": g[f"{arm_}_Vp"][1] > 0,
            "4_crps": r["crps_gain"][f"{arm_}_P"][0] > 0,
        }

    c, m = results["cacimbas"], results["malhadinha"]

    def control(arm_: str) -> bool:
        rm, cm = m["rmse_gain"][f"{arm_}_P"], m["crps_gain"][f"{arm_}_P"]
        return rm[0] >= 0 and cm[0] >= 0 and rm[2] >= 0 and cm[2] >= 0

    items = {
        **checks(c, "V"),
        "5_malhadinha": control("V"),
        "6_equality": equality_ok(equality),
    }
    vw = {**checks(c, "Vw"), "5_malhadinha": control("Vw")}
    holds = all(items.values())
    return {
        "items": items,
        "holds": holds,
        "vw_items": vw,
        "vw_alone": (not holds) and all(vw.values()),
        "shadow": holds,
    }


def equality_ok(equality: dict) -> bool:
    return all(v["ok"] for v in equality.values())


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t) -> str:  # noqa: ANN001
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "sim" if b else "não"


def render(results: dict, verdict: dict, equality: dict, seen: dict, today: str) -> str:  # noqa: PLR0915
    it = verdict["items"]
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/plants_obs_wind.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira sombra (portão G75), "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto.",
        "",
        "Insumos: o histórico **consolidado** de `restricao_coff_eolica_detail` (arquivos mensais `.parquet` do bucket do ONS, "
        f"{min(seen['cacimbas'])}..{max(seen['cacimbas'])}, em `data/raw/ons_detail/`, baixados em 2026-10-21 por "
        "`--stage fetch`; ressalva de vintage do pré-registro), o quadro de produção das usinas (`plants_d1.plant_frame` com "
        "GFS + IFS + ICON, `complete_rows`), com a série das usinas no vintage do commit "
        f"`{SERIES_VINTAGE}` (o mesmo com que os caches de produção de 2026-10-14 foram calculados, conferido linha a linha; o "
        "arquivo vivo tem revisões do ONS de outubro de 2026 que mudariam o viés de 14 dias e quebrariam o item 6), a receita eólica (`WIND_PARAMS`, parada antecipada temporal, refit mensal desde "
        "2024-10, viés de 14 dias), a mistura de produção (0,2 LightGBM + 0,8 dos membros AnEn, N-HiTS e TFT, do cache "
        "walk-forward de produção, que não leem as cinco colunas) e o calibrador `mondrian_median_aci`. Os testes de vazamento "
        "e de igualdade do pré-registro (`tests/experiments/test_plants_obs_wind.py`: point-in-time, envenenamento com "
        "tolerância zero, controle vermelho permanente, flag inválida, P bit a bit) passaram, vermelhos antes do código e "
        "verdes depois, antes deste número. Paradas programadas: `config/outages.toml` não tem nenhuma nas duas usinas.",
        "",
        "Mapeamento (fixado no código antes de qualquer número, por `nom_usina`, `id_ons` conferido): Cacimbas = "
        + ", ".join(
            f"{n} ({UNIT_IDS[n]}, {mw:g} MW)" for n, mw in UNITS["cacimbas"].items()
        )
        + f", soma {sum(UNITS['cacimbas'].values()):g} MW = capacidade ANEEL; as cinco unidades estão no arquivo, nenhuma "
        'fica fora. Malhadinha = Malhadinha 1 (CEEMAU, 23,1 MW). "Cacimbas 1" (Conj. Trairí) é outra usina e não entra.',
        "",
        "Igualdade (item 6): o braço P recalculado contra os caches de produção, maior |Δq50| em MW (linhas; faltantes):",
        "",
    ]
    for pid, e in equality.items():
        lines.append(
            f"- {LABELS[pid]}: LightGBM (`operational_d1_preds_plant_{pid}_b_adv`) {e['lgbm']['max_abs']:.2e} "
            f"({e['lgbm']['rows']}; {e['lgbm']['missing']}), semente final (`calib_seed_{pid}`, viés + mistura) "
            f"{e['seed']['max_abs']:.2e} ({e['seed']['rows']}; {e['seed']['missing']}) → {'reproduz' if e['ok'] else '**defeito**'}."
        )
    lines += [
        "",
        "### Portão G75",
        "",
        "Ganho = 1 − RMSE_arm / RMSE_ref do q50 (ou 1 − CRPS/CRPS_ref, CRPS completo de 99 níveis em fração da capacidade), "
        "IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Mesmas horas nos quatro braços (realizado, q50 e grade "
        "densa finitos em todos); dias de emissão da janela no quadro de produção (650 no calendário; os outros caem nas lacunas de NWP de `complete_rows`): "
        + ", ".join(
            f"{LABELS[k]} {r['window_days']} (usados {r['n_days']})"
            for k, r in results.items()
        )
        + ".",
        "",
        "| usina | dias | horas | RMSE P / V / Vw / Vp (MW) | ganho RMSE V vs P | V vs Vp | CRPS/cap P / V | ganho CRPS V vs P | V 2025 | V 2026 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in results.items():
        rm, g, cg, by = r["rmse"], r["rmse_gain"], r["crps_gain"], r["by_year"]
        lines.append(
            f"| {LABELS[pid]} | {r['n_days']} | {r['n_hours']} | {rm['P']:.3f} / {rm['V']:.3f} / {rm['Vw']:.3f} / {rm['Vp']:.3f} | "
            f"{_pct(g['V_P'])} | {_pct(g['V_Vp'])} | {r['crps']['P']:.4f} / {r['crps']['V']:.4f} | {_pct(cg['V_P'])} | "
            f"{_pct(by['2025']['rmse_V_P'])} | {_pct(by['2026']['rmse_V_P'])} |"
        )
    lines += [
        "",
        f"Itens: 1 (Cacimbas, ganho RMSE ≥ 2 % e IC > 0) {_yes(it['1_rmse'])}; 2 (pontual > 0 em 2025 e em 2026) "
        f"{_yes(it['2_years'])}; 3 (V sobre Vp com IC > 0) {_yes(it['3_placebo'])}; 4 (CRPS pontual > 0) {_yes(it['4_crps'])}; "
        f"5 (Malhadinha, RMSE e CRPS pontuais ≥ 0 e nenhum IC com limite superior < 0) {_yes(it['5_malhadinha'])}; "
        f"6 (igualdade) {_yes(it['6_equality'])}.",
        "",
        "**Resultado de G75:** "
        + (
            "**vale**: `plants_obs` pode ser declarada em `config/shadow.toml` (H75b), por commit à parte."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo "
            'máximo é "candidata a sombra" não exercida.'
        )
        + (
            " O Vw passaria sozinho nos itens 1 a 5: pelo pré-registro isso é outro nome e outro registro, não vale para V."
            if verdict["vw_alone"]
            else ""
        ),
        "",
        f"<!-- G75 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'vw_alone': verdict['vw_alone']})} -->",
        "",
        "### Descritivas (não decidem)",
        "",
        "Ganhos de Vw e do placebo Vp contra P, e por ano:",
        "",
        "| usina | RMSE Vw vs P | RMSE Vp vs P | Vw vs Vp | CRPS Vw vs P | CRPS Vp vs P | Vw 2025 / 2026 (RMSE) | Vp 2025 / 2026 (RMSE) | CRPS V 2025 / 2026 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in results.items():
        g, cg, by = r["rmse_gain"], r["crps_gain"], r["by_year"]
        lines.append(
            f"| {LABELS[pid]} | {_pct(g['Vw_P'])} | {_pct(g['Vp_P'])} | {_pct(g['Vw_Vp'])} | {_pct(cg['Vw_P'])} | {_pct(cg['Vp_P'])} | "
            f"{_pct(by['2025']['rmse_Vw_P'])} / {_pct(by['2026']['rmse_Vw_P'])} | "
            f"{_pct(by['2025']['rmse_Vp_P'])} / {_pct(by['2026']['rmse_Vp_P'])} | "
            f"{_pct(by['2025']['crps_V_P'])} / {_pct(by['2026']['crps_V_P'])} |"
        )
    lines += [
        "",
        "Cobertura do intervalo de 80 % e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):",
        "",
        "| usina | braço | cobertura (total; blocos) | P(y ≤ q50) (total; blocos) |",
        "|---|---|---|---|",
    ]
    for pid, r in results.items():
        for k in ARMS:
            c, b = r["coverage"][k], r["below"][k]
            lines.append(
                f"| {LABELS[pid]} | {k} | {c[0]:.3f}; {' / '.join(f'{x:.3f}' for x in c[1:])} | "
                f"{b[0]:.3f}; {' / '.join(f'{x:.3f}' for x in b[1:])} |"
            )
    if all("by_cut" in r for r in results.values()):
        lines += [
            "",
            "Ganho de V contra P por estado de corte **realizado** na hora-alvo (H71: corte do ONS > 1 % da capacidade):",
            "",
        ]
        for pid, r in results.items():
            lines.append(
                f"- {LABELS[pid]}: "
                + "; ".join(
                    f"{name} corte ({v['hours']} h) RMSE {_pct(v['rmse_V_P'])}, CRPS {_pct(v['crps_V_P'])}"
                    for name, v in r["by_cut"].items()
                )
            )
    lines += [
        "",
        "Dias da janela com cada grupo ausente, linhas de treino com a feature NaN e importância (ganho) no último ajuste do V (q50):",
        "",
    ]
    for pid, r in results.items():
        ms, tn, imp, rk = (
            r["missing"],
            r["train_nan"],
            r["importance"],
            r["importance_rank"],
        )
        lines.append(
            f"- {LABELS[pid]}: ausentes W {100 * ms['W']:.1f} %, E {100 * ms['E']:.1f} %, R {100 * ms['R']:.1f} %; "
            f"linhas de treino (de {tn['rows']}) com NaN: "
            + ", ".join(f"`{c}` {tn[c]}" for c in OBS_COLS)
            + "; importância: "
            + ", ".join(
                f"`{c}` {100 * imp[c]:.1f} % (#{rk[c]} de {r['n_features']})"
                for c in OBS_COLS
            )
            + "."
        )
    if all("vs_R" in r for r in results.values()):
        lines += [
            "",
            "Contra a referência forte R da H57 (QR linear, cache `data/processed/strong_baseline/`, mesmo calibrador):",
            "",
        ]
        for pid, r in results.items():
            v = r["vs_R"]
            lines.append(
                f"- {LABELS[pid]}: P vs R RMSE {_pct(v['P']['rmse'])}, CRPS {_pct(v['P']['crps'])}; "
                f"V vs R RMSE {_pct(v['V']['rmse'])}, CRPS {_pct(v['V']['crps'])}."
            )
    lines += [
        "",
        "Ressalva de vintage: o gravador write-once `data/ons_detail/` tem 1 dia gravado (2026-10-20); a medida de vintage "
        "do pré-registro (fração de meias horas revisadas e diferença média absoluta, por usina) fica para quando houver 30 dias.",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """Replace the "## Resultado" section (to the end of the file); the pre-registration
    above it is never touched (its sha256 is checked first)."""
    doc = DOC.read_text()
    head = doc[: doc.index(HEADER)]
    body = head[head.index("## Pré-registro") :]
    if not hashlib.sha256(body.strip().encode()).hexdigest().startswith(PREREG_SHA):
        raise SystemExit("the pre-registration text changed: refusing to write")
    DOC.write_text(head + text)


def months_needed() -> list[pd.Period]:
    return list(pd.period_range(FIRST_MONTH, WINDOW[1].to_period("M"), freq="M"))


def describe() -> int:
    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    chosen = [plants[pid] for pid in PLANTS]
    nwp = plants_d1.stage_nwp(settings, chosen)
    extra = plants_d1.stage_nwp_extra(settings, chosen)
    oni = fetch_oni(cache_path=ONI_CACHE)
    results, equality, seen = {}, {}, {}
    for plant in chosen:
        cap = plant.capacity_mw
        if abs(sum(UNITS[plant.id].values()) - cap) > 1e-9:
            raise SystemExit(f"{plant.id}: mapped units != ANEEL capacity")
        units, seen_m = load_units(plant.id, months_needed())
        seen[plant.id] = [
            m for m, u in seen_m.items() if set(u) == set(UNITS[plant.id])
        ]
        absent = {
            m: sorted(set(UNITS[plant.id]) - set(u))
            for m, u in seen_m.items()
            if set(u) != set(UNITS[plant.id])
        }
        logger.info(
            "%s: units %s; months with an absent unit: %s",
            plant.id,
            list(UNITS[plant.id]),
            absent,
        )
        hh = halfhourly(units, cap)
        frame, feats, gen = production_frame(plant, settings, nwp, extra, oni)
        feat, prov = obs_features(hh, frame, plant.id, cap)
        assert_obs_point_in_time(prov)
        train = frame.join(feat, on="issue_date")
        train = train[(train["issue_date"] >= NWP_TRAIN_START) & train["y"].notna()]
        train_nan = {
            "rows": int(len(train)),
            **{c: int(train[c].isna().sum()) for c in OBS_COLS},
        }
        members = cached_members(settings, plant, frame, feats, gen)
        runs = {}
        for kind in ARMS:
            logger.info("%s: arm %s", plant.id, kind)
            runs[kind] = arm(frame, feats, hh, plant, kind, members)
        equality[plant.id] = reproduces_caches(plant, runs["P"])
        logger.info("%s: equality %s", plant.id, equality[plant.id])
        results[plant.id] = evaluate(plant, runs, feat, train_nan)
        results[plant.id]["absent_units"] = absent
    verdict = gate(results, equality)
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(
        json.dumps(
            {"results": results, "equality": equality, "verdict": verdict},
            indent=1,
            default=float,
        )
    )
    write_result(
        render(
            results,
            verdict,
            equality,
            seen,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G75: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("fetch", "describe", "gate"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "fetch":
        paths = fetch(months_needed())
        logger.info("%d month files in %s", len(paths), RAW_DIR)
        return 0
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
