"""D+1 constrained-off (curtailment) risk per plant.

Issue D 13:00 (UTC-3) for target day D+1. For each plant two questions:

- (a) is there a *relevant* cut on D+1: curtailed MWh (all ONS reasons) greater
  than ``THRESHOLD_FRAC`` of the day's potential energy (generated + curtailed);
- (b) how many MWh (hurdle: P(relevant) x mean cut share given a relevant cut x
  predicted generation of the day).

Point-in-time contract (the golden rule): nothing published after D 13:00 is read.
Curtailment history is the ONS file rewritten ~12:07 with D-1 complete, so with
``lag_days=L`` the newest day used is D-L (checked by
:func:`data.sources.ons_curtailment.assert_curtailment_point_in_time`). Generation
and NWP wind come from the plant's D+1 forecast issued at D (rows must target D+1
exactly). Calendar features describe the target day and are known years ahead.
Training labels follow the same rule: a day is a label only once published.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.holidays_br import holiday_features
from data.sources.ons_curtailment import assert_curtailment_point_in_time
from models.forecasting import LeakageError

THRESHOLD_FRAC = 0.05  # relevant cut: > 5 % of the day's potential energy
RECENT_DAYS = 30  # "typical of recent weeks": relevant-cut rate over 30 published days
RELATIVE_BAND = 0.10  # |p - recent_rate| < 0.10 = "dentro do normal"
LEVEL_CUTS = (0.35, 0.65)  # p < .35 baixo, < .65 medio, else alto (base rate .5-.7)
CUT_COLUMNS = ("cut_ene_mw", "cut_cnf_mw", "cut_rel_mw", "cut_other_mw")
CAL_FEATURES = (
    "is_sat",
    "is_sun",
    "hol_today",
    "hol_eve",
    "hol_after",
    "hol_bridge",
    "month_sin",
    "month_cos",
)
CUT_FEATURES = ("cut_frac_last", "cut_frac_7d", "cut_rate_7d")
FEATURES = (*CAL_FEATURES, *CUT_FEATURES, "gen_cf", "wind_mean", "wind_max")
PROV_COLUMNS = (*CUT_FEATURES, "trail30")
__all__ = ["LeakageError"]  # re-exported: the gate raises it


def relative_level(p: float, recent_rate: float) -> str | None:
    """Today's probability against the plant's own recent normal (band documented)."""
    if not (np.isfinite(p) and np.isfinite(recent_rate)):
        return None  # no history yet: unknown, not "dentro do normal"
    if p - recent_rate >= RELATIVE_BAND:
        return "acima do normal"
    if recent_rate - p >= RELATIVE_BAND:
        return "abaixo do normal"
    return "dentro do normal"


def level(p: float) -> str | None:
    if not np.isfinite(p):
        return None  # no history yet: unknown, not "alto"
    return "baixo" if p < LEVEL_CUTS[0] else "medio" if p < LEVEL_CUTS[1] else "alto"


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #


def daily_table(halfhourly: pd.DataFrame) -> pd.DataFrame:
    """Per (plant_id, day) curtailed / potential MWh from the half-hourly rows.

    ``pot_mwh`` = generated + curtailed (ONS ``val_geracaoreferencia`` is erratic:
    up to 369x the actual, so it is not used). Incomplete days (!= 48 half hours)
    are dropped; ``last_ts`` is the newest hour label read, for the PIT gate.
    """
    h = halfhourly.copy()
    h["cut"] = h[list(CUT_COLUMNS)].sum(axis=1)
    h["day"] = h["timestamp"].dt.tz_localize(None).dt.normalize()
    g = h.groupby(["plant_id", "day"])
    out = pd.DataFrame(
        {
            **{f"{c[:-3]}_mwh": g[c].sum() / 2 for c in CUT_COLUMNS},
            "cut_mwh": g["cut"].sum() / 2,
            "pot_mwh": (g["gen_mw"].sum() + g["cut"].sum()) / 2,
            "n": g.size(),
            "last_ts": g["timestamp"].max().dt.floor("h"),
        }
    )
    return out[out["n"] == 48].drop(columns="n")


def merge_daily(cache: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Upsert ``new`` days into the compact per-plant history (index = day).

    The cache keeps every day ever seen; a re-published day (ONS reprocessing)
    replaces its old row. This is what lets a CI runner that only downloads the
    current month still see the whole history.
    """
    if cache is None or cache.empty:
        return new.sort_index()
    both = pd.concat([cache[~cache.index.isin(new.index)], new])
    return both.sort_index()


def label(daily: pd.DataFrame, threshold: float = THRESHOLD_FRAC) -> pd.Series:
    return daily["cut_mwh"] > threshold * daily["pot_mwh"]


def add_label(daily: pd.DataFrame, threshold: float = THRESHOLD_FRAC) -> pd.DataFrame:
    return daily.assign(y=label(daily, threshold))


# --------------------------------------------------------------------------- #
# Point-in-time features
# --------------------------------------------------------------------------- #


def assert_point_in_time(
    issue_dates: pd.Series, provenance: pd.DataFrame, *, lag_days: int
) -> None:
    """Fail closed if a curtailment feature read data newer than published."""
    assert_curtailment_point_in_time(issue_dates, provenance, lag_days=lag_days)


def plant_features(
    daily: pd.DataFrame,
    preds: pd.DataFrame,
    issue_days: pd.DatetimeIndex,
    *,
    plant_id: str,
    capacity_mw: float,
    lag_days: int,
    uf: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features of the D+1 risk model, one row per issue day, plus provenance.

    ``daily`` is indexed by day with ``cut_mwh``, ``pot_mwh``, ``y``, ``last_ts``.
    ``preds`` holds the plant's D+1 forecast rows (``issue_date``, ``target_time``,
    ``q0.5`` and ``nwp_wind_speed_100m_<plant_id>``). Rows are read only for the
    issue day itself and must target D+1 (else :class:`LeakageError`).
    """
    days = pd.DatetimeIndex(issue_days).normalize()
    wind_col = f"nwp_wind_speed_100m_{plant_id}"
    p = preds[preds["issue_date"].isin(days)].copy()
    target_day = p["target_time"].dt.tz_localize(None).dt.normalize()
    if (target_day != p["issue_date"] + pd.Timedelta(days=1)).any():
        raise LeakageError("generation/NWP rows must target exactly D+1 of the issue")
    g = p.groupby("issue_date")
    gen = pd.DataFrame(
        {
            "gen_cf": g["q0.5"].sum() / (capacity_mw * 24),
            "wind_mean": g[wind_col].mean(),
            "wind_max": g[wind_col].max(),
        }
    ).reindex(days)

    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    d = daily.reindex(full)
    roll = d[["cut_mwh", "pot_mwh"]].rolling(7, min_periods=7).sum()
    rate7 = d["y"].astype(float).rolling(7, min_periods=7).mean()
    rate30 = d["y"].astype(float).rolling(30, min_periods=30).mean()
    last = days - pd.Timedelta(days=lag_days)
    cur = d.reindex(last)
    r7 = roll.reindex(last)
    out = pd.DataFrame(
        {
            "issue_date": days,
            "cut_frac_last": (cur["cut_mwh"] / cur["pot_mwh"]).to_numpy(),
            "cut_frac_7d": (r7["cut_mwh"] / r7["pot_mwh"]).to_numpy(),
            "cut_rate_7d": rate7.reindex(last).to_numpy(),
            "trail30": rate30.reindex(last).to_numpy(),  # trailing-rate baseline
            "y_last": cur["y"].astype(float).to_numpy(),  # persistence baseline
            "cut_mwh_last": cur["cut_mwh"].to_numpy(),
        }
    )
    stamp = cur["last_ts"].to_numpy()
    prov = pd.DataFrame({c: stamp for c in PROV_COLUMNS})
    assert_point_in_time(out["issue_date"], prov, lag_days=lag_days)

    target = days + pd.Timedelta(days=1)
    cal = holiday_features(target, uf=uf).reset_index(drop=True)  # + state holidays
    out["target_date"] = target
    out["is_sat"] = (target.dayofweek == 5).astype(int)
    out["is_sun"] = (target.dayofweek == 6).astype(int)
    for c in ("hol_today", "hol_eve", "hol_after", "hol_bridge"):
        out[c] = cal[c].to_numpy()
    out["month_sin"] = np.sin(2 * np.pi * target.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * target.month / 12)
    out[["gen_cf", "wind_mean", "wind_max"]] = gen.to_numpy()
    return out, prov


# --------------------------------------------------------------------------- #
# Baselines and models
# --------------------------------------------------------------------------- #


class Climatology:
    """Base rate by month x dow, shrunk to the dow rate, then to the overall rate.

    ``K`` pseudo-observations per level (a cell has ~4 days per year). Works for
    the label (0/1) and for MWh alike. Fit only on days published at issue.
    """

    K = 4.0

    def __init__(self, overall: float, by_dow: dict, by_cell: dict) -> None:
        self.overall, self.by_dow, self.by_cell = overall, by_dow, by_cell

    @classmethod
    def fit(cls, y: pd.Series) -> Climatology:
        y = y.astype(float)
        overall = float(y.mean())
        dow, month = y.index.dayofweek, y.index.month
        by_dow = {
            k: (v.sum() + cls.K * overall) / (len(v) + cls.K) for k, v in y.groupby(dow)
        }
        by_cell = {}
        for (m, k), v in y.groupby([month, dow]):
            prior = by_dow[k]
            by_cell[(m, k)] = (v.sum() + cls.K * prior) / (len(v) + cls.K)
        return cls(overall, by_dow, by_cell)

    def predict(self, days: pd.DatetimeIndex) -> np.ndarray:
        out = []
        for d in pd.DatetimeIndex(days):
            dow = self.by_dow.get(d.dayofweek, self.overall)
            out.append(self.by_cell.get((d.month, d.dayofweek), dow))
        return np.array(out)


def make_model(kind: str) -> Any:
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000))
    if kind == "lgbm":
        return LGBMClassifier(
            n_estimators=120, learning_rate=0.04, num_leaves=4, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            random_state=0, n_jobs=1, verbose=-1,
        )  # fmt: skip
    raise ValueError(kind)


def fit_predict(
    kind: str, train: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, object]:
    model = make_model(kind).fit(train[list(FEATURES)], train["y"].astype(int))
    return model.predict_proba(test[list(FEATURES)])[:, 1], model


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def bss_ci(
    y: np.ndarray,
    p: np.ndarray,
    p_ref: np.ndarray,
    days: pd.DatetimeIndex,
    *,
    n_boot: int = 2000,
    block: int = 7,
    seed: int = 0,
) -> dict[str, float]:
    """Brier skill score vs ``p_ref`` with a moving-block bootstrap over days.

    Rows of the same day (several plants) are resampled together; blocks are
    ``block`` consecutive days (the cut is autocorrelated).
    """
    y, p, p_ref = (np.asarray(a, float) for a in (y, p, p_ref))
    days = pd.DatetimeIndex(days)
    uniq = days.unique().sort_values()
    rows = {d: np.flatnonzero(days == d) for d in uniq}
    se_m, se_r = (p - y) ** 2, (p_ref - y) ** 2
    day_m = np.array([se_m[rows[d]].sum() for d in uniq])
    day_r = np.array([se_r[rows[d]].sum() for d in uniq])
    n = len(uniq)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    boot = 1 - day_m[idx].sum(1) / day_r[idx].sum(1)
    return {
        "bss": float(1 - se_m.sum() / se_r.sum()),
        "lo": float(np.quantile(boot, 0.025)),
        "hi": float(np.quantile(boot, 0.975)),
    }


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Calibration by deciles of the forecast probability."""
    f = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    f["bin"] = pd.qcut(f["p"].rank(method="first"), bins, labels=False)
    t = f.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


MURPHY_EDGES = np.arange(11) / 10  # 0, 0.1, ..., 1.0 (k / 10: no float drift at edges)


def murphy(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Binned Murphy (1973) decomposition of the Brier score:
    ``BS = REL - RES + UNC + binning_residual``.

    Bins: 10 FIXED bins of equal width 0.1 on the probability, edges ``MURPHY_EDGES``
    (0, 0.1, ..., 1.0); bin k holds ``k/10 <= p < (k+1)/10``, the last one also p = 1.
    Unlike :func:`reliability` (deciles by ``qcut``, edges that move with the sample),
    the edges never move, so plants and evaluations are decomposed on the same grid.

    With N rows, bin k holding n_k rows of mean forecast pbar_k and observed frequency
    obar_k, and obar the base rate: REL = sum n_k (pbar_k - obar_k)^2 / N (calibration
    error, lower is better), RES = sum n_k (obar_k - obar)^2 / N (how much the bins
    separate days with and without cut, higher is better), UNC = obar (1 - obar).
    ``binning_residual`` = BS - (REL - RES + UNC), the within-bin terms
    (1/N) sum_i [(p_i - pbar_k)^2 - 2 (p_i - pbar_k) y_i]; 0 when p is constant in
    each bin. ``n_per_bin``: rows per bin.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.clip(np.digitize(p, MURPHY_EDGES[1:-1]), 0, 9)
    n, ybar = len(y), float(y.mean())
    rel = res = 0.0
    counts = []
    for k in range(10):
        m = b == k
        counts.append(int(m.sum()))
        if m.any():
            rel += m.sum() * (p[m].mean() - y[m].mean()) ** 2
            res += m.sum() * (y[m].mean() - ybar) ** 2
    bs, unc = brier(y, p), ybar * (1 - ybar)
    rel, res = float(rel / n), float(res / n)
    return {
        "brier": bs,
        "reliability": rel,
        "resolution": res,
        "uncertainty": unc,
        "binning_residual": bs - (rel - res + unc),
        "n": n,
        "n_per_bin": counts,
    }


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    return float("nan") if y.min() == y.max() else float(roc_auc_score(y, p))


def attach_targets(feat: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Add the target day's realised ``y``/``cut_mwh``/``pot_mwh`` (NaN if not out)."""
    t = daily.reindex(feat["target_date"])
    return feat.assign(
        y=t["y"].astype(float).to_numpy(),
        cut_mwh=t["cut_mwh"].to_numpy(),
        pot_mwh=t["pot_mwh"].to_numpy(),
    )


def _mwh(p: np.ndarray, ratio: float, gen_cf: np.ndarray, cap: float) -> np.ndarray:
    return p * ratio * gen_cf * cap * 24  # hurdle: P(event) x share | event x energy


def walk_forward(
    feat: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    capacity_mw: float,
    lag_days: int,
    first_month: str = "2025-01",
    kinds: tuple[str, ...] = ("logit", "lgbm"),
) -> pd.DataFrame:
    """Monthly walk-forward: refit on labels published before each month starts.

    For the month starting ``M0`` the training rows are those whose target day
    ``<= M0 - lag_days`` (the first issue day sees that label as published), the
    climatology uses the same cut of ``daily``. Test rows need complete features
    and a published label; all methods are scored on exactly those rows.
    """
    feat = attach_targets(feat, daily)
    ok = feat.dropna(subset=[*FEATURES, "y_last", "trail30"])
    months = pd.period_range(first_month, feat["issue_date"].max(), freq="M")
    out = []
    for m in months:
        m0 = m.to_timestamp()
        known = m0 - pd.Timedelta(days=lag_days)
        test = ok[(ok["issue_date"].dt.to_period("M") == m) & ok["y"].notna()]
        train = ok[(ok["target_date"] <= known) & ok["y"].notna()]
        hist = daily[daily.index <= known]
        if test.empty or train["y"].nunique() < 2 or len(hist) < 30:
            continue
        clim = Climatology.fit(hist["y"])
        clim_mwh = Climatology.fit(hist["cut_mwh"])
        days = pd.DatetimeIndex(test["target_date"])
        res = test[["issue_date", "target_date", "y", "cut_mwh"]].copy()
        res["p_clim"] = clim.predict(days)
        res["p_persist"] = test["y_last"].to_numpy()
        res["p_trail30"] = test["trail30"].clip(0.02, 0.98).to_numpy()
        res["mwh_clim"] = clim_mwh.predict(days)
        res["mwh_persist"] = test["cut_mwh_last"].to_numpy()
        ratio = float((train["cut_mwh"] / train["pot_mwh"])[train["y"] == 1].mean())
        for kind in kinds:
            p, _ = fit_predict(kind, train, test)
            res[f"p_{kind}"] = p
            res[f"mwh_{kind}"] = _mwh(p, ratio, test["gen_cf"].to_numpy(), capacity_mw)
        out.append(res)
    return pd.concat(out, ignore_index=True)


def factors(row: pd.Series, train: pd.DataFrame, *, model: bool) -> list[str]:
    """Plain-language drivers; the data-driven ones only when a model is used.

    "corte alto nos ultimos dias" / "vento forte previsto" = at or above the 75th
    percentile of the training days; calendar factors are known for any source.
    """
    out = []
    if row["hol_today"] or row["hol_bridge"]:
        out.append("feriado")
    if row["is_sun"]:
        out.append("domingo")
    if model:
        if row["cut_frac_7d"] >= train["cut_frac_7d"].quantile(0.75):
            out.append("corte alto nos ultimos dias")
        if row["wind_mean"] >= train["wind_mean"].quantile(0.75):
            out.append("vento forte previsto")
    return out


def _r(v: float, digits: int) -> float | None:
    """Rounded, or None for NaN/inf: the browser's JSON.parse rejects NaN."""
    return round(float(v), digits) if np.isfinite(v) else None


# Shown when the verdict says use the model but it could not run today (NaN features):
# the backtest line is about the model, so it must not be shown next to a climatology P.
FALLBACK_EVIDENCE = (
    "modelo indisponível hoje (faltam dados recentes do ONS): "
    "mostra o risco típico do dia"
)


def issue_row(
    plant_id: str,
    row: pd.Series,
    train: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    capacity_mw: float,
    lag_days: int,
    use_model: bool,
    kind: str = "logit",
    evidence: str = "",
) -> dict:
    """The JSON record of one plant: probability, MWh, level, factors, source."""
    known = pd.Timestamp(row["issue_date"]) - pd.Timedelta(days=lag_days)
    hist = daily[daily.index <= known]
    target = pd.DatetimeIndex([row["target_date"]])
    clim_p = float(Climatology.fit(hist["y"]).predict(target)[0])
    ratio_all = (hist["cut_mwh"] / hist["pot_mwh"])[hist["y"]]
    p, source = clim_p, "climatologia"
    if use_model and not row[list(FEATURES)].isna().any():
        p, _ = fit_predict(kind, train, row.to_frame().T.astype(float, errors="ignore"))
        p, source = float(p[0]), "modelo"
    elif use_model:
        evidence = FALLBACK_EVIDENCE
    gen_cf = row["gen_cf"] if source == "modelo" else np.nan
    pot = (
        gen_cf * capacity_mw * 24
        if np.isfinite(gen_cf)
        else float(hist["pot_mwh"].mean())
    )
    lo, hi = (float(q) for q in (ratio_all.quantile(0.1), ratio_all.quantile(0.9)))
    recent = float(hist["y"].astype(float).tail(RECENT_DAYS).mean())
    return {
        "plant_id": plant_id,
        "probability": _r(p, 3),
        "level": level(p),
        "source": source,
        "mwh_expected": _r(p * float(ratio_all.mean()) * pot, 1),
        "mwh_if_cut_range": [_r(lo * pot, 1), _r(hi * pot, 1)],
        "factors": factors(row, train, model=source == "modelo"),
        "climatology_probability": _r(clim_p, 3),
        "recent_rate": _r(recent, 3),
        "relative_level": relative_level(p, recent),
        "evidence": evidence,
    }


# --------------------------------------------------------------------------- #
# Emission (append-only, idempotent)
# --------------------------------------------------------------------------- #


def emit(path: Path, head: dict, rows: Iterable[dict]) -> bool:
    """Write ``rows`` (one per plant) into the day's JSON, never touching old ones.

    A plant already in the file keeps its locked row; only new plants are
    appended (atomic replace). Returns True when the file changed.
    """
    path = Path(path)
    doc = json.loads(path.read_text()) if path.exists() else {**head, "plants": []}
    have = {r["plant_id"] for r in doc["plants"]}
    new = [r for r in rows if r["plant_id"] not in have]
    if not new:
        return False
    doc["plants"].extend(new)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return True
