"""Promotion gate and model card of the monthly refit.

The refit trains on every target observed by the cutoff, so the candidate has no
data left to be judged on. The gate therefore judges the candidate's *recipe* on
shadow fits, with the same training rule as the refit and the backtest
(``target_time <= obs_cutoff(day)``), so no label of the evaluation window reaches
either model:

- Window: the last ``window_days`` (90) before the refit's cutoff. The versions that
  served in it (the active artifact and the archive's earlier ones) each cover the
  targets from their own ``trained_through`` to the next version's. On that segment
  the served version and a *shadow* (the refit's own fit, same features and
  hyperparameters, with the training cutoff at that version's ``trained_through``,
  i.e. the same rows) are both out of sample. Rows a version was trained on are never
  compared, otherwise the incumbent would win on in-sample error. With monthly refits
  the active covers ~1 month and each archived version one more, up to the window.
- Metrics, on the raw quantiles of both (before bias correction and conformal):
  RMSE of the median (the scoreboard's skill is ``1 - RMSE/RMSE_persistence``)
  and the central CRPS (``crps_quantile`` over tau in [0.1, 0.9]).
- Paired moving-block bootstrap (7-day blocks, same scheme as
  ``models.d1.block_bootstrap_skill``) of the relative change
  ``metric_candidate / metric_served - 1``; positive = worse.

Rule, exact: REJECT if, for the RMSE or for the CRPS, the whole 95 % CI of the
relative worsening lies above ``margin`` (0: the candidate is significantly worse),
or the candidate's
calibrated q10-q90 coverage on the window is outside [0.70, 0.90]; otherwise
PROMOTE. A non-inferiority rule (upper limit < margin) would block almost every
refit: with the first ~31 out-of-sample days the CI is about +/-4-8 %, so the model
would go stale; this rule keeps refits flowing and still stops a clear regression.
The coverage is
calibrated with the product's seed as warm-up history (like the live issue); a
product without a seed measures it cold-start, which over-covers, so it is
reported but never rejects. Otherwise the active stays and the candidate goes only
to the archive, marked rejected. No active artifact, an unreadable one, features the
frame lacks, or fewer than ``MIN_EVAL_DAYS`` out-of-sample days: nothing to compare
against, promote (the decision says why). ``force`` promotes regardless and records it.

The wind ensemble of the plants (``gate_ensemble``) passes the same rule: the
candidate recipe's shadow (retrained with the cutoff at the active ensemble's
``trained_through``) and the active ensemble, both mixed as served, on the active's
out-of-sample segment. The model card carries ``train_data_sha256``, the hash of the
training rows (``models.d1.train_data_sha256``), next to ``features_sha256``.

Median reliability (a warning, not a rejection): P(y <= q50) of the candidate on the
same window must lie within 0.50 +/- ``MEDIAN_BAND`` (0.05) or be no further from 0.5
than the active's. It is recorded in the card and the decision (``median``,
``warnings``). It stays advisory (``MEDIAN_BLOCKS`` False) because on ~31 out-of-sample
days the standard error of P is ~0.09 (autocorrelated days), a shadow of the same recipe
inherits the active's bias, and a rejection would hold the first real refit on noise;
flip ``MEDIAN_BLOCKS`` once a refit history shows the criterion separates good from bad.

What it can catch: a recipe, code, library or data-pipeline change (or a revision of
the data) since the served versions were trained. What it cannot: a bad *new* month
of data, which no out-of-sample row can judge at refit time; that is the live
scoreboard's job.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.operational import NWP_FEATURE_PREFIX
from evaluation.probabilistic import coverage_rate, crps_quantile
from models.d1 import QUANTILES, D1QuantileModel, block_bootstrap_skill, conformalize

logger = logging.getLogger(__name__)

WINDOW_DAYS = 90
MARGIN = 0.0  # reject only a significant worsening (CI lower limit > 0)
COVER_RANGE = (0.70, 0.90)
NOMINAL_COVERAGE = 0.80  # q10-q90: shown on the card next to the measured coverage
MIN_EVAL_DAYS = 14
WARM_UP_DAYS = 90  # seed history that starts the calibrator (60 scores/hour)
BLOCK_DAYS = 7
N_BOOT = 1000
MEDIAN_BAND = 0.05  # P(y <= q50) within 0.50 +/- this
MEDIAN_BLOCKS = False  # advisory: a miss warns, it does not reject (see module doc)

LIMITATIONS = (
    "Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do "
    "produto (D+1, D+2..D+6 ou atualização da manhã).",
    "O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o "
    "holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).",
    "Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés "
    "e da calibração conformal de produção.",
)

# Meta keys every new artifact carries (``D1QuantileModel.save`` + the stage_refit
# meta); ``render_card`` refuses a card that would miss one.
REQUIRED_META = (
    "trained_through",
    "train_start",
    "train_target_start",
    "train_target_end",
    "n_rows",
    "features_sha256",
    "train_data_sha256",
    "hyperparameters",
    "git_sha",
    "libs",
    "created_at",
    "promotion",
)
CARD_LABELS = (
    "Artefato",
    "Treino (início das emissões)",
    "Treino (alvos)",
    "Linhas de treino",
    "Features",
    "Hash dos dados de treino",
    "Hiperparâmetros",
    "Git SHA do código",
    "Bibliotecas",
    "Decisão de promoção",
    "Limitações",
)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def _day_sums(days: np.ndarray, *values: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(days, return_inverse=True)
    return [np.bincount(inverse, np.asarray(v, dtype=float)) for v in values]


def _ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    block_days: int = BLOCK_DAYS,
    seed: int = 0,
    zero_is_equal: bool = False,
) -> tuple[float, float, float]:
    """``sum(num)/sum(den)`` over days with a 95 % moving-block-bootstrap CI.

    ``num`` and ``den`` are per-day sums (days in chronological order). Same draws as
    ``block_bootstrap_skill``: the paired numerator and denominator share each
    resample, so the CI is on the difference between two models scored on the
    same days.
    """
    n_days = len(num)
    width = max(1, min(int(block_days), n_days // 2))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, n_blocks))
    draws = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]
    num_sum, den_sum = num[draws].sum(axis=1), den[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = num_sum / den_sum
        point = float(num.sum() / den.sum())
    if zero_is_equal:  # two perfect forecasts tie (0/0), they do not break the gate
        ratios = np.where((num_sum == 0) & (den_sum == 0), 1.0, ratios)
        point = 1.0 if num.sum() == 0 and den.sum() == 0 else point
    low, high = np.nanpercentile(ratios, [2.5, 97.5])
    return point, float(low), float(high)


def _central_crps_by_day(
    y: np.ndarray, q: np.ndarray, days: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-day sum of the central CRPS and per-day row count."""
    labels = np.unique(days)
    sums, counts = np.zeros(len(labels)), np.zeros(len(labels))
    for i, label in enumerate(labels):
        mask = days == label
        counts[i] = mask.sum()
        sums[i] = crps_quantile(y[mask], q[mask], QUANTILES) * counts[i]
    return sums, counts


def median_reliability(
    y: np.ndarray, candidate: np.ndarray, active: np.ndarray
) -> dict:
    """P(y <= q50) of both medians; ok = candidate in band or no worse than active."""
    y = np.asarray(y, float)
    p_c, p_a = (float(np.mean(y <= np.asarray(q, float))) for q in (candidate, active))
    in_band = bool(abs(p_c - 0.5) <= MEDIAN_BAND)
    not_worse = bool(abs(p_c - 0.5) <= abs(p_a - 0.5))
    return {
        "p_candidate": p_c,
        "p_active": p_a,
        "band": [0.5 - MEDIAN_BAND, 0.5 + MEDIAN_BAND],
        "in_band": in_band,
        "not_worse": not_worse,
        "ok": in_band or not_worse,
        "blocking": bool(MEDIAN_BLOCKS),
    }


def promotion_decision(
    y: np.ndarray,
    candidate: np.ndarray,
    active: np.ndarray,
    days: np.ndarray,
    *,
    ref: np.ndarray | None = None,
    cover: dict[str, Any] | None = None,
    margin: float = MARGIN,
    cover_range: tuple[float, float] = COVER_RANGE,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    """Apply the gate rule to two sets of quantiles scored on the same rows.

    ``candidate``/``active``: ``(n, 3)`` q10/q50/q90 in MW; ``days``: the issue day
    of each row (the bootstrap block unit; must sort chronologically); ``ref``:
    persistence, only to report skill; ``cover``: ``{"rate", "ci95", "n_hours"}`` of
    the candidate's calibrated interval, or ``None`` when it could not be measured.
    """
    y, days = np.asarray(y, float), np.asarray(days)
    cand, act = (np.sort(np.asarray(a, float), axis=1) for a in (candidate, active))
    sse_c, sse_a = _day_sums(days, (y - cand[:, 1]) ** 2, (y - act[:, 1]) ** 2)
    crps_c, n_c = _central_crps_by_day(y, cand, days)
    crps_a, _ = _central_crps_by_day(y, act, days)
    kw: dict[str, Any] = {"n_boot": n_boot, "seed": seed, "zero_is_equal": True}
    r_point, r_lo, r_hi = _ratio_ci(sse_c, sse_a, **kw)
    c_point, c_lo, c_hi = _ratio_ci(crps_c, crps_a, **kw)
    rmse_c, rmse_a = (float(np.sqrt(s.sum() / len(y))) for s in (sse_c, sse_a))
    metrics: dict[str, dict[str, Any]] = {
        # ratio of RMSEs = sqrt(ratio of squared errors); monotone, so CI maps over
        "rmse": {
            "candidate": rmse_c,
            "active": rmse_a,
            "rel_change": float(np.sqrt(r_point) - 1),
            "ci95": [float(np.sqrt(r_lo) - 1), float(np.sqrt(r_hi) - 1)],
        },
        "crps": {
            "candidate": float(crps_c.sum() / n_c.sum()),
            "active": float(crps_a.sum() / n_c.sum()),
            "rel_change": float(c_point - 1),
            "ci95": [float(c_lo - 1), float(c_hi - 1)],
        },
    }
    skill = None
    if ref is not None:
        ref = np.asarray(ref, float)
        ok = np.isfinite(ref)
        if ok.sum() > 0 and len(np.unique(days[ok])) >= 2:
            skill = {
                name: list(
                    block_bootstrap_skill(
                        y[ok], q[ok, 1], ref[ok], days[ok], n_boot=n_boot, seed=seed
                    )
                )
                for name, q in (("candidate", cand), ("active", act))
            }
    failed = []
    for name in ("rmse", "crps"):
        if metrics[name]["ci95"][0] > margin:
            failed.append(
                f"{name} (piora significativa, limite inferior "
                f"{metrics[name]['ci95'][0]:+.2%})"
            )
    median = median_reliability(y, cand[:, 1], act[:, 1])
    warnings = []
    if not median["ok"]:
        note = (
            f"mediana P(y ≤ q50) do candidato {median['p_candidate']:.3f} fora de "
            f"0,45 a 0,55 e pior que a do ativo ({median['p_active']:.3f})"
        )
        if MEDIAN_BLOCKS:
            failed.append(note)
        else:
            warnings.append(note)
    blocking = cover is not None and not cover.get("cold_start")
    if (
        cover is not None
        and blocking
        and not cover_range[0] <= cover["rate"] <= cover_range[1]
    ):
        failed.append(f"cobertura q10-q90 {cover['rate']:.3f} fora de {cover_range}")
    return {
        "evaluated": True,
        "decision": "rejected" if failed else "promoted",
        "reason": "; ".join(failed)
        if failed
        else "sem piora significativa e cobertura calibrada na faixa"
        + (
            ""
            if blocking
            else " (cobertura não medida)"
            if cover is None
            else " (cobertura sem semente de calibração: só informativa)"
        )
        + "".join(f"; AVISO: {w}" for w in warnings),
        "forced": False,
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "margin": margin,
        "cover_range": list(cover_range),
        **metrics,
        "skill_vs_persistence": skill,
        "coverage": cover,
        "median": median,
        "warnings": warnings,
    }


def calibrated_coverage(
    rows: pd.DataFrame,
    quantiles: np.ndarray,
    calibrator: Any,
    *,
    solar: bool,
    history: pd.DataFrame | None = None,
    n_boot: int = N_BOOT,
) -> dict[str, Any] | None:
    """Coverage of the calibrated q10-q90 interval of ``quantiles`` over ``rows``.

    Same online loop as production (``conformalize``: a score enters the calibrator
    only once its target was observed at issue). ``history``: earlier out-of-sample
    raw rows (``issue_date, hour, target_time, y, q0.1, q0.5, q0.9``, plus
    ``clearsky_ghi`` for solar) that warm the calibrator up as the live seed does;
    without it the first days of ``rows`` have no scores, carry no interval and are
    left out, and what remains over-covers (few scores = wide ranks). Solar counts
    daytime hours only. ``None`` when no row got an interval.
    """
    cols = ["issue_date", "hour", "target_time", "y"]
    extra = ["clearsky_ghi"] if solar else []
    raw = rows[[*cols, *extra]].reset_index(drop=True)
    raw[["q0.1", "q0.5", "q0.9"]] = np.sort(quantiles, axis=1)
    first = raw["issue_date"].min()
    if history is not None and len(history):
        raw = pd.concat([history[list(raw.columns)], raw], ignore_index=True)
    issued = conformalize(raw, calibrator).reset_index(drop=True)
    keep = (
        issued["conf_lo"].notna().to_numpy()
        & (issued["issue_date"] >= first).to_numpy()
    )
    if solar:
        keep = keep & (issued["clearsky_ghi"] > 0).to_numpy()
    if not keep.any():
        return None
    y = issued["y"].to_numpy()[keep]
    lo, hi = issued["conf_lo"].to_numpy()[keep], issued["conf_hi"].to_numpy()[keep]
    covered = ((y >= lo) & (y <= hi)).astype(float)
    num, den = _day_sums(
        issued["issue_date"].to_numpy()[keep], covered, np.ones(len(y))
    )
    _, low, high = _ratio_ci(num, den, n_boot=n_boot)
    return {
        "rate": coverage_rate(y, lo, hi),
        "ci95": [low, high],
        "n_hours": int(keep.sum()),
    }


# --------------------------------------------------------------------------- #
# The gate: shadow fit vs the active artifact
# --------------------------------------------------------------------------- #


def _no_comparison(reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "evaluated": False,
        "decision": "promoted",
        "reason": reason,
        "forced": False,
        "margin": MARGIN,
        "cover_range": list(COVER_RANGE),
        **extra,
    }


def gate_candidate(
    *,
    active_path: Path | str,
    frame: pd.DataFrame,
    fit_shadow: Callable[[pd.Timestamp], D1QuantileModel],
    cutoff: pd.Timestamp,
    make_calibrator: Callable[[], Any],
    solar: bool,
    seed: pd.DataFrame | None = None,
    archive_dir: Path | str | None = None,
    name: str | None = None,
    force: bool = False,
    window_days: int = WINDOW_DAYS,
    margin: float = MARGIN,
    min_eval_days: int = MIN_EVAL_DAYS,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Decide whether the candidate refit replaces the artifact at ``active_path``.

    ``frame``: the rows the refit trains from (``y``, ``scale``, ``target_time``,
    ``issue_date``, ``hour``, features); ``fit_shadow(day)``: the refit's own fit
    with the training cutoff at ``obs_cutoff(day)``; ``cutoff``: the refit's
    ``obs_cutoff(month)``. ``archive_dir``/``name``: where the versions that served
    before the active one are (see ``_evaluate``); ``seed``: the product's calibration
    seed (out-of-sample raw quantiles of the backtest, ``issue_date, hour,
    target_time, q0.1, q0.5, q0.9``) whose rows before the window warm the calibrator
    up; ``None``: coverage is measured cold-start and only reported, never blocks.
    Returns the decision dict stored in the artifact meta.
    """
    path = Path(active_path)
    if not path.exists():
        return _no_comparison("primeiro artefato: nada para comparar")
    try:
        active = D1QuantileModel.load(path)
    except (OSError, ValueError, KeyError) as exc:
        return _no_comparison(f"artefato ativo ilegível ({exc})", forced=force)
    served = _served_before(active, archive_dir, name)
    result = _evaluate(
        active, served, frame, fit_shadow, cutoff, make_calibrator, solar, seed,
        window_days=window_days, margin=margin, min_eval_days=min_eval_days,
        n_boot=n_boot,
    )  # fmt: skip
    result["active_sha256"] = active.meta["sha256"]
    result["active_trained_through"] = str(active.meta["trained_through"])
    return _forced(result) if force else result


def _forced(result: dict[str, Any]) -> dict[str, Any]:
    """``--force-promote``: promote whatever the gate said, and record what it said."""
    result["gate_decision"] = result["decision"]
    result.update(decision="promoted", forced=True)
    result["reason"] = f"--force-promote (gate: {result['reason']})"
    return result


def _served_before(
    active: D1QuantileModel, archive_dir: Path | str | None, name: str | None
) -> list[Path]:
    """Archived versions of ``name`` trained before the active one, one per
    ``trained_through`` (the newest made; a rejected candidate never served), oldest
    first. Each served from its ``trained_through`` to the next version's."""
    if archive_dir is None or name is None or not Path(archive_dir).is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(name)}_[0-9a-f]{{12}}\.json\.gz$")
    active_tt = pd.Timestamp(active.meta["trained_through"])
    best: dict[pd.Timestamp, tuple[str, Path]] = {}
    for path in Path(archive_dir).glob(f"{name}_*.json.gz"):
        if not pattern.match(path.name):
            continue
        try:
            meta = json.loads(gzip.decompress(path.read_bytes()))["meta"]
            tt = pd.Timestamp(meta["trained_through"])
        except (OSError, ValueError, KeyError):
            continue
        if tt >= active_tt or meta.get("promotion", {}).get("decision") == "rejected":
            continue
        created = str(meta.get("created_at", ""))
        if tt not in best or created > best[tt][0]:
            best[tt] = (created, path)
    return [best[tt][1] for tt in sorted(best)]


def _warm_up(
    seed: pd.DataFrame | None, frame: pd.DataFrame, first: pd.Timestamp, solar: bool
) -> pd.DataFrame | None:
    """Seed rows of the ``WARM_UP_DAYS`` before ``first`` with their observed ``y``
    (taken from ``frame``): the history the live calibrator starts the window with."""
    if seed is None:
        return None
    seed = seed[
        (seed["issue_date"] < first)
        & (seed["issue_date"] >= first - pd.Timedelta(days=WARM_UP_DAYS))
    ]
    obs = ["issue_date", "hour", "y", *(["clearsky_ghi"] if solar else [])]
    obs = frame[obs].dropna(subset=["y"]).drop_duplicates(["issue_date", "hour"])
    out = seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].merge(
        obs, on=["issue_date", "hour"]
    )
    return out if len(out) else None


def _evaluate(
    active: D1QuantileModel,
    served: list[Path],
    frame: pd.DataFrame,
    fit_shadow: Callable[[pd.Timestamp], D1QuantileModel],
    cutoff: pd.Timestamp,
    make_calibrator: Callable[[], Any],
    solar: bool,
    seed: pd.DataFrame | None,
    *,
    window_days: int,
    margin: float,
    min_eval_days: int,
    n_boot: int,
) -> dict[str, Any]:
    """Score the candidate recipe against what served, over the last ``window_days``.

    The versions that served in the window (the archive's, then the active) each
    cover the targets from their own ``trained_through`` to the next version's
    (the active: up to ``cutoff``). On a segment, version and shadow (the refit's fit
    with the same training cutoff, hence the same rows) are both out of sample; a
    version older than the window only contributes the part inside it. With only
    the active in the window this is one segment: ``(trained_through, cutoff]``.
    """
    cutoff = pd.Timestamp(cutoff)
    lo = cutoff - pd.Timedelta(days=window_days)
    versions: list[D1QuantileModel | Path] = [*served, active]
    tts = [
        pd.Timestamp(v.meta["trained_through"])
        if isinstance(v, D1QuantileModel)
        else _meta_tt(v)
        for v in versions
    ]
    edges = [*tts[1:], cutoff]
    parts, segments, skipped = [], [], []
    for version, tt, end in zip(versions, tts, edges, strict=True):
        if end <= lo:
            continue
        model = (
            version
            if isinstance(version, D1QuantileModel)
            else D1QuantileModel.load(version)
        )
        lacking = sorted(set(model.features) - set(frame.columns))
        if lacking:
            logger.warning("gate: version %s lacks frame features, skipped", tt)
            skipped.append(f"{tt:%Y-%m-%d}: {lacking[:3]}")
            continue
        first = max(tt, lo)
        rows = frame[
            (frame["target_time"] > first)
            & (frame["target_time"] <= end)
            & frame["y"].notna()
            & (frame["scale"] > 0)
        ]
        if rows["issue_date"].nunique() < 2:
            continue
        shadow = fit_shadow(tt + pd.Timedelta(hours=1))
        nwp = [
            c
            for c in {*shadow.features, *model.features}
            if c.startswith(NWP_FEATURE_PREFIX)
        ]
        rows = rows.dropna(subset=nwp)
        cand, act = shadow.predict(rows), model.predict(rows)
        parts.append(
            rows.assign(
                **{f"c{j}": cand.iloc[:, j].to_numpy() for j in range(3)}
            ).assign(**{f"a{j}": act.iloc[:, j].to_numpy() for j in range(3)})
        )
        segments.append(
            {
                "start": str(first),
                "trained_through": str(tt),
                "sha256": model.meta.get("sha256"),
                "n_days": int(rows["issue_date"].nunique()),
            }
        )
    window = {
        "start": str(min((pd.Timestamp(g["start"]) for g in segments), default=lo)),
        "end": str(cutoff),
        "window_days": window_days,
        "segments": segments,
    }
    rows = (
        pd.concat(parts).sort_values(["issue_date", "hour"])
        if parts
        else frame.iloc[0:0]
    )
    n_days = rows["issue_date"].nunique()
    if n_days < min_eval_days:
        return _no_comparison(
            f"só {n_days} dia(s) fora da amostra (mínimo {min_eval_days})"
            + (f"; features ausentes no frame em {skipped}" if skipped else ""),
            window=window,
            n_days=int(n_days),
        )
    result = _judge(
        rows, rows[["c0", "c1", "c2"]].to_numpy(), rows[["a0", "a1", "a2"]].to_numpy(),
        frame=frame, seed=seed, solar=solar, make_calibrator=make_calibrator,
        margin=margin, n_boot=n_boot,
    )  # fmt: skip
    result["window"] = window
    return result


def _judge(
    rows: pd.DataFrame,
    cand_q: np.ndarray,
    act_q: np.ndarray,
    *,
    frame: pd.DataFrame,
    seed: pd.DataFrame | None,
    solar: bool,
    make_calibrator: Callable[[], Any],
    margin: float,
    n_boot: int,
) -> dict[str, Any]:
    """The rule applied to the out-of-sample ``rows`` scored by both: calibrated
    coverage of the candidate (warmed up by ``seed``) and :func:`promotion_decision`."""
    history = _warm_up(seed, frame, rows["issue_date"].min(), solar)
    cover = calibrated_coverage(
        rows, cand_q, make_calibrator(), solar=solar, history=history, n_boot=n_boot
    )
    if cover is not None and history is None:
        # cold start over-covers (few scores per hour): a measurement of the loop's
        # warm-up, not of the model -- reported, never grounds to reject
        cover = {**cover, "cold_start": True}
    ref = rows["same_hour_d1"].to_numpy() if "same_hour_d1" in rows else None
    return promotion_decision(
        rows["y"].to_numpy(), cand_q, act_q, rows["issue_date"].to_numpy(),
        ref=ref, cover=cover, margin=margin, n_boot=n_boot,
    )  # fmt: skip


def gate_ensemble(
    *,
    active_tt: pd.Timestamp | None,
    frame: pd.DataFrame,
    cutoff: pd.Timestamp,
    score_pair: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray]],
    make_calibrator: Callable[[], Any],
    solar: bool = False,
    seed: pd.DataFrame | None = None,
    active_sha256: str | None = None,
    unusable: str | None = None,
    force: bool = False,
    window_days: int = WINDOW_DAYS,
    margin: float = MARGIN,
    min_eval_days: int = MIN_EVAL_DAYS,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """The gate rule for a model that is not one LightGBM file (the wind ensemble).

    Same rule, metrics and window as :func:`gate_candidate`: the targets in
    ``(max(active_tt, cutoff - window_days), cutoff]`` are out of sample for the
    active ensemble (trained through ``active_tt``) and for the candidate's *shadow*
    (the same recipe retrained with the cutoff at ``active_tt``, i.e. the same rows).
    ``score_pair(rows)`` returns ``(candidate, active)`` quantiles, ``(n, 3)`` MW, of
    those rows in the form that is served (the whole mixture, not a member). It runs
    only once there are ``min_eval_days`` days to judge, because that is where the
    shadow is trained. The window is the active ensemble's own segment: earlier
    ensembles are not kept beyond the archive of those that issued a log.

    ``active_tt`` ``None`` = no active ensemble (first artifact); ``unusable`` = why
    the active one cannot be scored (nothing to compare against). Both promote and
    say why, as the LightGBM gate does.
    """
    if active_tt is None:
        return _no_comparison("primeiro artefato: nada para comparar")
    if unusable:
        return _no_comparison(f"artefato ativo ilegível ({unusable})", forced=force)
    cutoff = pd.Timestamp(cutoff)
    first = max(pd.Timestamp(active_tt), cutoff - pd.Timedelta(days=window_days))
    rows = frame[
        (frame["target_time"] > first)
        & (frame["target_time"] <= cutoff)
        & frame["y"].notna()
        & (frame["scale"] > 0)
    ].sort_values(["issue_date", "hour"])
    n_days = int(rows["issue_date"].nunique())
    window = {
        "start": str(first),
        "end": str(cutoff),
        "window_days": window_days,
        "segments": [
            {
                "start": str(first),
                "trained_through": str(pd.Timestamp(active_tt)),
                "sha256": active_sha256,
                "n_days": n_days,
            }
        ],
    }
    if n_days < min_eval_days:
        return _no_comparison(
            f"só {n_days} dia(s) fora da amostra (mínimo {min_eval_days})",
            window=window,
            n_days=n_days,
            active_sha256=active_sha256,
        )
    cand_q, act_q = score_pair(rows)
    result = _judge(
        rows, np.asarray(cand_q, float), np.asarray(act_q, float), frame=frame,
        seed=seed, solar=solar, make_calibrator=make_calibrator, margin=margin,
        n_boot=n_boot,
    )  # fmt: skip
    result["window"] = window
    result["active_sha256"] = active_sha256
    result["active_trained_through"] = str(pd.Timestamp(active_tt))
    return _forced(result) if force else result


def _meta_tt(path: Path) -> pd.Timestamp:
    return pd.Timestamp(
        json.loads(gzip.decompress(path.read_bytes()))["meta"]["trained_through"]
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _pct(value: float) -> str:
    return f"{value * 100:+.1f} %".replace(".", ",")


def _change(block: dict[str, Any]) -> str:
    low, high = (_pct(v) for v in block["ci95"])
    return f"variação {_pct(block['rel_change'])} (IC 95 % {low} a {high})"


def summary_line(month: pd.Timestamp, name: str, decision: dict[str, Any]) -> str:
    """The internal alert line, e.g. ``refit de 2026-11: eol rejeitado (piora 3,1 % no
    RMSE, IC 95 % +1,2 % a +5,0 %; CRPS piora 2,0 %, IC 95 % +0,5 % a +3,0 %)``.
    Each number names its metric: the gate blocks on either, so a line that showed
    only the RMSE read "rejeitado (melhora ...)" when the CRPS was what blocked."""
    verb = "promovido" if decision["decision"] == "promoted" else "rejeitado"
    head = f"refit de {pd.Timestamp(month):%Y-%m}: {name} {verb}"
    if not decision.get("evaluated"):
        return f"{head} ({decision['reason']})"

    def change(block: dict[str, Any], metric: str, first: bool) -> str:
        low, high = (_pct(v) for v in block["ci95"])
        value = block["rel_change"]
        word = "piora" if value >= 0 else "melhora"
        size = f"{abs(value) * 100:.1f} %".replace(".", ",")
        said = f"{word} {size} no {metric}" if first else f"{metric} {word} {size}"
        return f"{said}, IC 95 % {low} a {high}"

    text = f"{head} ({change(decision['rmse'], 'RMSE', True)}"
    if "crps" in decision:
        text += f"; {change(decision['crps'], 'CRPS', False)}"
    if decision.get("forced"):
        text += "; forçado por --force-promote"
    for warning in decision.get("warnings") or ():
        text += f"; AVISO: {warning}"
    return text + ")"


def skew_guard_text(record: dict[str, Any] | None) -> str:
    """The card's words for ``meta["skew_guard"]`` (``models.d1.skew_guard``): only
    ``passed`` reads as checked."""
    if not record:
        return "não registrada (artefato salvo antes do registro da guarda)"
    run = f" (run {record['run_id']})" if record.get("run_id") else ""
    return {
        "passed": f"passou{run}",
        "network_error": "NÃO conferida: a guarda falhou sem divergência confirmada "
        "(rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não "
        f"confirmado em D-8), sem veredito, e o refit rodou mesmo assim{run}",
    }.get(
        record.get("status", ""),
        f"NÃO conferida, não rodou ({record.get('status')}): nenhum veredito da "
        "guarda chegou a este treino (guarda pulada no refit mensal, ou treino fora "
        "dele)" + run,
    )


def render_card(
    name: str, sha256: str, features: list[str], meta: dict[str, Any]
) -> str:
    """Markdown model card of one artifact. Raises ``ValueError`` listing every
    ``REQUIRED_META`` key ``meta`` lacks (a card is never written incomplete)."""
    missing = [k for k in REQUIRED_META if meta.get(k) in (None, "", {}, [])]
    if not features:
        missing.append("features")
    if missing:
        raise ValueError(f"model card of {name}: missing fields {missing}")
    decision = meta["promotion"]
    libs = ", ".join(f"{k} {v}" for k, v in sorted(meta["libs"].items()))
    params = ", ".join(f"{k}={v}" for k, v in sorted(meta["hyperparameters"].items()))
    lines = [
        f"# Ficha técnica: {name}",
        "",
        f"- **Artefato**: `{name}`, sha256 `{sha256}`, criado em {meta['created_at']}",
        f"- **Treino (início das emissões)**: {meta['train_start']}; treinado até "
        f"{meta['trained_through']} (mês de emissão {meta.get('issue_month', 'n/d')})",
        f"- **Treino (alvos)**: {meta['train_target_start']} a "
        f"{meta['train_target_end']}",
        f"- **Linhas de treino**: {meta['n_rows']}",
        f"- **Features**: {len(features)} (sha256 `{meta['features_sha256']}`): "
        + ", ".join(f"`{f}`" for f in features),
        f"- **Hash dos dados de treino**: `{meta['train_data_sha256']}`",
        f"- **Hiperparâmetros**: {params}",
        f"- **Git SHA do código**: `{meta['git_sha']}`",
        f"- **Guarda de skew do refit**: {skew_guard_text(meta.get('skew_guard'))}",
        f"- **Bibliotecas**: {libs}",
        "",
        "## Avaliação do gate de promoção",
        "",
        f"- **Decisão de promoção**: {decision['decision']} ({decision['reason']})",
    ]
    if decision.get("evaluated"):
        w = decision["window"]
        lines += [
            f"- Janela fora da amostra: {w['start']} a {w['end']} "
            f"({decision['n_days']} dias, {decision['n_hours']} horas); ativo "
            f"`{decision.get('active_sha256', 'n/d')[:12]}`",
            f"- RMSE da mediana: candidato {decision['rmse']['candidate']:.2f} MW, "
            f"ativo {decision['rmse']['active']:.2f} MW, {_change(decision['rmse'])}",
            f"- CRPS central: candidato {decision['crps']['candidate']:.2f} MW, "
            f"ativo {decision['crps']['active']:.2f} MW, {_change(decision['crps'])}",
        ]
        skill = decision.get("skill_vs_persistence")
        if skill:
            lines.append(
                "- Skill vs persistência (IC 95 %): candidato "
                f"{skill['candidate'][0]:.3f} ({skill['candidate'][1]:.3f}, "
                f"{skill['candidate'][2]:.3f}), ativo {skill['active'][0]:.3f} "
                f"({skill['active'][1]:.3f}, {skill['active'][2]:.3f})"
            )
        cover = decision.get("coverage")
        lines.append(
            f"- Cobertura q10-q90 calibrada do candidato: {cover['rate']:.3f} "
            f"(IC 95 % {cover['ci95'][0]:.3f} a {cover['ci95'][1]:.3f}, "
            f"{cover['n_hours']} horas; faixa aceita {decision['cover_range']}; "
            f"nominal {NOMINAL_COVERAGE:.2f})"
            + (
                " [sem semente de calibração: só informativa]"
                if cover.get("cold_start")
                else ""
            )
            if cover
            else "- Cobertura q10-q90 calibrada: não medida"
        )
        med = decision.get("median")
        if med:
            lines.append(
                f"- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato "
                f"{med['p_candidate']:.3f}, ativo {med['p_active']:.3f} (ideal 0,5; "
                f"critério: dentro de {med['band'][0]:.2f} a "
                f"{med['band'][1]:.2f} ou não "
                f"pior que o ativo): {'atende' if med['ok'] else 'NÃO atende'} "
                + ("(bloqueia a promoção)" if med["blocking"] else "(só aviso)")
            )
        lines.append(
            f"- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de "
            f"{decision['margin']:.0%}"
        )
        shadow = decision.get("shadow")
        if shadow:
            lines.append(
                "- Shadow do portão por membro (reaproveitado = o próprio artefato "
                "ativo, com os mesmos dados de treino, configuração, corte e versões, "
                "não retreinado): "
                + "; ".join(f"{n} {how}" for n, how in sorted(shadow.items()))
            )
    if decision.get("forced"):
        lines.append(
            f"- Promoção forçada por --force-promote; gate: {decision['gate_decision']}"
        )
    lines += ["", "## Limitações", "", *(f"- {t}" for t in LIMITATIONS), ""]
    return "\n".join(lines)


def write_card(
    cards_dir: Path | str,
    name: str,
    sha256: str,
    features: list[str],
    meta: dict[str, Any],
) -> Path:
    """Write ``cards_dir/<name>_<sha12>.md`` (idempotent: same name+sha, same card)."""
    path = Path(cards_dir) / f"{name}_{sha256[:12]}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_card(name, sha256, features, meta))
    return path


def missing_card_labels(text: str) -> list[str]:
    """``CARD_LABELS`` absent from ``text`` or with an empty value."""
    out = []
    for label in CARD_LABELS:
        if label == "Limitações":
            ok = "## Limitações" in text and LIMITATIONS[1] in text
        else:
            ok = any(
                line.startswith(f"- **{label}**:") and line.split(":", 1)[1].strip()
                for line in text.splitlines()
            )
        if not ok:
            out.append(label)
    return out


__all__ = [
    "CARD_LABELS",
    "COVER_RANGE",
    "LIMITATIONS",
    "MARGIN",
    "MIN_EVAL_DAYS",
    "REQUIRED_META",
    "WINDOW_DAYS",
    "calibrated_coverage",
    "gate_candidate",
    "gate_ensemble",
    "missing_card_labels",
    "promotion_decision",
    "render_card",
    "summary_line",
    "write_card",
]
