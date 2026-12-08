#!/usr/bin/env python
"""Why the live 80 % band under-covers on the prospective holdout (H112, descriptive).

Extends H70 (``solar_live_coverage_diag.py``, solar, 4 days) to the four served series
(NE solar, NE wind, Cacimbas, Malhadinha) and every prospective day with a realized
target. No pre-registration, no verdict. Four questions, one block each:

1. defect: served band against the replay from the snapshot (``forecast_daily.replay``
   / ``forecast_plants.replay``), against the production calibrator re-walked over seed
   + locked logs (``eval_report.build_series_frame``), the seed the 10-14 emission read
   (``git show``), ``served_by`` and the ACI state;
2. train/serve skew: each snapshot day re-issued with the snapshot's live NWP swapped
   for the Open-Meteo previous-runs cache the training reads, and/or the ONS series
   swapped for today's store (the replay machinery, the snapshot itself untouched);
3. regime: bias of the median, ONS curtailment of the live days against October
   history, and the bias shadows (``ne_bias``, ``ne_bias_hl``) on the same days;
4. rarity: windows of n days in the development backtest with coverage <= the live
   one, per series and jointly, with the day clustering (ICC, design effect).

Text: ``docs/results/live_coverage_diag.md``.

    PYTHONPATH=src:scripts NEML_NWP_OFFLINE=1 python \
        scripts/experiments/live_coverage_diag.py --ons-cut-dir <dir>

Offline: sockets are refused. ``--ons-cut-dir`` holds the ONS constrained-off CSVs of
2026-10 (``RESTRICAO_COFF_{EOLICA,FOTOVOLTAICA}_2026_10.csv``, downloaded apart from
the ONS bucket); without it the NE curtailment of the live days is left out. Replays
go to a temporary directory; nothing under ``data/forecasts`` is written. Output:
``data/processed/live_coverage_diag/diag.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solar_live_coverage as base  # noqa: E402
from solar_live_coverage_diag import episodes, icc_deff  # noqa: E402

OUT = Path("data/processed/live_coverage_diag/diag.json")
SERIES = ("ne_sol", "ne_eol", "cacimbas", "malhadinha")
JOINT = ("ne_sol", "ne_eol", "cacimbas")  # the three below target
NWP_RAW = Path("data/raw/open_meteo")  # previous-runs cache the training reads
CUT_HOURLY = Path("data/processed/ons_curtailment_hourly_{tech}.parquet")
PLANT_CUT = Path("data/operational/plants/curtailment_daily_{pid}.parquet")
SHADOWS = {"ne_bias": ("sol", "eol"), "ne_bias_hl": ("eol",)}
# Seed the emissions of 2026-10-13/14 read (the refit of 10-14 21:19, a79bd18,
# rewrote it). The 10-13 issue (14:19 BRT) ran before a773488 was committed (17:04),
# so its seed is not in git (H70).
OLD_SEED_COMMIT = "a773488"
TECH_OF = {"ne_sol": "sol", "ne_eol": "eol"}
SWAPS = ("nwp", "ons", "both")


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def covered(y, lo, hi) -> np.ndarray:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (y >= lo) & (y <= hi)


def per_day(frame: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """``covered`` / ``n`` per issue day (the input of ``base.block_coverage``)."""
    c = pd.Series(covered(frame["y"], frame[lo], frame[hi]), index=frame.index)
    g = c.groupby(frame["issue_date"])
    return pd.DataFrame({"covered": g.sum(), "n": g.size()})


def bias_stats(y, q50, lo, hi) -> dict:
    """Bias of the median and where the misses fall."""
    y, q50, lo, hi = (np.asarray(a, float) for a in (y, q50, lo, hi))
    return {
        "n": int(y.size),
        "cobertura": float(covered(y, lo, hi).mean()),
        "acima_q90": float(np.mean(y > hi)),
        "abaixo_q10": float(np.mean(y < lo)),
        "p_y_abaixo_q50": float(np.mean(y < q50)),
        "vies_mw": float(np.mean(y - q50)),
        "vies_pct_media_y": float(100 * np.mean(y - q50) / np.mean(y)),
    }


def rarity(windows: pd.Series, live: float) -> dict:
    """How many backtest windows are at or below the live coverage."""
    le = windows <= live + 1e-9
    return {
        "janelas": int(len(windows)),
        "janelas_le_vivo": int(le.sum()),
        "parcela": float(le.mean()) if len(windows) else float("nan"),
        "episodios_le_vivo": [str(d.date()) for d in episodes(windows, live + 1e-9)],
    }


def joint_rarity(windows: Mapping[str, pd.Series], live: Mapping[str, float]) -> dict:
    """Windows (same first day in every series) where every series is at or below its
    live coverage, against the product of the marginal shares (independence)."""
    w = pd.DataFrame(dict(windows)).dropna()
    le = pd.DataFrame({s: w[s] <= live[s] + 1e-9 for s in w})
    both = le.all(axis=1)
    return {
        "janelas_comuns": int(len(w)),
        "janelas_todas_le_vivo": int(both.sum()),
        "parcela": float(both.mean()) if len(w) else float("nan"),
        "parcela_se_independentes": float(np.prod(le.mean().to_numpy()))
        if len(w)
        else float("nan"),
        "episodios": [str(d.date()) for d in episodes((~both).astype(float), 0.5)]
        if len(w)
        else [],
        "correlacao_cobertura_janelas": {
            f"{a}~{b}": float(w[a].corr(w[b]))
            for i, a in enumerate(w)
            for b in list(w)[i + 1 :]
        },
    }


def swap_values(snap: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """``snap`` with every value column replaced by ``other``'s on the same
    (timestamp, location_id); a column ``other`` lacks becomes NaN (no mixing)."""
    key = ["timestamp", "location_id"]
    o = other.set_index(key)
    out = snap[key].copy()
    idx = pd.MultiIndex.from_frame(snap[key])
    for col in snap.columns:
        if col in key:
            continue
        out[col] = o[col].reindex(idx).to_numpy() if col in o else np.nan
    return out


def swap_series(snap: pd.Series, today: pd.Series) -> tuple[pd.Series, dict]:
    """Today's values on the snapshot's index (the snapshot's value where today has
    none) and how much they moved."""
    t = today.reindex(snap.index)
    moved = (t - snap).abs()
    out = t.fillna(snap).astype(float)
    return out, {
        "horas": int(len(snap)),
        "horas_sem_valor_hoje": int(t.isna().sum()),
        "horas_alteradas_gt_0_01": int((moved > 0.01).sum()),
        "max_dif_mw": float(moved.max()) if moved.notna().any() else 0.0,
        "max_dif_ultimos_30d_mw": float(moved.iloc[-720:].max())
        if moved.iloc[-720:].notna().any()
        else 0.0,
    }


def daily_cut(hourly: pd.DataFrame) -> pd.Series:
    """Curtailed share of the potential per calendar day."""
    g = hourly.groupby(hourly.index.tz_localize(None).normalize())
    return g["cut_mw"].sum() / g["potential_mw"].sum()


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def refuse_network() -> None:
    def _no(*_a, **_k):
        raise OSError("network refused (H112 is offline)")

    socket.socket.connect = _no  # type: ignore[method-assign]
    socket.create_connection = _no  # type: ignore[assignment]


def series_frames() -> tuple[dict, dict, Mapping]:
    """The eval_report frame (dev + prospective, production calibrator re-walked) of
    each series, its spec and the frozen protocol."""
    import eval_report as er

    from evaluation.protocol import load_protocol

    protocol = load_protocol()
    specs = {s.id: s for s in er.specs() if s.id in SERIES}
    return (
        {sid: er.build_series_frame(s, protocol) for sid, s in specs.items()},
        specs,
        protocol,
    )


def scored(frame: pd.DataFrame, phase: str, spec) -> pd.DataFrame:
    import eval_report as er

    return frame[er.eligible(frame, phase, spec)]


def locked_logs(sid: str) -> pd.DataFrame:
    if sid in TECH_OF:
        files = sorted(base.LIVE_DIR.glob(base.LIVE_GLOB))
        key, value = "tech", TECH_OF[sid]
    else:
        files = sorted((base.LIVE_DIR / "plants").glob(base.LIVE_GLOB))
        key, value = "plant_id", sid
    log = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    return log[log[key] == value]


# --------------------------------------------------------------------------- #
# 1. Defect
# --------------------------------------------------------------------------- #


def served_block(frames, specs) -> dict:
    """Per issue day: served band (file), re-walked band (production calibrator over
    seed + logs, today's ONS for y), raw band; served_by and artifacts from the log."""
    out = {}
    for sid, frame in frames.items():
        sp = scored(frame, "prospective", specs[sid])
        log = locked_logs(sid)
        days = {}
        for d, g in sp.groupby("issue_date"):
            gap = np.maximum(
                (g["conf_lo"] - g["file_q10"]).abs(),
                (g["conf_hi"] - g["file_q90"]).abs(),
            )
            lg = log[pd.to_datetime(log["issue_date"]) == d]
            days[str(d.date())] = {
                "n": len(g),
                "cob_servida": float(covered(g.y, g.file_q10, g.file_q90).mean()),
                "cob_recalculada": float(covered(g.y, g.conf_lo, g.conf_hi).mean()),
                "cob_bruta": float(covered(g.y, g["q0.1"], g["q0.9"]).mean()),
                "max_dif_banda_mw": float(gap.max()),
                "served_by": sorted(lg["served_by"].dropna().unique().tolist())
                if "served_by" in lg
                else ["(sem coluna)"],
                "calibrador": sorted(lg["calibrator"].unique().tolist()),
                "model_sha12": sorted(lg["model_sha256"].str[:12].unique().tolist()),
            }
        out[sid] = {
            "dias": days,
            "total": {
                "dias": int(sp["issue_date"].nunique()),
                "horas": len(sp),
                "cob_servida": float(covered(sp.y, sp.file_q10, sp.file_q90).mean()),
                "cob_recalculada": float(covered(sp.y, sp.conf_lo, sp.conf_hi).mean()),
                "cob_bruta": float(covered(sp.y, sp["q0.1"], sp["q0.9"]).mean()),
            },
            "served_by_todas_as_linhas": log["served_by"]
            .fillna("(sem coluna)")
            .value_counts()
            .to_dict()
            if "served_by" in log
            else {},
        }
    return out


def _snapshot_days(log_dir: Path) -> list[pd.Timestamp]:
    days = []
    for p in sorted(log_dir.glob(base.LIVE_GLOB)):
        f = pd.read_parquet(p, columns=None)
        if "inputs_sha256" in f and f["inputs_sha256"].notna().any():
            days.append(pd.Timestamp(p.stem.removeprefix("D+1_")))
    return days


def _compare(fc: pd.DataFrame, log: pd.DataFrame, key: str) -> dict:
    m = fc.merge(log, on=[key, "hour"], suffixes=("_r", "_l"))
    res = {}
    for sid, g in m.groupby(key):
        row = {
            f"max_dif_{q}_mw": float((g[f"{q}_r"] - g[f"{q}_l"]).abs().max())
            for q in ("q10", "q50", "q90", "raw_q10", "raw_q90")
        }
        row["max_dif_clearsky_ghi"] = float(
            (g["clearsky_ghi_r"] - g["clearsky_ghi_l"]).abs().max()
        )
        res[sid] = row
    return res


def _run_replays(
    swap: Callable[[object, pd.Timestamp], object] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Every snapshot day of both scopes re-issued into a temporary directory.
    ``swap(inputs, day)``: applied to the decoded snapshot (None = as recorded).
    The shadow replays are skipped (they do not change the production rows)."""
    import forecast_daily as fd
    import forecast_plants as fp
    import replay_inputs as ri

    orig_load = ri.load
    orig_shadow = (fd.shadow.replay_all, fp.shadow.replay_plants)
    out: dict = {"ne": {}, "plants": {}, "erros": {}}
    try:
        fd.shadow.replay_all = lambda *a, **k: {}
        fp.shadow.replay_plants = lambda *a, **k: {}
        if swap is not None:

            def load(path, sha256=None):
                inputs = orig_load(path, sha256)
                return swap(inputs, pd.Timestamp(Path(path).name[:10]))

            ri.load = load
        with tempfile.TemporaryDirectory() as tmp:
            for scope, mod, log_dir in (
                ("ne", fd, base.LIVE_DIR),
                ("plants", fp, base.LIVE_DIR / "plants"),
            ):
                for day in _snapshot_days(log_dir):
                    try:
                        fc, _ = mod.replay(day, Path(tmp) / scope / str(day.date()))
                    except RuntimeError as exc:  # a swap with NWP gaps: recorded
                        if swap is None:
                            raise
                        out["erros"][f"{scope} {day.date()}"] = repr(exc)
                        continue
                    out[scope][str(day.date())] = fc
    finally:
        ri.load = orig_load
        fd.shadow.replay_all, fp.shadow.replay_plants = orig_shadow
    return out


def replay_block(replays) -> dict:
    res = {}
    for scope, key, log_dir in (
        ("ne", "tech", base.LIVE_DIR),
        ("plants", "plant_id", base.LIVE_DIR / "plants"),
    ):
        for day, fc in replays[scope].items():
            log = pd.read_parquet(log_dir / f"D+1_{day}.parquet")
            res[f"{scope} {day}"] = _compare(fc, log, key)
    return res


def recalibrate(tech: str, day: str, seed: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """The NE band of ``day`` from the LOGGED raw quantiles, ``seed`` and the earlier
    logs, with the calibrator the log names (the calibration step alone)."""
    import forecast_daily as fd
    from operational_d1 import make_calibrator

    from models.d1 import conformalize

    log = pd.read_parquet(base.LIVE_DIR / f"D+1_{day}.parquet")
    log = log[log["tech"] == tech].sort_values("hour").reset_index(drop=True)
    hist = fd._calibration_history(tech, pd.Timestamp(day), None, seed).copy()
    hist["y"] = y.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()
    today = log.assign(**{"q0.1": log.raw_q10, "q0.5": log.q50, "q0.9": log.raw_q90})
    both = pd.concat(
        [hist, today[list(hist.columns.intersection(today.columns))]], ignore_index=True
    )
    iv = conformalize(both, make_calibrator(log["calibrator"].iloc[0]))
    iv = iv[iv["issue_date"] == pd.Timestamp(day)].sort_values("hour")
    return log.assign(
        rec_lo=iv["conf_lo"].to_numpy(), rec_hi=iv["conf_hi"].to_numpy()
    ).assign(y=y.reindex(pd.DatetimeIndex(log["target_time"])).to_numpy())


def old_seed_block() -> dict:
    """10-13 and 10-14 recomputed with the seed of a773488 and with today's."""
    import forecast_daily as fd

    store = pd.read_parquet(base.HOURLY).set_index("timestamp")
    res: dict = {}
    for tech in ("sol", "eol"):
        blob = subprocess.run(  # noqa: S603 -- fixed argv
            [  # noqa: S607
                "git",
                "show",
                f"{OLD_SEED_COMMIT}:data/operational/calib_seed_{tech}.parquet",
            ],
            capture_output=True,
            check=True,
        ).stdout
        seeds = {
            "a773488": pd.read_parquet(io.BytesIO(blob))[fd.SEED_COLUMNS],
            "disco": fd._seed_frame(tech),
        }
        for day in ("2026-10-13", "2026-10-14"):
            for name, seed in seeds.items():
                r = recalibrate(tech, day, seed, store[f"ne_{tech}"])
                r["rec_lo"] = r["rec_lo"].clip(lower=0.0)  # served = clipped at 0
                sun = r["clearsky_ghi"] > 0 if tech == "sol" else r["hour"] >= 0
                res.setdefault(tech, {}).setdefault(day, {})[name] = {
                    "max_dif_banda_mw": float(
                        max(
                            (r.rec_lo - r.q10).abs().max(),
                            (r.rec_hi - r.q90).abs().max(),
                        )
                    ),
                    "cob_recalculada": float(
                        covered(r.y, r.rec_lo, r.rec_hi)[sun].mean()
                    ),
                    "cob_servida": float(covered(r.y, r.q10, r.q90)[sun].mean()),
                }
    return res


def aci_block(frames, specs) -> dict:
    """ACI alpha and the centre of the residual windows at the end of the development
    holdout and after the last live issue (the same calibrator object re-walked)."""
    from operational_d1 import CALIBRATOR, make_calibrator

    from models.d1 import conformalize

    res = {}
    cols = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9", "y"]
    for sid, frame in frames.items():
        tech = specs[sid].tech
        sp = scored(frame, "prospective", specs[sid])
        out = {}
        for name, rows in (
            ("fim_desenvolvimento", frame[frame["phase"] != "prospective"]),
            ("fim_vivo", frame),
        ):
            cal = make_calibrator(CALIBRATOR[tech])
            conformalize(rows[cols].reset_index(drop=True), cal)
            hours = sorted(cal._residuals)
            alphas = [cal.alpha(h) for h in hours]
            centre = [float(np.mean(cal._residuals[h])) for h in hours]
            out[name] = {
                "alpha_min": float(min(alphas)),
                "alpha_max": float(max(alphas)),
                "alpha_medio": float(np.mean(alphas)),
                "centro_janela_medio_mw": float(np.mean(centre)),
            }
        out["residuo_vivo_medio_mw"] = float((sp["y"] - sp["q0.5"]).mean())
        res[sid] = out
    return res


# --------------------------------------------------------------------------- #
# 2. Train/serve skew
# --------------------------------------------------------------------------- #


def _cache(model: str, site: str) -> pd.DataFrame:
    return pd.read_parquet(NWP_RAW / model / site / "2026.parquet")


def _swap_nwp_frame(frame: pd.DataFrame | None, model: str, day) -> pd.DataFrame | None:
    import replay_inputs as ri

    if frame is None or frame.empty:
        return frame
    sites = tuple(frame["location_id"].unique())
    cache = pd.concat([_cache(model, s) for s in sites], ignore_index=True)
    cache["timestamp"] = cache["timestamp"].dt.tz_convert(frame["timestamp"].dt.tz)
    return swap_values(frame, ri.nwp_rows(cache, sites, day))


def make_swap(kind: str, nwp_log: list, ons_log: list):
    """``swap(inputs, day)`` for :func:`_run_replays`: the live NWP replaced by the
    previous-runs cache (``nwp``), the ONS series by today's store (``ons``), or both.
    The shadow-only point sets (``points:``, ``sol_points:``) are kept as recorded."""
    store = pd.read_parquet(base.HOURLY).set_index("timestamp")

    def today_series(name: str) -> pd.Series:
        if name in store:
            return store[name].astype(float)
        g = pd.read_parquet(Path("data/operational/plants") / f"{name}.parquet")
        return g.set_index("timestamp")["generation_mw"].astype(float)

    def swap(inputs, day):
        nwp, extra, series = inputs.nwp, dict(inputs.extra), dict(inputs.series)
        if kind in ("nwp", "both"):
            new = _swap_nwp_frame(inputs.nwp, "gfs_global", day)
            nwp_log.append(_nwp_diff(inputs.nwp, new, "gfs_global", day))
            nwp = new
            for m, f in inputs.extra.items():
                if ":" in m or f is None or not (NWP_RAW / m).exists():
                    continue
                extra[m] = _swap_nwp_frame(f, m, day)
                nwp_log.append(_nwp_diff(f, extra[m], m, day))
        if kind in ("ons", "both"):
            for name, s in inputs.series.items():
                series[name], info = swap_series(s, today_series(name))
                ons_log.append({"dia": str(day.date()), "serie": name} | info)
        return replace(inputs, nwp=nwp, extra=extra, series=series)

    return swap


def _nwp_diff(live: pd.DataFrame, prev: pd.DataFrame, model: str, day) -> dict:
    out = {
        "dia": str(day.date()),
        "modelo": model,
        "sitios": len(live.location_id.unique()),
    }
    for var in ("shortwave_radiation", "wind_speed_100m"):
        for v in (1, 2):
            col = f"{var}_previous_day{v}"
            if col not in live:
                continue
            d = prev[col].to_numpy(float) - live[col].to_numpy(float)
            ok = ~np.isnan(d)
            out[col] = {
                "n": int(ok.sum()),
                "n_nan_vivo": int(np.isnan(live[col].to_numpy(float)).sum()),
                "n_nan_previous": int(np.isnan(prev[col].to_numpy(float)).sum()),
                "media_previous_menos_vivo": float(d[ok].mean()) if ok.any() else None,
                "max_abs": float(np.abs(d[ok]).max()) if ok.any() else None,
                "media_vivo": float(np.nanmean(live[col].to_numpy(float))),
            }
    return out


def skew_block(frames, specs, replays) -> dict:
    """Per series and swap: q50 and band of the re-issue against the served one, and
    the coverage of each on the scored hours."""
    res: dict = {"por_serie": {}, "nwp": [], "ons": []}
    swapped = {}
    for kind in SWAPS:
        nwp_log: list = []
        ons_log: list = []
        swapped[kind] = _run_replays(make_swap(kind, nwp_log, ons_log))
        res.setdefault("erros", {})[kind] = swapped[kind]["erros"]
        if kind == "both":
            res["nwp"], res["ons"] = nwp_log, ons_log
    for sid, frame in frames.items():
        sp = scored(frame, "prospective", specs[sid])
        scope, key, value = (
            ("ne", "tech", TECH_OF[sid])
            if sid in TECH_OF
            else ("plants", "plant_id", sid)
        )
        served = pd.concat(replays[scope].values(), ignore_index=True)
        served = served[served[key] == value]
        row = {}
        for kind in SWAPS:
            fc = pd.concat(swapped[kind][scope].values(), ignore_index=True)
            fc = fc[fc[key] == value]
            m = served.merge(fc, on=["issue_date", "hour"], suffixes=("", "_s"))
            m["issue_date"] = pd.to_datetime(m["issue_date"]).astype("datetime64[ns]")
            # a gap in the swapped NWP sends a row to the GFS twin: another model
            other = m["served_by"] != m["served_by_s"]
            n_other = int(other.sum())
            m = m[~other]
            dq = m["q50_s"] - m["q50"]
            j = m.merge(
                sp[["issue_date", "hour", "y"]], on=["issue_date", "hour"], how="inner"
            )
            row[kind] = {
                "dias": int(m["issue_date"].nunique()),
                "linhas_com_outro_modelo_excluidas": n_other,
                "media_dq50_mw": float(dq.mean()),
                "max_abs_dq50_mw": float(dq.abs().max()),
                "media_abs_dq50_mw": float(dq.abs().mean()),
                "max_abs_dbanda_mw": float(
                    np.maximum((m.q10_s - m.q10).abs(), (m.q90_s - m.q90).abs()).max()
                ),
                "horas_pontuadas": len(j),
                "cob_servida_nesses_dias": float(covered(j.y, j.q10, j.q90).mean())
                if len(j)
                else None,
                "cob_reemitida": float(covered(j.y, j.q10_s, j.q90_s).mean())
                if len(j)
                else None,
                "vies_servido_mw": float((j.y - j.q50).mean()) if len(j) else None,
                "vies_reemitido_mw": float((j.y - j.q50_s).mean()) if len(j) else None,
            }
        res["por_serie"][sid] = row
    return res


def nwp_version_block() -> dict:
    """Rows whose logged NWP version is older than the one ``select_version`` picks
    (the live run was not out yet; the previous-runs archive always has it)."""
    from forecast_daily import issue_time

    from data.sources.open_meteo import select_version

    res = {}
    for scope, log_dir in (("ne", base.LIVE_DIR), ("plants", base.LIVE_DIR / "plants")):
        rows = []
        for p in sorted(log_dir.glob(base.LIVE_GLOB)):
            f = pd.read_parquet(p)
            want = select_version(
                f["target_time"], pd.to_datetime(f["issue_date"]).map(issue_time)
            ).to_numpy()
            rows.append(
                {
                    "dia": p.stem[4:],
                    "linhas": len(f),
                    "versao_mais_antiga": int(
                        (f["nwp_version"].to_numpy() > want).sum()
                    ),
                }
            )
        res[scope] = rows
    return res


# --------------------------------------------------------------------------- #
# 3. Regime
# --------------------------------------------------------------------------- #


def bias_block(frames, specs) -> dict:
    res = {}
    for sid, frame in frames.items():
        sp = scored(frame, "prospective", specs[sid])
        dev = scored(frame, "dev", specs[sid])
        oct_dev = dev[pd.DatetimeIndex(dev["target_time"]).month == 10]
        res[sid] = {
            "vivo": bias_stats(sp.y, sp["q0.5"], sp.file_q10, sp.file_q90),
            "desenvolvimento": bias_stats(dev.y, dev["q0.5"], dev.conf_lo, dev.conf_hi),
            "desenvolvimento_outubros": bias_stats(
                oct_dev.y, oct_dev["q0.5"], oct_dev.conf_lo, oct_dev.conf_hi
            ),
            "vivo_por_dia_pct": {
                str(d.date()): float(100 * (g.y - g["q0.5"]).mean() / g.y.mean())
                for d, g in sp.groupby("issue_date")
            },
        }
    return res


def _live_cut_ne(tech: str, cut_dir: Path | None) -> pd.DataFrame | None:
    from data.sources import ons_curtailment as oc

    if cut_dir is None:
        return None
    path = oc.month_path(cut_dir, tech, pd.Period("2026-10", "M"))
    if not path.exists():
        return None
    return oc.hourly_curtailment(oc.read_month(path))


CUT_BINS = (0.0, 0.10, 0.25, 0.40, 1.0)


def by_cut_bin(rows: pd.DataFrame, daily: pd.Series, served: bool = False) -> dict:
    """Coverage and median bias by the curtailed share of the target day (the cut is
    in the realized by construction: this conditions on the outcome, post hoc)."""
    day = pd.DatetimeIndex(rows["target_time"]).tz_localize(None).normalize()
    cut = daily.reindex(day).to_numpy()
    lo, hi = ("file_q10", "file_q90") if served else ("conf_lo", "conf_hi")
    out = {}
    bins = pd.cut(cut, CUT_BINS, right=False)
    for b in bins.categories:
        sel = np.asarray(bins == b)
        if not sel.any():
            continue
        g = rows[sel]
        out[str(b)] = {
            "dias": int(pd.Series(day[sel]).nunique()),
            "horas": int(sel.sum()),
            "cobertura": float(covered(g.y, g[lo], g[hi]).mean()),
            "vies_pct": float(100 * (g.y - g["q0.5"]).mean() / g.y.mean()),
        }
    return out


def curtailment_block(frames, specs, cut_dir: Path | None) -> dict:
    """Curtailed share of the potential on the live target days against the October
    days of 2024, 2025 and 2026-10-01..12 (and coverage by cut hour, live)."""
    res = {}
    for sid, frame in frames.items():
        sp = scored(frame, "prospective", specs[sid])
        targets = sorted(
            pd.DatetimeIndex(sp["target_time"]).tz_localize(None).normalize().unique()
        )
        if sid in TECH_OF:
            tech = TECH_OF[sid]
            hist = pd.read_parquet(str(CUT_HOURLY).format(tech=tech))
            live = _live_cut_ne(tech, cut_dir)
            if live is None:
                res[sid] = {"vivo": "sem arquivo de corte de 2026-10"}
                continue
            daily = daily_cut(pd.concat([hist, live[~live.index.isin(hist.index)]]))
            cut_h = live["cut_frac"].reindex(pd.DatetimeIndex(sp["target_time"]))
            hi = cut_h.to_numpy() > 0.05
            by_cut = {
                "horas_corte_gt_5pct": int(hi.sum()),
                "cob_nelas": float(covered(sp.y, sp.file_q10, sp.file_q90)[hi].mean())
                if hi.any()
                else None,
                "cob_demais": float(covered(sp.y, sp.file_q10, sp.file_q90)[~hi].mean())
                if (~hi).any()
                else None,
            }
        else:
            c = pd.read_parquet(str(PLANT_CUT).format(pid=sid))
            c["day"] = pd.to_datetime(c["day"])
            daily = (
                c.set_index("day")["cut_mwh"] / c.set_index("day")["pot_mwh"]
            ).dropna()
            by_cut = None
        live_days = daily.reindex(targets)
        octs = daily[
            (daily.index.month == 10) & (daily.index < pd.Timestamp("2026-10-13"))
        ]
        res[sid] = {
            "dias_alvo": len(targets),
            "dias_alvo_com_corte": int(live_days.notna().sum()),
            "corte_medio_vivo": float(live_days.mean()),
            "corte_por_dia_vivo": {
                str(d.date()): float(v) for d, v in live_days.items()
            },
            "outubros_historicos": {
                "dias": len(octs),
                "media": float(octs.mean()),
                "p50": float(octs.quantile(0.5)),
                "p90": float(octs.quantile(0.9)),
                "parcela_dias_le_media_viva": float((octs <= live_days.mean()).mean()),
                "media_out_2024": float(octs[octs.index.year == 2024].mean()),
                "media_out_2025": float(octs[octs.index.year == 2025].mean()),
                "media_out_2026_01_12": float(octs[octs.index.year == 2026].mean()),
            },
            "cobertura_por_corte_da_hora": by_cut,
            "cobertura_por_corte_do_dia": {
                "desenvolvimento": by_cut_bin(scored(frame, "dev", specs[sid]), daily),
                "vivo": by_cut_bin(sp, daily, served=True),
            },
        }
    return res


def shadow_block(frames, specs) -> dict:
    """Coverage and median bias of the bias shadows against production on the same
    scored hours (descriptive; the scoreboard is the place for any comparison)."""
    res: dict = {}
    for variant, techs in SHADOWS.items():
        files = sorted((base.LIVE_DIR / "shadow" / variant).glob(base.LIVE_GLOB))
        if not files:
            continue
        log = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        log["issue_date"] = pd.to_datetime(log["issue_date"]).astype("datetime64[ns]")
        for tech in techs:
            sid = f"ne_{tech}"
            sp = scored(frames[sid], "prospective", specs[sid])
            m = sp.merge(
                log[log["tech"] == tech][["issue_date", "hour", "q10", "q50", "q90"]],
                on=["issue_date", "hour"],
            )
            if m.empty:
                continue
            res[f"{variant} {tech}"] = {
                "dias": int(m["issue_date"].nunique()),
                "horas": len(m),
                "producao": bias_stats(m.y, m["q0.5"], m.file_q10, m.file_q90),
                "sombra": bias_stats(m.y, m.q50, m.q10, m.q90),
            }
    return res


# --------------------------------------------------------------------------- #
# 4. Rarity
# --------------------------------------------------------------------------- #


def rarity_block(frames, specs) -> dict:
    res: dict = {"por_serie": {}}
    windows_common: dict = {}
    live_common: dict = {}
    common = None
    for sid in JOINT:
        d = set(scored(frames[sid], "prospective", specs[sid])["issue_date"])
        common = d if common is None else common & d
    for sid, frame in frames.items():
        sp = scored(frame, "prospective", specs[sid])
        dev = scored(frame, "dev", specs[sid])
        k = sp["issue_date"].nunique()
        live = float(covered(sp.y, sp.file_q10, sp.file_q90).mean())
        pdays = per_day(dev, "conf_lo", "conf_hi")
        w = base.block_coverage(pdays, k)
        flag = pd.Series(covered(dev.y, dev.conf_lo, dev.conf_hi), index=dev.index)
        cl = icc_deff(flag, dev["issue_date"])
        p = float(flag.mean())
        se = float(np.sqrt(p * (1 - p) / (len(sp) / cl["deff"])))
        res["por_serie"][sid] = {
            "dias_vivos": int(k),
            "horas_vivas": len(sp),
            "cob_viva": live,
            "cob_backtest": p,
            "agrupamento": cl
            | {
                "n_efetivo_vivo": len(sp) / cl["deff"],
                "ep_cobertura_n_dias": se,
                "z_vivo": (live - p) / se,
            },
            "autocorr_lag1_cobertura_diaria": float(
                (pdays["covered"] / pdays["n"]).autocorr(1)
            ),
            f"janelas_{k}_dias": rarity(w, live),
            "janelas_le_0_70": int((w <= 0.70).sum()),
        }
        if sid in JOINT:
            spc = sp[sp["issue_date"].isin(common)]
            live_common[sid] = float(covered(spc.y, spc.file_q10, spc.file_q90).mean())
            windows_common[sid] = base.block_coverage(pdays, len(common))
    res["conjunta"] = {
        "series": list(JOINT),
        "dias_comuns": len(common),
        "cob_viva_nos_dias_comuns": live_common,
    } | joint_rarity(windows_common, live_common)
    return res


# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ons-cut-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    refuse_network()
    frames, specs, _ = series_frames()
    replays = _run_replays()
    res = {
        "1_defeito": {
            "servida_vs_recalculada": served_block(frames, specs),
            "replay_do_snapshot": replay_block(replays),
            "semente_10_13_14": old_seed_block(),
            "aci": aci_block(frames, specs),
        },
        "2_desvio": skew_block(frames, specs, replays)
        | {"versao_nwp": nwp_version_block()},
        "3_regime": {
            "vies": bias_block(frames, specs),
            "corte": curtailment_block(frames, specs, args.ons_cut_dir),
            "sombras": shadow_block(frames, specs),
        },
        "4_raridade": rarity_block(frames, specs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
