#!/usr/bin/env python
"""H139 (docs/results/ne_week_points.md): the NE wind week (D+2..D+6) with H50's 18
wind points.

Pre-registered in d9c6d12 (text only) before this file, any fetch or any number. Two
stages:

- ``fetch``: the one-off download, ONLY on a GitHub-hosted runner, keyless, by
  ``.github/workflows/fetch-wind-week-points.yml`` (approved once by the author,
  2026-11-06: "Sim, uma vez (Recommended)"). A 2-request probe, then
  ``wind_speed_100m_previous_day1..7`` at the 18 points x GFS / IFS 0.25, one request
  per model x point x calendar year (108), valid hours 2024-03-01 00:00 ..
  2026-10-12 23:00 UTC-3. One parquet per model plus a sha256 manifest under
  ``data/operational/wind_week_points_h139`` (committed by the job; the Mac only reads).
- ``evaluate`` (offline): the manifest's sha256, the pre-registered stop rules
  (versions 1 and 2 against the point cache; nulls of versions 3..7), then per k = 2..6
  WP = H125's W frame + the 6 regional indices (n, c, s x GFS, IFS), the production
  LightGBM walk-forward, daily energy against P1, P7 and C (DM-HLN, Holm m = 15); W
  and B0 read from H125's caches, descriptive.

    export PYTHONPATH=src:scripts:scripts/experiments
    python scripts/experiments/ne_week_points.py --stage count     # no network
    python scripts/experiments/ne_week_points.py --stage fetch     # the runner only
    NEML_NWP_OFFLINE=1 nice -n 15 .venv/bin/python \\
        scripts/experiments/ne_week_points.py --stage evaluate [--recompute]
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import algo_gate
import httpx
import ne_nwp_points as h50
import ne_week as h125
import numpy as np
import nwp_cache
import pandas as pd
from operational_d1 import NWP_TRAIN_START, ONI_CACHE, TEST_START, cached_walk_forward
from plants_week import band_coverage, daily_table

from data.config import Settings
from data.operational import NwpSpec, nwp_feature_names
from data.plants import load_plants
from data.sources import open_meteo
from data.sources.enso import fetch_oni
from data.sources.open_meteo import FORTALEZA_TZ, WEEK_VERSIONS, load_nwp, nwp_column
from evaluation.significance import holm_adjust
from models.d1 import ClimatologyD1

logger = logging.getLogger("ne_week_points")

DOC = Path("docs/results/ne_week_points.md")
PREREG_SHA = "49d5ff05d557"  # algo_gate.prereg_sha of d9c6d12
OUT = Path("data/operational/wind_week_points_h139")
VAR = h50.VAR  # wind_speed_100m
MODELS = h125.MODELS  # gfs_global, ecmwf_ifs025 (ICON out: version 7 is all null)
VERSIONS = WEEK_VERSIONS  # 1..7; 1 and 2 only for the fidelity check
COLUMNS = tuple(nwp_column(VAR, n) for n in VERSIONS)
# Request dates are GMT: the last one ends 2026-10-13 so 2026-10-12 21-23 h UTC-3 is in.
REQUESTS = (
    (date(2024, 3, 1), date(2024, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2026, 1, 1), date(2026, 10, 13)),
)
WINDOW = (
    pd.Timestamp("2024-03-01 00:00", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-10-12 23:00", tz=FORTALEZA_TZ),
)
PROBE = (date(2026, 10, 1), date(2026, 10, 14))  # 14 days at wp01, one per model
BUDGET_CALLS = 3000.0
ATTEMPTS, WAIT_S = 4, 70  # a 429 is retried, then the run stops (nothing committed)
# Stop rules, pre-registered: v1/v2 against the cache; nulls of v3..v7 per pair
FIDELITY_TOL_KMH, FIDELITY_MAX_SHARE = 0.05, 0.001
NULL_MAX_SHARE = 0.03
M_HOLM = len(h125.GATE_LEADS) * len(h125.REFS)  # 15: eol only
BAND = (0.75, 0.85)
DESCRIPTIVE = ("W", "B0")


# --------------------------------------------------------------------------- #
# Fetch (the GitHub-hosted runner only)
# --------------------------------------------------------------------------- #


def on_github_hosted_runner(env: Mapping[str, str] = os.environ) -> bool:
    """Live Open-Meteo calls never leave the Mac's network (shared IP and quota with
    the production runners): only a GitHub-hosted Actions runner, keyless, may fetch."""
    return (
        env.get("GITHUB_ACTIONS") == "true"
        and env.get("RUNNER_ENVIRONMENT") == "github-hosted"
        and not env.get("OPEN_METEO_API_KEY")
        and env.get("NEML_NWP_OFFLINE") != "1"
    )


def weighted_calls(lo: date, hi: date, n_columns: int = len(COLUMNS)) -> float:
    """The published weight of one request: max(1, columns/10) x max(1, days/14)."""
    return max(1.0, n_columns / 10) * max(1.0, ((hi - lo).days + 1) / 14)


def plan() -> list[tuple[str, str, date, date]]:
    """Every request of the fetch: (model, point, first GMT day, last GMT day)."""
    return [
        (m, p.id, lo, hi) for m in MODELS for p in h50.POINTS for lo, hi in REQUESTS
    ]


def plan_cost() -> dict[str, float]:
    reqs = plan()
    return {
        "requests": len(reqs),
        "days": sum((hi - lo).days + 1 for *_, lo, hi in reqs),
        "calls": round(sum(weighted_calls(lo, hi) for *_, lo, hi in reqs), 2),
        "probe_calls": len(MODELS) * weighted_calls(*PROBE),
    }


def expected_hours() -> int:
    return len(pd.date_range(*WINDOW, freq="h"))


def empty_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in COLUMNS if c not in frame or frame[c].isna().all()]


def _get(client: httpx.Client, model: str, point: str, lo: date, hi: date):
    loc = next(p.location for p in h50.POINTS if p.id == point)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return open_meteo.fetch_previous_runs(
                loc, pd.Timestamp(lo), pd.Timestamp(hi), client=client,
                versions=VERSIONS, model=model, variables=(VAR,),
            )  # fmt: skip
        except open_meteo.SourceError as exc:
            logger.warning("%s/%s %s attempt %d: %s", model, point, lo, attempt, exc)
            if attempt == ATTEMPTS:
                raise
            time.sleep(WAIT_S)
    raise AssertionError("unreachable")


def in_window(frame: pd.DataFrame) -> pd.DataFrame:
    ts = frame["timestamp"]
    return frame[(ts >= WINDOW[0]) & (ts <= WINDOW[1])]


def pack(
    frames: Mapping[str, pd.DataFrame], out: Path, cost: Mapping, run_id: str | None
) -> dict:
    """One parquet per model (18 points x every hour of the window, sorted) and
    ``manifest.json`` (sha256, rows, span and null share per column). Refuses a point
    with missing or duplicated hours: nothing is filled."""
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for m, f in frames.items():
        f = in_window(f)[["location_id", "timestamp", *COLUMNS]]
        f = f.sort_values(["location_id", "timestamp"], ignore_index=True)
        counts = f.groupby("location_id")["timestamp"].nunique()
        bad = {
            p.id: int(counts.get(p.id, 0))
            for p in h50.POINTS
            if counts.get(p.id, 0) != expected_hours()
        }
        if bad or f.duplicated(["location_id", "timestamp"]).any():
            raise RuntimeError(f"{m}: hours per point != {expected_hours()}: {bad}")
        path = out / f"{m}.parquet"
        f.to_parquet(path, index=False)
        files[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(f),
            "first": str(f["timestamp"].min()),
            "last": str(f["timestamp"].max()),
            "null_share": {c: round(float(f[c].isna().mean()), 6) for c in COLUMNS},
        }
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    manifest = {
        "hypothesis": "H139",
        "doc": str(DOC),
        "prereg_sha": PREREG_SHA,
        "variable": VAR,
        "versions": list(VERSIONS),
        "models": list(MODELS),
        "points": [p.id for p in h50.POINTS],
        "window_utc3": [str(WINDOW[0]), str(WINDOW[1])],
        "requests_gmt": [[str(lo), str(hi)] for lo, hi in REQUESTS],
        "probe": [str(PROBE[0]), str(PROBE[1]), h50.POINTS[0].id],
        "code_sha": head.stdout.strip() or None,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "github_run_id": run_id,
        "cost": dict(cost),
        "cost_note": "published-weight formula; retries not counted",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def fetch_all(out: Path = OUT) -> dict:
    if not on_github_hosted_runner():
        raise SystemExit("H139 fetch runs only on a GitHub-hosted runner, keyless")
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already fetched: a one-off, never re-run")
    cost = plan_cost()
    if cost["calls"] + cost["probe_calls"] > BUDGET_CALLS:
        raise SystemExit(f"the plan costs more than {BUDGET_CALLS}: {cost}")
    started = time.time()
    with httpx.Client(timeout=180.0) as client:
        point = h50.POINTS[0].id
        empty = {m: empty_columns(_get(client, m, point, *PROBE)) for m in MODELS}
        if any(empty.values()):
            raise SystemExit(f"probe: empty columns, nothing fetched: {empty}")
        logger.info("probe ok (%d requests)", len(MODELS))
        parts: dict[str, list[pd.DataFrame]] = {m: [] for m in MODELS}
        for i, (m, p, lo, hi) in enumerate(plan(), 1):
            parts[m].append(_get(client, m, p, lo, hi))
            logger.info("%d/%d %s %s %s", i, cost["requests"], m, p, lo.year)
    frames = {m: pd.concat(v, ignore_index=True) for m, v in parts.items()}
    cost = {**cost, "elapsed_s": round(time.time() - started)}
    return pack(frames, out, cost, os.environ.get("GITHUB_RUN_ID"))


# --------------------------------------------------------------------------- #
# Offline evaluation
# --------------------------------------------------------------------------- #


def read_fetched(out: Path = OUT) -> dict[str, pd.DataFrame]:
    """The committed parquets, each checked against the manifest's sha256 first."""
    man = json.loads((out / "manifest.json").read_text())
    for name, meta in man["files"].items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != meta["sha256"]:
            raise RuntimeError(f"{name}: sha256 differs from the manifest")
    return {m: pd.read_parquet(out / f"{m}.parquet") for m in MODELS}


def fidelity(fetched: pd.DataFrame, cached: pd.DataFrame) -> dict:
    """Versions 1 and 2 of the fetch against the point cache, on the hours where both
    are finite: the share off by more than the tolerance (stop rule)."""
    cols = [nwp_column(VAR, n) for n in (1, 2)]
    both = fetched.merge(cached, on=["location_id", "timestamp"], suffixes=("", "_c"))
    a = both[cols].to_numpy(float)
    b = both[[f"{c}_c" for c in cols]].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a - b)[ok]
    share = float((diff > FIDELITY_TOL_KMH).mean()) if diff.size else float("nan")
    off = pd.Series(((np.abs(a - b) > FIDELITY_TOL_KMH) & ok).sum(axis=1))
    n_ok = pd.Series(ok.sum(axis=1))
    by_point = (
        off.groupby(both["location_id"]).sum() / n_ok.groupby(both["location_id"]).sum()
    )
    return {
        "n": int(diff.size),
        "share_off": share,
        "worst_point_share_off": float(by_point.max()) if diff.size else float("nan"),
        "max_abs": float(diff.max()) if diff.size else float("nan"),
        "ok": bool(diff.size) and share <= FIDELITY_MAX_SHARE,
    }


def null_shares(fetched: pd.DataFrame) -> dict:
    """Null share of versions 3..7 per point; ``ok`` unless one passes the limit."""
    cols = [nwp_column(VAR, n) for n in VERSIONS if n >= 3]
    shares = fetched.groupby("location_id")[cols].agg(lambda s: s.isna().mean())
    worst = float(shares.to_numpy().max())
    return {"worst": worst, "ok": worst <= NULL_MAX_SHARE}


def index_specs(idx: Mapping[str, pd.DataFrame]) -> list:
    """The 6 regional indices (n, c, s x GFS, IFS) as feature blocks of the frame."""
    sites = tuple(h50.index_site(r) for r in h50.REGIONS)
    return [NwpSpec(idx[m], sites, ((VAR, "", 0),), m) for m in MODELS]


def index_features() -> list[str]:
    """The 6 feature names the index blocks write (H50's names, GFS and IFS only)."""
    return [
        name
        for m in MODELS
        for r in h50.REGIONS
        for name in nwp_feature_names(h50.index_site(r), m, ((VAR, "", 0),))
    ]


def on_rows(cached: pd.DataFrame, rows: pd.DataFrame, name: str) -> pd.DataFrame:
    """``cached`` (an H125 arm) restricted to ``rows``' keys, same order; it must hold
    every row of ``rows`` with the same ``y``."""
    keys = ["issue_date", "hour"]
    out = rows[keys].merge(cached, on=keys, how="left", indicator=True)
    if (out["_merge"] != "both").any():
        raise RuntimeError(f"{name}: the H125 cache lacks rows of WP")
    y = rows["y"].to_numpy(float)
    if not np.allclose(out["y"].to_numpy(float), y, equal_nan=True, rtol=0, atol=1e-9):
        raise RuntimeError(f"{name}: y differs from the reconstructed frame")
    return out.drop(columns="_merge").set_axis(rows.index)


def daily_arms(
    wp: pd.DataFrame,
    w: pd.DataFrame,
    b0: pd.DataFrame,
    clim,
    gen: pd.Series,
) -> pd.DataFrame:
    """Daily energy of WP (``q50``) with P1, P7, C and the descriptive W and B0, on
    WP's rows and complete days (every issue day: the band needs the 90 days before
    the test months; the scores take ``>= TEST_START``)."""
    daily = daily_table(wp, clim.predict(wp))
    daily = daily.rename(columns={"persist": "P1", "clim": "C"})
    daily["P7"] = h125.p7_energy(gen, daily.index)
    for name, raw in (("W", w), ("B0", b0)):
        daily[name] = daily_table(raw, clim.predict(raw))["q50"].reindex(daily.index)
    return daily


def gate(out: Mapping[int, dict]) -> dict:
    """G139: Holm m = 15 over k = 2..6 x (P1, P7, C); a cell holds with skill > 0 and
    p_holm < 0.05 against all three; the product is D+2..D+K contiguous."""
    keys = [(k, r) for k in h125.GATE_LEADS for r in h125.REFS]
    adj = holm_adjust([out[k]["refs"][r]["p"] for k, r in keys], m=M_HOLM)
    for (k, r), p in zip(keys, adj, strict=True):
        out[k]["refs"][r]["p_holm"] = float(p)
    valid = {
        k: all(
            out[k]["refs"][r]["skill"] > 0 and out[k]["refs"][r]["p_holm"] < h125.ALPHA
            for r in h125.REFS
        )
        for k in h125.GATE_LEADS
    }
    band = {k: BAND[0] <= out[k]["band_cover"] <= BAND[1] for k in h125.GATE_LEADS}
    return {"valid": valid, "product": h125.product_leads(valid), "band": band}


def stop_section(checks: dict) -> str:
    return (
        "## Resultado\n\n"
        "**Parado antes de qualquer modelo pela regra do pré-registro.** "
        f"Conferência: `{json.dumps(checks, default=float)}`. Seria outro registro.\n"
    )


def run(recompute: bool) -> tuple[dict, dict]:
    settings = Settings()
    fetched = read_fetched()
    locs = h50.locations()
    cache_root = settings.raw_dir / "open_meteo_points"
    checks = {
        m: {
            "fidelity": fidelity(fetched[m], nwp_cache.read(cache_root, m, locs)),
            "nulls": null_shares(fetched[m]),
        }
        for m in MODELS
    }
    if not all(c["fidelity"]["ok"] and c["nulls"]["ok"] for c in checks.values()):
        return {}, checks
    idx = {m: h50.regional_index(fetched[m], versions=VERSIONS) for m in MODELS}
    plant = next(p for p in load_plants() if p.id == h125.POINT)
    nwp = {
        m: load_nwp(
            [plant.location],
            [2024, 2025, 2026],
            root=settings.raw_dir / "open_meteo" / f"{m}_week",
            versions=VERSIONS,
            ahead_days=7,
            model=m,
        )  # fmt: skip
        for m in MODELS
    }
    oni = fetch_oni(cache_path=ONI_CACHE)
    out: dict = {}
    for k in h125.GATE_LEADS:
        gen, frame, feats, share = h125.frames(
            settings, "eol", nwp, oni, k, specs=index_specs(idx)
        )
        missing = sorted(set(index_features()) - set(feats))
        if missing:  # WP would be a re-fit of W
            raise RuntimeError(f"D+{k}: index features missing from WP: {missing}")
        wp = cached_walk_forward(
            settings, f"ne_week_points_eol_d{k}_WP", frame, feats, NWP_TRAIN_START,
            recompute=recompute,
        )  # fmt: skip
        cached = {
            a: pd.read_parquet(
                settings.processed_dir
                / f"operational_d1_preds_ne_week_eol_d{k}_{a}.parquet"
            )
            for a in DESCRIPTIVE
        }
        w, b0 = (on_rows(cached[a], wp, a) for a in DESCRIPTIVE)
        tz = frame["target_time"].dt.tz
        clim = ClimatologyD1().fit(
            frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
        )
        full = daily_arms(wp, w, b0, clim, gen)
        daily = full[full.index >= TEST_START]
        y, q = daily["y"].to_numpy(), daily["q50"].to_numpy()
        out[k] = {
            "hole_share": share,
            "n_days": len(daily),
            "from": str(daily.index.min().date()),
            "to": str(daily.index.max().date()),
            "mean_mwh": float(y.mean()),
            "rmse": float(np.sqrt(np.mean((y - q) ** 2))),
            "mae": float(np.mean(np.abs(y - q))),
            "bias": float(np.mean(q - y)),
            "band_cover": float(band_coverage(full, TEST_START)),
            "refs": {r: h125.cell(daily, r, k) for r in (*h125.REFS, *DESCRIPTIVE)},
        }
        print(k, {r: round(c["skill"], 3) for r, c in out[k]["refs"].items()})
    return out, checks


def render(out: dict, g: dict, checks: dict) -> str:
    pct, num = h125._pct, h125._num
    lines = [
        "## Resultado",
        "",
        "Gerado por `scripts/experiments/ne_week_points.py` (sem rede). Energia diária "
        "em MWh; skill = 1 − RMSE(WP)/RMSE(ref), IC 95 % de bloco móvel de 7 dias; "
        "p = DM-HLN bilateral, `horizon = k`; p Holm com m = 15. W e B0 são descritivos.",
        "",
        f"Conferência dos dados: `{json.dumps(checks, default=float)}`.",
        "",
        "| k | dias | energia média | RMSE WP (% da média) | MAE WP (%) | viés WP (%) | × P1 [IC] (p Holm) | "
        "× P7 [IC] (p Holm) | × C [IC] (p Holm) | WP × W [IC] (p) | WP × B0 [IC] (p) | "
        "cobertura da faixa (faixa sai?) | célula |",
        "|" + "---|" * 13,
    ]
    for k, c in out.items():
        cells = []
        for r in (*h125.REFS, *DESCRIPTIVE):
            x = c["refs"][r]
            p = x["p_holm"] if r in h125.REFS else x["p"]
            cells.append(
                f"{pct(x['skill'])} [{pct(x['lo'])}; {pct(x['hi'])}] "
                + f"({p:.3g})".replace(".", ",")
            )
        rel = {x: pct(c[x] / c["mean_mwh"]).lstrip("+") for x in ("rmse", "mae")}
        lines.append(
            f"| {k} | {c['n_days']} | {num(c['mean_mwh'])} | {num(c['rmse'])} ({rel['rmse']}) | "
            f"{num(c['mae'])} ({rel['mae']}) | {num(c['bias'])} ({pct(c['bias'] / c['mean_mwh'])}) | "
            + " | ".join(cells)
            + f" | {num(c['band_cover'], 3)} ({'sim' if g['band'][k] else 'não'}) | "
            + ("vale" if g["valid"][k] else "não vale")
            + " |"
        )
    leads = g["product"]
    span = f"D+2..D+{leads[-1]}" if leads else "nenhuma antecedência"
    lines += ["", f"Produto pela regra do portão: **{span}**."]
    lines.append(
        "Dias de emissão por k: "
        + "; ".join(f"k = {k}: {c['from']} a {c['to']}" for k, c in out.items())
        + ". Horas com buraco de NWP descartadas: "
        + ", ".join(
            f"k = {k}: {pct(c['hole_share']).lstrip('+')}" for k, c in out.items()
        )
        + "."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("count", "fetch", "evaluate"), required=True
    )
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if args.stage == "count":
        print(json.dumps(plan_cost(), indent=1))
        return 0
    if args.stage == "fetch":
        print(json.dumps(fetch_all()["cost"], indent=1))
        return 0
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (committed data and caches only)")
    out, checks = run(args.recompute)
    if not out:
        text = stop_section(checks)
    else:
        text = render(out, gate(out), checks)
    algo_gate.write_result(DOC, PREREG_SHA, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
