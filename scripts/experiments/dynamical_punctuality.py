"""When the dynamical.org IFS ENS 00 UTC run of D was complete: the H76b condition.

H76b (docs/results/ne_ifs_ens.md) may read the live run from dynamical.org only if
the 00 UTC run of D was published before 12:45 BRT on at least 13 of 14 days measured
before the shadow ``start``. Icechunk keeps every commit with its server time
(``written_at``), so the measurement reads the store's own history instead of
polling: for each day D, the first ``Update at`` commit (the end of an update pass)
whose snapshot holds the run of D with every member, every stored lead (24..54 h)
and the three H76 points non-NaN. That commit's time is an upper bound on the
publication time (the run was usable no later than that).

Research-only, like ne_ifs_ens.py (``dynamical-catalog`` extra). Writes
docs/results/dynamical_punctuality.md.

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/dynamical_punctuality.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ne_ifs_ens import DATASET, FETCH_LEADS_H, nearest_points

logger = logging.getLogger("dynamical_punctuality")

DEADLINE = pd.Timedelta(hours=12, minutes=45)  # BRT, H76b
REPORT = Path("docs/results/dynamical_punctuality.md")
BRT = "America/Fortaleza"


def update_commits(repo: Any, since: pd.Timestamp) -> dict[pd.Timestamp, list[Any]]:
    """``Update at`` commits written on or after ``since`` (UTC), oldest first, by
    UTC day."""
    by_day: dict[pd.Timestamp, list[Any]] = {}
    for snap in repo.ancestry(branch="main"):
        when = pd.Timestamp(snap.written_at)
        if when < since:
            break  # ancestry runs newest to oldest
        if snap.message.startswith("Update at"):
            day = when.tz_convert("UTC").normalize().tz_localize(None)
            by_day.setdefault(day, []).append(snap)
    return {d: sorted(s, key=lambda x: x.written_at) for d, s in by_day.items()}


def run_complete(repo: Any, snap: Any, day: pd.Timestamp) -> bool:
    """The 00 UTC run of ``day`` is in ``snap`` with nothing missing at the H76
    points, members and stored leads."""
    import xarray as xr

    session = repo.readonly_session(snapshot_id=snap.id)
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    inits = pd.DatetimeIndex(ds.init_time.values)
    if day not in inits:
        return False
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero((lead_h >= FETCH_LEADS_H[0]) & (lead_h <= FETCH_LEADS_H[1]))
    pts = nearest_points(ds.latitude.values, ds.longitude.values)
    sub = ds[["wind_u_100m", "wind_v_100m"]].isel(
        init_time=inits.get_loc(day),
        lead_time=leads,
        latitude=sorted({p["i"] for p in pts.values()}),
        longitude=sorted({p["j"] for p in pts.values()}),
    )
    return bool(
        np.isfinite(sub.wind_u_100m.values).all()
        and np.isfinite(sub.wind_v_100m.values).all()
    )


def measure(days: int, today: pd.Timestamp) -> pd.DataFrame:
    import dynamical_catalog as dc

    repo = dc.get_repository(DATASET)
    first = today - pd.Timedelta(days=days)
    commits = update_commits(repo, first.tz_localize("UTC"))
    rows = []
    for day in pd.date_range(first, today - pd.Timedelta(days=1), freq="D"):
        complete_at = None
        for snap in commits.get(day, []):
            if run_complete(repo, snap, day):
                complete_at = pd.Timestamp(snap.written_at).tz_convert(BRT)
                break
        deadline = (day + DEADLINE).tz_localize(BRT)
        rows.append(
            {
                "day": day.date(),
                "complete_at_brt": complete_at,
                "on_time": complete_at is not None and complete_at <= deadline,
            }
        )
        logger.info("%s: %s", day.date(), complete_at)
    return pd.DataFrame(rows)


def render(table: pd.DataFrame, today: pd.Timestamp) -> str:
    last14 = table.tail(14)
    ok = int(last14["on_time"].sum())
    lines = [
        "# Pontualidade da dynamical.org (IFS ENS 00 UTC): condição da H76b",
        "",
        f"Medido em {today.date()} por `scripts/experiments/dynamical_punctuality.py`, "
        f"no histórico de commits do Icechunk (`{DATASET}`). Para cada dia D, a hora "
        "do primeiro commit `Update at` cujo snapshot já tem a corrida das 00 UTC de "
        "D completa (51 membros, leads 24..54 h, os três pontos da H76, sem NaN): "
        "um limite superior da hora de publicação. Prazo da H76b: 12:45 BRT de D.",
        "",
        f"**Últimos 14 dias:** {ok} de 14 no prazo (a H76b exige pelo menos 13).",
        "",
        "Descritivo, sem número de acurácia. Leitura não prevista no registro "
        "(lá: medir antes do `start`; aqui: o histórico do servidor, retroativo); "
        "se for usada para declarar `ne_ens`, entra como desvio por commit à parte.",
        "",
        "| dia D | completa em (BRT) | no prazo |",
        "|---|---|---|",
    ]
    for row in table.itertuples():
        when = (
            row.complete_at_brt.strftime("%H:%M")
            if pd.notna(row.complete_at_brt)
            else "—"
        )
        lines.append(f"| {row.day} | {when} | {'sim' if row.on_time else 'não'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    today = pd.Timestamp.now(tz=BRT).normalize().tz_localize(None)
    table = measure(args.days, today)
    REPORT.write_text(render(table, today))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
