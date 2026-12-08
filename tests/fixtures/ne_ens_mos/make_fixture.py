r"""Regenerate the H90 replay fixture of ne_ens_mos (run by hand, commit the result).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts .venv/bin/python \\
        tests/fixtures/ne_ens_mos/make_fixture.py --h90 <dir of H90's outputs>

Needs the local caches (``data/raw``: the H76a IFS ENS download and the NWP caches; the
network is refused) and the outputs of ``scripts/experiments/ne_ens_members.py --stage
describe`` (``arm_EG.parquet``, ``mos.parquet``). It keeps, for one past issue day of
H90's window: the stored 00 UTC run of that day (``run.parquet``, the H76a file as
stored), the production features of that day from H90's own frame
(``recency_weights.ne_world("eol")``, ``frame.parquet``), H90's arm EG raw quantiles
and 5 ``mos_*`` columns of that day (``arm_EG.parquet``) and the sha256 of the committed
artifact of the month (``meta.json``). ``tests/scripts/test_shadow_ens_mos.py`` runs the
live path on them and must reproduce arm EG with difference 0. Regenerate ONLY on
purpose, never to silence the test.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from ne_solar_ens import offline  # noqa: E402

from models.d1 import D1QuantileModel  # noqa: E402

HERE = Path(__file__).parent
DAY = pd.Timestamp("2026-10-07")
ARTIFACT = ROOT / "data/operational/models/shadow/eol_ens_mos.json.gz"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h90", type=Path, required=True)
    args = parser.parse_args(argv)
    offline()
    import shadow_ens as se
    from recency_weights import ne_world

    art = D1QuantileModel.load(ARTIFACT)
    w = ne_world("eol")
    prod = [c for c in art.features if c not in (*se.ens_cols(), *se.mos_cols())]
    rows = w["frame"][w["frame"]["issue_date"] == DAY]
    keep = ["issue_date", "hour", "target_time", "scale"]
    rows[[*keep, *[c for c in prod if c not in keep]]].reset_index(
        drop=True
    ).to_parquet(HERE / "frame.parquet")
    arm = pd.read_parquet(args.h90 / "arm_EG.parquet")
    arm = arm[arm["issue_date"] == DAY][["issue_date", "hour", "q0.1", "q0.5", "q0.9"]]
    mos = pd.read_parquet(args.h90 / "mos.parquet")
    arm = arm.merge(mos, on=["issue_date", "hour"], how="left")
    arm.reset_index(drop=True).to_parquet(HERE / "arm_EG.parquet")
    run = ROOT / "data/raw/ifs_ens/runs" / f"{DAY:%Y-%m-%d}.parquet"
    shutil.copy2(run, HERE / "run.parquet")
    snapshot = pd.read_parquet(run).attrs.get("snapshot_id")
    meta = {
        "day": f"{DAY:%Y-%m-%d}",
        "artifact_sha256": art.meta["sha256"],
        "snapshot": snapshot,
        "h90_result_commit": "92ccb37",
        "rows": len(arm),
    }
    (HERE / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
