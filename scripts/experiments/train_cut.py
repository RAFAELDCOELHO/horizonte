"""``scripts/train_shadow.py`` with the ONS generation cut at ``obs_cutoff(--month)``.

It trained the first ``plan_cut_state`` and ``ne_wind_combo`` artifacts (month
2026-10) on the Mac on 2026-11-23 (docs/results/plan_cut_state.md, item 9 of the
readings; docs/results/ne_wind_combo.md, item 6). The CI refit does not use it.

Why: the local data/raw NWP caches end on 2026-10-24 while the ONS store runs on, so
the observed rows after the cache end are counted as NWP holes by
``operational_d1.drop_nwp_gaps`` (3.8 % > 3 %) although no fit row uses them. The fit
of month M only reads rows with target <= obs_cutoff(M), whose y, lagged features and
scale all come from generation <= obs_cutoff(M): cutting the generation there leaves
every fit row unchanged (the October ``eol_ens`` trained so has the
``train_data_sha256`` of the 2026-10-22 artifact, 0b0ed638...). Run from the repo root,
never without the offline flag (the Mac shares the runners' Open-Meteo quota):

    NEML_NWP_OFFLINE=1 python scripts/experiments/train_cut.py \\
        --variant plan_cut_state --month 2026-10-01 [--models-dir DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402
import train_shadow  # noqa: E402

from data.operational import obs_cutoff  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--month" not in argv:
        raise SystemExit("--month is required: the cut is obs_cutoff(month)")
    cut = obs_cutoff(pd.Timestamp(argv[argv.index("--month") + 1]))
    real = train_shadow.load_store_generation

    def cut_generation(tech: str) -> pd.Series:
        gen = real(tech)
        out = gen[gen.index <= cut]
        print(f"generation cut at {cut}: {len(gen)} -> {len(out)} hours", flush=True)
        return out

    train_shadow.load_store_generation = cut_generation
    try:
        return train_shadow.main(argv)
    finally:
        train_shadow.load_store_generation = real


if __name__ == "__main__":
    raise SystemExit(main())
