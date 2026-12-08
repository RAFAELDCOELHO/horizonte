r"""Regenerate the golden replay fixture (run by hand, commit the result).

    PYTHONPATH=src:scripts:tests/scripts .venv/bin/python \\
        tests/fixtures/replay/make_fixture.py

It trains two tiny artifacts on synthetic data, issues one NE day through the real
``forecast_daily.run`` and keeps what that wrote: ``models/``, the calibration seeds,
``log/D+1_<D>.parquet`` and ``inputs/``. ``tests/scripts/test_replay_golden.py`` replays
the day from them and must reproduce the log bit for bit. Regenerate ONLY on purpose
(an intended change of the numbers), never to silence the test.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import forecast_daily
import operational_d1
import pandas as pd
import test_forecast_daily as t

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models.d1 import D1QuantileModel

HERE = Path(__file__).parent
t.HOURS = pd.date_range(
    pd.Timestamp("2025-06-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)


def main() -> None:
    for sub in ("models", "log", "inputs"):
        shutil.rmtree(HERE / sub, ignore_errors=True)
    nwp = t._nwp()
    seeds = {}
    operational_d1.fetch_oni = lambda **k: t._oni()
    for tech in ("sol", "eol"):
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None), tech, nwp, gen=t._gen(tech)
        )
        train = frame[frame["target_time"] <= obs_cutoff(t.DAY)]
        model = D1QuantileModel(feats, params={"n_estimators": 8}).fit(train)
        meta = {"trained_through": str(obs_cutoff(t.DAY)), "tech": tech}
        model.save(HERE / "models" / f"{tech}.json.gz", meta=meta)
        seed = pd.concat([train, model.predict(train)], axis=1)
        cols = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
        seeds[tech] = HERE / f"calib_seed_{tech}.parquet"
        seed[cols].to_parquet(seeds[tech])
    store = t._store()
    store_path = HERE / "_store.parquet"
    store.to_parquet(store_path)
    forecast_daily.ONS_STORE = store_path
    forecast_daily.calib_seed_path = lambda tech: seeds[tech]
    forecast_daily.fetch_oni = lambda **k: t._oni()
    forecast_daily.live_nwp_for_issue = lambda locs, when: nwp
    forecast_daily.ne_capacity_mw = lambda day: t.CAPACITY
    forecast_daily.run(
        t.DAY, HERE / "log", models_dir=HERE / "models", inputs_dir=HERE / "inputs"
    )
    store_path.unlink()


if __name__ == "__main__":
    main()
