"""score_realized: same CRPS normalization as the backtest, idempotent output."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import pytest
import score_realized as sr

from data.sources.ons import load_capacity_reference
from evaluation.prospective import join_realized, scoreboard


def _forecasts(n_days: int = 3) -> pd.DataFrame:
    rows = []
    for d in range(n_days):
        issue = pd.Timestamp("2026-10-10") + pd.Timedelta(days=d)
        for hour in range(24):
            rows.append(
                {
                    "issue_date": issue,
                    "tech": "sol",
                    "hour": hour,
                    "target_time": (issue + pd.Timedelta(hours=24 + hour)).tz_localize(
                        "-03:00"
                    ),
                    "q10": 90.0,
                    "q50": 100.0,
                    "q90": 110.0,
                    "persistence": 50.0,
                    "clearsky_ghi": 500.0 if 6 <= hour <= 17 else 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def env(tmp_path: Path) -> tuple[Path, Path]:
    fdir = tmp_path / "forecasts"
    fdir.mkdir()
    _forecasts(n_days=3).to_parquet(fdir / "D+1_2026-10-10.parquet")
    index = pd.date_range("2026-10-10", "2026-10-20", freq="1h", tz="-03:00")
    store = tmp_path / "ons_hourly.parquet"
    pd.DataFrame({"timestamp": index, "ne_sol": 100.0, "ne_eol": 100.0}).to_parquet(
        store
    )
    return fdir, store


def test_scoreboard_uses_backtest_reference_capacity(env: tuple[Path, Path]) -> None:
    fdir, store = env
    assert sr.main(["--dir", str(fdir), "--store", str(store)]) == 0
    ref = load_capacity_reference()["NE"]
    realized = {
        "sol": pd.Series(
            100.0,
            index=pd.date_range("2026-10-10", "2026-10-20", freq="1h", tz="-03:00"),
        )
    }
    expected = scoreboard(
        join_realized(pd.read_parquet(fdir / "D+1_2026-10-10.parquet"), realized),
        {"sol": ref["SOL"]},
    ).loc["sol", "crps"]
    got = pd.read_csv(fdir / "scoreboard.csv", index_col=0).loc["sol", "crps"]
    assert got == pytest.approx(expected)
    md = (fdir / "scoreboard.md").read_text()
    assert "mesma normalização do backtest" in md
    assert "Solar coverage and median count daytime hours only." in md
    assert f"SOL {ref['SOL']:.0f} MW" in md and f"EOL {ref['EOL']:.0f} MW" in md
    assert "SIGA" not in md


def test_rerun_with_same_data_rewrites_nothing(env: tuple[Path, Path]) -> None:
    fdir, store = env
    sr.main(["--dir", str(fdir), "--store", str(store)])
    md, csv = fdir / "scoreboard.md", fdir / "scoreboard.csv"
    assert "Updated" not in md.read_text()  # no run timestamp, only the data date
    old = (md.stat().st_mtime_ns, csv.stat().st_mtime_ns)
    for path in (md, csv):
        os.utime(path, ns=(1, 1))
    sr.main(["--dir", str(fdir), "--store", str(store)])
    assert (md.stat().st_mtime_ns, csv.stat().st_mtime_ns) == (1, 1)
    assert old != (1, 1)


def test_new_data_rewrites(env: tuple[Path, Path]) -> None:
    fdir, store = env
    sr.main(["--dir", str(fdir), "--store", str(store)])
    md = fdir / "scoreboard.md"
    os.utime(md, ns=(1, 1))
    index = pd.date_range("2026-10-10", "2026-10-21", freq="1h", tz="-03:00")
    pd.DataFrame({"timestamp": index, "ne_sol": 100.0, "ne_eol": 100.0}).to_parquet(
        store
    )
    sr.main(["--dir", str(fdir), "--store", str(store)])
    assert md.stat().st_mtime_ns != 1
    assert "2026-10-21" in md.read_text()


def _plants_env(tmp_path: Path, n_days: int = 3) -> list[str]:
    """One configured wind plant (``tp``) + one removed from the config (``gone``)."""
    config = tmp_path / "plants.toml"
    config.write_text(
        '[[plant]]\nid = "tp"\nname = "Teste"\nportfolio = "atual"\n'
        'owner_now = "x"\nsubmarket = "NE"\ntech = "eol"\nuf = "CE"\n'
        'lat = -3.9\nlon = -41.0\ncapacity_mw = 50.0\nons_names = ["X"]\n'
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    index = pd.date_range("2026-10-10", "2026-10-20", freq="1h", tz="-03:00")
    pd.DataFrame({"timestamp": index, "generation_mw": 20.0}).to_parquet(
        cache / "tp.parquet"
    )
    pdir = tmp_path / "fdir" / "plants"
    pdir.mkdir(parents=True)
    frame = _forecasts(n_days=n_days).assign(tech="eol")
    frame["issued_at"] = frame["issue_date"] + pd.Timedelta(hours=16)
    frame["issued_at"] = frame["issued_at"].dt.tz_localize("UTC")
    for col in ("q10", "q50", "q90", "persistence"):
        frame[col] = frame[col] / 5
    frame = pd.concat([frame.assign(plant_id="tp"), frame.assign(plant_id="gone")])
    frame.to_parquet(pdir / "D+1_2026-10-10.parquet")
    return [
        "--plants-dir", str(pdir),
        "--plants-config", str(config),
        "--plants-cache", str(cache),
    ]  # fmt: skip


def test_plants_scoreboard_is_written_next_to_the_plant_log(
    env: tuple[Path, Path], tmp_path: Path
) -> None:
    import json

    fdir, store = env
    args = ["--dir", str(fdir), "--store", str(store), *_plants_env(tmp_path)]
    assert sr.main(args) == 0
    out = fdir.parent / "fdir" / "plants" / "scoreboard.json"
    board = json.loads(out.read_text())
    assert list(board["plants"]) == ["tp"]  # the removed plant is not scored
    assert board["plants"]["tp"]["scored_days"] == 3
    assert board["plants"]["tp"]["state"] == "accumulating"
    os.utime(out, ns=(1, 1))
    sr.main(args)  # same data: idempotent, nothing rewritten
    assert out.stat().st_mtime_ns == 1


def test_no_plant_log_means_no_plant_scoreboard(env: tuple[Path, Path]) -> None:
    fdir, store = env
    sr.main(["--dir", str(fdir), "--store", str(store)])
    assert not (fdir / "plants" / "scoreboard.json").exists()


def test_scoreboard_has_a_median_column_gated_on_the_issue_count(
    env: tuple[Path, Path],
) -> None:
    fdir, store = env  # 3 issues < MIN_ISSUES: the column exists, the value is withheld
    sr.main(["--dir", str(fdir), "--store", str(store)])
    board = pd.read_csv(fdir / "scoreboard.csv", index_col=0)
    assert sr.MEDIAN_COLUMN in board.columns
    assert board[sr.MEDIAN_COLUMN].isna().all()
    assert "mediana (P y ≤ q50)" in (fdir / "scoreboard.md").read_text()


def test_last_resort_issues_are_named_and_shown_apart(env: tuple[Path, Path]) -> None:
    """A climatology issue stays in the scored record (it is what was served), but the
    md names it and adds the board without it, so a reader can tell the model's
    numbers from the last resort's (2026-10-25: NE wind 7-day skill 0.695 -> 0.365)."""
    fdir, store = env
    clim = _forecasts(n_days=4)
    clim = clim[clim["issue_date"] == pd.Timestamp("2026-10-13")]
    clim = clim.assign(q10=0.0, q50=500.0, q90=900.0, served_by="climatology")
    clim.to_parquet(fdir / "D+1_2026-10-13.parquet")
    assert sr.main(["--dir", str(fdir), "--store", str(store)]) == 0
    md = (fdir / "scoreboard.md").read_text()
    assert "last-resort climatology: 2026-10-13 sol" in md
    board = pd.read_csv(fdir / "scoreboard.csv", index_col=0)
    assert board.loc["sol", "n_issues"] == 4  # the record keeps the served day
    head, apart = md.split("Without those issues", 1)
    assert re.search(r"n_issues\s+3\b", apart) and re.search(r"n_issues\s+4\b", head)
    # the model-only block scores the three primary days: q50 = 100 = y, so MAE 0
    assert re.search(r"mae_mw\s+0\.0\b", apart)


def test_no_last_resort_means_no_extra_block(env: tuple[Path, Path]) -> None:
    fdir, store = env
    sr.main(["--dir", str(fdir), "--store", str(store)])
    md = (fdir / "scoreboard.md").read_text()
    assert "last-resort" not in md and "Without those issues" not in md
