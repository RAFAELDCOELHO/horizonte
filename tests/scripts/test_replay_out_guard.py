"""A replay (``--date D --out DIR``) never writes inside the locked-log tree.

Each replay CLI used to refuse only its *own* log directory, but the products share
file names: the NE, the plants and the night all write ``D+1_<D>.parquet``, and the
shadows go to ``<out>/shadow/<variant>/``. So ``forecast_plants.py --date D --out
data/forecasts`` passed its guard and would have overwritten the NE's locked
``data/forecasts/D+1_<D>.parquet`` (and the locked ``plants_cqr`` shadow log).

The guard must fire before anything else runs: ``Settings`` is replaced by a stub that
fails the test, so a guard that lets the call through can never reach a write.
"""

from __future__ import annotations

from pathlib import Path

import forecast_daily
import forecast_plants
import plants_morning
import plants_week
import pytest
import replay_inputs as ri

INSIDE = [
    "data/forecasts",  # the NE log, from the plants replay
    "data/forecasts/plants",  # the plants log, from the NE replay
    "data/forecasts/night",  # the night log (also D+1_<D>.parquet)
    "data/forecasts/shadow/plants_cqr",
    "data/forecasts/replay_scratch",  # a new folder inside the tree is still the tree
]


def _boom(*_a, **_k):
    raise AssertionError("the --out guard let a replay into the locked-log tree")


@pytest.mark.parametrize("out", INSIDE)
@pytest.mark.parametrize(
    "module", [forecast_daily, forecast_plants, plants_week, plants_morning]
)
def test_cli_refuses_any_out_inside_the_log_tree(module, out, monkeypatch) -> None:
    monkeypatch.setattr(module, "Settings", _boom)
    stage = ["--stage", "issue"] if module in (plants_week, plants_morning) else []
    with pytest.raises(SystemExit) as exc:
        module.main([*stage, "--date", "2026-11-05", "--out", out])
    assert exc.value.code == 2  # argparse's parser.error


@pytest.mark.parametrize("module", [forecast_daily, forecast_plants])
def test_replay_function_refuses_the_log_tree(module, tmp_path: Path) -> None:
    # log_dir is an empty scratch dir: without the guard the call dies later, on
    # "does not exist", which is not the refusal asserted here.
    with pytest.raises(SystemExit, match="must not be written into the"):
        module.replay(
            forecast_daily.pd.Timestamp("2026-11-05"),
            Path("data/forecasts"),
            log_dir=tmp_path,
        )


def test_inside_log_tree() -> None:
    assert ri.inside_log_tree(Path("data/forecasts"))
    assert ri.inside_log_tree(Path("data/forecasts/plants/../night"))
    # a sibling, not inside
    assert not ri.inside_log_tree(Path("data/forecasts_replay"))
    assert not ri.inside_log_tree(Path("/tmp/replay"))
