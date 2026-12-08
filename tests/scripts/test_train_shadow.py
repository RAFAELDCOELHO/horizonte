"""The shadow trainer: production recipe, artifact one level down, card, seed."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import nwp_cache
import operational_d1
import pandas as pd
import pytest
import train_shadow
from test_forecast_daily import _gen, _nwp, _oni

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.locations import NE_LOCATIONS
from data.operational import obs_cutoff
from data.sources import open_meteo
from evaluation.promotion import missing_card_labels
from models.d1 import D1QuantileModel

MONTH = pd.Timestamp("2026-01-01")
EXTRAS = ("ecmwf_ifs025", "icon_global", "ecmwf_aifs025_single")


@pytest.fixture(scope="module")
def frame_feats() -> tuple[pd.DataFrame, list[str]]:
    extras = {m: _nwp(seed=20 + i) for i, m in enumerate(EXTRAS)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None), "eol", _nwp(), gen=_gen("eol"), extra_nwp=extras
        )
    return frame[frame["issue_date"] >= train_shadow.TRAIN_START], feats


def test_publish_trains_the_production_recipe_with_the_aifs_columns(
    frame_feats: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, feats = frame_feats
    monkeypatch.setattr(
        train_shadow, "fit_month_model", _fast(train_shadow.fit_month_model)
    )
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed)
    root = tmp_path / "shadow"
    model = D1QuantileModel.load(root / "eol_aifs.json.gz")
    assert model.meta["sha256"] == sha
    assert model.meta["nwp_extra"] == list(EXTRAS)
    assert model.meta["trained_through"] == str(obs_cutoff(MONTH))  # production's rule
    assert model.meta["train_start"] == "2025-02-19"  # the AIFS archive start
    assert model.meta["tech"] == "eol" and model.meta["variant"] == "ne_aifs"
    aifs = [f for f in model.features if "_aifs_" in f]
    assert len(aifs) == 15  # 5 columns x 3 NE wind sites
    assert (root / "archive" / f"eol_aifs_{sha[:12]}.json.gz").exists()
    # nothing at the production level: a flat reader of the models dir sees nothing
    assert not list(tmp_path.glob("*.json.gz")) and not (tmp_path / "cards").exists()


def test_the_card_is_complete_and_the_seed_is_written_once(
    frame_feats: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, feats = frame_feats
    monkeypatch.setattr(
        train_shadow, "fit_month_model", _fast(train_shadow.fit_month_model)
    )
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed)
    (card,) = (tmp_path / "shadow" / "cards").glob("eol_aifs_*.md")
    assert card.name == f"eol_aifs_{sha[:12]}.md"
    assert missing_card_labels(card.read_text()) == []
    path = tmp_path / "shadow" / "eol_aifs_seed.parquet"
    first = path.read_bytes()
    assert list(pd.read_parquet(path).columns) == train_shadow.HISTORY_COLS
    train_shadow.publish(
        frame, feats, MONTH, tmp_path, seed=seed.assign(**{"q0.5": 99.0})
    )  # a second month goes through the gate; the seed is not touched
    assert path.read_bytes() == first  # the history that served stays


def _fast(real):  # noqa: ANN001, ANN202
    """The recipe's own fit, with 20 trees so the test is quick."""

    def fit(frame, features, train_start, month):  # noqa: ANN001, ANN202
        cutoff = obs_cutoff(month)
        train = frame[
            (frame["issue_date"] >= train_start) & (frame["target_time"] <= cutoff)
        ]
        return D1QuantileModel(features, params={"n_estimators": 20}).fit(train)

    return fit


def test_the_default_month_is_the_production_artifact_month() -> None:
    assert train_shadow.production_month() == pd.Timestamp(
        D1QuantileModel.load(
            Path(__file__).parents[2] / "data/operational/models/eol.json.gz"
        ).meta["issue_month"]
    )


# --------------------------------------------------------------------------- #
# CI: the monthly refit of the shadow runs on a runner without data/raw
# --------------------------------------------------------------------------- #

WORKFLOW = Path(__file__).parents[2] / ".github/workflows/refit-monthly.yml"


class FakeApi:
    """Stands in for ``open_meteo.fetch_previous_runs``: records the calls, answers
    with the hours asked for (what the real previous-runs frame looks like)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, pd.Timestamp, pd.Timestamp]] = []

    def __call__(  # noqa: ANN204
        self, location, start, end, *, client=None, versions=(1, 2),  # noqa: ANN001
        model="gfs_global", variables=open_meteo.NWP_VARIABLES,
    ):  # fmt: skip
        self.calls.append((model, location.location_id, start, end))
        hours = pd.date_range(
            start, end + pd.Timedelta(hours=23), freq="1h", tz="UTC"
        ).tz_convert(FORTALEZA_TZ)
        rng = np.random.default_rng(len(model) + hours.size)
        frame = pd.DataFrame({"timestamp": hours, "location_id": location.location_id})
        for var in variables:
            for version in versions:
                frame[open_meteo.nwp_column(var, version)] = rng.uniform(
                    0, 10, hours.size
                )
        return frame

    def of(self, model: str) -> list[tuple[str, str, pd.Timestamp, pd.Timestamp]]:
        return [c for c in self.calls if c[0] == model]


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()
    monkeypatch.setattr(open_meteo, "fetch_previous_runs", fake)
    return fake


def test_the_cache_fetches_only_the_open_months(api: FakeApi, tmp_path: Path) -> None:
    sites = list(NE_LOCATIONS)
    sync = lambda today: nwp_cache.sync(  # noqa: E731
        tmp_path, "m", sites, first=date(2025, 2, 1), today=today
    )
    cold = sync(date(2026, 10, 17))
    assert cold["requests"] == 2 * len(sites)  # 2025 and 2026, one request each
    assert len(list(tmp_path.glob("m/*/*.parquet"))) == len(sites) * 21  # 2025-02..10
    closed = tmp_path / "m" / sites[0].location_id / "2026-03.parquet"
    before = closed.read_bytes()
    api.calls.clear()
    warm = sync(date(2026, 11, 2))  # the monthly refit: Oct (closes) and Nov (opens)
    assert warm["requests"] == len(sites)
    assert {c[2] for c in api.calls} == {pd.Timestamp("2026-10-01")}  # not the history
    assert warm["days"] == len(sites) * (31 + 4)  # Oct + Nov 1-4 (today + 2)
    assert closed.read_bytes() == before  # closed months are never rewritten
    # a month that is missing is refetched, from there on
    closed.unlink()
    api.calls.clear()
    sync(date(2026, 11, 2))
    first_site = {c[2] for c in api.calls if c[1] == sites[0].location_id}
    assert first_site == {pd.Timestamp("2026-03-01")}
    assert len(nwp_cache.read(tmp_path, "m", sites)) > 0
    with pytest.raises(FileNotFoundError):
        nwp_cache.read(tmp_path, "other", sites)


def test_the_shadow_trains_on_a_runner_without_data_raw(
    api: FakeApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no data/raw here, as on the runner
    monkeypatch.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(train_shadow, "load_store_generation", lambda tech: _gen(tech))
    monkeypatch.setattr(
        train_shadow, "fit_month_model", _fast(train_shadow.fit_month_model)
    )
    models = tmp_path / "models"
    argv = ["--month", str(MONTH.date()), "--models-dir", str(models)]
    assert train_shadow.main([*argv, "--aifs-cache", str(tmp_path / "cache")]) == 0
    model = D1QuantileModel.load(models / "shadow" / "eol_aifs.json.gz")
    assert model.meta["promotion"]["decision"] == "promoted"  # first artifact
    assert model.meta["issue_month"] == str(MONTH.date())
    assert len([f for f in model.features if "_aifs_" in f]) == 15
    # everything came from the (mocked) network: GFS, IFS, ICON from the raw caches
    # it wrote, the AIFS from the committed-style cache
    assert {c[0] for c in api.calls} == {"gfs_global", *EXTRAS}
    assert len(list((tmp_path / "data/raw/open_meteo").glob("*"))) == 3
    assert any((tmp_path / "cache" / "ecmwf_aifs025_single").glob("*/*.parquet"))
    # second month: the three raw caches are reused as they are, the AIFS only
    # refreshes its open months
    api.calls.clear()
    train_shadow.main([*argv, "--aifs-cache", str(tmp_path / "cache")])
    assert {c[0] for c in api.calls} == {"ecmwf_aifs025_single"}
    assert len(api.calls) == len(NE_LOCATIONS)


def _step(name: str) -> str:
    """Text of the ``refit`` job step called ``name`` (no YAML dependency)."""
    text = WORKFLOW.read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block


