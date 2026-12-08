"""scripts/forecast_night_shadow.py: the night shadow NA (H128), on the synthetic tree
of tests/scripts/test_forecast_night.py.

The served night is bit for bit the same with or without the shadow (either order), a
shadow failure leaves the served log and its snapshots untouched, the shadow reads A
(the ne_points log), not P, write-once, exact replay from its snapshots, nothing
invented."""

from __future__ import annotations

import hashlib
import sys
import tomllib
from datetime import date
from pathlib import Path

import forecast_night as fn
import forecast_night_shadow as fs
import numpy as np
import pandas as pd
import pytest
from test_forecast_night import DAY, NOW, SPECS, _gen, _ons, _p_rows, _seed, _toml

ROOT = Path(__file__).resolve().parents[2]
NE = SPECS[1]
LOG = f"D+1_{DAY:%Y-%m-%d}.parquet"
W_NA = (0.0, 0.0, 1.0)  # G only: the shadow's q50 is then G, P's and A's are not


def _shadow_toml(
    root: Path, start: str = "2026-10-20", stop: str | None = None
) -> None:
    lines = [
        "[meta]",
        'series = "ne_eol"',
        'input = "ne_points"',
        'seed = "data/operational/night/seed_ne_eol_h128_na.parquet"',
        "",
        "[weights]",
        *[f"b{b} = {list(W_NA)}" for b in range(4)],
        "",
        "[emission]",
        f'start = "{start}"',
        *([f'stop = "{stop}"'] if stop else []),
    ]
    (root / fs.CONFIG).write_text("\n".join(lines) + "\n")


def _tree(root: Path, *, shadow: bool) -> dict:
    """The served night's tree; with ``shadow``, also the shadow's config, seed, A."""
    _toml(root, w_ne=(0.25, 0.0, 0.75))
    seed = _seed("ne_eol")
    gens = {s.id: _gen(seed) for s in SPECS}
    night = root / "data/operational/night"
    night.mkdir(parents=True)
    for s in SPECS:
        seed.to_parquet(night / f"seed_{s.id}.parquet")
    fc = root / "data/forecasts"
    (fc / "plants").mkdir(parents=True)
    _p_rows(DAY, 50.0, tech="eol").to_parquet(fc / LOG)
    _p_rows(DAY, 40.0, plant_id="cacimbas", tech="eol", capacity_mw=86.1).to_parquet(
        fc / "plants" / LOG
    )
    _ons(root)
    if shadow:
        _shadow_toml(root)
        (seed.assign(**{"q0.5": seed["q0.5"] + 3.0})).to_parquet(
            night / "seed_ne_eol_h128_na.parquet"
        )
        a = fc / "shadow/ne_points" / LOG
        a.parent.mkdir(parents=True)
        _p_rows(DAY, 70.0, tech="eol").to_parquet(a)
    return {"root": root, "gens": gens}


def _served(t: dict) -> str:
    return fn.emit(DAY, t["root"], now=NOW, specs=SPECS, gens=t["gens"])


def _shadow(t: dict, **kw) -> str:
    return fs.emit(
        DAY, t["root"], now=kw.pop("now", NOW), spec=NE, gen=t["gens"]["ne_eol"], **kw
    )


def _files(root: Path) -> dict[str, str]:
    """sha256 of every file the served night owns: its log and its snapshots."""
    out = {}
    for d in (root / fn.OUT_SUBDIR, root / "data/forecasts/inputs/night"):
        for p in sorted(d.glob("*.parquet")):
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture
def tree(tmp_path: Path) -> dict:
    return _tree(tmp_path, shadow=True)


@pytest.mark.parametrize("order", ["served_first", "shadow_first"])
def test_the_served_night_is_bit_for_bit_the_same_with_the_shadow(
    tmp_path: Path, order: str
) -> None:
    alone = _tree(tmp_path / "alone", shadow=False)
    assert _served(alone) == "written"
    both = _tree(tmp_path / "both", shadow=True)
    if order == "shadow_first":
        assert _shadow(both) == "written"
    assert _served(both) == "written"
    if order == "served_first":
        assert _shadow(both) == "written"
    a = (alone["root"] / fn.OUT_SUBDIR / LOG).read_bytes()
    assert (both["root"] / fn.OUT_SUBDIR / LOG).read_bytes() == a
    # the served night's own snapshots are the same files (the shadow only adds its own)
    served = _files(alone["root"])
    assert {k: v for k, v in _files(both["root"]).items() if k in served} == served
    assert fn.replay(DAY, both["root"], specs=SPECS) == 0.0


@pytest.mark.parametrize("breakage", ["seed_missing", "config_broken", "build_raises"])
def test_a_shadow_failure_leaves_the_served_night_untouched(
    tree: dict, breakage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree["root"]
    assert _served(tree) == "written"
    before = _files(root)
    if breakage == "seed_missing":
        (root / "data/operational/night/seed_ne_eol_h128_na.parquet").unlink()
    elif breakage == "config_broken":
        (root / fs.CONFIG).write_text("[weights\n")
    else:

        def boom(*_a, **_k):
            raise RuntimeError("shadow broke")

        monkeypatch.setattr(fs.fn, "build_series", boom)
    with pytest.raises((FileNotFoundError, tomllib.TOMLDecodeError, RuntimeError)):
        _shadow(tree)
    assert _files(root) == before
    assert not (root / fs.OUT_SUBDIR / LOG).exists()


def test_the_shadow_blends_a_not_p_with_its_own_weights_and_seed(tree: dict) -> None:
    root = tree["root"]
    assert _served(tree) == "written"
    assert _shadow(tree) == "written"
    na = pd.read_parquet(root / fs.OUT_SUBDIR / LOG)
    served = pd.read_parquet(root / fn.OUT_SUBDIR / LOG)
    served = served[served["series"] == "ne_eol"].reset_index(drop=True)
    assert len(na) == 24 and set(na["series"]) == {"ne_eol"}
    assert (na["p_q50"] == 70.0).all() and (served["p_q50"] == 50.0).all()  # A vs P
    assert np.allclose(na["q50"], na["g_mw"].clip(0, NE.cap))  # W_NA = G only
    assert (na[["w_p", "w_o", "w_g"]].to_numpy() == W_NA).all()
    assert (na["variant"] == fs.NAME).all() and (na["input"] == "ne_points").all()
    a = root / "data/forecasts/shadow/ne_points" / LOG
    assert (na["p_log_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()).all()
    assert (
        na["weights_sha256"]
        == hashlib.sha256((root / fs.CONFIG).read_bytes()).hexdigest()
    ).all()
    seed = pd.read_parquet(root / "data/operational/night/seed_ne_eol_h128_na.parquet")
    assert (na["seed_sha256"] == fs.ri.table_sha256(seed)).all()
    assert (na["seed_sha256"] != served["seed_sha256"]).all()  # its own seed


def test_write_once_and_exact_replay_from_the_snapshots(
    tree: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree["root"]
    assert _shadow(tree) == "written"
    path = root / fs.OUT_SUBDIR / LOG
    before = path.read_bytes()
    assert _shadow(tree, now=NOW + pd.Timedelta(minutes=5)) == "exists"
    assert path.read_bytes() == before

    def live(*_a, **_k):
        raise AssertionError("replay read the live observations")

    monkeypatch.setattr(fs.fn, "realized", live)
    (root / "data/operational/night/seed_ne_eol_h128_na.parquet").unlink()  # the copy
    assert fs.replay(DAY, root, spec=NE) == 0.0


def test_the_next_day_calibrates_on_the_shadows_own_log_only(tree: dict) -> None:
    assert _served(tree) == "written" and _shadow(tree) == "written"
    nxt = DAY + pd.Timedelta(days=1)
    own = fn.own_history(tree["root"] / fs.OUT_SUBDIR, NE, nxt)
    served = fn.own_history(tree["root"] / fn.OUT_SUBDIR, NE, nxt)
    assert len(own) == 24 and (own["q0.5"] != served["q0.5"]).any()
    # the served night's history globs its own directory only, never the shadow's
    assert len(served) == 24


@pytest.mark.parametrize(
    "case",
    ["no_input", "input_late", "input_nat", "no_ons", "rewritten_ons", "start", "late"],
)
def test_nothing_is_invented(tree: dict, case: str) -> None:
    root = tree["root"]
    kw = {}
    if case == "no_input":
        (root / "data/forecasts/shadow/ne_points" / LOG).unlink()
        want = "input_missing"
    elif (
        case == "input_late"
    ):  # A issued after the night's clock (a replay, a backfill)
        a = root / "data/forecasts/shadow/ne_points" / LOG
        _p_rows(
            DAY, 70.0, tech="eol", issued_at=NOW + pd.Timedelta(hours=1)
        ).to_parquet(a)
        want = "input_late"
    elif case == "input_nat":  # one A row without a clock: max() skips NaT
        a = root / "data/forecasts/shadow/ne_points" / LOG
        rows = pd.read_parquet(a)
        rows.loc[rows.index[3], "issued_at"] = pd.NaT
        rows.to_parquet(a)
        want = "input_late"
    elif case == "no_ons":
        (root / "data/ons_forecast/2026-10-21.csv.xz").unlink()
        want = "ons_missing"
    elif case == "rewritten_ons":
        (root / "data/ons_forecast/2026-10-21.csv.xz").unlink()
        _ons(root, modified="Tue, 20 Oct 2026 23:50:00 GMT")  # after the issue clock
        want = "ons_invalid"
    elif case == "start":
        _shadow_toml(root, start="2026-10-21")
        want = "before_start"
    else:
        kw["now"] = pd.Timestamp("2026-10-21T02:00:00+00:00")  # 23:00 BRT
        want = "late"
    assert _shadow(tree, **kw) == want
    assert not (root / fs.OUT_SUBDIR / LOG).exists()


def test_from_the_stop_on_the_shadow_writes_nothing_and_exits_0(
    tree: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H128 stopped with H68 (its comparator N0 is the served night): the logs stay,
    # a day before the stop still issues.
    root = tree["root"]
    _shadow_toml(root, stop=f"{DAY:%Y-%m-%d}")
    assert _shadow(tree) == "stopped"
    assert _shadow(tree, start=date(2000, 1, 1)) == "stopped"  # --ignore-start too
    assert not (root / fs.OUT_SUBDIR / LOG).exists()
    _shadow_toml(root, stop=f"{DAY + pd.Timedelta(days=1):%Y-%m-%d}")
    assert _shadow(tree) == "written"
    monkeypatch.setattr(fs, "emit", lambda *a, **k: "stopped")
    assert fs.main(["--date", f"{DAY:%Y-%m-%d}"]) == 0  # no failure


def test_the_repo_config_is_frozen_na_from_2026_11_05_on_its_seed() -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import ne_points_night as pn

    cfg = fs.load_config(ROOT)
    assert cfg["weights"] == pn.FROZEN["NA"]
    assert str(cfg["start"]) == "2026-11-05" and cfg["series"] == pn.SERIES
    assert ROOT / cfg["seed"] == pn.SEED_PATH
    seed = pd.read_parquet(pn.SEED_PATH)
    assert list(seed.columns) == fn.SEED_COLUMNS
    days = pd.to_datetime(seed["issue_date"])
    assert (
        str(days.min().date()) == "2025-01-01" and str(days.max().date()) == pn.DEV_END
    )
    assert not seed.duplicated(["issue_date", "hour"]).any()
    # the served night's config, weights and seed are not the shadow's
    assert (
        fn.nb.load_config(ROOT / "config/night_blend.toml")["weights"]["ne_eol"]
        != cfg["weights"]
    )


def test_the_shadow_logs_are_locked_by_the_manifest() -> None:
    import fnmatch

    sys.path.insert(0, str(ROOT / "scripts" / "ops"))
    import update_manifest as um

    rel = f"{fs.OUT_SUBDIR}/{LOG}".removeprefix("data/forecasts/")
    assert any(fnmatch.fnmatch(rel, g) for g in um.LOG_GLOBS)


def test_the_shadow_never_calibrates_on_the_served_nights_logs(tmp_path: Path) -> None:
    """Through fs.emit: an earlier served night log (inside the seed's days, so its rows
    would replace the seed's in a history that read it) changes nothing; the same log in
    the shadow's own directory does (the positive control)."""
    seed = _seed("ne_eol")
    old = seed[seed["issue_date"] == seed["issue_date"].max()].rename(
        columns={"q0.1": "raw_q10", "q0.5": "q50", "q0.9": "raw_q90"}
    )
    old = old.assign(series="ne_eol", q50=old["q50"] + 20.0)
    name = f"D+1_{old['issue_date'].iloc[0]:%Y-%m-%d}.parquet"
    logs = {}
    for case in ("none", "served", "own"):
        t = _tree(tmp_path / case, shadow=True)
        where = {"served": fn.OUT_SUBDIR, "own": fs.OUT_SUBDIR}.get(case)
        if where:
            (t["root"] / where).mkdir(parents=True, exist_ok=True)
            old.to_parquet(t["root"] / where / name)
        assert _shadow(t) == "written"
        logs[case] = pd.read_parquet(t["root"] / fs.OUT_SUBDIR / LOG)
    cols = ["q10", "q50", "q90", "obs_sha256"]
    pd.testing.assert_frame_equal(logs["served"][cols], logs["none"][cols])
    assert (logs["own"]["q90"] != logs["none"]["q90"]).any()


def test_a_manual_out_dir_keeps_its_snapshots_next_to_it(tree: dict) -> None:
    out = tree["root"] / "elsewhere/night/shadow/h128_na"
    assert _shadow(tree, out_dir=out) == "written"
    assert list((tree["root"] / "elsewhere/inputs/night").glob("*.parquet"))
    assert not (tree["root"] / "data/forecasts/inputs/night").exists()
    assert fs.replay(DAY, tree["root"], out_dir=out, spec=NE) == 0.0


def test_the_shadow_logs_are_not_gitignored() -> None:
    """Ignored, a log would be listed in MANIFEST.sha256 but never committed."""
    import subprocess

    for rel in (f"{fs.OUT_SUBDIR}/{LOG}", "data/operational/night/seed_x.parquet"):
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", rel], cwd=ROOT, check=False
        )
        assert ignored.returncode == 1, f"{rel} is gitignored"
