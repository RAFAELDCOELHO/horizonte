"""``ne_chronos_c9`` (docs/results/ne_chronos_shadow.md, H126): the inputs are H123's,
the weights are pinned by sha256, the model runs in a child process, and a crash, a hang
or a missing weight never touches production or another shadow."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import forecast_daily
import numpy as np
import pandas as pd
import pytest
import replay_inputs as ri
import shadow
import shadow_chronos as sc
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    CAPACITY,
    DAY,
    _forbid_network,
    _gen,
    _nwp,
    _oni,
    _revise_store,
    trained,
    workspace,
)

REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO / "scripts" / "experiments"))
TZ = "-03:00"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def test_the_registry_is_the_pre_registered_one() -> None:
    (v,) = [v for v in shadow.load_registry() if v.name == sc.NAME]
    assert (v.scope, v.techs, v.primary, v.family, v.versus) == (
        "ne", ("eol",), "crps", False, "ne_points",
    )  # fmt: skip
    assert v.start == pd.Timestamp("2026-11-05") and v.status == "active"
    assert "docs/results/ne_chronos_shadow.md" in v.description
    assert shadow.BUILDERS[sc.NAME] is shadow.issue_ne_chronos
    assert shadow.SHADOW_POINTS[sc.NAME] == (
        "gfs_global",
        "ecmwf_ifs025",
        "icon_global",
    )
    assert sc.REVISION == "29ec3766d36d6f73f0696f85560a422f50e8498c"
    assert (sc.CONTEXT, sc.HORIZON) == (8192, 48)


def test_the_covariates_are_h123s_nine_indices_in_its_order() -> None:
    import ne_tsfm_chronos2 as h123

    names = sc.cov_names()
    places = ("fortaleza", "mossoro", "caetite", "idx_n", "idx_c", "idx_s")
    feats = [
        f"nwp{m}_wind_speed_100m_{p}" for m in ("", "_ifs", "_icon") for p in places
    ]
    assert names == h123.arm_covariates(feats)["C9"]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def _world() -> tuple[pd.DataFrame, pd.Series]:
    t = pd.date_range("2023-08-01", "2024-10-05 23:00", freq="h", tz=TZ)
    y = pd.Series(np.arange(len(t), dtype=float), index=t)
    rows = []
    for d in pd.date_range("2024-09-30", "2024-10-03"):
        for h in range(24):
            tt = (d + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            rows.append(
                {"issue_date": d, "hour": h, "target_time": tt, "f": 100.0 * d.day + h}
            )
    return pd.DataFrame(rows), y


def test_the_input_is_the_one_h123_scored() -> None:
    """Same y context, same past and future covariates as the study's ``day_input``."""
    import ne_tsfm_chronos2 as h123

    frame, y = _world()
    day = pd.Timestamp("2024-10-02")
    mine = sc.context_input(y, sc.cov_series(frame, ["f"]), day, ["f"])
    ref = h123.day_input(y, h123.covariate_series(frame, ["f"]), day, ["f"])
    assert np.array_equal(mine["target"], ref["target"])
    assert np.array_equal(mine["past"][0], ref["past_covariates"]["f"], equal_nan=True)
    assert np.array_equal(mine["future"][0], ref["future_covariates"]["f"])


def test_a_hole_in_the_context_is_masked_but_the_last_hour_is_required() -> None:
    frame, y = _world()
    cov, day = sc.cov_series(frame, ["f"]), pd.Timestamp("2024-10-02")
    holed = y.drop(pd.Timestamp("2024-09-15 05:00", tz=TZ))
    assert np.isnan(sc.context_input(holed, cov, day, ["f"])["target"]).sum() == 1
    with pytest.raises(RuntimeError, match="no generation"):
        sc.context_input(
            y.drop(pd.Timestamp("2024-10-01 23:00", tz=TZ)), cov, day, ["f"]
        )


def test_the_history_takes_the_table_then_the_own_log_and_nothing_from_today(
    tmp_path: Path,
) -> None:
    frame, _ = _world()
    (tmp_path / shadow.SHADOW_MODEL_DIR).mkdir()
    frame.to_parquet(tmp_path / shadow.SHADOW_MODEL_DIR / sc.COV_TABLE)
    own = frame[frame["issue_date"] == pd.Timestamp("2024-10-01")].assign(
        tech="eol", f=-1.0
    )
    hist = sc.cov_history(pd.Timestamp("2024-10-02"), tmp_path, own, ["f"])
    assert sorted(hist["issue_date"].unique()) == list(
        pd.date_range("2024-09-30", "2024-10-01")
    )
    assert (
        hist.loc[hist["issue_date"] == pd.Timestamp("2024-10-01"), "f"] == -1.0
    ).all()


# --------------------------------------------------------------------------- #
# Weights and the child process
# --------------------------------------------------------------------------- #


def _weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import hashlib

    folder = tmp_path / "w"
    folder.mkdir()
    pinned = {}
    for name in sc.FILES:
        (folder / name).write_bytes(name.encode())
        pinned[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(sc, "FILES", pinned)
    return folder


def test_the_weights_are_checked_by_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _weights(tmp_path, monkeypatch)
    assert sc.verified_weights(folder) == folder
    (folder / "config.json").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        sc.verified_weights(folder)
    (folder / "config.json").unlink()
    with pytest.raises(RuntimeError, match="absent"):
        sc.verified_weights(folder)


def test_the_cache_folder_is_the_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", "/hub")
    assert sc.weights_dir() == Path(
        f"/hub/models--amazon--chronos-2/snapshots/{sc.REVISION}"
    )


def _child(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "child.py"
    script.write_text("import sys, numpy as np\n" + body)
    return script


INPUT = {
    "target": np.ones(4),
    "past": np.empty((0, 4)),
    "future": np.empty((0, 48)),
    "names": np.array([], dtype=str),
}  # noqa: E501


def test_the_child_output_is_sorted(tmp_path: Path) -> None:
    body = "np.save(sys.argv[2], np.stack([np.full(48, v) for v in (3.0, 2.0, 1.0)]))\n"
    ok = _child(tmp_path, body)
    q = sc.run_model(INPUT, tmp_path, infer=ok)
    assert q.shape == (3, 48) and (q[0] == 1.0).all() and (q[2] == 3.0).all()


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)\n", "exited"),
        ("import time; time.sleep(30)\n", "over"),
        ("np.save(sys.argv[2], np.ones((3, 24)))\n", "returned"),
        ("np.save(sys.argv[2], np.full((3, 48), np.nan))\n", "non-finite"),
    ],
    ids=["segfault", "hang", "shape", "nan"],
)
def test_a_crash_a_hang_or_a_bad_output_of_the_child_raises(
    tmp_path: Path, body: str, match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        sc.run_model(INPUT, tmp_path, infer=_child(tmp_path, body), timeout=3)


# --------------------------------------------------------------------------- #
# Isolation in the real issue
# --------------------------------------------------------------------------- #


def _same_bits(a: pd.DataFrame, b: pd.DataFrame, also: tuple = ()) -> bool:
    drop = ["issued_at", *also]
    return list(a.columns) == list(b.columns) and ri.compare_exact(
        a.drop(columns=drop), b.drop(columns=drop), ["tech", "hour"]
    ) == []  # fmt: skip


def _run(ws: dict) -> pd.DataFrame:
    out = forecast_daily.run(DAY, ws["out"], models_dir=ws["models"])
    shutil.rmtree(ws["out"])
    return out


def _registry(monkeypatch: pytest.MonkeyPatch) -> None:
    started = [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active", t)
        for n, t in (("ne_bias", ("sol", "eol")), (sc.NAME, ("eol",)))
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)


def _shadow_file(ws: dict, name: str) -> Path:
    return ws["out"] / "shadow" / name / f"D+1_{DAY:%Y-%m-%d}.parquet"


@pytest.mark.parametrize("failure", ["segfault", "no_weights", "no_points"])
def test_a_failing_chronos_shadow_never_touches_production(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    failure: str,
) -> None:
    """The real issue. Against a run without the variant, production differs only in
    ``inputs_sha256`` (the snapshot carries the points it asks, as with ne_points);
    against a run where the variant fails cleanly, production is bit for bit the same,
    hash included, and ne_bias is still issued. ``segfault`` reaches the child process:
    a real SIGSEGV of the model's process."""
    only_bias = [
        shadow.Variant("ne_bias", "ne", "t", pd.Timestamp("2026-01-01"), "active")
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: only_bias)
    without = _run(workspace)
    _registry(monkeypatch)

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("clean failure")

    with monkeypatch.context() as m:
        m.setitem(shadow.BUILDERS, sc.NAME, boom)
        clean = _run(workspace)
    if failure != "no_weights":
        monkeypatch.setattr(sc, "verified_weights", lambda *a, **k: tmp_path)
    if failure == "segfault":
        tt = pd.date_range(DAY + pd.Timedelta(days=1), periods=24, freq="h", tz=TZ)
        rows = pd.DataFrame({"issue_date": DAY, "hour": range(24), "target_time": tt})
        rows = rows.assign(**{c: 5.0 for c in sc.cov_names()})
        monkeypatch.setattr(sc, "issue_cov_rows", lambda *a, **k: (rows, rows))
        monkeypatch.setattr(sc, "cov_history", lambda *a, **k: rows.iloc[:0])
        crash = "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)\n"
        monkeypatch.setattr(sc, "INFER", _child(tmp_path, crash))
    capsys.readouterr()
    prod = forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    assert _same_bits(prod, clean)
    assert _same_bits(prod, without, also=("inputs_sha256",))
    assert _shadow_file(workspace, "ne_bias").exists()
    assert not _shadow_file(workspace, sc.NAME).exists()
    out = capsys.readouterr().out
    assert f"::warning::shadow {sc.NAME}" in out
    want = {"segfault": "exited", "no_weights": "absent", "no_points": "absent"}[
        failure
    ]
    assert want in out


FAKE = (
    "d = np.load(sys.argv[1]); m = float(np.nanmean(d['target'][-24:]))\n"
    "np.save(sys.argv[2], np.stack([np.full(48, m * f) for f in (0.8, 1.0, 1.2)]))\n"
)


def _fake_model(ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The variant alone, with a fake child (deterministic in its input), fixed
    covariates and production's eol seed as its own: everything but Chronos runs."""
    only = [
        shadow.Variant(
            sc.NAME, "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: only)
    monkeypatch.setattr(sc, "verified_weights", lambda *a, **k: tmp_path)
    tt = pd.date_range(DAY + pd.Timedelta(days=1), periods=24, freq="h", tz=TZ)
    rows = pd.DataFrame({"issue_date": DAY, "hour": range(24), "target_time": tt})
    rows = rows.assign(**{c: 5.0 for c in sc.cov_names()})
    frame = rows.assign(older_run_used=False, older_run_version=2)  # nwp_version_of
    monkeypatch.setattr(sc, "issue_cov_rows", lambda *a, **k: (rows, frame))
    monkeypatch.setattr(sc, "cov_history", lambda *a, **k: rows.iloc[:0])
    monkeypatch.setattr(sc, "INFER", _child(tmp_path, FAKE))
    target = ws["models"] / shadow.SHADOW_MODEL_DIR / "eol_chronos_c9_seed.parquet"
    target.parent.mkdir(exist_ok=True)
    shutil.copy(forecast_daily.calib_seed_path("eol"), target)


def test_the_variant_is_issued_and_replays_bit_for_bit(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The success path end to end (fake model): a calibrated, finite, ordered log with
    its covariates and weights' sha; the replay is bit for bit; without the weights
    the replay is a recorded False, never an exception."""
    _fake_model(workspace, monkeypatch, tmp_path)
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    log = pd.read_parquet(_shadow_file(workspace, sc.NAME))
    assert len(log) == 24 and (log["tech"] == "eol").all()
    q = log[["q10", "q50", "q90"]].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    assert (log[sc.cov_names()] == 5.0).all().all() and (
        log["context_nan_hours"] >= 0
    ).all()
    assert (log["model_sha256"] == sc.FILES["model.safetensors"]).all()
    assert log["q50"].dtype == np.float64 and log["raw_q10"].dtype == np.float64
    exact: dict = {}
    forecast_daily.replay(
        DAY, tmp_path / "r1", log_dir=workspace["out"], models_dir=workspace["models"],
        shadow_exact=exact,
    )  # fmt: skip
    assert exact[sc.NAME] is True
    again = pd.read_parquet(
        tmp_path / "r1" / "shadow" / sc.NAME / _shadow_file(workspace, sc.NAME).name
    )
    pd.testing.assert_frame_equal(again, log, check_exact=True)

    def no_weights(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("weights not downloaded")

    monkeypatch.setattr(sc, "verified_weights", no_weights)
    exact = {}
    forecast_daily.replay(
        DAY, tmp_path / "r2", log_dir=workspace["out"], models_dir=workspace["models"],
        shadow_exact=exact,
    )  # fmt: skip
    assert exact[sc.NAME] is False


def test_the_late_ens_step_never_replays_the_shadows(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``emit_ens`` only needs production's sink: re-issuing every shadow there would
    rerun Chronos inside the ne_ens step's 10-minute limit."""
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    seen: dict = {}

    def spy(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen.update(k)
        return pd.DataFrame(), False

    monkeypatch.setattr(forecast_daily, "replay", spy)
    ens = shadow.Variant(
        "ne_ens", "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",)
    )
    shadow.emit_ens(
        DAY, workspace["out"], models_dir=workspace["models"], registry=[ens],
        now=pd.Timestamp("2026-01-10 16:00", tz="UTC"),
    )  # fmt: skip
    assert seen.get("shadows") is False


def test_a_production_only_replay_never_reaches_the_shadows(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("replay_all ran")

    monkeypatch.setattr(shadow, "replay_all", boom)
    _, exact = forecast_daily.replay(
        DAY, tmp_path / "r", log_dir=workspace["out"], models_dir=workspace["models"],
        shadows=False,
    )  # fmt: skip
    assert exact is True
