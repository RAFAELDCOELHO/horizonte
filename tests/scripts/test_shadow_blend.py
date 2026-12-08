"""``ne_c9_a_blend`` (docs/results/ne_c9_a_blend_shadow.md, H134): H129's blend of the
raw quantiles of the ``ne_points`` and ``ne_chronos_c9`` logs of the same issue, on the
production calibrator over the blended seed plus its own logs; a missing, late or odd
input means no row, and the blend never touches production or another shadow."""

from __future__ import annotations

import shutil
from pathlib import Path

import forecast_daily
import numpy as np
import pandas as pd
import pytest
import shadow
import shadow_chronos as sc
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    DAY,
    _forbid_network,
    trained,
    workspace,
)
from test_shadow_chronos import _fake_model

NAME = "ne_c9_a_blend"
TZ = "-03:00"


def test_the_registry_is_the_pre_registered_one() -> None:
    reg = shadow.load_registry()
    names = [v.name for v in reg]
    (v,) = [v for v in reg if v.name == NAME]
    assert (v.scope, v.techs, v.primary, v.family, v.versus) == (
        "ne", ("eol",), "crps", True, "ne_points",
    )  # fmt: skip
    assert v.start == pd.Timestamp("2026-11-06") and v.status == "active"
    assert "docs/results/ne_c9_a_blend_shadow.md" in v.description
    # emit writes in registry order: the blend comes after the log it reads
    assert names.index(NAME) > names.index("ne_chronos_c9")
    assert names.index(NAME) > names.index("ne_points")
    assert shadow.BUILDERS[NAME] is shadow.issue_ne_c9_a_blend
    assert (shadow.BLEND_INPUTS, shadow.BLEND_W) == (
        ("ne_points", "ne_chronos_c9"),
        0.5,
    )
    assert NAME not in shadow.SHADOW_NWP and NAME not in shadow.SHADOW_POINTS


def _hist(days: list[str], q: list[list[float]]) -> pd.DataFrame:
    d = pd.to_datetime(days)
    out = pd.DataFrame(
        {"issue_date": d, "hour": 0, "target_time": d + pd.Timedelta(1, "D")}
    )
    out[["q0.1", "q0.5", "q0.9"]] = np.asarray(q, float)
    return out


def test_the_blend_is_h129s_by_hand() -> None:
    a = _hist(["2026-01-01", "2026-01-02"], [[100, 200, 300], [10, 20, 30]])
    c = _hist(["2026-01-01", "2026-01-03"], [[0, 100, 500], [1, 2, 3]])
    got = shadow.blend_quantiles(a, c, 0.5)
    assert got["issue_date"].tolist() == [pd.Timestamp("2026-01-01")]  # both only
    assert got[["q0.1", "q0.5", "q0.9"]].to_numpy()[0].tolist() == [50.0, 150.0, 400.0]
    crossed = shadow.blend_quantiles(
        _hist(["2026-01-01"], [[100, 110, 120]]),
        _hist(["2026-01-01"], [[300, 0, 10]]),
        0.5,
    )
    assert crossed[["q0.1", "q0.5", "q0.9"]].to_numpy()[0].tolist() == [
        55.0,
        65.0,
        200.0,
    ]
    other = _hist(["2026-01-01"], [[0, 0, 0]]).assign(
        target_time=pd.Timestamp("2026-01-05")
    )
    with pytest.raises(ValueError):
        shadow.blend_quantiles(a, other, 0.5)


def test_the_seed_is_the_blend_of_the_two_inputs_seeds(tmp_path: Path) -> None:
    d = tmp_path / shadow.SHADOW_MODEL_DIR
    d.mkdir()
    a = _hist(["2025-01-01", "2025-01-02"], [[100, 200, 300], [10, 20, 30]])
    c = _hist(["2025-01-01", "2025-01-02"], [[300, 400, 500], [30, 40, 50]])
    a.to_parquet(d / "eol_points_seed.parquet")
    c.to_parquet(d / "eol_chronos_c9_seed.parquet")
    got = shadow.shadow_seed(NAME, tmp_path)
    assert got[["q0.1", "q0.5", "q0.9"]].to_numpy().tolist() == [
        [200.0, 300.0, 400.0],
        [20.0, 30.0, 40.0],
    ]


def _a_log(ws: dict, *, hours: int = 24, late: bool = False) -> Path:
    """A stand-in for the day's locked ne_points log (the served recipe's rows)."""
    tt = pd.date_range(DAY + pd.Timedelta(days=1), periods=24, freq="h", tz=TZ)
    clock = (
        pd.Timestamp("2030-01-01", tz="UTC") if late else pd.Timestamp(DAY, tz="UTC")
    )
    log = pd.DataFrame(
        {
            "issue_date": DAY,
            "issued_at": clock,
            "tech": "eol",
            "hour": range(24),
            "target_time": tt,
            "q10": 1000.0,
            "q50": 2000.0 + np.arange(24),
            "q90": 3000.0,
            "raw_q10": 1000.0 + np.arange(24),
            "raw_q90": 3000.0 + np.arange(24),
        }
    ).iloc[:hours]
    path = shadow.shadow_path(DAY, "ne_points", ws["out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(path)
    return path


def _both(ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """C9 with its fake child (test_shadow_chronos) and the blend after it; the blend's
    two input seeds = production's eol seed (as the C9 fixture does for its own)."""
    _fake_model(ws, monkeypatch, tmp_path)
    reg = [
        shadow.Variant(n, "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",))
        for n in ("ne_chronos_c9", NAME)
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: reg)
    target = ws["models"] / shadow.SHADOW_MODEL_DIR / "eol_points_seed.parquet"
    shutil.copy(forecast_daily.calib_seed_path("eol"), target)


def _file(ws: dict, name: str) -> Path:
    return shadow.shadow_path(DAY, name, ws["out"])


def test_the_blend_is_issued_from_the_two_logs_and_replays_bit_for_bit(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _both(workspace, monkeypatch, tmp_path)
    a_path = _a_log(workspace)
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    log = pd.read_parquet(_file(workspace, NAME))
    a = pd.read_parquet(a_path).sort_values("hour")
    c = pd.read_parquet(_file(workspace, "ne_chronos_c9")).sort_values("hour")
    assert len(log) == 24 and (log["tech"] == "eol").all()
    # by hand: the mean of the two raw medians (sorted with the other two quantiles)
    raw = np.sort(
        0.5 * c[["raw_q10", "q50", "raw_q90"]].to_numpy()
        + 0.5 * a[["raw_q10", "q50", "raw_q90"]].to_numpy(),
        axis=1,
    )
    assert np.array_equal(log.sort_values("hour")["q50"].to_numpy(), raw[:, 1])
    assert np.array_equal(log.sort_values("hour")["raw_q10"].to_numpy(), raw[:, 0])
    assert np.array_equal(log.sort_values("hour")["raw_q90"].to_numpy(), raw[:, 2])
    q = log[["q10", "q50", "q90"]].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    from evaluation.protocol import sha256_of

    shas = (sha256_of(a_path), sha256_of(_file(workspace, "ne_chronos_c9")))
    assert (log["model_sha256"] == f"blend:{shas[0][:16]}+{shas[1][:16]}").all()
    exact: dict = {}
    forecast_daily.replay(
        DAY, tmp_path / "r1", log_dir=workspace["out"], models_dir=workspace["models"],
        shadow_exact=exact,
    )  # fmt: skip
    assert exact[NAME] is True


@pytest.mark.parametrize(
    "case", ["no_a", "late_a", "short_a", "nan_a", "nan_a_q90", "nat_a"]
)
def test_a_bad_input_means_no_blend_and_nothing_else_moves(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
) -> None:
    _both(workspace, monkeypatch, tmp_path)
    if case == "late_a":
        _a_log(workspace, late=True)
    elif case == "short_a":
        _a_log(workspace, hours=23)
    elif case == "nat_a":  # one row with no clock: max() skips it, the guard must not
        path = _a_log(workspace)
        a = pd.read_parquet(path)
        a.loc[5, "issued_at"] = pd.NaT
        path.unlink()
        a.to_parquet(path)
    elif case.startswith("nan_a"):  # a NaN raw quantile must not be sorted away
        path = _a_log(workspace)
        a = pd.read_parquet(path)
        a.loc[5, "q50" if case == "nan_a" else "raw_q90"] = np.nan
        path.unlink()
        a.to_parquet(path)
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    assert not _file(workspace, NAME).exists()
    prod = pd.read_parquet(forecast_daily.forecast_path(DAY, workspace["out"]))
    c9 = pd.read_parquet(_file(workspace, "ne_chronos_c9"))
    # the same day without the blend in the registry: production and C9 bit for bit
    other = tmp_path / "other"
    shutil.copytree(
        workspace["out"], other, ignore=shutil.ignore_patterns(f"D+1_{DAY:%Y-%m-%d}*")
    )
    only = [
        shadow.Variant(
            "ne_chronos_c9", "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: only)
    forecast_daily.run(DAY, other, models_dir=workspace["models"])
    prod2 = pd.read_parquet(forecast_daily.forecast_path(DAY, other))
    c92 = pd.read_parquet(shadow.shadow_path(DAY, "ne_chronos_c9", other))
    keep = [c for c in prod.columns if c != "issued_at"]
    pd.testing.assert_frame_equal(prod[keep], prod2[keep], check_exact=True)
    keep = [c for c in c9.columns if c != "issued_at"]
    pd.testing.assert_frame_equal(c9[keep], c92[keep], check_exact=True)
    assert sc.NAME == "ne_chronos_c9"


def test_no_c9_log_means_no_blend_and_production_is_issued(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The likeliest bad day: the Chronos child did not issue (weights, packages)."""
    _both(workspace, monkeypatch, tmp_path)
    _a_log(workspace)
    only = [
        shadow.Variant(NAME, "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",))
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: only)
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    assert not _file(workspace, "ne_chronos_c9").exists()
    assert not _file(workspace, NAME).exists()
    assert forecast_daily.forecast_path(DAY, workspace["out"]).exists()


def test_a_nat_clock_is_refused_before_any_input_is_read() -> None:
    prod = pd.DataFrame({"hour": [0], "issued_at": [pd.NaT]})
    with pytest.raises(RuntimeError, match="clock"):
        shadow.issue_ne_c9_a_blend(
            "eol", DAY, prod, None, None, 1.0, None, pd.DataFrame(),
            shadow_root=Path("/nonexistent"),
        )  # fmt: skip


def test_the_scoreboard_rebuilds_exactly_what_the_emission_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H134's deviation: the scoreboard rebuilds the blend from its seed plus its own
    logs; issued day by day with the emission function, every delivered interval must
    come back to the last digit."""
    from test_shadow import _score, _world

    w = _world(
        tmp_path, monkeypatch, days=12, better=True, names=(*shadow.BLEND_INPUTS, NAME)
    )
    root, gen = w["root"], w["gen"]["eol"]
    shadow_models = w["models"] / shadow.SHADOW_MODEL_DIR
    for seed in ("eol_points_seed", "eol_chronos_c9_seed"):
        shutil.copyfile(
            shadow_models / "eol_aifs_seed.parquet", shadow_models / f"{seed}.parquet"
        )
    c9_seed = shadow_models / "eol_chronos_c9_seed.parquet"
    shifted = pd.read_parquet(c9_seed)
    shifted[["q0.1", "q0.5", "q0.9"]] += 3.0  # the two seeds differ too
    shifted.to_parquet(c9_seed)
    for path in sorted((root / "shadow" / "ne_chronos_c9").glob("D+1_*.parquet")):
        c = pd.read_parquet(path)  # C9 differs from A: the blend is not one of them
        c[["q10", "q50", "q90", "raw_q10", "raw_q90"]] += 3.0
        c.to_parquet(path)
    for path in sorted(root.glob("D+1_*.parquet")):
        day = pd.Timestamp(path.stem.removeprefix("D+1_"))
        prod = pd.read_parquet(path)
        rows = shadow.issue_ne_c9_a_blend(
            "eol", day, prod, None, gen, 25000.0, None,
            shadow._own_logs(root / "shadow" / NAME, day),
            models_dir=w["models"], shadow_root=root,
        )  # fmt: skip
        target = shadow.shadow_path(day, NAME, root)
        target.unlink()
        rows.to_parquet(target)
    w["registry"] = [
        shadow.Variant(NAME, "ne", "t", pd.Timestamp("2026-01-01"), "active", ("eol",))
    ]
    cell = _score(w)["cells"][(NAME, "eol")]
    assert cell["n_days"] == 12
    assert cell["check_var_mw"] < 1e-6


def test_a_backfill_of_c9_and_the_blend_under_one_stamp_issues_both(
    workspace: dict,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The replay/backfill clock is the stamp passed in (``issued_at``), the same for C9
    and the blend: the blend's input is not "late" (the review's mutant M3)."""
    _both(workspace, monkeypatch, tmp_path)
    reg = shadow.load_registry()
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    _a_log(workspace)
    forecast_daily.run(DAY, workspace["out"], models_dir=workspace["models"])
    assert not _file(workspace, "ne_chronos_c9").exists()
    stamp = pd.Timestamp("2031-01-01", tz="UTC")
    shadow.backfill(
        workspace["out"], models_dir=workspace["models"], now=stamp, registry=reg
    )
    log = pd.read_parquet(_file(workspace, NAME))
    assert (pd.to_datetime(log["issued_at"]) == stamp).all()
