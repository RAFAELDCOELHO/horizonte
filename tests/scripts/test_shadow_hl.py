# ruff: noqa: F811
"""ne_bias_hl (docs/results/ne_bias_hl.md, H60): the NE WIND median bias estimated per
(hour block x forecast-level class) over a 60-day window, shrunk to the global bias.

Pins: the corrector (cells, shrinkage, window edges, no leakage, same function on a
prefix), the frozen constants, the registry/`versus` plumbing, the scoreboard cell
against ``ne_bias`` and, end to end, the promises of every shadow: production untouched
bit for bit, write-once, exact replay."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import forecast_daily
import numpy as np
import pandas as pd
import pytest
import shadow
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    CAPACITY,
    DAY,
    trained,
    workspace,
)
from test_shadow import (
    NAME as BIAS,
)
from test_shadow import (
    REAL_REGISTRY,
    _hand_world,
    _same_bits,
    _score,
    _world,
    assert_write_once,
    drop_production_log,
)

from evaluation.protocol import load_protocol

HL = "ne_bias_hl"
REPO = Path(__file__).parents[2]
DOC = REPO / "docs" / "results" / "ne_bias_hl.md"
CUTS = (100.0, 200.0)
START = pd.Timestamp("2026-01-01")


@pytest.fixture(autouse=True)
def _registry_with_the_hl_shadow(monkeypatch: pytest.MonkeyPatch) -> None:
    """The NE fixtures issue on 2026-01-10; the real variant starts on 2026-10-19."""
    started = [shadow.Variant(HL, "ne", "test", START, "active", ("eol",), "crps")]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)


# --------------------------------------------------------------------------- #
# The corrector
# --------------------------------------------------------------------------- #


def _preds(days: int, err=lambda d, h: 0.0, q50=lambda d, h: 50.0) -> pd.DataFrame:  # noqa: ANN001
    """``days`` issue days x 24 hours; ``y`` is ``q0.5 + err(day, hour)``."""
    issue = pd.date_range("2026-01-01", periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    d = np.repeat(np.arange(days), 24)
    h = rows["hour"].to_numpy()
    mid = np.array([q50(i, j) for i, j in zip(d, h, strict=True)], dtype=float)
    rows["q0.1"], rows["q0.5"], rows["q0.9"] = mid - 10.0, mid, mid + 10.0
    rows["y"] = mid + np.array(
        [err(i, j) for i, j in zip(d, h, strict=True)], dtype=float
    )
    return rows


def _hl(preds: pd.DataFrame, **kw) -> pd.DataFrame:  # noqa: ANN003
    kw.setdefault("cuts", CUTS)
    kw.setdefault("beta", 1.0)
    return shadow.hl_bias_correct(preds, 1000.0, **kw)


def _shift(out: pd.DataFrame, day: int, hour: int) -> float:
    row = out[
        (out["issue_date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=day))
        & (out["hour"] == hour)
    ]
    return float(row["q0.5"].iloc[0] - 50.0)


def test_a_uniform_error_shifts_every_cell_by_beta_times_it() -> None:
    p = _preds(20, err=lambda d, h: 10.0)
    for beta in (0.5, 1.0):
        out = _hl(p, k=5, beta=beta)
        assert _shift(out, 10, 3) == pytest.approx(10.0 * beta)
        assert _shift(out, 10, 20) == pytest.approx(10.0 * beta)
    # day 0 and 1 have no observed error yet (the first usable day is D-2)
    assert _shift(out, 0, 3) == 0.0 and _shift(out, 1, 3) == 0.0
    assert _shift(out, 2, 3) == pytest.approx(10.0)


def test_each_cell_is_shrunk_to_the_global_bias_of_the_window() -> None:
    """Error +20 only in the 06-11 block: its cell is (S + lam m_g) / (N + lam) with
    N = 360 hours, S = 7200, m_g = 5; a block with error 0 gets
    (0 + lam m_g) / (N + lam); the empty level classes fall back to the global bias."""
    p = _preds(70, err=lambda d, h: 20.0 if 6 <= h <= 11 else 0.0)
    out = _hl(p, k=60, lam=48.0)
    lam, n, m_g = 48.0, 360.0, 5.0
    assert _shift(out, 69, 7) == pytest.approx((20.0 * n + lam * m_g) / (n + lam))
    assert _shift(out, 69, 2) == pytest.approx((lam * m_g) / (n + lam))
    assert _shift(out, 69, 20) == pytest.approx((lam * m_g) / (n + lam))
    # a row issued at another level (class 1, no history there) takes the global bias
    q = _preds(70, err=lambda d, h: 20.0 if 6 <= h <= 11 else 0.0)
    row = (q["issue_date"] == q["issue_date"].max()) & (q["hour"] == 7)
    q.loc[row, ["q0.1", "q0.5", "q0.9"]] = (140.0, 150.0, 160.0)
    got = _hl(q, k=60, lam=48.0)
    last = got[(got["issue_date"] == got["issue_date"].max()) & (got["hour"] == 7)]
    assert last["q0.5"].iloc[0] - 150.0 == pytest.approx(m_g)


def test_the_level_class_is_the_raw_median_of_each_row_against_the_cuts() -> None:
    """Low-level rows are biased +30, high-level rows 0: the shift follows the class of
    the row being corrected (today's raw q0.5), not of its neighbours."""
    low = lambda d, h: 50.0 if d % 2 == 0 else 250.0  # noqa: E731
    p = _preds(40, q50=low, err=lambda d, h: 30.0 if d % 2 == 0 else 0.0)
    out = _hl(p, k=20, lam=1.0, beta=1.0)
    even = out[out["issue_date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=30)]
    odd = out[out["issue_date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=31)]
    assert (even["q0.5"] - 50.0).mean() > 25.0  # class 0: the +30 cell
    assert (odd["q0.5"] - 250.0).abs().max() < 5.0  # class 2: the 0 cell


def test_block_edges_are_the_hours_5_6_11_12_17_18() -> None:
    p = _preds(70, err=lambda d, h: 30.0 if 6 <= h <= 11 else 0.0)
    out = _hl(p, k=60, lam=1e-9)  # no shrinkage: the cells speak for themselves
    assert _shift(out, 69, 5) == pytest.approx(0.0, abs=1e-6)
    assert _shift(out, 69, 6) == pytest.approx(30.0, abs=1e-6)
    assert _shift(out, 69, 11) == pytest.approx(30.0, abs=1e-6)
    assert _shift(out, 69, 12) == pytest.approx(0.0, abs=1e-6)


def test_window_is_days_d_minus_2_to_d_minus_k_minus_1() -> None:
    """With k = 3, day D reads the errors of the issue days D-2, D-3, D-4 (the ONS
    cut-off: the target of D-1 ends at D-1 23 h) and nothing older or newer."""
    day = 12
    for src, used in (
        (day - 5, False),
        (day - 4, True),
        (day - 2, True),
        (day - 1, False),
        (day, False),
    ):
        p = _preds(20, err=lambda d, h, s=src: 100.0 if d == s else 0.0)
        shift = _shift(_hl(p, k=3), day, 9)
        assert (shift > 1.0) is used, (src, shift)


def test_nothing_after_d_minus_2_leaks_into_the_shift_of_d() -> None:
    p = _preds(30, err=lambda d, h: 7.0)
    day = 25
    last = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
    for mutate in (np.nan, 1e6):
        q = p.copy()
        q.loc[q["issue_date"] >= last - pd.Timedelta(days=1), "y"] = mutate
        a = _hl(p, k=10)
        b = _hl(q, k=10)
        da, db = a[a["issue_date"] == last], b[b["issue_date"] == last]
        assert (da["q0.5"].to_numpy() == db["q0.5"].to_numpy()).all()


def test_the_same_function_gives_the_same_bits_on_a_prefix_of_the_series() -> None:
    """The daily issue (history + today) and the backtest (the whole series) are one
    function: the first n days are identical with or without what comes later."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 20, (40, 24))
    p = _preds(40, err=lambda d, h: float(noise[d, h]) + 5.0 * (h // 6))
    full = _hl(p, k=15, beta=0.75)
    cut = p[p["issue_date"] < pd.Timestamp("2026-01-01") + pd.Timedelta(days=25)]
    short = _hl(cut, k=15, beta=0.75)
    pd.testing.assert_frame_equal(short, full.loc[short.index], check_exact=True)


def test_with_the_ne_bias_settings_it_is_recent_bias_correct() -> None:
    """14 days, one cell per hour, no shrinkage, beta 0.5: the plants' recipe, so the
    cell machinery (prefix sums, window, calendar days) is the proven one."""
    from models.d1 import recent_bias_correct

    rng = np.random.default_rng(5)
    noise = rng.normal(0, 20, (60, 24))
    p = _preds(
        60,
        err=lambda d, h: float(noise[d, h]) + 4.0 * (h // 3),
        q50=lambda d, h: 40.0 + h,
    )
    ref = recent_bias_correct(p, 1000.0, k=14, beta=0.5, mode="hour")
    got = shadow.hl_bias_correct(
        p, 1000.0, k=14, beta=0.5, block=1, lam=1e-12, cuts=(1e18,)
    )
    cols = ["q0.1", "q0.5", "q0.9"]
    assert np.abs(ref[cols].to_numpy() - got[cols].to_numpy()).max() < 1e-6


def test_unobserved_hours_are_skipped_and_never_filled() -> None:
    p = _preds(20, err=lambda d, h: 10.0)
    p.loc[p["hour"].between(6, 11), "y"] = np.nan  # the whole 06-11 block is a hole
    out = _hl(p, k=5, lam=1e-9)
    # the hole is skipped (not read as a zero error, which would give a global of 7.5);
    # its cell is empty, so it takes the global bias of what was observed
    assert _shift(out, 10, 8) == pytest.approx(10.0)
    assert _shift(out, 10, 20) == pytest.approx(10.0)
    none = p.assign(y=np.nan)
    assert (_hl(none, k=5)["q0.5"] == 50.0).all()  # no observation at all: untouched


def test_quantiles_stay_in_the_plant_range_and_ordered() -> None:
    up = _hl(_preds(20, err=lambda d, h: 5000.0), k=5)  # shift beyond the capacity
    assert (up[["q0.1", "q0.5", "q0.9"]] <= 1000.0).all().all()
    down = _hl(_preds(20, err=lambda d, h: -5000.0), k=5)
    assert (down[["q0.1", "q0.5", "q0.9"]] >= 0.0).all().all()
    for out in (up, down, _hl(_preds(20, err=lambda d, h: 3.0), k=5)):
        assert (out["q0.1"] <= out["q0.5"]).all() and (out["q0.5"] <= out["q0.9"]).all()


def test_the_result_keeps_the_callers_index_and_is_sorted() -> None:
    p = _preds(10, err=lambda d, h: 2.0).sample(frac=1.0, random_state=1)
    out = _hl(p, k=5)
    assert set(out.index) == set(p.index)
    assert out[["issue_date", "hour"]].apply(tuple, axis=1).is_monotonic_increasing


# --------------------------------------------------------------------------- #
# Frozen constants, registry, doc
# --------------------------------------------------------------------------- #


def test_the_constants_are_the_pre_registered_ones() -> None:
    cfg = shadow.NE_BIAS_HL
    assert cfg["k"] == 60 and cfg["lam"] == 48.0 and cfg["block"] == 6
    assert cfg["beta"] in (0.25, 0.5, 0.75, 1.0)  # the grid of the training
    c1, c2 = cfg["cuts"]
    assert 0 < c1 < c2 and c1 == int(c1) and c2 == int(c2)  # integer MW, ordered
    assert cfg["k"] == shadow.CONFORMAL_WINDOW  # a priori: production's window


def test_the_real_registry_declares_ne_bias_hl_against_ne_bias() -> None:
    variants = {v.name: v for v in REAL_REGISTRY()}
    v = variants[HL]
    assert (v.scope, v.status, v.techs, v.primary) == ("ne", "active", ("eol",), "crps")
    assert v.start == pd.Timestamp("2026-10-19")
    assert v.versus == BIAS and variants[BIAS].versus is None
    assert "docs/results/ne_bias_hl.md" in v.description
    assert HL in shadow.BUILDERS and HL in shadow.RECIPES


def test_versus_is_parsed_and_must_name_a_declared_ne_variant(tmp_path: Path) -> None:
    both = (
        '[[variant]]\nname = "a"\nscope = "ne"\ndescription = "d"\n'
        'start = "2026-10-19"\n'
        'status = "active"\n[[variant]]\nname = "b"\nscope = "ne"\ndescription = "d"\n'
        'start = "2026-10-19"\nstatus = "active"\nversus = "a"\n'
    )
    path = tmp_path / "ok.toml"
    path.write_text(both)
    ok = {v.name: v.versus for v in REAL_REGISTRY(path)}
    assert ok == {"a": None, "b": "a"}
    for bad in (
        both.replace('versus = "a"', 'versus = "zzz"'),
        both.replace('versus = "a"', 'versus = "b"'),
    ):
        path.write_text(bad)
        with pytest.raises(shadow.RegistryError, match="versus"):
            REAL_REGISTRY(path)
    path.write_text(
        both.replace('name = "a"\nscope = "ne"', 'name = "a"\nscope = "plants"')
    )
    with pytest.raises(shadow.RegistryError, match="versus"):
        REAL_REGISTRY(path)


def test_the_pre_registration_hash_matches_the_frozen_text() -> None:
    """The sha256 of the "Pré-registro" section is recorded in the "Resultado" section;
    editing the frozen text breaks this test on purpose."""
    text = DOC.read_text(encoding="utf-8")
    a = text.index("## Pré-registro")
    b = text.find("## Resultado")
    section = text[a : b if b >= 0 else len(text)].rstrip()
    digest = hashlib.sha256(section.encode("utf-8")).hexdigest()
    assert b >= 0, "the Resultado section (with the sha) is missing"
    assert digest in text[b:], digest


def test_the_doc_records_the_frozen_parameters() -> None:
    text = DOC.read_text(encoding="utf-8")
    cfg = shadow.NE_BIAS_HL
    c1, c2 = (int(c) for c in cfg["cuts"])
    assert f"c1 = {c1}" in text and f"c2 = {c2}" in text
    assert re.search(rf"β\\?\* = {cfg['beta']:g}".replace(".", r"[.,]"), text), cfg[
        "beta"
    ]


# --------------------------------------------------------------------------- #
# The issuer, in a hand-made world
# --------------------------------------------------------------------------- #


def test_issue_shifts_the_quantiles_with_the_cell_bias_and_recalibrates() -> None:
    w = _hand_world(days=70)  # y = 60 everywhere, the raw median is 50: error +10
    out = shadow.issue_ne_bias_hl(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        w["gen"],
        1000.0,
        w["history"],
        pd.DataFrame(),
    )
    beta = shadow.NE_BIAS_HL["beta"]
    assert out["q50"].to_numpy() == pytest.approx(50.0 + beta * 10.0)
    assert out["raw_q10"].to_numpy() == pytest.approx(40.0 + beta * 10.0)
    assert out["raw_q90"].to_numpy() == pytest.approx(60.0 + beta * 10.0)
    assert (out["variant"] == HL).all()
    assert list(out.columns) == [*w["prod"].columns, "variant"]
    assert np.isfinite(out[["q10", "q50", "q90"]].to_numpy()).all()
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()


def test_issue_with_no_observed_error_leaves_the_model_alone() -> None:
    w = _hand_world(days=70)
    truth = w["gen"] * 0 + 50.0
    out = shadow.issue_ne_bias_hl(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        truth,
        1000.0,
        w["history"],
        pd.DataFrame(),
    )
    assert out["q50"].to_numpy() == pytest.approx(50.0)


def test_ne_bias_is_unchanged_by_the_refactor() -> None:
    """ne_bias still shifts by beta 0.5 x the recent per-hour error (the old test, here
    pinned against the shared issuer)."""
    w = _hand_world()
    out = shadow.issue_ne_bias(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        w["gen"],
        1000.0,
        w["history"],
        pd.DataFrame(),
    )
    assert out["q50"].to_numpy() == pytest.approx(55.0)


# --------------------------------------------------------------------------- #
# The scoreboard: the cell against production and the cell against ne_bias
# --------------------------------------------------------------------------- #


def _variants() -> list[shadow.Variant]:
    bias = shadow.Variant(BIAS, "ne", "t", START, "active", ("sol", "eol"))
    hl = shadow.Variant(HL, "ne", "t", START, "active", ("eol",), "crps", BIAS)
    return [bias, hl]


def test_scoreboard_adds_the_versus_cell_to_the_holm_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=(BIAS, HL))
    w["registry"] = _variants()
    res = _score(w, techs=("sol", "eol"))
    versus = f"{HL} vs {BIAS}"
    assert list(res["cells"]) == [
        (BIAS, "sol"),
        (BIAS, "eol"),
        (HL, "eol"),
        (versus, "eol"),
    ]
    assert {c["family"] for c in res["cells"].values()} == {4}
    assert res["cells"][(HL, "eol")]["n_days"] == 12
    assert res["cells"][(versus, "eol")]["n_days"] == 12
    assert res["cells"][(versus, "eol")]["primary"] == "crps"
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert f"| `{versus}` | NE eólica | 12 |" in text and "p Holm (m=4)" in text


def test_versus_cell_is_zero_when_both_sides_are_the_same_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two shadows with byte-identical logs, same recipe family: no difference in the
    median (the cell compares the two logs, not production)."""
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=(BIAS, HL))
    w["registry"] = _variants()
    cell = _score(w)["cells"][(f"{HL} vs {BIAS}", "eol")]
    # same logged median on both sides: the RMSE of the two q50 columns is the same
    assert cell["rmse_prod"] == pytest.approx(cell["rmse_var"], rel=1e-12)
    assert cell["rmse_d_pct"] == pytest.approx(0.0, abs=1e-9)


def test_the_scoreboard_reports_a_dm_on_the_squared_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, monkeypatch, days=25, better=True, names=(HL,))
    w["registry"] = [shadow.Variant(HL, "ne", "t", START, "active", ("eol",))]
    cell = _score(w)["cells"][(HL, "eol")]
    assert cell["dm_mse"] is not None and 0.0 <= cell["dm_mse"]["p"] <= 1.0
    text = shadow.render(_score(w), load_protocol(), today="2026-11-10")
    assert "p (MSE)" in text


# --------------------------------------------------------------------------- #
# End to end: production untouched, write-once, exact replay
# --------------------------------------------------------------------------- #


def _log(ws: dict) -> Path:
    return ws["out"] / "shadow" / HL / f"D+1_{DAY:%Y-%m-%d}.parquet"


def _run(ws: dict) -> pd.DataFrame:
    return forecast_daily.run(DAY, ws["out"], models_dir=ws["models"])


def test_one_run_issues_production_and_the_wind_shadow(workspace: dict) -> None:
    prod = _run(workspace)
    logged = pd.read_parquet(_log(workspace))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == HL).all() and (logged["tech"] == "eol").all()
    assert len(logged) == 24  # the wind only
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "inputs_sha256", "model_sha256", "issued_at"):
        assert logged[col].equals(eol[col])
    assert not logged["q50"].equals(eol["q50"])  # a different median
    assert (logged["q10"] >= 0).all() and (logged["q90"] <= CAPACITY["EOL"]).all()
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()


def test_the_log_is_write_once(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _log(workspace),
        HL,
        lambda i: _run(workspace),
        lambda: drop_production_log(workspace),
    )


def test_production_is_bit_for_bit_the_same_with_and_without_the_shadow(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    with_shadow = _run(workspace)
    shutil.rmtree(workspace["out"])
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    without = _run(workspace)
    assert not _log(workspace).exists()
    assert _same_bits(with_shadow, without)


def test_a_failing_ne_bias_hl_never_touches_production(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    reference = _run(workspace)
    shutil.rmtree(workspace["out"])

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("injected shadow failure")

    monkeypatch.setitem(shadow.BUILDERS, HL, boom)
    prod = _run(workspace)
    assert _same_bits(prod, reference)
    assert not _log(workspace).exists()
    assert "::warning::" in capsys.readouterr().out


def test_the_shadow_replays_bit_for_bit_and_a_tampered_log_fails(
    workspace: dict, tmp_path: Path
) -> None:
    _run(workspace)
    logged = pd.read_parquet(_log(workspace))
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"],
        models_dir=workspace["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == {HL: True}
    again = pd.read_parquet(tmp_path / "replay" / "shadow" / HL / _log(workspace).name)
    pd.testing.assert_frame_equal(again, logged, check_exact=True)
    bad = logged.copy()
    bad.loc[0, "q50"] += 1.0
    bad.to_parquet(_log(workspace))
    exact = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay2",
        log_dir=workspace["out"],
        models_dir=workspace["models"],
        shadow_exact=exact,
    )
    assert exact == {HL: False}
