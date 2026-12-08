"""H82a (docs/results/ne_wind_combo.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número"),
for each of the two sources (IFS ENS of H76, ONS plan of H81) and for the join.

1. right run (H76): the 12 columns of issue day D come only from the 00 UTC run of D and
   its leads 27..51 h; an absent run is NaN and never borrows another;
2. member by member (H76) is the source's own test (``test_ne_ifs_ens.py``); here it is
   the same code: the 12 columns are the source's, imported, not rewritten (test 7);
3. right plan (H81): ``dat_programacao`` = D in the content of the file read for D (the
   live copy: the ``source`` header), any other content is NaN;
4. alignment and arithmetic (H81): hour h of D+1 from patamares 2h+1 and 2h+2, positive
   part per point and patamar, a pair with a missing side out of both sums, the 1 % floor;
5. poisoning the future of both sources at once, zero tolerance: the realised after the
   production cut, every NWP and IFS ENS run of issue days after D and every plan of
   ``dat_programacao`` >= D+1 (history and live copy) leave the 16 columns and EV's
   quantiles (raw, interval, dense grid) of every issue day <= D identical; poisoning
   the IFS ENS from D-2, and separately the plan of D, changes them (not empty);
6. permanent red controls, one per source: a version that reads the 00 UTC run of D+1 and
   one that reads the plan of D+1 are each caught by 5;
7. join: the 16 columns are the 12 of E and the 4 of V built by the sources' own code, no
   name collision, no row lost or duplicated, and the EVp permutation is one for the 16
   columns and the 24 hours (a version that permutes each source apart fails);
8. the models never see the scored month, and production stays intact: P is
   ``operational_d1.walk_forward`` bit for bit and the study leaves its inputs as they
   were.

Synthetic world only; the real run reads the local caches.
"""

# ruff: noqa: E501

from __future__ import annotations

import dataclasses
import gzip
import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import pytest
from archive_ons_forecast import META_KEYS, write_day

from data.contracts import FORTALEZA_TZ
from data.operational import build_d1_frame, obs_cutoff
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_ifs_ens  # noqa: E402
import ne_wind_combo as ex  # noqa: E402
import plan_cut_state  # noqa: E402

D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
DAY = pd.Timedelta(days=1)
FIRST_FILE, LAST_FILE = pd.Timestamp("2024-02-25"), pd.Timestamp("2025-01-12")
# point -> MW at 100 % (E1/E2 are the NE wind, the others the rest of the SIN)
POINTS = {"E1": 120.0, "E2": 80.0, "S1": 60.0, "N1": 90.0, "N2": 70.0}
NWP = ["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]
MEMBERS = 6


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


# --------------------------------------------------------------------------- #
# Synthetic plans and files (formats of the consolidated history and the live copy)
# --------------------------------------------------------------------------- #


def _retention() -> pd.Series:
    days = pd.date_range("2024-02-01", "2025-01-15")
    return pd.Series(np.random.default_rng(6).uniform(0.4, 1.0, len(days)), index=days)


def _plan(day: pd.Timestamp, r: float) -> pd.DataFrame:
    rows = []
    shape = 1.0 + 0.3 * np.sin(2 * np.pi * np.arange(48) / 48)
    for cod, mw in POINTS.items():
        keep = min(1.0, r + 0.25) if cod.startswith("N") else r
        prev = np.round(mw * shape, 2)
        rows.append(
            pd.DataFrame(
                {
                    "dat_programacao": int(f"{day:%Y%m%d}"),
                    "num_patamar": np.arange(1, 49),
                    "cod_usinapdp": cod.ljust(12),
                    "nom_usinapdp": cod,
                    "val_previsao": prev,
                    "val_programado": np.round(prev * keep, 2),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _write_hist(path: Path, plan: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(plan.to_csv(sep=";", index=False).encode()))


def _write_live(path: Path, plan: pd.DataFrame, day: pd.Timestamp) -> None:
    wide = plan.assign(cod=plan["cod_usinapdp"].str.strip())
    wide = wide[["cod", "nom_usinapdp"]].drop_duplicates("cod").set_index("cod")
    for prefix, col in (("prev", "val_previsao"), ("prog", "val_programado")):
        tab = plan.assign(cod=plan["cod_usinapdp"].str.strip()).pivot(
            index="cod", columns="num_patamar", values=col
        )
        tab.columns = [f"{prefix}_{k:02d}" for k in tab.columns]
        wide = wide.join(tab)
    wide = wide.rename_axis("cod_usinapdp").reset_index()
    meta = dict.fromkeys(META_KEYS, "x")
    meta["source"] = f"https://example.test/PROGRAMACAO_X_PREVISAO_{day:%Y_%m_%d}.csv"
    write_day(path, wide, meta)


def _poison(plan: pd.DataFrame) -> pd.DataFrame:
    out = plan.copy()
    out["val_previsao"] = out["val_previsao"] * 3 + 100.0
    out["val_programado"] = out["val_programado"] * 0.1
    return out


def _make_dirs(root: Path, poison_from: pd.Timestamp | None) -> tuple[Path, Path]:
    hist, live = root / "xprev", root / "live"
    ret = _retention()
    for day in pd.date_range(FIRST_FILE, LAST_FILE):
        plan = _plan(day, float(ret[day]))
        if poison_from is not None and day >= poison_from:
            plan = _poison(plan)
        _write_hist(hist / f"{day:%Y_%m_%d}.csv.gz", plan)
        _write_live(live / f"{day:%Y-%m-%d}.csv.xz", plan, day)
    return hist, live


@pytest.fixture(scope="module")
def dirs(tmp_path_factory) -> dict:  # noqa: ANN001
    """base / plans >= D+1 poisoned / plans >= D poisoned (the plan of D too)."""
    root = tmp_path_factory.mktemp("plans")
    return {
        name: _make_dirs(root / name, start)
        for name, start in (("base", None), ("late", D + DAY), ("early", D))
    }


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch, dirs: dict):  # noqa: ANN001, ANN201
    def pick(name: str) -> None:
        monkeypatch.setattr(plan_cut_state, "HIST_DIR", dirs[name][0])
        monkeypatch.setattr(plan_cut_state, "LIVE_DIR", dirs[name][1])

    pick("base")
    return pick


# --------------------------------------------------------------------------- #
# Synthetic production-like world: wind generation hit by the planned retention,
# production frame, IFS ENS around the true wind
# --------------------------------------------------------------------------- #


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_localize(
        FORTALEZA_TZ
    )


def _base(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = _hours("2023-03-01", "2025-01-12")
    days = idx.normalize()
    daily = pd.Series(rng.uniform(4, 12, len(days.unique())), index=days.unique())
    wind = daily.reindex(days).to_numpy() + 1.5 * np.sin(
        2 * np.pi * idx.hour.to_numpy() / 24
    )
    wind = pd.Series(wind + 0.5 * rng.normal(size=len(idx)), index=idx)
    kept = (
        _retention()
        .reindex(pd.DatetimeIndex(days.tz_localize(None)) - DAY)
        .fillna(1.0)
        .to_numpy()
    )
    y = pd.Series(np.clip(wind.to_numpy(), 0, None) ** 2 * 60.0 * kept, index=idx)
    cs = pd.Series(
        np.clip(np.sin(np.pi * (idx.hour.to_numpy() - 5.5) / 13), 0, None) * 1000,
        index=idx,
    )
    oni = pd.Series(0.3, index=pd.date_range("2022-01-31", "2026-01-31", freq="ME"))
    return {"y": y, "wind": wind, "cs": cs, "oni": oni}


def _ensemble(b: dict, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    inits = pd.date_range("2024-04-01", "2025-01-12", freq="D")
    leads = np.arange(24, 55, 3)
    grid = pd.MultiIndex.from_product(
        [inits, list(ne_ifs_ens.SITES), leads, range(MEMBERS)],
        names=["init_time", "site", "lead_h", "member"],
    ).to_frame(index=False)
    valid = (
        (grid["init_time"] + pd.to_timedelta(grid["lead_h"], "h"))
        .dt.tz_localize("UTC")
        .dt.tz_convert(FORTALEZA_TZ)
        .dt.floor("h")
    )
    true = b["wind"].reindex(pd.DatetimeIndex(valid)).to_numpy()
    true = np.where(np.isfinite(true), true, 8.0)
    speed = np.clip(true + rng.normal(scale=1.5, size=len(grid)), 0.1, None)
    angle = rng.uniform(0, 2 * np.pi, len(grid))
    grid["u"] = (speed * np.cos(angle)).astype("float32")
    grid["v"] = (speed * np.sin(angle)).astype("float32")
    return grid


def _world(
    b: dict,
    *,
    y_from: pd.Timestamp | None = None,
    nwp_from: pd.Timestamp | None = None,
    ens_from: pd.Timestamp | None = None,
) -> ex.World:
    """The production-like frame (``build_d1_frame``), NWP known at issue, the IFS ENS.
    ``y_from``: the realised after the production cut of that day is corrupted;
    ``nwp_from``: the NWP of issue days after it; ``ens_from``: the runs initialised
    after it."""
    y = b["y"].copy()
    if y_from is not None:
        y[y.index > obs_cutoff(y_from)] = 1e5
    days = pd.date_range("2024-03-01", "2025-01-10")
    frame, _ = build_d1_frame(y, days, clearsky=b["cs"], oni=b["oni"])
    true = b["wind"].reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    noise = np.random.default_rng(7).normal(size=(len(frame), 2))
    frame[NWP[0]] = true + 1.0 * noise[:, 0]
    frame[NWP[1]] = true + 1.2 * noise[:, 1]
    if nwp_from is not None:
        frame.loc[(frame["issue_date"] > nwp_from.normalize()).to_numpy(), NWP] = 1e3
    raw = _ensemble(b)
    if ens_from is not None:
        raw.loc[raw["init_time"] > ens_from.normalize(), ["u", "v"]] = np.float32(300.0)
    scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    return ex.World(
        frame=frame,
        feats=[*operational_d1.BASE_FEATURES, *NWP],
        raw=raw,
        capacity=pd.Series(1e5, index=pd.DatetimeIndex(days)),
        series=ex.plan.Serie("ne_eol", frozenset({"E1", "E2"}), scale),
    )


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


@pytest.fixture(scope="module")
def clean(base: dict) -> ex.World:
    return _world(base)


# --------------------------------------------------------------------------- #
# 1. the IFS ENS: the right run and the right leads
# --------------------------------------------------------------------------- #

DAY1 = pd.Timestamp("2024-07-10")


def _ens(world: ex.World, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    w = world if raw is None else dataclasses.replace(world, raw=raw)
    e, _, _ = ex.source_columns(w)
    return e.set_index(["issue_date", "hour"])[ex.ENS_COLS]


def test_ens_columns_come_only_from_the_00utc_run_of_d_and_leads_27_to_51(clean, use):  # noqa: ANN001
    raw = clean.raw
    ref = _ens(clean).loc[DAY1]
    assert ref.notna().all().all() and len(ref) == 24
    # every other run (D+1's included), scaled: nothing moves
    other = raw.copy()
    other.loc[other["init_time"] != DAY1, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_ens(clean, other).loc[DAY1], ref, check_exact=True)
    # D's run outside 27..51 h: nothing moves
    out = raw.copy()
    out.loc[(out["init_time"] == DAY1) & out["lead_h"].isin([24, 54]), ["u", "v"]] *= (
        np.float32(3.0)
    )
    pd.testing.assert_frame_equal(_ens(clean, out).loc[DAY1], ref, check_exact=True)
    # D's run at 27 h moves hours 0..2 (27..30 h), not hour 3
    inn = raw.copy()
    inn.loc[(inn["init_time"] == DAY1) & (inn["lead_h"] == 27), ["u", "v"]] *= (
        np.float32(3.0)
    )
    moved = _ens(clean, inn).loc[DAY1]
    assert [h for h in range(24) if not np.array_equal(moved.loc[h], ref.loc[h])] == [
        0,
        1,
        2,
    ]
    # D's run at 51 h moves only hours 22..23 (48..51 h)
    inn = raw.copy()
    inn.loc[(inn["init_time"] == DAY1) & (inn["lead_h"] == 51), ["u", "v"]] *= (
        np.float32(3.0)
    )
    moved = _ens(clean, inn).loc[DAY1]
    assert [h for h in range(24) if not np.array_equal(moved.loc[h], ref.loc[h])] == [
        22,
        23,
    ]


def test_ens_absent_run_leaves_nan_and_never_borrows_another(clean, use):  # noqa: ANN001
    got = _ens(clean, clean.raw[clean.raw["init_time"] != DAY1])
    assert got.loc[DAY1].isna().all().all()
    assert got.loc[DAY1 + DAY].notna().all().all()
    assert got.loc[DAY1 - DAY].notna().all().all()


# --------------------------------------------------------------------------- #
# 3. the plan of D (H81): the right file
# --------------------------------------------------------------------------- #


def _series() -> dict:
    return {"s": ex.plan.Serie("s", frozenset({"E1", "E2"}), 1000.0)}


def test_plan_read_for_d_has_d_in_its_content(use):  # noqa: ANN001
    for source in ("hist", "live"):
        got = ex.plan.read_plan(D, source)
        assert got is not None and len(got) == len(POINTS) * 48
        cols, has = ex.plan.plan_columns([D], _series(), source)
        assert has[D] and cols["s"][ex.PLAN_COLS].notna().all().all()


def test_plan_file_whose_content_is_not_of_d_is_nan_never_accepted(
    monkeypatch, tmp_path
):  # noqa: ANN001
    hist, live = tmp_path / "xprev", tmp_path / "live"
    ret = _retention()
    nxt, two = D + DAY, D + 2 * DAY
    # the file of D+1 saved under the name of D (content and live header of D+1)
    _write_hist(hist / f"{D:%Y_%m_%d}.csv.gz", _plan(nxt, float(ret[nxt])))
    _write_live(live / f"{D:%Y-%m-%d}.csv.xz", _plan(nxt, float(ret[nxt])), nxt)
    # a file of D+1 with a single row of another day
    mixed = _plan(nxt, 0.5)
    mixed.loc[0, "dat_programacao"] = int(f"{D:%Y%m%d}")
    _write_hist(hist / f"{nxt:%Y_%m_%d}.csv.gz", mixed)
    # D+2: the right file
    _write_hist(hist / f"{two:%Y_%m_%d}.csv.gz", _plan(two, 0.5))
    _write_live(live / f"{two:%Y-%m-%d}.csv.xz", _plan(two, 0.5), two)
    monkeypatch.setattr(plan_cut_state, "HIST_DIR", hist)
    monkeypatch.setattr(plan_cut_state, "LIVE_DIR", live)
    assert ex.plan.read_plan(D, "hist") is None
    assert ex.plan.read_plan(D, "live") is None
    assert ex.plan.read_plan(nxt, "hist") is None
    assert ex.plan.read_plan(two, "hist") is not None
    assert ex.plan.read_plan(two, "live") is not None
    cols, has = ex.plan.plan_columns([D, nxt, two], _series(), "hist")
    got = cols["s"].set_index(["issue_date", "hour"])[ex.PLAN_COLS]
    assert got.loc[D].isna().all().all() and got.loc[nxt].isna().all().all()
    assert got.loc[two].notna().all().all()
    assert list(has) == [False, False, True]


def test_plan_absent_day_leaves_nan_and_never_borrows_another(monkeypatch, tmp_path):  # noqa: ANN001
    hist = tmp_path / "xprev"
    for day in (D - DAY, D + DAY):
        _write_hist(hist / f"{day:%Y_%m_%d}.csv.gz", _plan(day, 0.7))
    monkeypatch.setattr(plan_cut_state, "HIST_DIR", hist)
    cols, has = ex.plan.plan_columns([D - DAY, D, D + DAY], _series(), "hist")
    got = cols["s"].set_index(["issue_date", "hour"])[ex.PLAN_COLS]
    assert got.loc[D].isna().all().all()
    assert got.loc[D - DAY].notna().all().all() and got.loc[D + DAY].notna().all().all()
    assert list(has) == [True, False, True]


# --------------------------------------------------------------------------- #
# 4. alignment and arithmetic of the four plan columns
# --------------------------------------------------------------------------- #

A = frozenset({"A", "B"})
CAPACITY = 100.0


def _grid(prev: float = 100.0, prog: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame(
        [(c, k, prev, prog) for c in ("A", "B", "C") for k in range(1, 49)],
        columns=["cod", "patamar", "prev", "prog"],
    )


def _set(plan: pd.DataFrame, cod: str, patamar: int, prev: float, prog: float) -> None:
    sel = (plan["cod"] == cod) & (plan["patamar"] == patamar)
    plan.loc[sel, ["prev", "prog"]] = (prev, prog)


def _hour7() -> pd.DataFrame:
    """Hour 7 (patamares 15, 16) with a hand-computed answer; its neighbours (14 and 17)
    carry very different values so a shifted hour cannot pass."""
    plan = _grid()
    for k, (a, b, c) in {
        15: ((10, 4), (6, 9), (5, 0)),  # A cut 6, B above plan (0), C cut 5
        16: ((20, 20), (8, 2), (5, np.nan)),  # B cut 6, C: pair with a missing side
        14: ((1000, 0), (1000, 0), (1000, 0)),
        17: ((1000, 0), (1000, 0), (1000, 0)),
    }.items():
        _set(plan, "A", k, *a)
        _set(plan, "B", k, *b)
        _set(plan, "C", k, *c)
    return plan


def _col(plan: pd.DataFrame, hour: int, name: str, cap: float = CAPACITY) -> float:
    return float(ex.plan.day_columns(plan, A, cap)[hour, ex.PLAN_COLS.index(name)])


def test_plan_hour_h_comes_from_patamares_2h_plus_1_and_2h_plus_2():
    # series: sum prev = 10 + 20 + 6 + 8 = 44, sum prog = 4 + 20 + 9 + 2 = 35
    assert _col(_hour7(), 7, "plan_ret_h") == pytest.approx(35 / 44)


def test_plan_positive_part_is_per_point_and_per_patamar():
    # (prev - prog)+ per point and patamar: A15 6, A16 0, B15 0, B16 6, C15 5, C16 dropped
    # -> 17 over sum prev 44 + 5 = 49; on the sum of the hour it would be (49 - 35)+ = 14
    assert _col(_hour7(), 7, "plan_sin_h") == pytest.approx(17 / 49)


def test_plan_a_pair_with_a_missing_side_leaves_both_sums():
    plan = _hour7()
    assert _col(plan, 7, "plan_sin_h") == pytest.approx(17 / 49)  # C16 out of prev too
    _set(plan, "B", 16, 8, np.nan)  # the same pair in the series
    assert _col(plan, 7, "plan_ret_h") == pytest.approx((4 + 20 + 9) / (10 + 20 + 6))
    assert _col(plan, 7, "plan_sin_h") == pytest.approx(11 / 41)


def test_plan_series_hour_under_one_percent_of_capacity_is_nan():
    plan = _grid()
    for k in (5, 6):  # hour 2: the series' sum of prev is 0.4 MW, 1 % of 100 is 1
        for cod in ("A", "B"):
            _set(plan, cod, k, 0.1, 0.1)
    assert np.isnan(_col(plan, 2, "plan_ret_h"))
    assert _col(plan, 2, "plan_ret_h", cap=10.0) == pytest.approx(1.0)  # 0.4 >= 0.1
    assert np.isfinite(_col(plan, 5, "plan_ret_h"))


def test_plan_alignment_through_the_file_to_the_columns_of_the_frame(
    monkeypatch, tmp_path
):  # noqa: ANN001
    """File of D -> read_plan -> plan_columns: hour h of the columns of issue day D comes
    from the patamares 2h+1, 2h+2 of that file (retention changes with the patamar)."""
    plan = _plan(D, 1.0)
    pat = plan["num_patamar"].to_numpy()
    plan["val_programado"] = np.round(plan["val_previsao"] * (0.4 + 0.01 * pat), 4)
    _write_hist(tmp_path / "xprev" / f"{D:%Y_%m_%d}.csv.gz", plan)
    monkeypatch.setattr(plan_cut_state, "HIST_DIR", tmp_path / "xprev")
    cols, _ = ex.plan.plan_columns([D], _series(), "hist")
    got = cols["s"].set_index("hour")["plan_ret_h"]
    ser = plan[plan["cod_usinapdp"].str.strip().isin(["E1", "E2"])]
    for h in (0, 7, 23):
        two = ser[ser["num_patamar"].isin([2 * h + 1, 2 * h + 2])]
        assert got.loc[h] == pytest.approx(
            two["val_programado"].sum() / two["val_previsao"].sum(), abs=1e-6
        )
    assert got.loc[0] != pytest.approx(got.loc[1], abs=1e-3)


# --------------------------------------------------------------------------- #
# 5-6. poisoning the future of both sources at once (zero tolerance), red controls
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> dict[str, bool]:
    """For every issue day <= day: the 12 IFS ENS columns, the 4 plan columns and EV's
    quantiles (raw, interval, dense grid) identical."""
    fa, fb = a["fev"], b["fev"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    res = {
        name: bool(
            np.array_equal(
                fa.loc[ma, cols].to_numpy(float),
                fb.loc[mb, cols].to_numpy(float),
                equal_nan=True,
            )
        )
        for name, cols in (("ens", ex.ENS_COLS), ("plan", ex.PLAN_COLS))
    }
    ra, rb = a["raw"]["EV"], b["raw"]["EV"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same = ra[ka].index.equals(rb[kb].index)
    for c in ex.ens.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"]["EV"], b["arms"]["EV"]
    for c in ("q0.5", "conf_lo", "conf_hi"):
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    res["quantiles"] = bool(same)
    return res


def _ev(use, plans: str, base: dict, **poison) -> dict:  # noqa: ANN001, ANN003
    use(plans)
    return ex.run(_world(base, **poison), arms=("EV",))


def _poison_check(use, base: dict) -> tuple[dict, dict, dict]:  # noqa: ANN001
    """(late, early IFS ENS, early plan) against the clean run, each ``_same_through`` D.
    late: everything after D corrupted in both sources and in the realised and NWP;
    early IFS ENS: only the IFS ENS runs from D-2; early plan: only the plans from D."""
    clean = _ev(use, "base", base)
    late = _ev(use, "late", base, y_from=D, nwp_from=D, ens_from=D)
    early_ens = _ev(use, "base", base, ens_from=D - 2 * DAY)
    early_plan = _ev(use, "early", base)
    return (
        _same_through(clean, late, D),
        _same_through(clean, early_ens, D),
        _same_through(clean, early_plan, D),
    )


@pytest.fixture(scope="module")
def poisoned(base, dirs, request) -> tuple[dict, dict, dict]:  # noqa: ANN001, ARG001
    mp = pytest.MonkeyPatch()
    try:

        def pick(name: str) -> None:
            mp.setattr(plan_cut_state, "HIST_DIR", dirs[name][0])
            mp.setattr(plan_cut_state, "LIVE_DIR", dirs[name][1])

        mp.setitem(d1._PARAMS, "n_estimators", 15)
        mp.setitem(d1._PARAMS, "num_leaves", 7)
        return _poison_check(pick, base)
    finally:
        mp.undo()


def test_poisoning_after_the_cut_changes_nothing_in_the_16_columns_nor_in_ev(poisoned):  # noqa: ANN001
    late, _, _ = poisoned
    assert late == {
        "ens": True,
        "plan": True,
        "quantiles": True,
    }  # zero tolerance through D


def test_poisoning_the_ifs_ens_from_d_minus_2_changes_the_columns_and_the_quantiles(
    poisoned,
):  # noqa: ANN001
    _, early_ens, _ = poisoned
    assert not early_ens["ens"]  # the run of D reaches the 12 columns of D ...
    assert early_ens["plan"]  # ... and only them
    assert not early_ens["quantiles"]  # ... and EV's quantiles (the test is not empty)


def test_poisoning_the_plan_of_d_changes_the_columns_and_the_quantiles(poisoned):  # noqa: ANN001
    _, _, early_plan = poisoned
    assert not early_plan["plan"]  # the plan of D reaches the 4 columns of D ...
    assert early_plan["ens"]  # ... and only them
    assert not early_plan["quantiles"]  # ... and EV's quantiles (the test is not empty)


def test_live_copy_columns_ignore_the_plans_of_d_plus_1_on(use):  # noqa: ANN001
    days = list(pd.date_range("2024-11-15", D))
    use("base")
    base_cols, _ = ex.plan.plan_columns(days, _series(), "live")
    use("late")
    late_cols, _ = ex.plan.plan_columns(days, _series(), "live")
    pd.testing.assert_frame_equal(base_cols["s"], late_cols["s"], check_exact=True)
    use("early")
    early_cols, _ = ex.plan.plan_columns(days, _series(), "live")
    assert not base_cols["s"].equals(early_cols["s"])


def test_red_control_reading_the_00utc_run_of_d_plus_1_is_caught(
    use, monkeypatch, base
):  # noqa: ANN001
    real = ne_ifs_ens.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - DAY: a for t, a in real(raw).items()}

    monkeypatch.setattr(ne_ifs_ens, "member_speeds", leaky)
    clean = _ev(use, "base", base)
    late = _ev(use, "late", base, y_from=D, nwp_from=D, ens_from=D)
    same = _same_through(clean, late, D)
    assert not (same["ens"] and same["quantiles"])


def test_red_control_reading_the_plan_of_d_plus_1_is_caught(use, monkeypatch, base):  # noqa: ANN001
    real = plan_cut_state.read_plan

    def leaky(day, source="hist"):  # the plan of D+1 dressed as the plan of D
        return real(day + DAY, source)

    monkeypatch.setattr(plan_cut_state, "read_plan", leaky)
    clean = _ev(use, "base", base)
    late = _ev(use, "late", base, y_from=D, nwp_from=D, ens_from=D)
    same = _same_through(clean, late, D)
    assert not (same["plan"] and same["quantiles"])


# --------------------------------------------------------------------------- #
# 7. the join and the placebo
# --------------------------------------------------------------------------- #


def _sources(world: ex.World) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    e, p, _ = ex.source_columns(world)
    return e, p, ex.combine(world.frame, e, p)


def test_join_16_columns_are_the_12_of_e_and_the_4_of_v_without_losing_or_duplicating_rows(
    clean, use
):  # noqa: ANN001
    e, p, fev = _sources(clean)
    frame = clean.frame
    assert ex.ENS_COLS is ne_ifs_ens.ENS_COLS and ex.PLAN_COLS is plan_cut_state.COLS
    assert (
        len(ex.ENS_COLS) == 12 and len(ex.PLAN_COLS) == 4 and len(set(ex.EV_COLS)) == 16
    )
    assert not set(ex.EV_COLS) & set(frame.columns)
    assert list(fev.columns) == [*frame.columns, *ex.ENS_COLS, *ex.PLAN_COLS]
    assert len(fev) == len(frame) and fev.index.equals(frame.index)
    assert not fev.duplicated(["issue_date", "hour"]).any()
    # the blocks are exactly the sources' own attach
    only_e = ne_ifs_ens.attach(frame, e)
    only_v = plan_cut_state.attach(frame, p)
    pd.testing.assert_frame_equal(
        fev[ex.ENS_COLS], only_e[ex.ENS_COLS], check_exact=True
    )
    pd.testing.assert_frame_equal(
        fev[ex.PLAN_COLS], only_v[ex.PLAN_COLS], check_exact=True
    )
    pd.testing.assert_frame_equal(fev[list(frame.columns)], frame, check_exact=True)


def test_join_name_collision_or_repeated_key_is_refused(clean, use):  # noqa: ANN001
    e, p, _ = _sources(clean)
    bad = clean.frame.assign(plan_ret_h=0.0)
    with pytest.raises(ValueError, match="collide"):
        ex.combine(bad, e, p)
    with pytest.raises(ValueError, match="repeat"):
        ex.combine(clean.frame, pd.concat([e, e.iloc[:5]], ignore_index=True), p)
    with pytest.raises(ValueError, match="repeat"):
        ex.combine(clean.frame, e, pd.concat([p, p.iloc[:5]], ignore_index=True))


def _donor_days(perm: pd.DataFrame, orig: pd.DataFrame) -> list:
    """For every day of ``perm`` the days of ``orig`` (same month) whose whole 24 x 16
    block it equals; empty when the block comes from no single day."""
    cols = ex.EV_COLS

    def block(frame: pd.DataFrame, day) -> bytes:  # noqa: ANN001
        g = frame[frame["issue_date"] == day].sort_values("hour")
        return np.nan_to_num(g[cols].to_numpy(float), nan=-9.0).tobytes()

    days = sorted(orig["issue_date"].unique())
    src = {}
    for d in days:
        src.setdefault((pd.Timestamp(d).to_period("M"), block(orig, d)), []).append(d)
    return [
        (d, src.get((pd.Timestamp(d).to_period("M"), block(perm, d)), []))
        for d in sorted(perm["issue_date"].unique())
    ]


def _placebo_checks(clean: ex.World) -> None:
    e, p, fev = _sources(clean)
    perm = ex.placebo(fev)
    # one donor day for the 16 columns and the 24 hours, wherever both sources have values
    both = fev.groupby("issue_date")[ex.EV_COLS].apply(lambda g: g.notna().all().all())
    full_days = set(both[both].index)
    for d, donors in _donor_days(perm, fev):
        if d in full_days and pd.Timestamp(d) >= pd.Timestamp("2024-10-15"):
            assert donors, f"{d}: its 16 columns come from no single donor day"
    # it is the permutation of the sources' own placebos (same days, same seed)
    ep = ex.placebo_days(ne_ifs_ens.attach(clean.frame, e), ex.ENS_COLS)
    vp = ex.placebo_days(plan_cut_state.attach(clean.frame, p), ex.PLAN_COLS)
    pd.testing.assert_frame_equal(perm[ex.ENS_COLS], ep[ex.ENS_COLS], check_exact=True)
    pd.testing.assert_frame_equal(
        perm[ex.PLAN_COLS], vp[ex.PLAN_COLS], check_exact=True
    )
    # it moves things, and keeps every other column of the frame
    moved = [d for d, donors in _donor_days(perm, fev) if d not in donors]
    assert len(moved) > 100
    keep = [c for c in fev.columns if c not in ex.EV_COLS]
    pd.testing.assert_frame_equal(perm[keep], fev[keep])


def test_placebo_is_one_permutation_for_the_16_columns_and_the_24_hours(clean, use):  # noqa: ANN001
    _placebo_checks(clean)


def test_placebo_permuting_each_source_apart_fails(clean, use, monkeypatch):  # noqa: ANN001
    real = ex.placebo_days

    def split(rf, cols, seed=0):  # red version: each source with its own generator
        a = real(rf, [c for c in cols if c in ex.ENS_COLS], seed=0)
        return real(a, [c for c in cols if c in ex.PLAN_COLS], seed=1)

    monkeypatch.setattr(ex, "placebo_days", split)
    with pytest.raises(AssertionError):
        _placebo_checks(clean)


# --------------------------------------------------------------------------- #
# 8. the models never see the scored month; production intact
# --------------------------------------------------------------------------- #


def test_fits_only_see_targets_before_the_month(clean, use, monkeypatch):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    ex.run(clean, arms=ex.ARMS)
    last = clean.frame["issue_date"].max().to_period("M").to_timestamp()
    months = pd.date_range(operational_d1.WARMUP_START, last, freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    n = len(ex.ARMS)
    assert len(seen) == n * len(months)
    for arm in range(n):
        for i, start in enumerate(starts):
            assert seen[arm * len(months) + i] < start


def test_p_is_the_production_walk_forward_bit_for_bit(clean, use):  # noqa: ANN001
    out = ex.run(clean, arms=("P", "EV"))
    prod = operational_d1.walk_forward(
        clean.frame, clean.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    assert not out["raw"]["EV"]["q0.5"].equals(prod["q0.5"])  # EV is another model


def test_the_study_leaves_every_input_as_it_was(clean, use):  # noqa: ANN001
    snap = (
        clean.frame.copy(),
        clean.raw.copy(),
        list(clean.feats),
        clean.capacity.copy(),
        clean.series.capacity.copy(),
    )
    out = ex.run(clean, arms=("P", "EV"))
    pd.testing.assert_frame_equal(clean.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(clean.raw, snap[1], check_exact=True)
    pd.testing.assert_series_equal(clean.capacity, snap[3], check_exact=True)
    pd.testing.assert_series_equal(clean.series.capacity, snap[4], check_exact=True)
    assert clean.feats == snap[2]
    # EV adds exactly the 16 columns, after the production ones
    assert list(out["fev"].columns) == [
        *clean.frame.columns,
        *ex.ENS_COLS,
        *ex.PLAN_COLS,
    ]


# --------------------------------------------------------------------------- #
# Gate, equality, report, document
# --------------------------------------------------------------------------- #


def _res(**over) -> dict:  # noqa: ANN003
    ci = lambda a, b, c: [a, b, c]  # noqa: E731
    g = {
        r: {"crps": ci(0.03, 0.01, 0.05), "rmse": ci(0.03, 0.01, 0.05)}
        for r in ("P", "E", "V", "EVp")
    }
    res = {
        "EV_vs": g,
        "by_year": {
            y: {"EV_vs": {"P": {"crps": ci(0.02, 0.0, 0.04)}}} for y in ("2025", "2026")
        },
        "coverage": {"EV": [0.80]},
        "item6": {"EV_vs": {r: g[r] for r in ("P", "E", "V")}},
    }
    for path, val in over.items():
        node = res
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = val
    return res


def test_gate_items_flip_one_by_one():
    eq = {"ok": True}
    assert ex.gate(_res(), eq)["holds"] and ex.gate(_res(), eq)["family"]
    cases = {
        "1_crps_vs_P": _res(
            EV_vs__P={"crps": [0.019, 0.01, 0.05], "rmse": [0.03, 0.01, 0.05]}
        ),
        "2_vs_sources": _res(
            EV_vs__V={"crps": [0.03, -0.001, 0.05], "rmse": [0.03, 0.01, 0.05]}
        ),
        "3_rmse_vs_P": _res(
            EV_vs__P={"crps": [0.03, 0.01, 0.05], "rmse": [0.03, 0.0, 0.05]}
        ),
        "4_years": _res(
            by_year__2026={"EV_vs": {"P": {"crps": [-0.001, -0.02, 0.01]}}}
        ),
        "5_placebo": _res(
            EV_vs__EVp={"crps": [0.03, 0.0, 0.05], "rmse": [0.03, 0.01, 0.05]}
        ),
        "6_cover": _res(coverage__EV=[0.84]),
    }
    for item, res in cases.items():
        v = ex.gate(res, eq)
        assert not v["items"][item] and sum(not x for x in v["items"].values()) == 1, (
            item
        )
        assert not v["holds"] and not v["family"]
    v = ex.gate(_res(), {"ok": False})
    assert not v["items"]["7_equality"] and not v["holds"]
    # family needs the six lower limits of the 2026 cut above 0
    low = _res(
        item6__EV_vs={
            r: {"crps": [0.03, 0.01, 0.05], "rmse": [0.03, -0.01, 0.05]}
            for r in ("P", "E", "V")
        }
    )
    assert ex.gate(low, eq)["holds"] and not ex.gate(low, eq)["family"]


def test_arm_equality_is_exact_on_the_common_rows_and_counts_the_rest():
    cols = {c: np.arange(6, dtype=float) for c in ex.EQ_COLS}
    arm = pd.DataFrame(
        {"issue_date": pd.Timestamp("2025-01-01"), "hour": range(6), **cols}
    )
    file = arm.iloc[1:].copy()
    eq = ex.arm_equality(arm, file)
    assert (
        eq["ok"]
        and eq["rows_common"] == 5
        and eq["rows_only_study"] == 1
        and eq["max_abs"] == 0
    )
    file.loc[file.index[0], "q0.5"] += 1e-9
    assert not ex.arm_equality(arm, file)["ok"]
    file2 = arm.iloc[1:].copy()
    file2.loc[file2.index[0], "q0.9"] = np.nan  # one-sided NaN is a difference
    assert np.isinf(ex.arm_equality(arm, file2)["q0.9"])
    both = arm.copy()
    both.loc[0, "q0.9"] = np.nan
    assert ex.arm_equality(both, both)["q0.9"] == 0.0  # NaN on both sides is equal


def test_smoke_evaluate_gate_and_render_run_on_a_synthetic_world(
    clean, use, monkeypatch
):  # noqa: ANN001
    """Structure only (no value is read): the report code runs end to end."""
    monkeypatch.setattr(
        ex, "WINDOW", (pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-20"))
    )
    monkeypatch.setattr(
        ex, "ITEM6", (pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-20"))
    )
    out = ex.run(clean, arms=ex.ARMS)
    imp = ex.importance(clean, out["fev"])
    assert imp["n"] == len(clean.feats) + 16 and set(imp["cols"]) == set(ex.EV_COLS)
    keys = ["issue_date", "hour", "target_time", "y"]
    ref = out["raw"]["P"][[*keys, *ex.ens.Q]]  # R := P's own quantiles: skill exactly 0
    res = ex.evaluate(out, imp, ref, clean.capacity)
    assert res["vs_R"]["P"]["crps"][0] == 0.0 and res["vs_R"]["P"]["rmse"][0] == 0.0
    assert set(res["vs_R"]) == {"P", "E", "V", "EV"}
    assert ex.evaluate(out, imp, ref.iloc[:10], clean.capacity)["vs_R"] is None
    eq = {
        "P": {
            "first": "a",
            "last": "b",
            "rows": 1,
            "missing": 0,
            "max_abs": 0.0,
            "ok": True,
        },
        **{
            k: {
                "rows_common": 1,
                "rows_only_study": 0,
                "rows_only_file": 0,
                "max_abs": 0.0,
                "ok": True,
                **dict.fromkeys(ex.EQ_COLS, 0.0),
            }
            for k in ("E", "V")
        },
        "ok": True,
        "max_abs": 0.0,
    }
    verdict = ex.gate(res, eq)
    assert set(verdict["items"]) == {
        "1_crps_vs_P",
        "2_vs_sources",
        "3_rmse_vs_P",
        "4_years",
        "5_placebo",
        "6_cover",
        "7_equality",
    }
    assert res["dropped_hours"] == 0 and res["n_hours"] > 0
    info = {
        "y_last": "x",
        "runs": 1,
        "first_run": "a",
        "last_run": "b",
        "members": 6,
        "plan_files": 3,
        "n_hours_E": 1,
        "n_hours_V": 1,
    }
    text = ex.render(res, verdict, eq, info, "2024-12-20")
    assert text.startswith(ex.HEADER) and "Portão G82" in text and "<!-- G82 " in text


def test_doc_keeps_the_registered_text():
    assert ex.prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
