"""H81a (docs/results/plan_cut_state.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. right plan: the plan read for issue day D has ``dat_programacao`` = D in its content
   (the live copy: the ``source`` header names the file of D); any other content is NaN,
   never accepted, never another day;
2. poisoning the future, zero tolerance: corrupting every plan of ``dat_programacao`` >= D+1
   (history and live copy), the realised after the production cut and every NWP of issue
   days after the first day D of a month leaves the columns and V's quantiles (raw,
   interval and dense grid) of every issue day <= D identical; poisoning the plan of D too
   changes them (not empty);
3. permanent red control: a version that reads the plan of D+1 is caught by 2;
4. alignment and arithmetic: hour h comes from patamares 2h+1 and 2h+2, the positive part
   is taken per point and per patamar, a pair with a missing side leaves both sums, a
   series sum under 1 % of the capacity is NaN;
5. the models never see the scored month, and production stays intact: P is
   ``operational_d1.walk_forward`` (NE) and ``plants_d1.plant_walk_forward`` (plants) bit
   for bit and the study leaves its inputs as they were.

Synthetic world only; the real run reads the local caches.
"""

# ruff: noqa: E501

from __future__ import annotations

import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import plants_d1
import pytest
from archive_ons_forecast import META_KEYS, write_day

from data.contracts import FORTALEZA_TZ
from data.operational import build_d1_frame, obs_cutoff
from data.plants import Plant
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plan_cut_state as ex  # noqa: E402

D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
DAY = pd.Timedelta(days=1)
FIRST_FILE, LAST_FILE = pd.Timestamp("2024-02-25"), pd.Timestamp("2025-01-12")
# point -> MW at 100 % (CAC is the plant, E1/E2 the NE wind, S1 the NE solar, N* the rest)
POINTS = {"CAC": 40.0, "E1": 120.0, "E2": 80.0, "S1": 60.0, "N1": 90.0, "N2": 70.0}
NWP = ["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]
CAP = 50.0
PLANT = Plant(
    id="p1", name="p1", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=CAP, ons_names=["P1"],
    ons_pdp_code="CAC",
)  # fmt: skip
WS = ["nwp_wind_speed_100m_p1", "nwp_ifs_wind_speed_100m_p1"]
LIGHT = {
    "params": {"num_leaves": 4, "n_estimators": 30, "learning_rate": 0.1},
    "early_stopping": {"days": 14, "rounds": 5, "max": 30},
    "bias": {"mode": "hour", "k": 14, "beta": 0.5},
}


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)


# --------------------------------------------------------------------------- #
# Synthetic plans and files
# --------------------------------------------------------------------------- #


def _retention() -> pd.Series:
    """The planned retention of each programming day (the regime the cut persists)."""
    days = pd.date_range("2024-02-01", "2025-01-15")
    return pd.Series(np.random.default_rng(6).uniform(0.4, 1.0, len(days)), index=days)


def _plan(day: pd.Timestamp, r: float) -> pd.DataFrame:
    """The plan of ``day``: 48 patamares for each point; prog = prev x retention (the
    points that are not the series' keep a milder cut)."""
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
    """History (gz, ``dat_programacao`` in the content) and live copy (xz) of every day
    2024-02-25..2025-01-12; the plans of ``poison_from`` on are corrupted."""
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
    """base / poisoned from D+1 / poisoned from D (the plan of D too) file trees."""
    root = tmp_path_factory.mktemp("plans")
    return {
        name: _make_dirs(root / name, start)
        for name, start in (("base", None), ("late", D + DAY), ("early", D))
    }


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch, dirs: dict):  # noqa: ANN001, ANN201
    def pick(name: str) -> None:
        monkeypatch.setattr(ex, "HIST_DIR", dirs[name][0])
        monkeypatch.setattr(ex, "LIVE_DIR", dirs[name][1])

    pick("base")
    return pick


# --------------------------------------------------------------------------- #
# Synthetic production-like worlds (NE wind and one plant)
# --------------------------------------------------------------------------- #


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_localize(
        FORTALEZA_TZ
    )


def _base(seed: int = 0) -> dict:
    """Hourly wind (m/s), NE wind generation hit by the planned retention of the day
    before (2023-03-01..2025-01-12) and the plant's NWP-driven generation."""
    rng = np.random.default_rng(seed)
    idx = _hours("2023-03-01", "2025-01-12")
    days = idx.normalize()
    daily = pd.Series(rng.uniform(4, 12, len(days.unique())), index=days.unique())
    wind = daily.reindex(days).to_numpy() + 1.5 * np.sin(
        2 * np.pi * idx.hour.to_numpy() / 24
    )
    wind = pd.Series(wind + 0.5 * rng.normal(size=len(idx)), index=idx)
    ret = _retention()
    kept = (
        ret.reindex(pd.DatetimeIndex(days.tz_localize(None)) - DAY)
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


def _ne_world(
    b: dict, *, y: pd.Series | None = None, nwp_after: pd.Timestamp | None = None
) -> ex.World:
    y = b["y"] if y is None else y
    days = pd.date_range("2024-03-01", "2025-01-10")
    frame, _ = build_d1_frame(y, days, clearsky=b["cs"], oni=b["oni"])
    true = b["wind"].reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    noise = np.random.default_rng(7).normal(size=(len(frame), 2))
    frame[NWP[0]] = true + 1.0 * noise[:, 0]
    frame[NWP[1]] = true + 1.2 * noise[:, 1]
    if nwp_after is not None:
        frame.loc[(frame["issue_date"] > nwp_after).to_numpy(), NWP] = 1e3
    scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    return ex.World(
        series=ex.Serie("ne_eol", frozenset({"E1", "E2"}), scale),
        tech="eol",
        frame=frame,
        feats=[*operational_d1.BASE_FEATURES, *NWP],
        capacity=pd.Series(1e5, index=pd.DatetimeIndex(days)),
    )


def _plant_world(
    *, kept_after: pd.Timestamp | None = None, nwp_after: pd.Timestamp | None = None
) -> ex.World:
    rng = np.random.default_rng(1)
    days = pd.date_range("2024-03-01", "2024-12-31")
    issue = np.repeat(days.to_numpy(), 24)
    hour = np.tile(np.arange(24), len(days))
    target = (pd.DatetimeIndex(issue) + DAY + pd.to_timedelta(hour, "h")).tz_localize(
        FORTALEZA_TZ
    )
    frame = pd.DataFrame(
        {"issue_date": issue, "hour": hour, "target_time": target, "scale": CAP}
    )
    for c in WS:
        frame[c] = rng.uniform(3, 12, len(frame))
    ret = _retention()
    kept = ret.reindex(pd.DatetimeIndex(issue)).to_numpy()
    frame["y"] = (
        np.clip(3 * frame[WS].mean(axis=1) + rng.normal(0, 4, len(frame)), 0, CAP)
        * kept
    )
    if kept_after is not None:  # the realised after the production cut
        frame.loc[frame["target_time"] > obs_cutoff(kept_after), "y"] = 1e5
    if nwp_after is not None:
        frame.loc[(frame["issue_date"] > nwp_after).to_numpy(), WS] = 1e3
    return ex.World(
        series=ex.Serie("p1", frozenset({"CAC"}), CAP),
        tech="eol",
        frame=frame,
        feats=["hour", *WS],
        plant=PLANT,
    )


def _worlds(start: pd.Timestamp | None) -> dict[str, ex.World]:
    """Both worlds; with ``start`` the realised after its production cut and the NWP of
    the issue days after it are corrupted (the plan files are the ``use`` fixture's)."""
    b = _base()
    if start is None:
        return {"ne": _ne_world(b), "plant": _plant_world()}
    y = b["y"].copy()
    y[y.index > obs_cutoff(start)] = 1e5
    return {
        "ne": _ne_world(b, y=y, nwp_after=start.normalize()),
        "plant": _plant_world(kept_after=start, nwp_after=start.normalize()),
    }


# --------------------------------------------------------------------------- #
# 1. the right plan
# --------------------------------------------------------------------------- #


def _series() -> dict[str, ex.Serie]:
    return {"s": ex.Serie("s", frozenset({"E1", "E2"}), 1000.0)}


def test_plan_read_for_d_has_d_in_its_content(use):  # noqa: ANN001
    for source in ("hist", "live"):
        plan = ex.read_plan(D, source)
        assert plan is not None and len(plan) == 6 * 48
        assert sorted(plan["cod"].unique()) == sorted(POINTS)  # stripped
        cols, has = ex.plan_columns([D], _series(), source)
        assert has[D] and cols["s"][ex.COLS].notna().all().all()


def test_a_file_whose_content_is_not_of_d_is_nan_never_accepted(monkeypatch, tmp_path):  # noqa: ANN001
    hist, live = tmp_path / "xprev", tmp_path / "live"
    ret = _retention()
    nxt = D + DAY
    # the file of D+1 saved under the name of D
    _write_hist(hist / f"{D:%Y_%m_%d}.csv.gz", _plan(nxt, float(ret[nxt])))
    _write_live(live / f"{D:%Y-%m-%d}.csv.xz", _plan(nxt, float(ret[nxt])), nxt)
    # a file of D+1 with a single row of another day
    mixed = _plan(nxt, 0.5)
    mixed.loc[0, "dat_programacao"] = int(f"{D:%Y%m%d}")
    _write_hist(hist / f"{nxt:%Y_%m_%d}.csv.gz", mixed)
    # D+2: right file
    two = D + 2 * DAY
    _write_hist(hist / f"{two:%Y_%m_%d}.csv.gz", _plan(two, 0.5))
    _write_live(live / f"{two:%Y-%m-%d}.csv.xz", _plan(two, 0.5), two)
    monkeypatch.setattr(ex, "HIST_DIR", hist)
    monkeypatch.setattr(ex, "LIVE_DIR", live)
    assert ex.read_plan(D, "hist") is None
    assert ex.read_plan(D, "live") is None
    assert ex.read_plan(nxt, "hist") is None
    assert ex.read_plan(two, "hist") is not None
    assert ex.read_plan(two, "live") is not None
    cols, has = ex.plan_columns([D, nxt, two], _series(), "hist")
    got = cols["s"].set_index(["issue_date", "hour"])[ex.COLS]
    assert got.loc[D].isna().all().all() and got.loc[nxt].isna().all().all()
    assert got.loc[two].notna().all().all()
    assert list(has) == [False, False, True]


def test_an_absent_day_leaves_nan_and_never_borrows_another(monkeypatch, tmp_path):  # noqa: ANN001
    hist = tmp_path / "xprev"
    for day in (D - DAY, D + DAY):
        _write_hist(hist / f"{day:%Y_%m_%d}.csv.gz", _plan(day, 0.7))
    monkeypatch.setattr(ex, "HIST_DIR", hist)
    cols, has = ex.plan_columns([D - DAY, D, D + DAY], _series(), "hist")
    got = cols["s"].set_index(["issue_date", "hour"])[ex.COLS]
    assert got.loc[D].isna().all().all()
    assert got.loc[D - DAY].notna().all().all() and got.loc[D + DAY].notna().all().all()
    assert list(has) == [True, False, True]


# --------------------------------------------------------------------------- #
# 4. alignment and arithmetic
# --------------------------------------------------------------------------- #


def _grid(prev: float = 100.0, prog: float = 100.0) -> pd.DataFrame:
    """Points A and B (the series) and C (the rest of the SIN), 48 patamares, no cut."""
    return pd.DataFrame(
        [(c, k, prev, prog) for c in ("A", "B", "C") for k in range(1, 49)],
        columns=["cod", "patamar", "prev", "prog"],
    )


def _set(plan: pd.DataFrame, cod: str, patamar: int, prev: float, prog: float) -> None:
    sel = (plan["cod"] == cod) & (plan["patamar"] == patamar)
    plan.loc[sel, ["prev", "prog"]] = (prev, prog)


def _hour7() -> pd.DataFrame:
    """Hour 7 (patamares 15, 16) with a hand-computed answer; its neighbours (14 and 17)
    carry other, very different values so a shifted hour cannot pass."""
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


A = frozenset({"A", "B"})
CAPACITY = 100.0


def _col(plan: pd.DataFrame, hour: int, name: str, cap: float = CAPACITY) -> float:
    return float(ex.day_columns(plan, A, cap)[hour, ex.COLS.index(name)])


def test_hour_h_comes_from_patamares_2h_plus_1_and_2h_plus_2():
    plan = _hour7()
    # series: sum prev = 10 + 20 + 6 + 8 = 44, sum prog = 4 + 20 + 9 + 2 = 35
    assert _col(plan, 7, "plan_ret_h") == pytest.approx(35 / 44)


def test_positive_part_is_per_point_and_per_patamar():
    plan = _hour7()
    # (prev - prog)+ per point and patamar: A15 6, A16 0, B15 0 (prog above prev), B16 6,
    # C15 5, C16 dropped (a missing side) -> 17 over sum prev 44 + 5 = 49.
    # Taken on the sum of the hour it would be (49 - 35)+ = 14.
    assert _col(plan, 7, "plan_sin_h") == pytest.approx(17 / 49)


def test_a_pair_with_a_missing_side_leaves_both_sums():
    plan = _hour7()
    assert _col(plan, 7, "plan_sin_h") == pytest.approx(17 / 49)  # C16 out of prev too
    # the same pair in the series: B16's prog missing -> out of prev and prog
    _set(plan, "B", 16, 8, np.nan)
    assert _col(plan, 7, "plan_ret_h") == pytest.approx((4 + 20 + 9) / (10 + 20 + 6))
    assert _col(plan, 7, "plan_sin_h") == pytest.approx(11 / 41)


def test_day_columns_c_and_d():
    plan = _hour7()
    # hours 6 and 8 hold the 1000/0 patamares (14 and 17): 3 x 1000 cut over 3300
    b = [_col(plan, h, "plan_sin_h") for h in range(24)]
    assert b[6] == pytest.approx(3000 / 3300)
    assert b[8] == pytest.approx(3000 / 3300)
    c = _col(plan, 0, "plan_sin_dia")
    assert c == pytest.approx(np.mean(b[6:18]))
    assert all(_col(plan, h, "plan_sin_dia") == c for h in range(24))
    # series (A, B) over the 48 patamares: 44 untouched x 200 + 2 x 2000 (14, 17)
    # + 16 (15) + 28 (16) = 12844 of prev; cut 2 x 2000 + 6 + 6 = 4012
    assert _col(plan, 3, "plan_ser_dia") == pytest.approx(4012 / 12844)


def test_c_is_nan_when_an_hour_of_the_window_is_absent_and_d_survives():
    plan = _hour7()
    plan = plan[plan["patamar"] != 21]  # hour 10, nobody has patamar 21
    assert np.isnan(_col(plan, 10, "plan_sin_h"))
    assert np.isnan(_col(plan, 0, "plan_sin_dia"))
    assert np.isfinite(_col(plan, 0, "plan_ser_dia"))
    assert np.isfinite(_col(plan, 11, "plan_sin_h"))


def test_series_hour_under_one_percent_of_capacity_or_missing_a_patamar_is_nan():
    plan = _grid()
    for k in (5, 6):  # hour 2: the series' sum of prev is 0.4 MW, 1 % of 100 is 1
        for cod in ("A", "B"):
            _set(plan, cod, k, 0.1, 0.1)
    assert np.isnan(_col(plan, 2, "plan_ret_h"))
    assert _col(plan, 2, "plan_ret_h", cap=10.0) == pytest.approx(1.0)  # 0.4 >= 0.1
    plan = plan[~(plan["cod"].isin(A) & (plan["patamar"] == 10))]  # hour 4 lacks one
    assert np.isnan(_col(plan, 4, "plan_ret_h"))
    assert np.isfinite(_col(plan, 4, "plan_sin_h"))  # the SIN still has patamar 10 (C)
    assert np.isfinite(_col(plan, 5, "plan_ret_h"))


def _slow(plan: pd.DataFrame, codes: frozenset[str], cap: float) -> np.ndarray:
    """The registered definitions, literally, with loops."""
    rows = {(r.cod, r.patamar): (r.prev, r.prog) for r in plan.itertuples()}
    out = np.full((24, 4), np.nan)

    def sums(sel, pats):  # noqa: ANN001
        prev = prog = pos = 0.0
        n = dict.fromkeys(pats, 0)
        for cod in {c for c, _ in rows}:
            if sel is not None and cod not in sel:
                continue
            for k in pats:
                pv, pg = rows.get((cod, k), (np.nan, np.nan))
                if np.isnan(pv) or np.isnan(pg):
                    continue
                prev, prog, pos = prev + pv, prog + pg, pos + max(pv - pg, 0)
                n[k] += 1
        return prev, prog, pos, list(n.values())

    b = np.full(24, np.nan)
    for h in range(24):
        pats = (2 * h + 1, 2 * h + 2)
        sp, sg, _, sn = sums(codes, pats)
        if min(sn) > 0 and sp >= 0.01 * cap:
            out[h, 0] = sg / sp
        np_, _, pos, nn = sums(None, pats)
        if min(nn) > 0 and np_ > 0:
            b[h] = pos / np_
    out[:, 1] = b
    out[:, 2] = np.nan if np.isnan(b[6:18]).any() else b[6:18].mean()
    prev, _, pos, _ = sums(codes, tuple(range(1, 49)))
    out[:, 3] = pos / prev if prev > 0 else np.nan
    return out


def test_vectorised_columns_equal_the_literal_definitions_on_random_plans():
    rng = np.random.default_rng(5)
    for _ in range(6):
        plan = _grid()
        plan["prev"] = rng.uniform(0, 50, len(plan))
        plan["prog"] = plan["prev"] * rng.uniform(0.2, 1.3, len(plan))
        plan.loc[rng.random(len(plan)) < 0.05, "prev"] = np.nan
        plan.loc[rng.random(len(plan)) < 0.05, "prog"] = np.nan
        plan = plan[rng.random(len(plan)) > 0.05]
        np.testing.assert_allclose(
            ex.day_columns(plan, A, 80.0), _slow(plan, A, 80.0), equal_nan=True
        )


def test_file_to_columns_for_the_synthetic_series(use, dirs):  # noqa: ANN001
    """History and live copy give the same columns, and plan_ret_h is the planned
    retention of the day (prog = prev x r for the series' points)."""
    r = float(_retention()[D])
    hist, _ = ex.plan_columns([D], _series(), "hist")
    live, _ = ex.plan_columns([D], _series(), "live")
    pd.testing.assert_frame_equal(hist["s"], live["s"])
    assert hist["s"]["plan_ret_h"].to_numpy() == pytest.approx(r, abs=1e-2)


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> tuple[bool, bool]:
    """(columns identical, V's quantiles identical) for every issue day <= day."""
    ca, cb = a["cols"], b["cols"]
    ma, mb = ca["issue_date"] <= day, cb["issue_date"] <= day
    cols = np.array_equal(
        ca.loc[ma, ex.COLS].to_numpy(float),
        cb.loc[mb, ex.COLS].to_numpy(float),
        equal_nan=True,
    )
    va, vb = a["arms"]["V"], b["arms"]["V"]
    ka, kb = va["issue_date"] <= day, vb["issue_date"] <= day
    q = va[ka].index.equals(vb[kb].index)
    for c in ("q0.5", "conf_lo", "conf_hi", *ex.Q):
        q &= np.array_equal(
            va.loc[ka, c].to_numpy(float), vb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    q &= np.array_equal(
        va.attrs["dense"][ka.to_numpy()],
        vb.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    ra, rb = va.attrs["raw"], vb.attrs["raw"]
    qa, qb = ra["issue_date"] <= day, rb["issue_date"] <= day
    for c in ex.Q:
        q &= np.array_equal(
            ra.loc[qa, c].to_numpy(float), rb.loc[qb, c].to_numpy(float), equal_nan=True
        )
    return bool(cols), bool(q)


def _poison_check(use, kind: str) -> tuple[tuple[bool, bool], tuple[bool, bool]]:  # noqa: ANN001
    use("base")
    base = ex.run(_worlds(None)[kind], arms=("V",))
    use("late")  # plans >= D+1, the realised after the cut, the NWP of issue days > D
    late = ex.run(_worlds(D)[kind], arms=("V",))
    use("early")  # the plan of D too (the rest as in `late`)
    early = ex.run(_worlds(D)[kind], arms=("V",))
    return _same_through(base, late, D), _same_through(base, early, D)


@pytest.mark.parametrize("kind", ["ne", "plant"])
def test_poisoning_after_the_cut_changes_nothing_and_before_it_does(use, kind):  # noqa: ANN001
    (cols, q), (cols_early, q_early) = _poison_check(use, kind)
    assert cols and q  # zero tolerance through D
    assert not cols_early  # the plan of D reaches the columns of D ...
    assert not q_early  # ... and V's quantiles (the test is not empty)


@pytest.mark.parametrize("kind", ["ne", "plant"])
def test_red_control_reading_the_plan_of_d_plus_1_is_caught(use, monkeypatch, kind):  # noqa: ANN001
    real = ex.read_plan

    def leaky(day, source="hist"):  # the plan of D+1 dressed as the plan of D
        return real(day + DAY, source)

    monkeypatch.setattr(ex, "read_plan", leaky)
    (cols, q), _ = _poison_check(use, kind)
    assert not (cols and q)


def test_live_copy_columns_ignore_the_plans_of_d_plus_1_on(use):  # noqa: ANN001
    days = list(pd.date_range("2024-11-15", D))
    use("base")
    base, _ = ex.plan_columns(days, _series(), "live")
    use("late")
    late, _ = ex.plan_columns(days, _series(), "live")
    pd.testing.assert_frame_equal(base["s"], late["s"], check_exact=True)
    use("early")
    early, _ = ex.plan_columns(days, _series(), "live")
    assert not base["s"].equals(early["s"])


# --------------------------------------------------------------------------- #
# 5. the models never see the scored month; production intact
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["ne", "plant"])
def test_fits_only_see_targets_before_the_month(use, monkeypatch, kind):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    world = _worlds(None)[kind]
    ex.run(world, arms=("P", "V", "Vp"))
    last = world.frame["issue_date"].max().to_period("M").to_timestamp()
    months = pd.date_range(operational_d1.WARMUP_START, last, freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 3 * len(months)
    for arm in range(3):
        for i, start in enumerate(starts):
            assert seen[arm * len(months) + i] < start


def test_p_is_the_ne_production_walk_forward_and_inputs_stay_untouched(use):  # noqa: ANN001
    world = _worlds(None)["ne"]
    snap = (world.frame.copy(), list(world.feats), world.capacity.copy())
    out = ex.run(world, arms=("P", "V"))
    prod = operational_d1.walk_forward(
        world.frame, world.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["arms"]["P"].attrs["raw"], prod, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    pd.testing.assert_series_equal(world.capacity, snap[2], check_exact=True)
    assert world.feats == snap[1]
    # V adds exactly the four columns, among the LightGBM features only
    raw_cols = list(out["arms"]["V"].attrs["raw"].columns)
    assert raw_cols[: len(world.frame.columns) + 4] == [*world.frame.columns, *ex.COLS]


def test_p_is_the_plant_production_walk_forward_and_inputs_stay_untouched(use):  # noqa: ANN001
    world = _worlds(None)["plant"]
    snap = (world.frame.copy(), list(world.feats))
    out = ex.run(world, arms=("P", "V"))
    prod = plants_d1.plant_walk_forward(world.frame, world.feats, PLANT)
    pd.testing.assert_frame_equal(out["arms"]["P"].attrs["raw"], prod, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    assert world.feats == snap[1]
    assert not out["arms"]["V"].attrs["raw"].equals(prod)  # V is another model


def test_placebo_permutes_whole_days_within_the_month(use):  # noqa: ANN001
    world = _worlds(None)["ne"]
    days = list(pd.DatetimeIndex(sorted(world.frame["issue_date"].unique())))
    cols, _ = ex.plan_columns(days, {"s": world.series})
    fv = ex.attach(world.frame, cols["s"])
    perm = ex.placebo_days(fv, ex.COLS)
    cc = ex.COLS
    for _, g in fv.groupby(fv["issue_date"].dt.to_period("M")):
        a = np.nan_to_num(g[cc].to_numpy(float), nan=-1)
        p = np.nan_to_num(perm.loc[g.index, cc].to_numpy(float), nan=-1)
        assert sorted(map(tuple, a)) == sorted(map(tuple, p))
    keep = [c for c in fv.columns if c not in cc]
    pd.testing.assert_frame_equal(perm[keep], fv[keep])


# --------------------------------------------------------------------------- #
# Frozen mapping, parity, report, document
# --------------------------------------------------------------------------- #


def test_ne_codes_come_from_the_frozen_mapping(tmp_path):
    eol, sol = ex.ne_codes("eol"), ex.ne_codes("sol")
    assert eol and sol and not (eol & sol)
    assert all(c == c.strip() for c in eol | sol)
    other = tmp_path / "ons_ne_mapping.csv"
    other.write_text(ex.MAPPING.read_text() + "X,X,NE,eol,x\n")
    with pytest.raises(SystemExit):
        ex.ne_codes("eol", other)


def test_parity_is_zero_when_the_copies_agree_and_sees_a_regrav(
    use, tmp_path, monkeypatch
):  # noqa: ANN001
    days = [D - DAY, D]
    res = ex.parity_columns(days, _series())
    for c in ex.COLS:
        assert res["s"][c]["max_abs"] == 0 and res["s"][c]["share_days_differ"] == 0
    assert res["days"] == 2 and not res["enough"]
    live = tmp_path / "live"  # D regravada: another plan under the live file of D
    _write_live(
        live / f"{D - DAY:%Y-%m-%d}.csv.xz",
        _plan(D - DAY, float(_retention()[D - DAY])),
        D - DAY,
    )
    _write_live(live / f"{D:%Y-%m-%d}.csv.xz", _plan(D, 0.3), D)
    monkeypatch.setattr(ex, "LIVE_DIR", live)
    res = ex.parity_columns(days, _series())
    assert res["s"]["plan_ret_h"]["share_days_differ"] == 0.5
    assert res["s"]["plan_ret_h"]["max_abs"] > 0


def test_smoke_evaluate_gate_and_render_run_on_a_synthetic_world(use, monkeypatch):  # noqa: ANN001
    """Structure only (no value is read): the report code runs end to end."""
    monkeypatch.setattr(
        ex, "WINDOW", (pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-20"))
    )
    monkeypatch.setattr(
        ex, "ITEM6", (pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-20"))
    )
    results, eqs, verdicts = {}, {}, {}
    for kind, sid in (("ne", "ne_eol"), ("plant", "cacimbas")):
        world = _worlds(None)[kind]
        out = ex.run(world, arms=ex.ARMS)
        imp = ex.importance(world, ex.attach(world.frame, out["cols"]))
        res = ex.evaluate(out, ex._extra_ok(world, out["arms"]["P"]), imp)
        eqs[sid] = {"ok": True, "max_abs": 0.0, "missing": 0}
        results[sid], verdicts[sid] = res, ex.gate(res, eqs[sid], sid)
        assert set(verdicts[sid]["items"]) == {
            "1_crps", "2_rmse", "3_years", "4_placebo", "5_cover", "6_equality",
        }  # fmt: skip
        assert imp["n"] == len(world.feats) + 4
    text = ex.render(results, eqs, verdicts, "2024-12-20")
    assert text.startswith(ex.HEADER) and "NE eólica" in text and "Cacimbas" in text


def test_doc_keeps_the_registered_text():
    assert ex.prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)


def test_parity_report_hashes_every_input_and_leaves_the_partial_ons_days_out(
    use, tmp_path, monkeypatch
):  # noqa: ANN001
    days = [D - DAY, D, D + DAY]
    ret = _retention()
    live = tmp_path / "live"  # only the live file of D differs from the history
    for day in days:
        r = 0.3 if day == D else float(ret[day])
        _write_live(live / f"{day:%Y-%m-%d}.csv.xz", _plan(day, r), day)
    monkeypatch.setattr(ex, "LIVE_DIR", live)
    monkeypatch.setattr(ex, "PARTIAL_ONS_ISSUES", (D,))
    res = ex.parity_report(days, _series(), [])
    for src, path in (("hist", ex.hist_path), ("live", ex.live_path)):
        assert res["inputs"][src] == {
            f"{d:%Y-%m-%d}": hashlib.sha256(path(d).read_bytes()).hexdigest()
            for d in days
        }
    code = hashlib.sha256(Path(ex.__file__).read_bytes()).hexdigest()
    assert res["inputs"]["code"] == code
    assert res["days"] == 3 and res["valid_days"] == {"hist": 3, "live": 3}
    assert res["s"]["plan_ret_h"]["share_days_differ"] == pytest.approx(1 / 3)
    out = res["without_partial_ons_issues"]
    assert out["excluded"] == [f"{D:%Y-%m-%d}"] and out["days"] == 2
    assert out["s"]["plan_ret_h"]["share_days_differ"] == 0
    text = ex.render_parity(res)
    assert text.startswith(ex.PARITY_HEADER) and "| s | plan_ret_h |" in text


def test_parity_section_goes_after_the_rest_and_survives_a_result_rewrite(
    tmp_path, monkeypatch
):  # noqa: ANN001
    doc = tmp_path / "doc.md"
    real = ex.DOC.read_text()  # without the section the real run wrote, if it is there
    doc.write_text(real[: real.index(ex.PARITY_HEADER)] if ex.PARITY_HEADER in real else real)
    monkeypatch.setattr(ex, "DOC", doc)
    before = doc.read_text().rstrip("\n")
    ex.write_parity(ex.PARITY_HEADER + "\n\nfirst\n")
    ex.write_parity(ex.PARITY_HEADER + "\n\nsecond\n")
    text = doc.read_text()
    assert text.startswith(before) and text.count(ex.PARITY_HEADER) == 1
    assert text.endswith("second\n") and "first" not in text[len(before) :]
    ex.write_result(ex.HEADER + "\n\nnew result\n")
    text = doc.read_text()
    assert ex.prereg_sha(text).startswith(ex.PREREG_SHA)
    assert text.endswith(ex.PARITY_HEADER + "\n\nsecond\n")
