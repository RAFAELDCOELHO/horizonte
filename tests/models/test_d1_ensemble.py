"""Wind D+1 ensemble members (``models.d1_ensemble``): shapes, point in time,
determinism, artifacts, the mixture and the fixed configurations of tournament A."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models import d1_ensemble as de

PID = "eol_z"
CAP = 80.0
DAY = pd.Timestamp("2026-01-10")
CUT = obs_cutoff(DAY)  # 2026-01-09 23:00
TINY = {  # same architectures, a few seconds of training
    "nhits": {
        "length": 48, "stride": 6, "lr": 0.01, "wd": 0.0, "dropout": 0.0, "batch": 64,
        "max_epochs": 3, "patience": 2, "seeds": 2, "hidden": 16, "layers": 2,
        "pools": [4, 2, 1], "freqs": [4, 2, 1],
    },
    "tft": {
        "length": 24, "stride": 24, "lr": 0.01, "wd": 0.0, "dropout": 0.0, "batch": 64,
        "max_epochs": 2, "patience": 2, "seeds": 2, "d": 8, "heads": 2,
    },
}  # fmt: skip
torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, cfg in TINY.items():
        monkeypatch.setitem(de.CONFIGS, name, cfg)


def make_rows(first: str = "2025-10-01", last: str = "2026-01-10", seed: int = 0):
    """Issue days ``first..last`` (24 rows each) of a synthetic wind plant + its
    generation series (hourly, up to the last target)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(first, last, freq="D")
    n = len(days) * 24
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(days.to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(days)),
            "scale": CAP,
        }
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.Timedelta(days=1) + pd.to_timedelta(rows["hour"], "h")
    ).dt.tz_localize(FORTALEZA_TZ)
    for col in de.nn_cov_cols(PID):
        rows[col] = rng.uniform(0.0, 10.0, n)
    for col in de.ws_cols(PID):
        rows[col] = rng.uniform(3.0, 12.0, n)
    wind = rows[de.ws_cols(PID)].mean(axis=1)
    rows["y"] = np.clip(0.07 * wind + rng.normal(0, 0.05, n), 0, 1) * CAP
    idx = pd.date_range(
        rows["target_time"].min() - pd.Timedelta(days=10),
        rows["target_time"].max(),
        freq="1h",
    )
    gen = pd.Series(rng.uniform(0, CAP, len(idx)), index=idx)
    gen.loc[rows["target_time"]] = rows["y"].to_numpy()
    return rows, gen


@pytest.fixture(scope="module")
def data():
    return make_rows()


def split(rows: pd.DataFrame):
    train = rows[rows["target_time"] <= CUT]
    today = rows[rows["issue_date"] == DAY]
    return train, today


FEATURES = de.nn_cov_cols(PID)


@pytest.mark.parametrize("name", de.MEMBERS)
def test_a_member_returns_ordered_bounded_quantiles_for_every_row(name, data) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    out = de.predict_member(member, today, gen[gen.index <= CUT], PID, CAP)
    assert list(out.columns) == ["q0.1", "q0.5", "q0.9"]
    assert out.index.equals(today.index) and len(out) == 24
    assert out.notna().all().all()
    assert ((out >= 0) & (out <= CAP)).all().all()
    assert (out["q0.1"] <= out["q0.5"]).all() and (out["q0.5"] <= out["q0.9"]).all()


def test_an_incomplete_issue_day_is_nan_not_a_guess(data) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member("ae", train, gen, PID, CUT, features=FEATURES)
    broken = today.copy()
    broken.loc[broken.index[5], de.nn_cov_cols(PID)[0]] = np.nan
    out = de.predict_member(member, broken, gen, PID, CAP)
    assert out.isna().all().all()  # the day needs its 24 h: all or nothing


@pytest.mark.parametrize("name", de.MEMBERS)
def test_nothing_after_the_cut_reaches_the_prediction(name, data) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    clean = de.predict_member(member, today, gen[gen.index <= CUT], PID, CAP)
    future = gen.copy()
    future[future.index > CUT] = 1e6  # D's own generation, wildly wrong
    tomorrow = today.assign(y=1e6)  # the target is not an input either
    leaky = de.predict_member(member, tomorrow, future, PID, CAP)
    assert np.array_equal(clean.to_numpy(), leaky.to_numpy())
    # ...and the test is sensitive: the last observed hours do matter to the networks
    if name != "ae":
        moved = gen[gen.index <= CUT].copy()
        moved.iloc[-6:] += 40.0
        assert not np.allclose(
            clean, de.predict_member(member, today, moved, PID, CAP).to_numpy()
        )


def test_the_window_of_an_issue_ends_at_the_cut(data) -> None:
    rows, gen = data
    _, today = split(rows)
    tl = de.Timeline(today, gen[gen.index <= CUT], PID)
    starts = de.eval_starts(tl, pd.DatetimeIndex([DAY]))
    last = tl.windows(starts, 48)["last_obs_pos"]
    assert tl.idx[last[0]] == CUT  # D-1 23:00, 25 h before the first target (D+1 00:00)
    assert tl.idx[starts[0]] - tl.idx[last[0]] == pd.Timedelta(hours=de.GAP)
    train_cut = tl.windows(starts, 48)
    assert train_cut["past"].shape == (1, 48)


@pytest.mark.parametrize("name", de.MEMBERS)
def test_fixed_seeds_give_the_same_member_twice(name, data) -> None:
    rows, gen = data
    train, today = split(rows)
    a = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    b = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    assert a.arrays.keys() == b.arrays.keys()
    assert all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays)
    assert np.array_equal(
        de.predict_member(a, today, gen, PID, CAP),
        de.predict_member(b, today, gen, PID, CAP),
    )


@pytest.mark.parametrize("name", de.MEMBERS)
def test_save_load_predict_round_trip(name, data, tmp_path: Path) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    sha = de.save_member(member, tmp_path / "m.npz")
    again = de.save_member(member, tmp_path / "m2.npz")
    assert sha == again  # deterministic bytes: the sha is reproducible
    loaded = de.load_member(tmp_path / "m.npz", sha)
    assert loaded.meta["sha256"] == sha and loaded.name == name
    want = de.predict_member(member, today, gen, PID, CAP)
    got = de.predict_member(loaded, today, gen, PID, CAP)
    assert np.allclose(want.to_numpy(), got.to_numpy(), atol=1e-6, rtol=0)


def test_a_tampered_or_unsafe_artifact_is_refused(data, tmp_path: Path) -> None:
    rows, gen = data
    train, _ = split(rows)
    member = de.fit_member("ae", train, gen, PID, CUT, features=FEATURES)
    path = tmp_path / "m.npz"
    sha = de.save_member(member, path)
    with pytest.raises(de.MemberError, match="sha256"):
        de.load_member(path, "0" * 64)
    flipped = bytearray(path.read_bytes())
    flipped[len(flipped) // 2] ^= 0xFF
    path.write_bytes(bytes(flipped))
    with pytest.raises(de.MemberError):
        de.load_member(path, sha)
    with pytest.raises(de.MemberError, match="missing"):
        de.load_member(tmp_path / "absent.npz", sha)
    # an object array (pickle) would need allow_pickle: it is never enabled
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        raw = io.BytesIO()
        np.lib.format.write_array(
            raw, np.array([{"x": 1}], dtype=object), allow_pickle=True
        )
        zf.writestr("evil.npy", raw.getvalue())
    path.write_bytes(buf.getvalue())
    import hashlib

    with pytest.raises(de.MemberError, match="unreadable"):
        de.load_member(path, hashlib.sha256(buf.getvalue()).hexdigest())


def test_load_ensemble_reports_each_unavailable_member(
    data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, gen = data
    train, _ = split(rows)
    members = {
        n: de.fit_member(n, train, gen, PID, CUT, features=FEATURES) for n in de.MEMBERS
    }
    de.save_ensemble(members, tmp_path, PID, {"prod_sha256": "p"})
    got, skipped = de.load_ensemble(tmp_path, PID)
    assert set(got) == set(de.MEMBERS) and not skipped
    monkeypatch.setattr(de, "torch_available", lambda: False)
    got, skipped = de.load_ensemble(tmp_path, PID)
    assert set(got) == {"ae"} and skipped.keys() == {"nhits", "tft"}
    assert "torch unavailable" in skipped["tft"]
    de.member_path(tmp_path, PID, "ae").write_bytes(b"junk")
    got, skipped = de.load_ensemble(tmp_path, PID)
    assert "ae" in skipped and "sha256" in skipped["ae"]
    de.manifest_path(tmp_path, PID).unlink()
    got, skipped = de.load_ensemble(tmp_path, PID)
    assert not got and set(skipped) == set(de.MEMBERS)


def test_the_mixture_is_point2_prod_point8_members_and_falls_back_per_row() -> None:
    rng = np.random.default_rng(1)

    def q(n):  # ordered q10 <= q50 <= q90
        return np.sort(rng.uniform(0, 80, (n, 3)), axis=1)

    prod, a, b, c = q(6), q(6), q(6), q(6)
    got = de.mix_rows(prod, {"ae": a, "nhits": b, "tft": c})
    assert np.allclose(got, 0.2 * prod + 0.8 * (a + b + c) / 3)
    assert (np.diff(got, axis=1) >= 0).all()
    b[2] = np.nan  # a member missing on a row: the others carry it
    c[:] = np.nan  # one member gone altogether
    part = de.mix_rows(prod, {"ae": a, "nhits": b, "tft": c})
    assert np.allclose(part[0], 0.2 * prod[0] + 0.8 * (a[0] + b[0]) / 2)
    assert np.allclose(part[2], 0.2 * prod[2] + 0.8 * a[2])
    none = de.mix_rows(prod, {"ae": a * np.nan})
    assert np.array_equal(none, prod)  # no member = the LightGBM, unchanged
    assert np.array_equal(de.mix_rows(prod, {}), prod)


def test_ensemble_sha_names_what_ran() -> None:
    full = de.ensemble_sha256("p", {"ae": "1", "nhits": "2", "tft": "3"})
    assert full != de.ensemble_sha256("p", {"ae": "1", "nhits": "2"})
    assert full != de.ensemble_sha256("q", {"ae": "1", "nhits": "2", "tft": "3"})
    assert full == de.ensemble_sha256("p", {"tft": "3", "ae": "1", "nhits": "2"})


FINAL = Path("data/processed/sota_a/final.json")


@pytest.mark.skipif(not FINAL.exists(), reason="tournament outputs are not in git")
def test_configs_are_the_winners_of_the_tournament(monkeypatch) -> None:
    monkeypatch.undo()  # the autouse fixture shrank the networks
    bases = json.loads(FINAL.read_text())["finalists"][0]["bases"]
    assert [b["family"] for b in bases] == ["ae", "nhits", "tft"]
    for base in bases:
        cfg = {k: v for k, v in base["cfg"].items() if k != "w_dir"}  # 0 = no direction
        assert cfg == de.CONFIGS[base["family"]]
    assert de.BLEND_W == 0.8


def test_the_analog_ensemble_equals_the_tournament_code() -> None:
    pytest.importorskip("pyarrow")
    path = Path("data/processed/sota_a/rows_full_cacimbas.parquet")
    if not path.exists():
        pytest.skip("tournament rows are not in git")
    import sys

    sys.path.insert(0, "scripts/experiments")
    import sota_a as sa

    rows = pd.read_parquet(path)
    month = pd.Timestamp("2026-03-01")
    train, test = sa.month_train_test(rows, month)
    cfg = {**de.CONFIGS["ae"], "w_dir": 0.0}
    want = sa.ae_predict(train, test, "cacimbas", cfg, 100.0)
    member = de.fit_member(
        "ae", train, pd.Series(dtype=float), "cacimbas", obs_cutoff(month)
    )
    got = de.predict_member(member, test, pd.Series(dtype=float), "cacimbas", 100.0)
    assert np.array_equal(want.to_numpy(), got.to_numpy())


@pytest.mark.parametrize("name", ["nhits", "tft"])
def test_a_hole_in_the_past_window_is_nan_not_zero_mw(name, data) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member(name, train, gen, PID, CUT, features=FEATURES)
    past = gen[gen.index <= CUT]
    clean = de.predict_member(member, today, past, PID, CAP)
    length = de.CONFIGS[name]["length"]
    # the ONS delays the last hours: the series simply ends earlier
    late = de.predict_member(
        member, today, past[past.index <= CUT - pd.Timedelta(hours=3)], PID, CAP
    )
    assert late.isna().all().all()  # not read as 0 MW and served
    # a hole in the middle of the window the network reads
    holed = past.drop(past.index[-length // 2])
    assert de.predict_member(member, today, holed, PID, CAP).isna().all().all()
    nan_hour = past.copy()
    nan_hour.iloc[-1] = np.nan
    assert de.predict_member(member, today, nan_hour, PID, CAP).isna().all().all()
    # a hole older than the window is not read: identical to the clean series
    old = past.drop(past.index[-length - 1])
    assert np.array_equal(de.predict_member(member, today, old, PID, CAP), clean)


def test_the_analog_ensemble_does_not_read_the_past_generation(data) -> None:
    rows, gen = data
    train, today = split(rows)
    member = de.fit_member("ae", train, gen, PID, CUT, features=FEATURES)
    past = gen[gen.index <= CUT]
    out = de.predict_member(member, today, past.iloc[:-5], PID, CAP)
    assert out.notna().all().all()


def test_only_the_issue_day_whose_window_has_the_hole_goes_nan(data) -> None:
    rows, gen = data
    train, _ = split(rows)
    member = de.fit_member("tft", train, gen, PID, CUT, features=FEATURES)
    two = rows[rows["issue_date"].isin([DAY - pd.Timedelta(days=1), DAY])]
    holed = gen.drop(CUT)  # inside DAY's window (ends at CUT), not the day before's
    out = de.predict_member(member, two, holed, PID, CAP)
    is_day = (two["issue_date"] == DAY).to_numpy()
    assert out[is_day].isna().all().all() and out[~is_day].notna().all().all()
    # ...and the mixture then serves that day with the members that remain (never 0 MW)
    prod = np.full((len(two), 3), 10.0)
    ae = np.full((len(two), 3), 20.0)
    mixed = de.mix_rows(prod, {"ae": ae, "tft": out.to_numpy()})
    assert np.allclose(mixed[is_day], 0.2 * 10 + 0.8 * 20)  # AE alone, no NN


# --- training never reads a missing past hour as 0 MW ----------------------- #


def _tl(gen, rows):
    return de.Timeline(rows[rows["target_time"] <= CUT], gen, PID)


def test_train_starts_drop_the_windows_whose_past_has_a_hole(data) -> None:
    rows, gen = data
    train, _ = split(rows)
    length, stride = 48, 6
    full = de.train_starts(_tl(gen, rows), train, CUT, stride, length)
    hole = gen.index[len(gen) // 2]
    tl = _tl(gen.drop(hole), rows)
    got = de.train_starts(tl, train, CUT, stride, length)
    assert 0 < len(got) < len(full)  # the windows reading the hole are gone...
    assert tl.windows(got, length)["past_ok"].all()  # ...and only they
    pos = tl.pos[hole]
    reads = (tl.windows(full, length)["last_obs_pos"] - length < pos) & (
        pos <= tl.windows(full, length)["last_obs_pos"]
    )
    assert set(full) - set(got) == set(full[reads])
    assert np.isfinite(tl.G[pos]) and tl.G[pos] == 0.0  # the 0 is still there to see


@pytest.mark.parametrize("name", ["nhits", "tft"])
def test_a_hole_in_the_series_does_not_reach_the_net_as_zero_mw(
    name, data, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, gen = data
    train, _ = split(rows)
    seen: list[np.ndarray] = []
    real = de._tensors
    monkeypatch.setattr(
        de,
        "_tensors",
        lambda w, mu, sd: (seen.append(w["past_ok"]), real(w, mu, sd))[1],
    )
    hole = gen.index[len(gen) // 2]
    de.fit_member(name, train, gen.drop(hole), PID, CUT, features=FEATURES)
    assert seen and all(ok.all() for ok in seen)


@pytest.mark.parametrize("name", ["nhits", "tft"])
def test_a_complete_series_trains_on_exactly_the_same_windows(name, data) -> None:
    rows, gen = data
    train, _ = split(rows)
    tl = _tl(gen, rows)
    assert tl.G_ok.all()  # no hole: the new rule drops nothing
    length, stride = de.CONFIGS[name]["length"], de.CONFIGS[name]["stride"]
    old = tl.pos[pd.DatetimeIndex(train["target_time"]).min()]
    cand = np.arange(old, tl.pos[CUT] - de.HOR + 2)
    cand = cand[(tl.hod[cand] % stride) == 0]
    want = cand[tl.windows(cand, 1)["ym"].sum(axis=1) >= 12]  # the pre-fix rule
    assert np.array_equal(de.train_starts(tl, train, CUT, stride, length), want)


def test_members_carry_a_stable_hash_of_their_training_data(data) -> None:
    rows, gen = data
    train, _ = split(rows)
    hashes = {
        n: de.fit_member(n, train, gen, PID, CUT, features=FEATURES).meta[
            "train_data_sha256"
        ]
        for n in de.MEMBERS
    }
    again = de.fit_member("ae", train, gen, PID, CUT, features=FEATURES)
    assert len(set(hashes.values())) == 1  # the three train on the same rows
    assert again.meta["train_data_sha256"] == hashes["ae"] and len(hashes["ae"]) == 64
    shuffled = train.sample(frac=1.0, random_state=1)
    other = de.fit_member("ae", shuffled, gen, PID, CUT, features=FEATURES)
    assert other.meta["train_data_sha256"] == hashes["ae"]  # order is not data
    edited = train.copy()
    edited.iloc[10, edited.columns.get_loc("y")] += 1.0
    changed = de.fit_member("ae", edited, gen, PID, CUT, features=FEATURES)
    assert changed.meta["train_data_sha256"] != hashes["ae"]
    # the generation series the nets read as their past is data too
    gen2 = gen.copy()
    gen2.iloc[5] += 1.0
    other_gen = de.fit_member("ae", train, gen2, PID, CUT, features=FEATURES)
    assert other_gen.meta["train_data_sha256"] != hashes["ae"]
