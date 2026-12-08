"""H115a (docs/results/ne_wind_vincent.md): the tests the pre-registration asks before
any number (section "Vazamento e correção", items 1-4), on H108's synthetic world (H82's
world, H100's regional index and plan files, H107's synthetic curtailment).

1. the averages are the registered weights, rows sorted; a member with itself is itself;
2. the average reads only the same row;
3. poisoning the future, zero tolerance on V4's delivered quantiles;
4. a saved H111 file with one byte changed is refused by the SHA256SUMS check, and one
   value of a recomputed member differing from the saved arm is refused.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_points_reg_bag as h103  # noqa: E402
import ne_wind_vincent as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_gefs_potential import _hourly  # noqa: E402
from test_ne_points_reg import _same_through  # noqa: E402
from test_ne_wind_combo import D, _base  # noqa: E402
from test_ne_wind_points_plan import _light, _w, dirs, use  # noqa: E402, F401

Q = ex.Q


@pytest.fixture(autouse=True)
def _light_each(monkeypatch: pytest.MonkeyPatch) -> None:
    _light(monkeypatch)
    monkeypatch.setattr(h103, "SEEDS", (0, 1))  # two seeds keep the synthetic run short


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _raw(rows: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=Q)


def test_the_prereg_text_is_the_committed_one():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)


# --------------------------------------------------------------------------- #
# 1-2. the averages
# --------------------------------------------------------------------------- #


def test_the_averages_are_the_registered_weights():
    assert ex.AVERAGES["V4"] == dict.fromkeys(ex.MEMBERS, 0.25)
    assert ex.AVERAGES["VA"] == {"ACV": 0.25, "A": 0.75}
    raws = {
        "A": _raw([[1, 2, 3]]),
        "AB8": _raw([[3, 4, 5]]),
        "AC": _raw([[5, 6, 7]]),
        "ACV": _raw([[7, 8, 9]]),
    }
    np.testing.assert_allclose(
        ex.average(raws, ex.AVERAGES["V4"])[Q].to_numpy(), [[4, 5, 6]]
    )
    va = {"ACV": _raw([[8, 10, 12]]), "A": _raw([[0, 2, 4]])}
    np.testing.assert_allclose(
        ex.average(va, ex.AVERAGES["VA"])[Q].to_numpy(), [[2, 4, 6]]
    )
    # VA is ACV with three copies of A
    four = {"ACV": va["ACV"], "A1": va["A"], "A2": va["A"], "A3": va["A"]}
    np.testing.assert_allclose(
        ex.average(four, dict.fromkeys(four, 0.25))[Q].to_numpy(), [[2, 4, 6]]
    )


def test_the_rows_are_sorted_and_a_member_with_itself_is_itself():
    crossed = {"x": _raw([[5, 1, 3]]), "y": _raw([[5, 1, 3]])}
    np.testing.assert_array_equal(
        ex.average(crossed, {"x": 0.5, "y": 0.5})[Q].to_numpy(), [[1, 3, 5]]
    )
    m = _raw(np.random.default_rng(0).uniform(0, 1e4, (50, 3)).tolist())
    m[Q] = np.sort(m[Q].to_numpy(), axis=1)
    same = ex.average({"a": m, "b": m.copy()}, {"a": 0.5, "b": 0.5})
    np.testing.assert_array_equal(same[Q].to_numpy(), m[Q].to_numpy())


def test_the_average_reads_only_the_same_row_and_refuses_other_rows():
    rng = np.random.default_rng(1)
    raws = {
        k: _raw(np.sort(rng.uniform(0, 1e4, (20, 3)), axis=1).tolist())
        for k in ex.MEMBERS
    }
    v = ex.average(raws, ex.AVERAGES["V4"])
    moved = {k: r.copy() for k, r in raws.items()}
    moved["AC"].loc[7, Q] = [1e6, 2e6, 3e6]
    w = ex.average(moved, ex.AVERAGES["V4"])
    diff = ~np.isclose(v[Q].to_numpy(), w[Q].to_numpy()).all(axis=1)
    assert diff.tolist() == [i == 7 for i in range(20)]
    shifted = dict(raws, AB8=raws["AB8"].set_axis(range(1, 21)))
    with pytest.raises(ValueError):
        ex.average(shifted, ex.AVERAGES["V4"])


def test_the_delivered_mean_is_level_by_level():
    a = _raw([[1, 2, 3]]).assign(conf_lo=0.0, conf_hi=4.0)
    b = _raw([[3, 4, 5]]).assign(conf_lo=2.0, conf_hi=8.0)
    a.attrs["dense"], b.attrs["dense"] = np.array([[1.0, 2.0]]), np.array([[3.0, 6.0]])
    out = ex.delivered_mean({"a": a, "b": b}, ["a", "b"])
    np.testing.assert_allclose(
        out[[*Q, "conf_lo", "conf_hi"]].to_numpy(), [[2, 3, 4, 1, 6]]
    )
    np.testing.assert_allclose(out.attrs["dense"], [[2.0, 4.0]])


# --------------------------------------------------------------------------- #
# 3. poisoning the future
# --------------------------------------------------------------------------- #


def _build(b: dict, *, from_: pd.Timestamp | None = None) -> dict:
    if from_ is None:
        return ex.build(_w(b), _hourly(b))
    w = _w(b, idx_from=from_, y_from=from_, nwp_from=from_)
    return ex.build(w, _hourly(b, from_=from_))


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does(base, use):  # noqa: ANN001, F811
    clean = _build(base)
    assert set(clean["arms"]) == set(ex.ARMS)
    use("late")  # the plan files of D+1 onward poisoned too
    late = _build(base, from_=D)
    for arm in ("V4", "VA", "AB8", "ACV"):
        assert _same_through(clean, late, D, arm), arm
    use("base")
    assert not _same_through(
        clean, _build(base, from_=D - pd.Timedelta(days=2)), D, "V4"
    )


# --------------------------------------------------------------------------- #
# 4. integrity and reproduction
# --------------------------------------------------------------------------- #


def _write_saved(folder: Path, arms: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in ex.SAVED_ARMS:
        rows = arms[k].copy()
        rows.attrs = {}
        rows.to_parquet(folder / f"arm_{k}.parquet")
        np.save(folder / f"dense_{k}.npy", arms[k].attrs["dense"])
        for name in (f"arm_{k}.parquet", f"dense_{k}.npy"):
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            lines.append(f"{digest}  {name}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def test_the_saved_arms_are_checked_by_sha256_and_bit_for_bit(base, use, tmp_path):  # noqa: ANN001, F811
    out = _build(base)
    folder = tmp_path / "saved"
    _write_saved(folder, out["arms"])
    assert len(ex.verify_saved(folder)) == 2 * len(ex.SAVED_ARMS)
    assert ex.matches_saved(out["arms"], folder)["ok"]
    # one value of a recomputed member off: refused
    off = dict(out["arms"])
    off["AC"] = out["arms"]["AC"].copy()
    off["AC"].attrs = out["arms"]["AC"].attrs
    off["AC"].iloc[5, off["AC"].columns.get_loc("q0.5")] += 1e-9
    got = ex.matches_saved(off, folder)
    assert not got["ok"] and not got["AC"]["rows"] and got["ACV"]["rows"]
    # one byte of a saved file changed: refused
    path = folder / "dense_A.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    with pytest.raises(SystemExit):
        ex.verify_saved(folder)


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def _pair(lo: float, pt: float = 0.02) -> dict:
    return {"crps": (pt, lo, 0.05), "rmse": (pt, lo, 0.05)}


def _res(**over: dict) -> dict:
    pairs = {f"{a}_{r}": _pair(0.01) for a, r in ex.PAIRS}
    pairs.update(over)
    return {
        "pairs": pairs,
        "item6": {"days": 10, "V4_ACV": _pair(0.01), "V4_A": _pair(0.01)},
        "coverage": {"V4": 0.80},
        "pit_dev": {"V4": 0.03, "ACV": 0.03},
    }


def test_gate_items():
    ok = {"ok": True}
    g = ex.gate(_res(), ok)
    assert g["holds"] and g["family"]
    assert not ex.gate(_res(V4_ACV=_pair(0.0)), ok)["items"]["1_crps"]
    assert not ex.gate(_res(V4_VA=_pair(-0.001)), ok)["items"]["2_control"]
    r = _res()
    r["coverage"]["V4"] = 0.83
    assert not ex.gate(r, ok)["items"]["5_calib"]
    r = _res()
    r["pit_dev"]["V4"] = 0.05
    assert not ex.gate(r, ok)["items"]["5_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


def test_the_h103_reproduction_compares_the_printed_digits():
    res = {m: {"AB8": v} for m, v in ex.H103_AB8.items()}
    assert ex.reproduces_h103(res)["ok"]
    res["crps"]["AB8"] = 973.16
    assert not ex.reproduces_h103(res)["ok"]


def test_the_members_are_their_studies_arms_and_vd_their_mean(base, use):  # noqa: ANN001, F811
    import ne_ifs_ens as ens
    import ne_wind_full_v2 as h111

    w, hourly = _w(base), _hourly(base)
    out = ex.build(w, hourly)
    full = h111.run(w, hourly, arms=("P", "A", "AC", "ACV"))
    bag = h103.run(w, arms=("AB8",))
    for k in ("P", "A", "AC", "ACV"):
        pd.testing.assert_frame_equal(out["raw"][k], full["raw"][k], check_exact=True)
    pd.testing.assert_frame_equal(
        out["raw"]["AB8"], bag["raw"]["AB8"], check_exact=True
    )
    for k in ("V4", "VA"):
        want = ex.average(out["raw"], ex.AVERAGES[k])
        pd.testing.assert_frame_equal(out["raw"][k], want, check_exact=True)
        np.testing.assert_array_equal(
            out["arms"][k].attrs["dense"], ens.deliver(want, w.capacity).attrs["dense"]
        )
    np.testing.assert_allclose(
        out["arms"]["Vd"].attrs["dense"],
        np.mean([out["arms"][k].attrs["dense"] for k in ex.MEMBERS], axis=0),
    )
