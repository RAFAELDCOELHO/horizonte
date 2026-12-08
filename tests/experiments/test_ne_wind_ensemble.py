"""scripts/experiments/ne_wind_ensemble.py: pseudo-site, arms, verdict (H56)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_wind_ensemble as ex  # noqa: E402

from models import d1_ensemble as de  # noqa: E402
from models.d1 import WIND_BIAS  # noqa: E402

SITES = ("fortaleza", "mossoro", "caetite")


def _site_frame() -> pd.DataFrame:
    """Every non-calendar covariate of the members, per site: site i holds i + 1."""
    cols = {}
    for name in de.nn_cov_cols(ex.PID):
        if not name.endswith(f"_{ex.PID}"):
            continue
        base = name[: -len(f"_{ex.PID}")]
        for i, site in enumerate(SITES):
            cols[f"{base}_{site}"] = [float(i + 1)] * 3
    return pd.DataFrame(cols, index=[10, 11, 12])


def test_pinned_recipe_is_the_registered_one():
    assert ex.BIAS == WIND_BIAS == {"mode": "hour", "k": 14, "beta": 0.5}
    assert ex.GAIN_MIN == 0.015 and ex.ALPHA_ONE_SIDED == 0.025
    assert ex.COVER_RANGE == (0.77, 0.83)
    assert ex.ARMS == ("P", "B", "E") and len(ex.HOLM_FAMILY) == 2
    assert de.BLEND_W == 0.8 and de.MEMBERS == ("ae", "nhits", "tft")


def test_site_mean_is_the_plain_mean_over_the_sites_and_covers_what_members_read():
    frame = _site_frame()
    out = ex.site_mean_columns(frame, SITES)
    want = [c for c in de.nn_cov_cols(ex.PID) if c.endswith(f"_{ex.PID}")]
    assert list(out.columns) == want and len(want) == 15  # 5 variables x 3 NWPs
    assert (out.to_numpy() == 2.0).all()  # mean(1, 2, 3)
    assert list(out.index) == [10, 11, 12]
    assert set(de.ws_cols(ex.PID)) <= set(out.columns)  # the Analog Ensemble's winds


def test_site_mean_never_fills_a_hole():
    frame = _site_frame()
    frame.loc[11, f"nwp_wind_speed_100m_{SITES[1]}"] = np.nan
    out = ex.site_mean_columns(frame, SITES)
    col = f"nwp_wind_speed_100m_{ex.PID}"
    assert out[col].isna().tolist() == [False, True, False]
    assert out.drop(columns=col).notna().all().all()


def _raw(q50: list[float], n_days: int = 20) -> pd.DataFrame:
    """One hour per issue day; the same ``q50`` pattern repeated, y = 100."""
    n = n_days
    q = np.resize(np.asarray(q50, float), n)
    return pd.DataFrame(
        {
            "issue_date": pd.date_range("2025-03-01", periods=n, freq="D"),
            "hour": 0,
            "target_time": pd.date_range("2025-03-02", periods=n, freq="D"),
            "y": 100.0,
            "q0.1": q - 10,
            "q0.5": q,
            "q0.9": q + 10,
        }
    )


def _member(
    raw: pd.DataFrame, shift: float, holes: slice | None = None
) -> pd.DataFrame:
    m = raw[["q0.1", "q0.5", "q0.9"]] + shift
    if holes is not None:
        m = m.copy()
        m.iloc[holes] = np.nan
    return m


def test_arms_p_is_untouched_b_is_bias_and_e_falls_back_to_b_without_members():
    plant = ex.plant_like(1e6)
    prod = _raw([90.0])  # always 10 below y: a steady bias
    members = {n: _member(prod, 5.0, slice(0, 5)) for n in de.MEMBERS}
    arms = ex.mix_arms(plant, prod, members)
    assert set(arms) == {"P", "B", "E", "E2"}
    pd.testing.assert_frame_equal(arms["P"], prod)
    # B learns the steady error after two days (D-2 is the first usable) -> moves up
    assert arms["B"]["q0.5"].iloc[0] == 90.0 and arms["B"]["q0.5"].iloc[-1] > 90.0
    # rows 0..4 have no member: E and E2 equal B there
    for name in ("E", "E2"):
        pd.testing.assert_frame_equal(arms[name].iloc[:5], arms["B"].iloc[:5])
    # with members: 0.2 B + 0.8 member (every member = prod + 5, then its own bias)
    last = arms["E"].iloc[-1]
    assert last["q0.5"] > arms["B"]["q0.5"].iloc[-1]  # members sit 5 above, 100 is y
    assert (
        (arms["E"][["q0.1", "q0.5", "q0.9"]].diff(axis=1).dropna(axis=1) >= 0)
        .all()
        .all()
    )


def _res(
    gain_p=0.03,
    ci_p=(0.01, 0.05),
    p_p=0.001,
    gain_b=0.02,
    ci_b=(0.005, 0.04),
    p_b=0.01,
    crps=0.02,
    cover=0.80,
    halves=None,
) -> dict:
    halves = halves or {"2025": [0.02, 0.0, 0.04], "2026": [0.04, 0.01, 0.07]}
    return {
        "arms": {"E": {"cover": cover}},
        "vs": {
            "E_vs_P": {"gain": gain_p, "ci": list(ci_p), "p_one_sided": p_p,
                       "crps_gain": crps, "halves": halves},
            "E_vs_B": {"gain": gain_b, "ci": list(ci_b), "p_one_sided": p_b},
        },
    }  # fmt: skip


def test_verdict_approves_only_when_every_check_holds():
    out = ex.verdict(_res())
    assert out["verdict"] == "candidato a sombra prospectiva"
    assert all(out["checks"].values())
    assert out["p_holm"]["E_vs_P"] == pytest.approx(0.002)  # Holm, m = 2


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"gain_p": 0.014}, "gain_vs_P_ge_1_5pct"),
        ({"ci_p": (-0.001, 0.05)}, "vs_P_ci_excludes_0_and_p_holm"),
        ({"p_p": 0.03}, "vs_P_ci_excludes_0_and_p_holm"),  # Holm p = 0.03 > 0.025
        ({"ci_b": (-0.001, 0.04)}, "vs_B_ci_excludes_0_and_p_holm"),
        ({"crps": -0.001}, "crps_full_not_worse_than_P"),
        ({"cover": 0.84}, "coverage_in_range"),
        ({"halves": {"2025": [-0.01, -0.03, 0.01], "2026": [0.05, 0.0, 0.1]}},
         "gain_vs_P_positive_each_year"),
        ({"halves": {"2026": [0.05, 0.0, 0.1]}}, "gain_vs_P_positive_each_year"),
    ],
)  # fmt: skip
def test_verdict_each_check_can_fail_alone(change, failed):
    out = ex.verdict(_res(**change))
    assert not out["checks"][failed]
    assert [k for k, v in out["checks"].items() if not v] == [failed]
    assert out["verdict"] == "inconclusivo"


def test_verdict_rejects_when_the_upper_limit_is_below_the_threshold():
    out = ex.verdict(_res(gain_p=0.002, ci_p=(-0.01, 0.012)))
    assert out["verdict"] == "rejeitado"


def test_siga_capacity_reads_the_last_wind_value(tmp_path):
    path = tmp_path / "siga.parquet"
    pd.DataFrame({"EOL": [1.0, 2.5], "SOL": [9.0, 9.0]}).to_parquet(path)
    assert ex.siga_capacity(path) == 2.5
