"""scripts/night_scoreboard.py: the night update's product family (H68), synthetic."""

from __future__ import annotations

from datetime import date

import night_blend as nb
import night_scoreboard as sb
import numpy as np
import pandas as pd

TZ = "America/Fortaleza"
METRIC = {"dm_hac_lag_days": 6, "dm_horizon": 1}


def _stub_frame(hist: pd.DataFrame, tech: str):  # noqa: ANN202, ARG001
    """A fixed spread around q0.5 (no calibrator): the scoreboard plumbing only."""
    frame = hist.reset_index(drop=True).copy()
    frame["conf_lo"], frame["conf_hi"] = frame["q0.5"] - 5, frame["q0.5"] + 5
    dense = frame[["q0.5"]].to_numpy() + np.linspace(-6, 6, 99)[None, :]
    return frame, dense


def _log(
    days: int, late: tuple[int, ...] = ()
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    issue = pd.date_range("2026-10-20", periods=days)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    f["target_time"] = (
        f["issue_date"] + pd.Timedelta(days=1) + pd.to_timedelta(f["hour"], "h")
    ).dt.tz_localize(TZ)
    truth = 50.0 + 10 * np.sin(f["hour"] / 4) + rng.normal(0, 3, len(f))
    gen = pd.Series(truth.to_numpy(), index=pd.DatetimeIndex(f["target_time"]))
    first = f.groupby("issue_date")["target_time"].transform("min")
    f["issued_at"] = (first - pd.Timedelta(hours=3)).dt.tz_convert("UTC")
    for d in late:
        f.loc[f["issue_date"] == issue[d], "issued_at"] += pd.Timedelta(
            hours=4
        )  # after hour 0
    f["ons_last_modified"] = (f["issued_at"] - pd.Timedelta(hours=1)).dt.strftime(
        "%a, %d %b %Y %H:%M:%S GMT"
    )
    f["series"] = "ne_eol"
    f["p_q50"] = truth.to_numpy() + 8.0  # P biased, C close
    f["p_q10"], f["p_q90"] = f["p_q50"] - 6, f["p_q50"] + 6
    f["o_mw"] = truth.to_numpy() + rng.normal(0, 6, len(f))
    f["g_mw"] = truth.to_numpy() + rng.normal(0, 5, len(f))
    f["q50"] = truth.to_numpy() + rng.normal(0, 1, len(f))
    f["q10"], f["q90"] = f["q50"] - 4, f["q50"] + 4
    f["raw_q10"], f["raw_q90"] = f["q10"], f["q90"]
    hist = f.rename(columns={"p_q50": "q0.5"}).assign(
        **{"q0.1": f["p_q10"], "q0.9": f["p_q90"]}
    )
    p_hist = hist[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]]
    c_hist = f.rename(columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"})[
        sb.nb_cols()
    ]
    return f, p_hist, c_hist, gen


def _cell(days: int, late: tuple[int, ...] = ()) -> dict:
    f, p_hist, c_hist, gen = _log(days, late)
    return sb.score_series(100.0, "eol", f, p_hist, c_hist, gen, METRIC, _stub_frame)


def test_a_stopped_night_is_abandoned_with_no_verdict() -> None:
    # "Parada pelas regras de abandono -> abandonada" (docs/results/ons_night_blend.md);
    # the emitted days still score, and with n < 90 nothing else labels.
    cell = _cell(12, late=(3,))
    stop = date(2026, 11, 23)
    for args in ((True, 0.01, 0.05), (False, 1.0, 0.05)):
        assert sb.verdict(cell, *args, stop=stop) == (
            "abandonada em 2026-11-23 (critério de abandono); 11 dias, sem veredito"
        )
    assert sb.verdict(cell, True, 0.01, 0.05) == "acumulando 11 de 90"  # no stop


def test_few_days_accumulate_and_a_late_log_does_not_count() -> None:
    cell = _cell(12, late=(3,))
    assert cell["ok"] and cell["n_days"] == 11 and cell["n_late"] == 1
    assert sb.verdict(cell, True, 0.01, 0.05) == "acumulando 11 de 90"
    assert sb.verdict(cell, False, 1.0, 0.05) == "acumulando 11 de 90"


def test_c_beats_the_three_arms_in_the_synthetic_cell() -> None:
    cell = _cell(40)
    assert cell["rmse"]["C"] < min(
        cell["rmse"]["P"], cell["rmse"]["O"], cell["rmse"]["G"]
    )
    assert all(cell["skill_rmse"][r][1] > 0 for r in ("P", "O", "G"))
    assert cell["p_cell"] < 0.05  # the max of three p-values, all means < 0


def test_the_cell_p_is_one_if_any_mean_is_not_better() -> None:
    f, p_hist, c_hist, gen = _log(40)
    f["q50"] = f["g_mw"] + 3.0  # C worse than G
    cell = sb.score_series(100.0, "eol", f, p_hist, c_hist, gen, METRIC, _stub_frame)
    assert cell["p_cell"] == 1.0


def test_verdict_labels_at_90_days() -> None:
    cell = _cell(95)
    assert sb.verdict(cell, True, 0.001, 0.05) in {
        "candidata a produto",
        "inconclusiva",
    }
    assert sb.verdict(cell, False, 1.0, 0.05).startswith("descritiva, fora do Holm")
    worse = {**cell, "skill_rmse": {**cell["skill_rmse"], "G": (-0.1, -0.2, 0.0)}}
    assert sb.verdict(worse, True, 0.001, 0.05) == "o programado do ONS basta"
    none = {**cell, "skill_rmse": {**cell["skill_rmse"], "P": (-0.1, -0.2, 0.0)}}
    assert sb.verdict(none, True, 0.5, 0.05) == "a nossa D+1 basta"


def test_holm_family_is_the_configured_members_and_the_rest_is_descriptive() -> None:
    cells = {
        s: {"ok": True, "n_days": 5, "n_late": 0, "p_cell": 0.01} for s in nb.SERIES
    }
    config = {"family": ["ne_eol", "ne_sol"], "start": "2026-10-20"}
    protocol = {"promotion": {"alpha": 0.05}}
    res = sb.scoreboard(None, protocol, config, {}, lambda s: dict(cells[s]))
    assert set(res["p_holm"]) == {"ne_eol", "ne_sol"}
    assert res["p_holm"]["ne_eol"] == res["p_holm"]["ne_sol"] == 0.02  # Holm, m = 2
    assert res["verdict"]["cacimbas"] == "acumulando 5 de 90"


def test_render_says_acumulando_and_states_the_family() -> None:
    res = {
        "cells": {s: {"ok": False, "n_days": 0, "n_late": 0} for s in nb.SERIES},
        "p_holm": {},
        "verdict": {s: "acumulando 0 de 90" for s in nb.SERIES},
        "config": {"start": "2026-10-20", "family": ["ne_eol", "ne_sol"]},
    }
    text = sb.render(res, "2026-10-21")
    assert (
        "acumulando 0 de 90" in text
        and "m = 2" in text
        and "NE eólica, NE solar" in text
    )
    assert "Cacimbas" in text and "descritivas" in text


def test_c_history_adds_the_log_rows_and_drops_stopped_hours() -> None:
    f, _, c_hist, _ = _log(2)
    seed = c_hist.iloc[:0]
    f["outage_mw"] = 0.0
    f.loc[f.index[0], "outage_mw"] = 5.0
    out = sb.c_history(seed, f)
    assert len(out) == len(f) - 1


def test_c_history_with_no_night_log_yet_is_the_seed() -> None:
    """Before the first night issue night_logs() returns a frame with no columns; the
    scoreboard must say 'acumulando 0' instead of raising KeyError (seen 2026-10-19)."""
    _, _, c_hist, _ = _log(2)
    out = sb.c_history(c_hist, pd.DataFrame())
    assert len(out) == len(c_hist.drop_duplicates(sb.KEY))


def test_scored_days_whose_13h_log_was_climatology_are_counted_not_dropped() -> None:
    """P = the 13:00 log (H68), and on a last-resort day that log is the climatology:
    the day still counts (the pre-registration has no rule that drops it), but the
    scoreboard says how many of the scored days had P from the climatology."""
    f, p_hist, c_hist, gen = _log(12, late=(3,))
    days = sorted(f["issue_date"].unique())
    clim = frozenset({days[3], days[5]})  # day 3 is late (not scored), day 5 is scored
    cell = sb.score_series(
        100.0, "eol", f, p_hist, c_hist, gen, METRIC, _stub_frame, clim_days=clim
    )
    base = _cell(12, late=(3,))
    assert cell["n_clim"] == 1 and base["n_clim"] == 0
    assert cell["n_days"] == base["n_days"] == 11
    assert cell["rmse"] == base["rmse"]  # counting changes no number


def test_render_states_the_climatology_days_per_series() -> None:
    res = {
        "cells": {
            s: {"ok": False, "n_days": 0, "n_late": 0, "n_clim": int(s == "cacimbas")}
            for s in nb.SERIES
        },
        "p_holm": {},
        "verdict": {s: "acumulando 0 de 90" for s in nb.SERIES},
        "config": {"start": "2026-10-20", "family": ["ne_eol", "ne_sol"]},
    }
    text = sb.render(res, "2026-11-15")
    assert "P das 13h pela climatologia" in text
    assert "Cacimbas 1, Malhadinha 0, NE eólica 0, NE solar 0" in text


def test_climatology_days_reads_served_by_of_the_13h_logs(tmp_path) -> None:  # noqa: ANN001
    plants = tmp_path / "plants"
    plants.mkdir()
    for day, how in (("2026-10-25", "climatology"), ("2026-10-26", "primary")):
        pd.DataFrame(
            {"plant_id": ["cacimbas", "malhadinha"], "served_by": [how, "primary"]}
        ).to_parquet(plants / f"D+1_{day}.parquet")
        pd.DataFrame(
            {"tech": ["eol", "sol"], "served_by": ["primary", how]}
        ).to_parquet(tmp_path / f"D+1_{day}.parquet")
    pd.DataFrame({"tech": ["eol", "sol"]}).to_parquet(  # an early log, no served_by
        tmp_path / "D+1_2026-10-13.parquet"
    )
    want = frozenset({pd.Timestamp("2026-10-25")})
    assert sb.climatology_days(tmp_path, plant_id="cacimbas") == want
    assert sb.climatology_days(tmp_path, plant_id="malhadinha") == frozenset()
    assert sb.climatology_days(tmp_path, tech="sol") == want
    assert sb.climatology_days(tmp_path, tech="eol") == frozenset()
