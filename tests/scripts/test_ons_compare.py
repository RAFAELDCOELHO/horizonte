"""scripts/ons_compare.py: métricas num caso conhecido, corte, IC e 'acumulando'."""

from __future__ import annotations

import numpy as np
import ons_compare as oc
import pandas as pd

from data.contracts import FORTALEZA_TZ

CAP = 100.0


def _frame(
    first: str,
    days: int,
    *,
    origem: str = "backtest",
    y: float = 10.0,
    ours: float = 11.0,
    prev: float = 12.0,
    prog: float = 8.0,
    pers: float = 14.0,
    cut: float | None = 0.0,
    noise: np.ndarray | None = None,
) -> pd.DataFrame:
    idx = pd.date_range(
        first, periods=24 * days, freq="1h", tz=FORTALEZA_TZ, name="timestamp"
    )
    n = np.zeros(len(idx)) if noise is None else noise
    return pd.DataFrame(
        {
            "y": y,
            "ours": y + (ours - y) * (1 + n),
            "pers": pers,
            "prev": prev,
            "prog": prog,
            "cut": np.nan if cut is None else cut,
            "origem": origem,
        },
        index=idx,
    )


def test_known_case_metrics() -> None:
    m = oc.compare(_frame("2026-01-01", 2), CAP)
    assert m["rmse_mw"] == {
        "nossa": 1.0,
        "ons_previsao": 2.0,
        "ons_programado": 2.0,
        "persistencia": 4.0,
    }
    assert m["skill_vs_ons_previsao"]["valor"] == 0.5  # 1 - 1/2
    assert m["skill_vs_ons_programado"]["valor"] == 0.5
    assert m["pct_dias_vencidos"] == 100.0
    assert m["erro_energia_dia_mwh"]["nossa"] == 24.0  # +1 MW x 24 h
    assert m["vies_mw"]["ons_previsao"] == 2.0
    assert m["skill_vs_ons_previsao"]["ic95"] is None  # < 30 dias: sem IC
    assert m["ganhamos"] is None


def test_ci_and_verdict_with_enough_days() -> None:
    rng = np.random.default_rng(0)
    df = _frame("2026-01-01", 40, noise=rng.normal(0, 0.3, 960))
    m = oc.compare(df, CAP)
    lo, hi = m["skill_vs_ons_previsao"]["ic95"]
    assert lo <= m["skill_vs_ons_previsao"]["valor"] <= hi and lo > 0
    assert m["ganhamos"] is True
    worse = oc.compare(
        _frame("2026-01-01", 40, ours=14.0, noise=rng.normal(0, 0.3, 960)), CAP
    )
    assert worse["ganhamos"] is False and worse["pct_dias_vencidos"] == 0.0


def test_sem_corte_drops_cut_and_unknown_hours() -> None:
    df = _frame("2026-01-01", 2)
    df.loc[df.index[:6], "cut"] = 5.0  # > 1 % de 100 MW
    df.loc[df.index[6:7], "cut"] = np.nan  # desconhecido também sai
    df.loc[df.index[:7], "ours"] = 100.0  # erro enorme, só nas horas excluídas
    com, sem = oc.compare(df, CAP), oc.compare(df, CAP, sem_corte=True)
    assert sem["n_horas"] == 48 - 7 and sem["rmse_mw"]["nossa"] == 1.0
    assert com["rmse_mw"]["nossa"] > 10
    assert sem["erro_energia_dia_mwh"]["n_dias"] == 1  # só o 2º dia está inteiro


def test_incomplete_days_are_dropped() -> None:
    df = _frame("2026-01-01", 2).iloc[:-3]
    assert len(oc.complete_days(df)) == 24


def test_payload_accumulating_and_series() -> None:
    bt = _frame("2025-06-01", 5)
    live = _frame("2026-10-01", 3, origem="ao_vivo")
    live = live.iloc[:-5]  # último dia incompleto
    payload = oc.ons_compare_payload({"x": pd.concat([bt, live])}, {"x": CAP})
    p = payload["plants"]["x"]
    w30, w90 = p["ao_vivo"]["janelas"]
    assert (w30["janela"], w30["n_dias"], w30["estado"]) == (30, 2, "acumulando")
    assert (
        w30["rotulo"] == "acumulando 2 de 30" and w90["rotulo"] == "acumulando 2 de 90"
    )
    assert w30["com_corte"]["skill_vs_ons_previsao"]["ic95"] is None
    assert (
        p["backtest"]["com_corte"]["n_dias"] == 5
        and p["backtest"]["de"] == "2025-06-01"
    )
    assert p["backtest"]["ultimos_90_dias"]["com_corte"]["n_dias"] == 5
    assert [r["origem"] for r in p["serie_diaria"]] == ["backtest"] * 5 + [
        "ao_vivo"
    ] * 2
    assert p["serie_diaria"][-1]["real_mwh"] == 240.0
    assert payload["notas"] and payload["janelas"] == [30, 90]


def test_reader_texts_follow_the_glossary() -> None:
    import re

    payload = oc.ons_compare_payload({"x": _frame("2025-06-01", 2)}, {"x": CAP})
    backtest_kind = payload["plants"]["x"]["backtest"]["tipo"]
    blob = " ".join([*payload["notas"], payload["criterio"], backtest_kind])
    for banned in (
        "BRT", "UTC", "backtest", "Backtest", "travad", "trava", "commit", "emissão",
        "pra ", "nossa_gfs", "val_previsao", "IC 95", "IC95", "apurad", "ganhamos",
    ):  # fmt: skip
        assert banned not in blob, banned
    assert not re.search(r"\d{4}-\d{2}-\d{2}", blob)  # no ISO date in prose
    assert not re.search(r"\d %", blob)  # always a non-breaking space before %
    assert "O ONS não documenta a origem nem o horário exato da previsão" in blob
    assert "Só vale como prova o placar ao vivo" in blob
    assert "13/10/2026" in blob and "Por isso, superar o ONS vale mais." in blob
    assert "1\u00a0%" in blob and "intervalo de 95\u00a0%" in blob


def test_payload_without_live_days() -> None:
    payload = oc.ons_compare_payload({"x": _frame("2025-06-01", 2)}, {"x": CAP})
    w30 = payload["plants"]["x"]["ao_vivo"]["janelas"][0]
    assert w30["rotulo"] == "acumulando 0 de 30" and w30["com_corte"] is None


def test_live_frame_joins_locked_log_realized_and_ons(tmp_path) -> None:
    idx = pd.date_range("2026-10-14", periods=24, freq="1h", tz=FORTALEZA_TZ)
    pd.DataFrame(
        {
            "plant_id": "x",
            "target_time": idx,
            "q50": 7.0,
            "persistence": 5.0,
            "model_sha256": "a" * 64,
        }
    ).to_parquet(tmp_path / "D+1_2026-10-13.parquet")
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame(
        {"timestamp": idx, "prev_mw": 8.0, "prog_mw": 6.0, "cut_mw": 0.0}
    ).to_parquet(cache / "x.parquet")
    realized = pd.Series(6.5, index=idx)
    df = oc.live_frame("x", realized, cache, tmp_path)
    assert len(df) == 24 and set(df["origem"]) == {"ao_vivo"}
    assert df.iloc[0][["y", "ours", "pers", "prev", "prog"]].tolist() == [
        6.5,
        7.0,
        5.0,
        8.0,
        6.0,
    ]
    assert len(oc.complete_days(df)) == 24


def _fake_model(archive, name: str, extra: list[str]) -> None:
    import gzip
    import json

    with gzip.open(archive / f"{name}.json.gz", "wt") as fh:
        json.dump({"meta": {"nwp_extra": extra}}, fh)


def test_model_kind_reads_archive_meta(tmp_path) -> None:
    _fake_model(tmp_path, "x_" + "a" * 12, ["icon_global"])
    _fake_model(tmp_path, "x_gfs_" + "b" * 12, [])
    assert oc.model_kind("x", "a" * 64, tmp_path) == "multi"
    assert oc.model_kind("x", "b" * 64, tmp_path) == "gfs"
    assert oc.model_kind("x", "c" * 64, tmp_path) == "desconhecido"


def test_model_kind_resolves_an_ensemble_sha_through_its_manifest(tmp_path) -> None:
    import json

    from models.d1_ensemble import ensemble_sha256

    arch, plants = tmp_path / "archive", tmp_path / "plants"
    arch.mkdir()
    plants.mkdir()
    prod = "a" * 64
    _fake_model(arch, "x_" + "a" * 12, ["icon_global"])
    members = {"ae": "1" * 64, "nhits": "2" * 64, "tft": "3" * 64}
    entries = {n: {"sha256": s} for n, s in members.items()}
    manifest = {"prod_sha256": prod, "members": entries}
    (plants / "x_ensemble.json").write_text(json.dumps(manifest))
    assert oc.model_kind("x", ensemble_sha256(prod, members), arch) == "multi"
    assert oc.model_kind("x", ensemble_sha256(prod, {"ae": "1" * 64}), arch) == "multi"
    assert oc.model_kind("x", "f" * 64, arch) == "desconhecido"
    assert oc.model_kind("x", "climatology", arch) == "desconhecido"


def test_live_frame_flags_model_and_keeps_gfs_only_for_gfs_days(tmp_path) -> None:
    arch = tmp_path / "arch"
    arch.mkdir()
    _fake_model(arch, "x_" + "a" * 12, [])
    _fake_model(arch, "x_" + "b" * 12, ["icon_global"])
    idx = pd.date_range("2026-10-14", periods=48, freq="1h", tz=FORTALEZA_TZ)
    sha = ["a" * 64] * 24 + ["b" * 64] * 24
    pd.DataFrame(
        {"plant_id": "x", "target_time": idx, "q50": 7.0, "persistence": 5.0,
         "model_sha256": sha}
    ).to_parquet(tmp_path / "D+1_2026-10-13.parquet")  # fmt: skip
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame(
        {"timestamp": idx, "prev_mw": 8.0, "prog_mw": 6.0, "cut_mw": 0.0}
    ).to_parquet(cache / "x.parquet")
    df = oc.live_frame("x", pd.Series(6.5, index=idx), cache, tmp_path, arch)
    assert df["modelo"].tolist() == ["gfs"] * 24 + ["multi"] * 24
    assert (
        df["ours_gfs"].iloc[:24].eq(7.0).all() and df["ours_gfs"].iloc[24:].isna().all()
    )
    payload = oc.ons_compare_payload({"x": df}, {"x": CAP})
    w = payload["plants"]["x"]["ao_vivo"]["janelas"][0]
    assert w["dias_por_modelo"] == {"gfs": 1, "multi": 1} and w["n_dias"] == 2
    assert "nossa_gfs" not in w["com_corte"]["rmse_mw"]  # um dia é multi
    only_gfs = oc.ons_compare_payload({"x": df.iloc[:24]}, {"x": CAP})
    assert (
        "nossa_gfs"
        in only_gfs["plants"]["x"]["ao_vivo"]["janelas"][0]["com_corte"]["rmse_mw"]
    )
    assert [r["modelo"] for r in payload["plants"]["x"]["serie_diaria"]] == [
        "gfs",
        "multi",
    ]


def test_backtest_reference_and_model_labels(tmp_path) -> None:
    gfs = _frame("2025-06-01", 40, ours=12.0)
    multi = _frame("2025-06-01", 40, ours=10.5)
    df = multi.assign(ours_gfs=gfs["ours"], modelo="multi")
    p = oc.ons_compare_payload({"x": df}, {"x": CAP})["plants"]["x"]["backtest"]
    m = p["com_corte"]
    assert p["modelo_nossa"] == "GFS + ECMWF IFS + ICON"
    assert m["rmse_mw"]["nossa"] == 0.5 and m["rmse_mw"]["nossa_gfs"] == 2.0
    assert m["skill_vs_nossa_gfs"]["valor"] == 0.75
    assert m["skill_gfs_vs_ons_previsao"]["valor"] == 0.0  # 2,0 contra 2,0
    assert m["ganhamos"] is True
    same = df.assign(ours=df["ours_gfs"])
    assert (
        oc.ons_compare_payload({"x": same}, {"x": CAP})["plants"]["x"]["backtest"][
            "modelo_nossa"
        ]
        == "GFS (só GFS)"
    )


def test_multi_q50_snapshot_is_written_and_used_without_processed(tmp_path) -> None:
    idx = pd.date_range("2025-06-01", periods=3, freq="1h", tz=FORTALEZA_TZ)
    proc, cache = tmp_path / "proc", tmp_path / "cache"
    proc.mkdir()
    cache.mkdir()
    pd.DataFrame({"target_time": idx, "q0.5": [1.0, 2.0, 3.0]}).to_parquet(
        proc / "operational_d1_preds_plant_x_b_mnwp.parquet"
    )
    first = oc.multi_q50("x", cache, proc)
    assert (
        first.tolist() == [1.0, 2.0, 3.0]
        and (cache / "backtest_multi_x.parquet").exists()
    )
    assert oc.multi_q50("x", cache, tmp_path / "vazio").tolist() == [1.0, 2.0, 3.0]
    assert oc.multi_q50("y", cache, tmp_path / "vazio") is None


def _write_backtest_inputs(tmp_path, seed_q50: float, old_q50: float):  # noqa: ANN202
    """Fake processed/, seed dir and ONS cache for one plant ``x`` (2 days)."""
    idx = pd.date_range("2025-06-02", periods=48, freq="1h", tz=FORTALEZA_TZ)
    proc, seeds, cache = tmp_path / "proc", tmp_path / "seeds", tmp_path / "cache"
    for d in (proc, seeds, cache):
        d.mkdir()
    pd.DataFrame(
        {"target_time": idx, "y": 10.0, "q0.5": 12.0, "same_hour_d1": 14.0}
    ).to_parquet(proc / "operational_d1_preds_plant_x_b.parquet")
    pd.DataFrame({"target_time": idx, "q0.5": old_q50}).to_parquet(
        proc / "operational_d1_preds_plant_x_b_mnwp.parquet"
    )
    pd.DataFrame(
        {"issue_date": idx.floor("D"), "hour": idx.hour, "target_time": idx,
         "q0.1": 0.0, "q0.5": seed_q50, "q0.9": 99.0}
    ).to_parquet(seeds / "calib_seed_x.parquet")  # fmt: skip
    pd.DataFrame(
        {"timestamp": idx, "prev_mw": 12.0, "prog_mw": 8.0, "cut_mw": 0.0}
    ).to_parquet(cache / "x.parquet")
    return proc, seeds, cache


def test_backtest_scores_the_production_q50_and_keeps_the_old_model(tmp_path) -> None:
    proc, seeds, cache = _write_backtest_inputs(tmp_path, seed_q50=10.5, old_q50=9.0)
    bt = oc.backtest_frame("x", cache, proc, seeds)
    assert (bt["ours"] == 10.5).all()  # q50 do calib_seed, não a do b_mnwp
    assert (bt["ours_old"] == 9.0).all() and (bt["ours_gfs"] == 12.0).all()
    assert (bt["modelo"] == "producao").all()
    p = oc.ons_compare_payload({"x": bt}, {"x": CAP})["plants"]["x"]["backtest"]
    r = p["com_corte"]["rmse_mw"]
    assert (r["nossa"], r["nossa_anterior"], r["nossa_gfs"]) == (0.5, 1.0, 2.0)
    assert p["com_corte"]["skill_vs_nossa_anterior"]["valor"] == 0.5
    assert p["com_corte"]["skill_anterior_vs_ons_previsao"]["valor"] == 0.5
    assert "modelo anterior" in p["modelo_anterior"]
    assert p["modelo_nossa"].startswith("produção")


def test_backtest_without_production_seed_falls_back_to_old_model(tmp_path) -> None:
    proc, seeds, cache = _write_backtest_inputs(tmp_path, seed_q50=10.5, old_q50=9.0)
    (seeds / "calib_seed_x.parquet").unlink()
    bt = oc.backtest_frame("x", cache, proc, seeds)
    assert (bt["ours"] == 9.0).all() and "ours_old" not in bt
    assert (bt["modelo"] == "multi").all()


def test_plant_without_pdp_code_is_named_in_a_warning(caplog) -> None:  # noqa: ANN001
    from data.plants import load_plants

    plants = load_plants()
    with_code = [p for p in plants if p.ons_pdp_code]
    nameless = plants[0].model_copy(update={"id": "sem_codigo", "ons_pdp_code": None})
    with caplog.at_level("WARNING", logger="ons_compare"):
        kept = oc.plants_with_pdp_code([*with_code, nameless])
    assert [p.id for p in kept] == [p.id for p in with_code]
    assert "sem_codigo" in caplog.text
