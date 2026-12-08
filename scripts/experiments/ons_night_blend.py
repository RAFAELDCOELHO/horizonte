#!/usr/bin/env python
"""H68 `night_blend`: the 13:00 D+1 (P) blended with the ONS O (`val_previsao`) and G (`val_programado`).

Pre-registered in docs/results/ons_night_blend.md (read it first). Only local caches, except
``--stage leak --refetch`` (two public GETs of the ONS bucket, nothing is written to the cache).

* ``--stage train``: per series and 6-h block, the weights ``(w_P, w_O, w_G)`` of the 15-point
  simplex grid with the lowest RMSE of the q50 on the 2025 issue days (P only unless >= 1.0 %
  better). Writes ``config/night_blend.toml`` (write-once) before any evaluation outside 2025.
* ``--stage leak``: the live ONS copies of ``data/ons_forecast/`` against the consolidated
  history of the same day (cache) and, with ``--refetch``, a fresh download.
* ``--stage describe``: P, O, G and C on the same eligible rows, and the gate G68 per series on
  the issue days 2026-01-01 .. 2026-10-12 (lower bound of the 95 % moving-block CI of 7 days
  > 0 on the RMSE of the q50 and the full CRPS, against P, O and G). Descriptive: no verdict.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ons_night_blend.py --stage train
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from night_blend import (  # noqa: F401 -- re-exported: the tests and the stages use them
    CONFIG,
    MAPPING,
    N_BLOCKS,
    SERIES,
    TECH,
    TZ,
    apply_weights,
    attach_ons,
    block_of,
    hourly_from_wide,
    key,
    load_weights,
    ne_codes,
)

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/results/ons_night_blend.md"
MAPPING_SRC = ROOT / "data/processed/ons_compare_ne/mapping.csv"
LIVE_DIR = ROOT / "data/ons_forecast"
PLANT_CACHE = ROOT / "data/operational/ons_forecast"
PDP_CODE = {"cacimbas": "IYCBS", "malhadinha": "MLEMAU"}
TRAIN = ("2025-01-01", "2025-12-31")
EVAL_START = "2026-01-01"
DEV_END = "2026-10-12"
MIN_GAIN = 0.01
ARMS = ("P", "O", "G", "C")
REFS = ("P", "O", "G")


def _grid() -> tuple[tuple[float, float, float], ...]:
    steps = [0.0, 0.25, 0.5, 0.75, 1.0]
    return tuple(
        (a, b, round(1.0 - a - b, 2))
        for a in steps
        for b in steps
        if a + b <= 1.0 + 1e-12
    )


GRID = _grid()
P_ONLY = (1.0, 0.0, 0.0)


def rmse(y: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(q, float)) ** 2)))


def choose_weights(
    y: np.ndarray,
    p: np.ndarray,
    o: np.ndarray,
    g: np.ndarray,
    *,
    min_gain: float = MIN_GAIN,
) -> tuple[float, float, float]:
    """The grid point with the lowest RMSE, unless it is not at least ``min_gain`` better than
    P only; a tie goes to the larger ``w_P``, then to the larger ``w_G``."""
    if len(y) == 0:
        return P_ONLY
    y, p, o, g = (np.asarray(a, float) for a in (y, p, o, g))
    scores = {w: rmse(y, w[0] * p + w[1] * o + w[2] * g) for w in GRID}
    base = scores[P_ONLY]
    ok = [w for w in GRID if w != P_ONLY and scores[w] <= base * (1.0 - min_gain)]
    if not ok:
        return P_ONLY
    return min(ok, key=lambda w: (round(scores[w], 9), -w[0], -w[2]))


def train_weights(
    rows: pd.DataFrame, *, solar: bool
) -> dict[int, tuple[float, float, float]]:
    """Weights per 6-h block from the 2025 issue days of ``rows`` (``issue_date``, ``hour``,
    ``y``, ``q0.5`` = P, ``o``, ``g`` and, for solar, ``clearsky_ghi``); holes are never filled."""
    day = pd.to_datetime(rows["issue_date"])
    ok = (day >= TRAIN[0]) & (day <= TRAIN[1])
    ok &= np.isfinite(rows[["y", "q0.5", "o", "g"]].to_numpy(float)).all(axis=1)
    if solar:
        ok &= rows["clearsky_ghi"] > 0
    sub = rows[ok]
    blocks = block_of(sub["hour"])
    out = {}
    for b in range(N_BLOCKS):
        s = sub[blocks == b]
        out[b] = choose_weights(
            s["y"].to_numpy(float),
            s["q0.5"].to_numpy(float),
            s["o"].to_numpy(float),
            s["g"].to_numpy(float),
        )
    return out


def gate_passes(cis: Mapping[tuple[str, str], tuple[float, float, float]]) -> bool:
    """G68 of a series: C against P, O and G, the lower bound of the CI > 0 on RMSE and CRPS."""
    return all(cis[(r, m)][1] > 0 for r in REFS for m in ("RMSE", "CRPS"))


def preregistration_sha256(text: str) -> str:
    """The awk of the doc: from the line '## Pré-registro' up to the line '## Resultado'
    (anchored at the line start: the text quotes the heading), trailing blanks off."""
    a = re.search(r"^## Pré-registro", text, re.M)
    b = re.search(r"^## Resultado", text, re.M)
    assert a is not None
    end = b.start() if b else len(text)
    return hashlib.sha256(text[a.start() : end].rstrip().encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Weights file
# --------------------------------------------------------------------------- #


def write_weights(
    path: Path,
    weights: Mapping[str, Mapping[int, Sequence[float]]],
    meta: Mapping[str, str],
) -> None:
    """``config/night_blend.toml``, write-once: [meta] then one [weights.<series>] per series."""
    if path.exists():
        raise FileExistsError(f"{path} exists: the weights are frozen (write-once)")
    lines = [
        "# H68 night_blend: weights (w_P, w_O, w_G) per series and 6-h target block (hour // 6).",
        "# Frozen by `ons_night_blend.py --stage train` on the 2025 issue days; docs/results/ons_night_blend.md.",
        "",
        "[meta]",
    ]
    lines += [f'{k} = "{v}"' for k, v in meta.items()]
    for s in weights:
        lines += ["", f"[weights.{s}]"]
        lines += [
            f"b{b} = [{', '.join(repr(float(x)) for x in weights[s][b])}]"
            for b in sorted(weights[s])
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# ONS series (hourly BRT; patamar 1 = 00:00-00:30)
# --------------------------------------------------------------------------- #


def long_to_wide(xp: pd.DataFrame) -> pd.DataFrame:
    """``ons_compare_ne.read_xprev`` rows (cod, patamar, prev, prog) in the archive's wide shape."""
    parts = []
    for prefix in ("prev", "prog"):
        t = xp.pivot(index="cod", columns="patamar", values=prefix).reindex(
            columns=range(1, 49)
        )
        t.columns = [f"{prefix}_{k:02d}" for k in t.columns]
        parts.append(t)
    return (
        pd.concat(parts, axis=1).reset_index().rename(columns={"cod": "cod_usinapdp"})
    )


def _days(first: date, last: date) -> dict[date, pd.DataFrame]:
    import ons_compare_ne as oc

    return oc.read_days(first, last)


def ons_history(
    series: str, first: date, last: date, mapping: pd.DataFrame
) -> pd.DataFrame:
    """Consolidated O and G, hourly, for the target days ``first``..``last`` (cache)."""
    import ons_compare_ne as oc

    if series in PDP_CODE:
        h = pd.read_parquet(PLANT_CACHE / f"{series}.parquet").set_index("timestamp")
        return h.rename(columns={"prev_mw": "o", "prog_mw": "g"})[["o", "g"]]
    days = _days(first, last)
    ne = oc.ne_series(days, mapping, TECH[series]).rename(
        columns={"prev": "o", "prog": "g"}
    )
    return ne


# --------------------------------------------------------------------------- #
# Frames of P (the eval_report machinery) with O and G attached
# --------------------------------------------------------------------------- #


def load_mapping() -> pd.DataFrame:
    return pd.read_csv(MAPPING)


def series_frame(series: str) -> tuple[pd.DataFrame, np.ndarray, Any]:
    """P's frame of ``series`` up to the end of the development period with O and G attached,
    the aligned dense quantiles of P (same row order) and the series spec."""
    from eval_report import build_series_frame, specs

    from evaluation.protocol import load_protocol

    spec = next(s for s in specs() if s.id == series)
    frame = build_series_frame(spec, load_protocol())
    dense = frame.attrs["dense"]
    frame.attrs = {}  # the dense arrays would break pandas' concat
    keep = (pd.to_datetime(frame["issue_date"]) <= DEV_END).to_numpy()
    frame, dense = frame[keep].reset_index(drop=True), dense[keep]
    last = (pd.Timestamp(DEV_END) + pd.Timedelta(days=1)).date()
    ons = ons_history(series, date(2024, 10, 1), last, load_mapping())
    cols = ["issue_date", "hour", "target_time", "y", "q0.1", "q0.5", "q0.9"]
    if "clearsky_ghi" in frame:
        cols.append("clearsky_ghi")
    out = attach_ons(frame[cols], ons)
    out["p_lo"], out["p_hi"] = (
        frame["conf_lo"].to_numpy(float),
        frame["conf_hi"].to_numpy(float),
    )
    return out, dense, spec


def stage_train(force: bool = False) -> str:
    import hashlib as h

    if CONFIG.exists() and not force:
        raise FileExistsError(f"{CONFIG} exists: the weights are frozen")
    weights: dict[str, dict[int, tuple[float, float, float]]] = {}
    lines = []
    for s in SERIES:
        rows, _, _ = series_frame(s)
        weights[s] = train_weights(rows, solar=TECH[s] == "sol")
        day = pd.to_datetime(rows["issue_date"])
        ok = (
            (day >= TRAIN[0])
            & (day <= TRAIN[1])
            & np.isfinite(rows[["y", "q0.5", "o", "g"]].to_numpy(float)).all(axis=1)
        )
        if TECH[s] == "sol":
            ok &= rows["clearsky_ghi"] > 0
        sub = rows[ok]
        lines.append(
            f"## {s}: {len(sub)} linhas de treino ({sub['issue_date'].nunique()} dias de emissão)"
        )
        for b in range(N_BLOCKS):
            m = block_of(sub["hour"]) == b
            w = weights[s][b]
            if m.sum():
                y = sub.loc[m, "y"].to_numpy(float)
                p, o, g = (sub.loc[m, c].to_numpy(float) for c in ("q0.5", "o", "g"))
                c = w[0] * p + w[1] * o + w[2] * g
                lines.append(
                    f"bloco {b}: n {int(m.sum())}, pesos (P,O,G) = {w}, RMSE treino P {rmse(y, p):.3f} O {rmse(y, o):.3f} G {rmse(y, g):.3f} C {rmse(y, c):.3f}"
                )
            else:
                lines.append(f"bloco {b}: sem linhas de treino, pesos {w}")
    if not MAPPING.exists():
        MAPPING.write_bytes(MAPPING_SRC.read_bytes())
    meta = {
        "hypothesis": "H68",
        "train_issue_days": f"{TRAIN[0]}..{TRAIN[1]}",
        "mapping_sha256": h.sha256(MAPPING.read_bytes()).hexdigest(),
        "min_gain": str(MIN_GAIN),
    }
    write_weights(CONFIG, weights, meta)
    lines.append(f"\nmapping {MAPPING.name} sha256 {meta['mapping_sha256']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# describe: P / O / G / C and the gate G68
# --------------------------------------------------------------------------- #


def c_arm(
    rows: pd.DataFrame, weights: Mapping[int, Sequence[float]], spec: Any
) -> tuple[pd.DataFrame, np.ndarray]:
    """C's replayed conformal frame and aligned dense quantiles (production calibrator), on the
    issue days from 2025-01-01, indexed like ``rows`` (NaN dense where C has no row)."""
    import shadow

    start = pd.to_datetime(rows["issue_date"]) >= TRAIN[0]
    raw = apply_weights(rows[start], weights, spec.capacity)
    fr, dense = shadow._frame(
        raw.drop(columns=["o", "g", "w_p", "w_o", "w_g", "p_lo", "p_hi"]), spec.tech
    )  # noqa: SLF001
    fr.index = raw.index
    full = np.full((len(rows), dense.shape[1]), np.nan)
    full[rows.index.get_indexer(raw.index)] = dense
    conf = pd.DataFrame(index=rows.index, columns=["conf_lo", "conf_hi"], dtype=float)
    conf.loc[fr.index, ["conf_lo", "conf_hi"]] = fr[["conf_lo", "conf_hi"]].to_numpy()
    q = pd.DataFrame(index=rows.index, columns=["q0.5"], dtype=float)
    q.loc[fr.index, "q0.5"] = fr["q0.5"].to_numpy()
    return pd.concat([q, conf], axis=1), full


def describe_series(
    series: str, weights: Mapping[int, Sequence[float]]
) -> tuple[str, dict]:
    from ne_scale_const import crps_block_skill

    from evaluation.probabilistic import crps_dense_per_obs
    from models.d1 import block_bootstrap_skill

    rows, p_dense, spec = series_frame(series)
    cap = spec.capacity
    cf, c_dense = c_arm(rows, weights, spec)
    day = pd.to_datetime(rows["issue_date"])
    ok = (
        (day >= TRAIN[0])
        & rows["y"].notna()
        & np.isfinite(rows[["o", "g", "q0.5"]].to_numpy(float)).all(axis=1)
    )
    ok &= (
        np.isfinite(p_dense).all(axis=1)
        & np.isfinite(c_dense).all(axis=1)
        & cf["conf_lo"].notna()
        & cf["conf_hi"].notna()
    )
    ok &= np.isfinite(cf["conf_lo"]) & np.isfinite(cf["conf_hi"])
    if spec.tech == "sol":
        ok &= rows["clearsky_ghi"] > 0
    y = rows["y"].to_numpy(float)
    q = {
        "P": rows["q0.5"].clip(0, cap).to_numpy(float),
        "O": rows["o"].to_numpy(float),
        "G": rows["g"].to_numpy(float),
        "C": cf["q0.5"].clip(0, cap).to_numpy(float),
    }
    q["M"] = 0.5 * (q["P"] + q["G"])
    crps = {
        "P": crps_dense_per_obs(np.nan_to_num(y), np.nan_to_num(p_dense)),
        "C": crps_dense_per_obs(np.nan_to_num(y), np.nan_to_num(c_dense)),
        "O": np.abs(y - q["O"]),
        "G": np.abs(y - q["G"]),
    }
    cover = {
        "P": (
            (y >= rows["p_lo"].clip(0, cap)) & (y <= rows["p_hi"].clip(0, cap))
        ).to_numpy(),
        "C": (
            (y >= cf["conf_lo"].clip(0, cap)) & (y <= cf["conf_hi"].clip(0, cap))
        ).to_numpy(),
    }
    dev = rows[ok]
    free = (pd.to_datetime(dev["issue_date"]) >= EVAL_START).to_numpy()
    lines = [
        f"## {series} ({spec.id}): {len(dev)} linhas elegíveis, {dev['issue_date'].nunique()} dias de emissão; 2026 fora da seleção: {int(free.sum())} linhas, {dev.loc[free, 'issue_date'].nunique()} dias",
        "",
    ]
    idx = dev.index

    def table(title: str, sel: np.ndarray) -> None:
        ii = idx[sel]
        yy = y[ii]
        recs = {}
        for a in (*ARMS, "M"):
            r = {
                "RMSE": rmse(yy, q[a][ii]),
                "viés %": 100 * float((q[a][ii] - yy).sum() / yy.sum()),
                "P(y<=q50)": float(np.mean(yy <= q[a][ii])),
            }
            r["CRPS"] = float(crps[a][ii].mean()) if a in crps else np.nan
            r["cob 80 %"] = float(cover[a][ii].mean()) if a in cover else np.nan
            recs[a] = r
        lines.append(
            f"### {title} (n = {len(ii)})\n{pd.DataFrame(recs).T.round(3).to_markdown()}\n"
        )

    all_ = np.ones(len(idx), bool)
    table("2026 fora da seleção (2026-01-01..2026-10-12)", free)
    table("2025 (treino dos pesos; in-sample)", ~free)
    table("desenvolvimento total", all_)
    hours = rows.loc[idx, "hour"].to_numpy(int)
    blk = block_of(hours)
    for b in range(N_BLOCKS):
        sel = free & (blk == b)
        if sel.sum():
            table(
                f"2026 fora da seleção, bloco {b} ({6 * b:02d}-{6 * b + 5:02d} h-alvo), pesos {tuple(weights[b])}",
                sel,
            )
    lines.append(
        "### Portão G68: ganho de C (positivo = C melhor), IC 95 % de bloco móvel de 7 dias, 2026 fora da seleção\n"
    )
    ii = idx[free]
    days = dev.loc[free, "issue_date"].to_numpy()
    cis: dict[tuple[str, str], tuple[float, float, float]] = {}
    for ref in (*REFS, "M"):
        rm = block_bootstrap_skill(y[ii], q["C"][ii], q[ref][ii], days)
        if ref == "M":
            lines.append(
                f"* C contra M = (P+G)/2 (informativo): RMSE do q50 {100 * rm[0]:+.2f} % [{100 * rm[1]:+.2f}; {100 * rm[2]:+.2f}]"
            )
            continue
        cr = crps_block_skill(crps["C"][ii], crps[ref][ii], days)
        cis[(ref, "RMSE")], cis[(ref, "CRPS")] = rm, cr
        note = " (CRPS contra um ponto: |y−x|, favorece C)" if ref in ("O", "G") else ""
        lines.append(
            f"* C contra {ref}: RMSE do q50 {100 * rm[0]:+.2f} % [{100 * rm[1]:+.2f}; {100 * rm[2]:+.2f}]; CRPS completo {100 * cr[0]:+.2f} % [{100 * cr[1]:+.2f}; {100 * cr[2]:+.2f}]{note}"
        )
    verdict = gate_passes(cis)
    lines.append(f"\n**G68 {series}: {'VALE' if verdict else 'NÃO VALE'}**\n")
    # informative: the same on the whole development period
    ii2 = idx
    days2 = dev["issue_date"].to_numpy()
    for ref in REFS:
        rm = block_bootstrap_skill(y[ii2], q["C"][ii2], q[ref][ii2], days2)
        cr = crps_block_skill(crps["C"][ii2], crps[ref][ii2], days2)
        lines.append(
            f"* (informativo, desenvolvimento total) C contra {ref}: RMSE {100 * rm[0]:+.2f} % [{100 * rm[1]:+.2f}; {100 * rm[2]:+.2f}]; CRPS {100 * cr[0]:+.2f} % [{100 * cr[1]:+.2f}; {100 * cr[2]:+.2f}]"
        )
    return "\n".join(lines) + "\n", {"gate": verdict, "cis": cis}


def stage_describe() -> str:
    weights = load_weights()
    out, gates = [], {}
    for s in SERIES:
        text, res = describe_series(s, weights[s])
        out.append(text)
        gates[s] = res["gate"]
    m = sum(gates.values())
    out.append(
        "## Resumo do portão G68\n"
        + "\n".join(f"* {s}: {'VALE' if v else 'NÃO VALE'}" for s, v in gates.items())
        + f"\n\nm da família de produto = {m}\n"
    )
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# leak: live copies against the consolidated history
# --------------------------------------------------------------------------- #


def leak_summary(n_live: int, n_overlap: int) -> str:
    """The leak block's closing line. The overlap is the days with the live copy AND the
    consolidated file (what the pre-registration's ">= 30 dias de sobreposição" counts, the
    digest's count_overlap); the live copies alone are not overlap (2026-11-12: 27 vs 1)."""
    head = (
        "\nRMSE contra o realizado: indisponível (o `ons_hourly` ainda não cobre os dias de programação ao vivo). "
        f"Sobreposição de {n_overlap} dia(s) ({n_live} cópias ao vivo)"
    )
    if n_overlap < 30:
        return (
            head
            + ": < 30: **insuficiente** para o rótulo de vazamento material; só os números acima."
        )
    return (
        head
        + ": o rótulo de vazamento material se avalia pela regra do pré-registro (não calculado aqui)."
    )


def stage_leak(refetch: bool = False) -> str:
    import ons_compare_ne as oc
    from archive_ons_forecast import make_client, read_day, url_for

    mapping = load_mapping()
    codes = {
        "cacimbas": {PDP_CODE["cacimbas"]},
        "malhadinha": {PDP_CODE["malhadinha"]},
        "ne_eol": ne_codes(mapping, "eol"),
        "ne_sol": ne_codes(mapping, "sol"),
    }
    files = sorted(LIVE_DIR.glob("*.csv.xz"))
    lines = [
        f"cópias ao vivo: {len(files)} dias ({', '.join(f.name[:10] for f in files)}); regra do pré-registro: avaliar o rótulo com >= 30 dias de sobreposição.\n"
    ]
    rec = []
    with make_client() as client:
        for f in files:
            day = date.fromisoformat(f.name[:10])
            meta, live = read_day(f)
            versions: dict[str, pd.DataFrame | None] = {}
            gz = oc.XPREV / f"{day:%Y_%m_%d}.csv.gz"
            versions["cache"] = (
                long_to_wide(oc._read_xprev_gz(gz)) if gz.exists() else None
            )  # noqa: SLF001
            same_bytes = None
            if refetch:
                resp = client.get(url_for(day))
                if resp.status_code == 200:
                    versions["rebaixado"] = long_to_wide(oc.read_xprev(resp.content))
                    same_bytes = hashlib.sha256(resp.content).hexdigest() == meta.get(
                        "sha256"
                    )
            for vname, wide in versions.items():
                if wide is None:
                    rec.append({"dia": day, "versão": vname, "arquivo": "ausente"})
                    continue
                common = sorted(
                    set(live["cod_usinapdp"].str.strip()) & set(wide["cod_usinapdp"])
                )
                a = (
                    live.assign(cod_usinapdp=live["cod_usinapdp"].str.strip())
                    .set_index("cod_usinapdp")
                    .loc[common]
                )
                b = wide.set_index("cod_usinapdp").loc[common]
                cols = [c for c in a.columns if c.startswith(("prev_", "prog_"))]
                diff = (a[cols].astype(float) - b[cols].astype(float)).abs()
                row: dict[str, Any] = {
                    "dia": day,
                    "versão": vname,
                    "pontos": len(common),
                    "pontos iguais %": round(
                        100 * float((diff.fillna(0) < 0.005).all(axis=1).mean()), 1
                    ),
                    "bytes iguais": same_bytes if vname == "rebaixado" else "n/d",
                    "last_modified ao vivo": meta.get("last_modified"),
                }
                for s, cs in codes.items():
                    hl = hourly_from_wide(live, cs, day)
                    hh = hourly_from_wide(wide, cs, day)
                    for col in ("o", "g"):
                        d = (hl[col] - hh[col]).abs().dropna()
                        row[f"{s} {col.upper()} |dif| MW"] = (
                            round(float(d.mean()), 3) if len(d) else np.nan
                        )
                        row[f"{s} {col.upper()} nível MW"] = round(
                            float(hl[col].mean()), 1
                        )
                rec.append(row)
    lines.append(pd.DataFrame(rec).to_markdown(index=False))
    overlap = sum(r["versão"] == "cache" and r.get("arquivo") != "ausente" for r in rec)
    lines.append(leak_summary(len(files), overlap))
    return "\n".join(lines)


SEED_DIR = ROOT / "data/operational/night"
SEED_COLUMNS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


def stage_seed() -> str:
    """The seed of C's calibration history (docs: \"A semente de C\"): C's raw quantiles for the
    issue days 2025-01-01 .. 2026-10-12 with the frozen weights, write-once, versioned
    (the emission has no ONS history cache in CI)."""
    weights = load_weights()
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for s in SERIES:
        path = SEED_DIR / f"seed_{s}.parquet"
        if path.exists():
            raise FileExistsError(f"{path} exists: the seed is write-once")
        rows, _, spec = series_frame(s)
        start = pd.to_datetime(rows["issue_date"]) >= TRAIN[0]
        raw = apply_weights(rows[start], weights[s], spec.capacity)[SEED_COLUMNS]
        raw = raw.sort_values(["issue_date", "hour"]).reset_index(drop=True)
        raw.to_parquet(path)
        lines.append(
            f"{s}: {len(raw)} linhas, {raw['issue_date'].nunique()} dias -> {path}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage", choices=("train", "seed", "leak", "describe"), required=True
    )
    parser.add_argument(
        "--refetch", action="store_true", help="leak: also GET the files again"
    )
    args = parser.parse_args(argv)
    if args.stage == "train":
        print(stage_train())
    elif args.stage == "seed":
        print(stage_seed())
    elif args.stage == "leak":
        print(stage_leak(args.refetch))
    else:
        print(stage_describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
