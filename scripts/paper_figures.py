"""Figuras de dados dos papers do Horizonte (PDF vetorial, en e pt).

Lê os dados e os docs do repositório (somente leitura) e escreve, para cada figura,
``paper/horizonte/figures/{en,pt}/<nome>.pdf``. O contorno dos estados é o GeoJSON do
IBGE em ``paper/horizonte/data/`` (baixado uma vez, ver ``fetch_geojson``).

    PYTHONPATH=src:scripts .venv/bin/python scripts/paper_figures.py [nome ...]

Com ``--png docs/img``, escreve também o PNG em português que o README mostra.

Sem argumento gera todas. Figura sem dado (por exemplo ``hypotheses_forest`` antes de
existir ``paper/horizonte/hypotheses.csv``) sai como "pending": nada é inventado.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FuncFormatter, MultipleLocator

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "horizonte"
OUT = PAPER / "figures"
GEOJSON = PAPER / "data" / "br_uf_ibge.geojson"
IBGE_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR"
    "?formato=application/vnd.geo%2Bjson&qualidade=minima&intrarregiao=UF"
)
HYPOTHESES = PAPER / "hypotheses.csv"
RESULTS = ROOT / "docs" / "results"
GATE = ROOT / "data" / "processed" / "plan_cut_state" / "gate.json"

logger = logging.getLogger("paper_figures")

COL, PAGE = 3.5, 7.2  # largura de coluna e de página (in)

PAL = {
    "blue": "#29a8df",
    "blue_mid": "#1a75bb",
    "blue_dark": "#1d4f9c",
    "graphite": "#3a3a3c",
    "text": "#2a2c30",
    "wind": "#1a75bb",
    "wind_hi": "#3cc0ee",
    "solar": "#e09a1e",
    "solar_dark": "#b8620a",
    "ene": "#8fb3cf",
    "cnf": "#7d96ae",
    "rel": "#8f78ff",
    "ok": "#2e9e5b",
    "alert": "#d9534f",
    "grid": "#e3ebf2",
    "neutral": "#8a94a0",
    "land": "#eef4f9",
    "land_edge": "#9fb6c9",
    "other_land": "#f7f9fb",
    "other_edge": "#d5dee7",
}
SERIES = ["ne_sol", "ne_eol", "cacimbas", "malhadinha"]
SERIES_COLOR = {
    "ne_sol": PAL["solar"],
    "ne_eol": PAL["wind"],
    "cacimbas": PAL["blue_dark"],
    "malhadinha": PAL["blue"],
}

TXT: dict[str, dict[str, str]] = {
    "en": {
        "ne_sol": "NE solar",
        "ne_eol": "NE wind",
        "cacimbas": "Cacimbas",
        "malhadinha": "Malhadinha",
        "year_2025": "2025",
        "year_2026": "2026",
        "total": "Full period",
        "skill_y": "Skill vs persistence (1 − RMSE ratio)",
        "hour_x": "Target hour of day (UTC−3)",
        "cov_y": "Coverage of the 80 % interval",
        "cov_band": "0.77–0.83",
        "cov_nominal": "Nominal 0.80",
        "pit_x": "PIT",
        "pit_y": "Share of hours",
        "pit_uniform": "Uniform (0.10)",
        "rel_x": "Nominal quantile level τ",
        "rel_y": "Observed − nominal frequency",
        "fan_band": "80 % interval (q10–q90)",
        "fan_q50": "Forecast q50",
        "fan_real": "Realized",
        "fan_cut": "ONS curtailment (stacked)",
        "fan_cac_y": "Cacimbas power (MW)",
        "fan_ne_y": "NE wind power (GW)",
        "cut_y": "Curtailed share of potential generation (%)",
        "cut_wind": "NE wind (all plants)",
        "cut_solar": "NE solar (all plants)",
        "cut_cac": "Cacimbas by reason",
        "cut_cac_total": "Cacimbas (wind plant)",
        "ENE": "ENE (energy)",
        "CNF": "CNF (reliability)",
        "REL": "REL (ext. unavail.)",
        "OTHER": "Other",
        "forest_x": "Gain or skill with 95 % CI (%, symlog scale)",
        "forest_pass": "Passed",
        "forest_fail": "Failed",
        "forest_desc": "Descriptive",
        "forest_shadow": "Passed, in shadow",
        "forest_pending": "Pending",
        "forest_thr": "2 % threshold",
        "h81_y": "CRPS gain, plan-cut-state vs production (%)",
        "h81_thr": "2 % gate",
        "block": "Target-hour block (UTC−3)",
        "tercile": "Tercile of plan_sin_dia",
        "low": "low",
        "mid": "middle",
        "high": "high",
        "ons_y": "RMSE reduction vs ONS (%)",
        "ons_prev": "ONS forecast\n(val_previsao)",
        "ons_prog": "ONS schedule\n(val_programado)",
        "map_wind": "Wind NWP points (area ∝ MW)",
        "map_solar": "Solar NWP points (area ∝ MW)",
        "map_plants": "Cacimbas and Malhadinha (CE)",
        "map_size": "MW weight",
        "dec": ".",
        "wd": "Mon Tue Wed Thu Fri Sat Sun",
        "mo": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec",
        "west": "W",
        "ufs": "MA PI CE RN PB PE AL SE BA",
    },
    "pt": {
        "ne_sol": "NE solar",
        "ne_eol": "NE eólica",
        "cacimbas": "Cacimbas",
        "malhadinha": "Malhadinha",
        "year_2025": "2025",
        "year_2026": "2026",
        "total": "Período todo",
        "skill_y": "Skill vs persistência (1 − razão de RMSE)",
        "hour_x": "Hora-alvo do dia (UTC−3)",
        "cov_y": "Cobertura do intervalo de 80 %",
        "cov_band": "0,77–0,83",
        "cov_nominal": "Nominal 0,80",
        "pit_x": "PIT",
        "pit_y": "Fração das horas",
        "pit_uniform": "Uniforme (0,10)",
        "rel_x": "Nível de quantil nominal τ",
        "rel_y": "Frequência observada − nominal",
        "fan_band": "Intervalo de 80 % (q10–q90)",
        "fan_q50": "Previsão q50",
        "fan_real": "Realizado",
        "fan_cut": "Corte do ONS (empilhado)",
        "fan_cac_y": "Potência de Cacimbas (MW)",
        "fan_ne_y": "Potência eólica do NE (GW)",
        "cut_y": "Fração cortada da geração potencial (%)",
        "cut_wind": "NE eólica (todas as usinas)",
        "cut_solar": "NE solar (todas as usinas)",
        "cut_cac": "Cacimbas por motivo",
        "cut_cac_total": "Cacimbas (usina eólica)",
        "ENE": "ENE (energia)",
        "CNF": "CNF (confiabilidade)",
        "REL": "REL (indisp. ext.)",
        "OTHER": "Outros",
        "forest_x": "Ganho ou skill com IC de 95 % (%, escala symlog)",
        "forest_pass": "Passou",
        "forest_fail": "Falhou",
        "forest_desc": "Descritiva",
        "forest_shadow": "Passou, em sombra",
        "forest_pending": "Pendente",
        "forest_thr": "Limiar de 2 %",
        "h81_y": "Ganho de CRPS, plan-cut-state vs produção (%)",
        "h81_thr": "Portão de 2 %",
        "block": "Bloco de hora-alvo (UTC−3)",
        "tercile": "Tercil de plan_sin_dia",
        "low": "baixo",
        "mid": "médio",
        "high": "alto",
        "ons_y": "Redução do RMSE vs ONS (%)",
        "ons_prev": "Previsão do ONS\n(val_previsao)",
        "ons_prog": "Programação do ONS\n(val_programado)",
        "map_wind": "Pontos de NWP eólicos (área ∝ MW)",
        "map_solar": "Pontos de NWP solares (área ∝ MW)",
        "map_plants": "Cacimbas e Malhadinha (CE)",
        "map_size": "Peso em MW",
        "dec": ",",
        "wd": "seg ter qua qui sex sáb dom",
        "mo": "jan fev mar abr mai jun jul ago set out nov dez",
        "west": "O",
        "ufs": "MA PI CE RN PB PE AL SE BA",
    },
}


def tr(lang: str, key: str) -> str:
    return TXT[lang][key]


# --------------------------------------------------------------------------- #
# Estilo e utilidades
# --------------------------------------------------------------------------- #


def style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "text.color": PAL["text"],
            "axes.labelcolor": PAL["text"],
            "xtick.color": PAL["text"],
            "ytick.color": PAL["text"],
            "axes.edgecolor": PAL["graphite"],
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": PAL["grid"],
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def num_fmt(lang: str, decimals: int = 0, scale: float = 1.0, sign: bool = False):
    """Formatador de eixo com vírgula decimal em português."""
    sep = tr(lang, "dec")

    def f(v: float, _pos: int) -> str:
        x = v * scale
        s = (
            f"{x:+.{decimals}f}"
            if sign and round(x, decimals) != 0
            else f"{x:.{decimals}f}"
        )
        s = s.replace("-", "−")
        return s.replace(".", sep)

    return FuncFormatter(f)


def dec(lang: str, x: float, nd: int = 2, sign: bool = False) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", tr(lang, "dec"))


def save(fig: plt.Figure, name: str, lang: str, png: Path | None = None) -> Path:
    path = OUT / lang / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"Creator": "scripts/paper_figures.py", "CreationDate": None},
    )
    if png is not None and lang == "pt":  # the README is in Portuguese
        png.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            png / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.03,
            metadata={"Software": None},
        )  # fmt: skip
    plt.close(fig)
    return path


def panel_tag(ax: plt.Axes, tag: str) -> None:
    ax.text(
        -0.02,
        1.04,
        tag,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def to_float(s: str) -> float:
    """'−0,058' / '2 110' / '+0,19' -> float (vírgula decimal, menos unicode)."""
    t = re.sub(r"[\s  *`]", "", s).replace("−", "-").replace(",", ".")
    return float(t)


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #


@cache
def frames() -> dict:
    """{id: (Spec, frame)} das quatro séries, com o intervalo entregue (conf_lo/hi)."""
    import eval_report as er

    from evaluation.protocol import PROTOCOL_PATH, load_protocol

    protocol = load_protocol(PROTOCOL_PATH)
    return {s.id: (s, er.build_series_frame(s, protocol)) for s in er.specs()}


@cache
def dev_rows() -> dict[str, pd.DataFrame]:
    """Linhas pontuadas do período de desenvolvimento (mesma máscara do relatório)."""
    import eval_report as er

    out = {}
    for sid, (spec, f) in frames().items():
        ok = er.eligible(f, "dev", spec).to_numpy()
        sub = f[ok].copy()
        sub["_dense"] = list(f.attrs["dense"][ok])
        out[sid] = sub
    return out


def fetch_geojson() -> None:
    """Baixa uma vez as malhas por UF do IBGE (única escrita de rede do script)."""
    import urllib.request

    GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(IBGE_URL, timeout=60) as r:  # noqa: S310
        GEOJSON.write_bytes(r.read())


def md_rows(path: Path, prefix: str) -> list[list[str]]:
    """Células das linhas de tabela markdown cuja primeira célula começa com prefix."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0].startswith(prefix):
                rows.append(cells)
    return rows


# --------------------------------------------------------------------------- #
# 1. map_ne
# --------------------------------------------------------------------------- #

NE_CODES = {21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL"}
NE_CODES |= {28: "SE", 29: "BA"}


def _centroid(ring: np.ndarray) -> tuple[float, float]:
    x, y = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2
    return (
        float(((x + x1) * cross).sum() / (6 * a)),
        float(((y + y1) * cross).sum() / (6 * a)),
    )


def nwp_points(doc: str, prefix: str) -> pd.DataFrame:
    rows = []
    for c in md_rows(RESULTS / doc, prefix):
        if re.fullmatch(rf"{prefix}\d\d", c[0]):
            rows.append(
                {
                    "id": c[0],
                    "mw": to_float(c[-3]),
                    "lat": to_float(c[-2]),
                    "lon": to_float(c[-1]),
                }
            )
    return pd.DataFrame(rows)


def fig_map_ne(lang: str) -> plt.Figure | None:
    if not GEOJSON.exists():
        fetch_geojson()
    gj = json.loads(GEOJSON.read_text())
    wind = nwp_points("ne_nwp_points.md", "wp")
    solar = nwp_points("ne_solar_points.md", "sp")
    if len(wind) != 18 or len(solar) != 12:
        raise ValueError(f"pontos de NWP: {len(wind)} eólicos, {len(solar)} solares")
    from data.plants import load_plants

    plants = load_plants()

    fig, ax = plt.subplots(figsize=(PAGE * 0.62, 4.6))
    ax.grid(False)
    for s in ("left", "bottom", "top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_aspect(1 / np.cos(np.radians(9)))
    labels = dict(zip(NE_CODES, tr(lang, "ufs").split(), strict=True))
    for feat in gj["features"]:
        code = int(feat["properties"]["codarea"])
        geom = feat["geometry"]
        polys = (
            geom["coordinates"]
            if geom["type"] == "MultiPolygon"
            else [geom["coordinates"]]
        )
        rings = [np.asarray(p[0]) for p in polys]
        ne = code in NE_CODES
        for ring in rings:
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    fc=PAL["land"] if ne else PAL["other_land"],
                    ec=PAL["land_edge"] if ne else PAL["other_edge"],
                    lw=0.7 if ne else 0.4,
                    zorder=1,
                )
            )
        if ne:
            cx, cy = _centroid(max(rings, key=len))
            # RN e PB: rótulo no mar, para não cobrir os pontos
            at = {"RN": (-34.55, -5.3), "PB": (-34.55, -7.1)}.get(
                labels[code], (cx, cy)
            )
            ax.text(
                at[0],
                at[1],
                labels[code],
                fontsize=6.5,
                color=PAL["land_edge"],
                fontweight="bold",
                ha="center",
                va="center",
                zorder=2,
            )
    wmax = float(max(wind.mw.max(), solar.mw.max()))

    def area(mw):
        return 8 + 70 * np.asarray(mw) / wmax

    ax.scatter(
        wind.lon, wind.lat, s=area(wind.mw), c=PAL["wind"], ec="white", lw=0.5,
        alpha=0.9, zorder=3,
    )  # fmt: skip
    ax.scatter(
        solar.lon, solar.lat, s=area(solar.mw), c=PAL["solar"], marker="s",
        ec="white", lw=0.5, alpha=0.95, zorder=4,
    )  # fmt: skip
    ax.scatter(
        [p.lon for p in plants], [p.lat for p in plants], s=60, marker="*",
        c=PAL["blue_dark"], ec="white", lw=0.6, zorder=6,
    )  # fmt: skip
    pl = plants[0]
    ax.annotate(
        tr(lang, "map_plants"),
        (pl.lon, pl.lat),
        xytext=(-47.9, -1.95),
        fontsize=6.5,
        color=PAL["blue_dark"],
        arrowprops={"arrowstyle": "-", "color": PAL["blue_dark"], "lw": 0.6},
        va="center",
        zorder=7,
    )
    ax.set_xlim(-48.2, -34.2)
    ax.set_ylim(-18.2, -1.4)
    w = tr(lang, "west")
    ax.set_xticks([-46, -42, -38, -34])
    ax.set_xticklabels([f"{-x}°{w}" for x in (-46, -42, -38, -34)])
    ax.set_yticks([-16, -12, -8, -4])
    ax.set_yticklabels([f"{-y}°S" for y in (-16, -12, -8, -4)])
    ax.tick_params(length=2, color=PAL["other_edge"])
    handles = [
        Line2D([], [], marker="o", ls="", mfc=PAL["wind"], mec="white", ms=6),
        Line2D([], [], marker="s", ls="", mfc=PAL["solar"], mec="white", ms=6),
        Line2D([], [], marker="*", ls="", mfc=PAL["blue_dark"], mec="white", ms=9),
    ]
    names = [tr(lang, "map_wind"), tr(lang, "map_solar"), tr(lang, "map_plants")]
    leg = ax.legend(handles, names, loc="lower left", fontsize=6.5, borderaxespad=0.2)
    ax.add_artist(leg)
    size_h = [
        ax.scatter([], [], s=area(m), c=PAL["neutral"], ec="white", lw=0.5)
        for m in (500, 1500, 2500)
    ]
    ax.legend(
        size_h,
        ["500 MW", "1 500 MW", "2 500 MW"],
        title=tr(lang, "map_size"),
        title_fontsize=6.5,
        loc="lower right",
        fontsize=6.5,
        labelspacing=1.1,
        borderaxespad=0.2,
    )
    return fig


# --------------------------------------------------------------------------- #
# 2. skill_by_series
# --------------------------------------------------------------------------- #


@cache
def skill_table() -> dict[str, dict[str, tuple[float, float, float]]]:
    from models.d1 import block_bootstrap_skill

    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for sid, (_, f) in frames().items():
        d = f[f["phase"] == "dev"].dropna(subset=["y", "persistence", "q0.5"])
        year = d["issue_date"].dt.year
        out[sid] = {}
        for key, g in (
            ("2025", d[year == 2025]),
            ("2026", d[year == 2026]),
            ("total", d),
        ):
            out[sid][key] = block_bootstrap_skill(
                g["y"],
                g["q0.5"],
                g["persistence"],
                g["issue_date"].to_numpy(),
                block_days=1,  # bootstrap por dia, como operational_d1.md e o GUIA
            )
    return out


def fig_skill_by_series(lang: str) -> plt.Figure | None:
    tab = skill_table()
    fig, ax = plt.subplots(figsize=(PAGE, 2.7))
    w = 0.26
    alphas = {"2025": 0.42, "2026": 0.7, "total": 1.0}
    for i, sid in enumerate(SERIES):
        for j, key in enumerate(("2025", "2026", "total")):
            v, lo, hi = tab[sid][key]
            x = i + (j - 1) * (w + 0.03)
            ax.bar(x, v, w, color=SERIES_COLOR[sid], alpha=alphas[key], lw=0, zorder=2)
            ax.errorbar(
                x, v, yerr=[[v - lo], [hi - v]], color=PAL["graphite"], lw=0.8,
                capsize=1.8, capthick=0.8, zorder=3,
            )  # fmt: skip
            ax.text(
                x, hi + 0.012, dec(lang, v, 2), ha="center", va="bottom", fontsize=6.2,
                fontweight="bold" if key == "total" else "normal",
            )  # fmt: skip
    ax.set_xticks(range(len(SERIES)))
    ax.set_xticklabels([tr(lang, s) for s in SERIES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.56)
    ax.yaxis.set_major_formatter(num_fmt(lang, 1))
    ax.set_ylabel(tr(lang, "skill_y"))
    ax.legend(
        [Patch(fc=PAL["graphite"], alpha=a) for a in alphas.values()],
        [tr(lang, "year_2025"), tr(lang, "year_2026"), tr(lang, "total")],
        ncol=3,
        loc="upper right",
    )
    return fig


# --------------------------------------------------------------------------- #
# 3. fan_week
# --------------------------------------------------------------------------- #


@cache
def week_data() -> dict:
    """Semana escolhida e as séries (Cacimbas e NE eólica) com o corte do ONS."""
    from data.cut_features import load_cut_hourly
    from data.plants import load_plants

    plant = next(p for p in load_plants() if p.id == "cacimbas")
    cut_cac = load_cut_hourly(plant)
    ne_cut = pd.read_parquet(ROOT / "data/processed/ons_curtailment_hourly_eol.parquet")
    dev = dev_rows()
    cac = dev["cacimbas"].set_index("target_time")
    ne = dev["ne_eol"].set_index("target_time")
    cac = cac.assign(cut=cut_cac.reindex(cac.index))
    ne = ne.assign(cut=ne_cut["cut_mw"].reindex(ne.index))
    common = cac.index.intersection(ne.index)
    cac, ne = cac.loc[common], ne.loc[common]
    ok = cac["cut"].notna() & ne["cut"].notna()
    cac, ne = cac[ok], ne[ok]
    # Regra (fixada no código): semana de 7 dias com corte visível nas duas séries
    # (20–35 % do potencial em Cacimbas, 20–30 % no NE) e cobertura semanal do
    # intervalo de 80 % mais perto do nominal, para não escolher uma semana boa
    # nem ruim demais.
    best, best_dev = None, 9.0
    days = pd.date_range(
        cac.index.min().normalize(), cac.index.max().normalize(), freq="D"
    )
    for d0 in days[:-7]:
        sl = slice(d0, d0 + pd.Timedelta(days=7) - pd.Timedelta(hours=1))
        a, b = cac.loc[sl], ne.loc[sl]
        if len(a) != 168 or len(b) != 168:
            continue
        sa = a["cut"].sum() / (a["cut"].sum() + a["y"].sum())
        sb = b["cut"].sum() / (b["cut"].sum() + b["y"].sum())
        if not (0.20 <= sa <= 0.35 and 0.20 <= sb <= 0.30):
            continue
        cov = [
            ((x["y"] >= x["conf_lo"]) & (x["y"] <= x["conf_hi"])).mean() for x in (a, b)
        ]
        dev_ = sum(abs(c - 0.8) for c in cov)
        if dev_ < best_dev:
            best, best_dev = d0, dev_
    assert best is not None
    sl = slice(best, best + pd.Timedelta(days=7) - pd.Timedelta(hours=1))
    logger.info(
        "fan_week: semana de %s (desvio de cobertura %.3f)", best.date(), best_dev
    )
    return {"start": best, "cac": cac.loc[sl], "ne": ne.loc[sl]}


def fig_fan_week(lang: str) -> plt.Figure | None:
    wk = week_data()
    start = wk["start"]
    wd = tr(lang, "wd").split()
    mo = tr(lang, "mo").split()
    fig, axes = plt.subplots(2, 1, figsize=(PAGE, 4.5), sharex=True)
    for ax, key, ylab, scale in (
        (axes[0], "cac", tr(lang, "fan_cac_y"), 1.0),
        (axes[1], "ne", tr(lang, "fan_ne_y"), 1e-3),
    ):
        d = wk[key]
        t = d.index.tz_localize(None) if d.index.tz is not None else d.index
        y, lo, hi = d["y"] * scale, d["conf_lo"] * scale, d["conf_hi"] * scale
        q50, cut = d["q0.5"] * scale, d["cut"] * scale
        ax.fill_between(t, lo, hi, color=PAL["wind_hi"], alpha=0.28, lw=0, zorder=1)
        ax.fill_between(
            t, y, y + cut, facecolor=PAL["ene"], edgecolor=PAL["blue_dark"],
            hatch="////", lw=0, alpha=0.75, zorder=2,
        )  # fmt: skip
        ax.plot(t, q50, color=PAL["wind"], lw=1.3, zorder=4)
        ax.plot(t, y, color=PAL["graphite"], lw=1.0, zorder=5)
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(num_fmt(lang, 0 if key == "cac" else 0))
        ax.set_xlim(t[0], t[-1] + pd.Timedelta(minutes=30))
        ax.grid(False)
        ax.grid(axis="y")
    ticks = [start.tz_localize(None) + pd.Timedelta(days=i, hours=12) for i in range(7)]
    axes[1].set_xticks([t - pd.Timedelta(hours=12) for t in ticks])
    axes[1].set_xticklabels([])
    axes[1].set_xticks(ticks, minor=True)
    axes[1].set_xticklabels(
        [
            f"{wd[t.weekday()]}\n{t.day} {mo[t.month - 1]}"
            if lang == "pt"
            else f"{wd[t.weekday()]}\n{mo[t.month - 1]} {t.day}"
            for t in ticks
        ],
        minor=True,
    )
    for ax in axes:
        ax.tick_params(axis="x", which="minor", length=0)
        ax.tick_params(axis="x", which="major", length=2.5)
        for t in ticks:
            ax.axvline(t - pd.Timedelta(hours=12), color=PAL["grid"], lw=0.5, zorder=0)
    handles = [
        Patch(fc=PAL["wind_hi"], alpha=0.35),
        Line2D([], [], color=PAL["wind"], lw=1.3),
        Line2D([], [], color=PAL["graphite"], lw=1.0),
        Patch(fc=PAL["ene"], ec=PAL["blue_dark"], hatch="////", alpha=0.75, lw=0),
    ]
    names = [tr(lang, k) for k in ("fan_band", "fan_q50", "fan_real", "fan_cut")]
    axes[0].legend(
        handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4
    )
    fig.subplots_adjust(hspace=0.1)
    return fig


# --------------------------------------------------------------------------- #
# 4. pit_reliability
# --------------------------------------------------------------------------- #


def fig_pit_reliability(lang: str) -> plt.Figure | None:
    from evaluation.probabilistic import pit_histogram, pit_values, reliability

    levels = np.arange(1, 10) / 10
    fig = plt.figure(figsize=(PAGE, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.7, wspace=0.2)
    dev = dev_rows()
    rel = {}
    first = None
    for i, sid in enumerate(SERIES):
        d = dev[sid]
        pit = pit_values(d["y"].to_numpy(float), np.vstack(d["_dense"]))
        hist = pit_histogram(pit, bins=10)
        rel[sid] = reliability(pit, levels)
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        ax.bar(
            np.arange(10) / 10 + 0.05, hist, 0.092, color=SERIES_COLOR[sid], lw=0,
            zorder=2,
        )  # fmt: skip
        ax.axhline(0.1, color=PAL["graphite"], ls="--", lw=0.8, zorder=3)
        ax.set_ylim(0, 0.2)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(num_fmt(lang, 1))
        ax.yaxis.set_major_formatter(num_fmt(lang, 2))
        ax.set_xlabel(tr(lang, "pit_x"))
        if i == 0:
            ax.set_ylabel(tr(lang, "pit_y"))
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(tr(lang, sid), fontsize=7.5, color=SERIES_COLOR[sid], loc="left")
        ax.grid(False)
        ax.grid(axis="y")
    ax = fig.add_subplot(gs[1, :])
    ax.axhline(0, color=PAL["graphite"], ls="--", lw=0.8, zorder=1)
    for sid in SERIES:
        ax.plot(
            levels, rel[sid] - levels, color=SERIES_COLOR[sid], marker="o", ms=3.2,
            mec="white", mew=0.4, label=tr(lang, sid), zorder=3,
        )  # fmt: skip
    ax.set_xlim(0.05, 0.95)
    ax.set_xticks(levels)
    ax.xaxis.set_major_formatter(num_fmt(lang, 1))
    ax.yaxis.set_major_formatter(num_fmt(lang, 2, sign=True))
    ax.set_xlabel(tr(lang, "rel_x"))
    ax.set_ylabel(tr(lang, "rel_y"))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    for tag, y in (("(a)", 0.955), ("(b)", 0.485)):
        fig.text(0.0, y, tag, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
    return fig


# --------------------------------------------------------------------------- #
# 5. coverage_by_hour
# --------------------------------------------------------------------------- #


def fig_coverage_by_hour(lang: str) -> plt.Figure | None:
    fig, ax = plt.subplots(figsize=(PAGE, 2.7))
    ax.axhspan(0.77, 0.83, color=PAL["ok"], alpha=0.14, lw=0, zorder=0)
    ax.axhline(0.8, color=PAL["ok"], lw=0.8, ls="--", zorder=1)
    for sid in SERIES:
        d = dev_rows()[sid]
        hit = ((d["y"] >= d["conf_lo"]) & (d["y"] <= d["conf_hi"])).astype(float)
        g = hit.groupby(d["hour"]).agg(["mean", "count"])
        g = g[g["count"] >= 100]
        ax.plot(
            g.index, g["mean"], color=SERIES_COLOR[sid], marker="o", ms=2.6,
            mec="white", mew=0.3, label=tr(lang, sid), zorder=3,
        )  # fmt: skip
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0.74, 0.88)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(num_fmt(lang, 2))
    ax.set_xlabel(tr(lang, "hour_x"))
    ax.set_ylabel(tr(lang, "cov_y"))
    ax.text(
        23.4, 0.832, tr(lang, "cov_band"), ha="right", va="bottom", fontsize=6.5,
        color=PAL["ok"],
    )  # fmt: skip
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    return fig


# --------------------------------------------------------------------------- #
# 6. curtailment_growth
# --------------------------------------------------------------------------- #


def _monthly_full(idx: pd.DatetimeIndex, hours: pd.Series) -> pd.Series:
    """Meses completos (>= 95 % das horas do mês presentes)."""
    month = idx.tz_localize(None).to_period("M")
    n = hours.groupby(month).count()
    expect = pd.Series(n.index.days_in_month * 24, index=n.index)
    return n >= 0.95 * expect


def fig_curtailment_growth(lang: str) -> plt.Figure | None:
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.8), gridspec_kw={"wspace": 0.22})
    c = pd.read_parquet(
        ROOT / "data/operational/plants/curtailment_daily_cacimbas.parquet"
    )
    c["m"] = c["day"].dt.to_period("M")
    g = c.groupby("m").agg(
        ENE=("cut_ene_mwh", "sum"), CNF=("cut_cnf_mwh", "sum"),
        REL=("cut_rel_mwh", "sum"), OTHER=("cut_other_mwh", "sum"),
        cut=("cut_mwh", "sum"), pot=("pot_mwh", "sum"), days=("day", "nunique"),
    )  # fmt: skip
    g = g[g["days"] >= g.index.days_in_month]  # só meses completos
    ax = axes[0]
    for tech, color, key in (
        ("eol", PAL["wind"], "cut_wind"),
        ("sol", PAL["solar"], "cut_solar"),
    ):
        d = pd.read_parquet(
            ROOT / f"data/processed/ons_curtailment_hourly_{tech}.parquet"
        )
        m = d.index.tz_localize(None).to_period("M")
        agg = d.groupby(m).agg(cut=("cut_mw", "sum"), pot=("potential_mw", "sum"))
        full = _monthly_full(d.index, d["cut_mw"])
        frac = (agg["cut"] / agg["pot"] * 100)[full]
        ax.plot(
            frac.index.to_timestamp(), frac, color=color, marker="o", ms=2.8,
            mec="white", mew=0.3, label=tr(lang, key), zorder=3,
        )  # fmt: skip
    ax.plot(
        g.index.to_timestamp(), g["cut"] / g["pot"] * 100, color=PAL["blue_dark"],
        ls="--", marker="o", ms=2.4, mec="white", mew=0.3, lw=1.0,
        label=tr(lang, "cut_cac_total"), zorder=3,
    )  # fmt: skip
    ax.legend(loc="upper left")
    ax.set_ylim(0, 62)
    ax = axes[1]
    bottom = np.zeros(len(g))
    x = g.index.to_timestamp() + pd.Timedelta(days=14)
    for k, color in (
        ("ENE", PAL["ene"]),
        ("CNF", PAL["cnf"]),
        ("REL", PAL["rel"]),
        ("OTHER", PAL["neutral"]),
    ):
        v = (g[k] / g["pot"] * 100).to_numpy()
        ax.bar(x, v, 24, bottom=bottom, color=color, lw=0, label=tr(lang, k), zorder=2)
        bottom += v
    ax.set_ylim(0, bottom.max() * 1.32)
    ax.legend(loc="upper left", ncol=2, title=tr(lang, "cut_cac"), title_fontsize=7)
    mo = tr(lang, "mo").split()
    for i, a in enumerate(axes):
        panel_tag(a, "(a)" if i == 0 else "(b)")
        a.set_ylabel(tr(lang, "cut_y"))
        a.yaxis.set_major_formatter(num_fmt(lang, 0))
        a.set_xlim(pd.Timestamp("2024-01-15"), pd.Timestamp("2026-10-20"))
        a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        a.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _p: (lambda t: f"{mo[t.month - 1]}\n{t.year}")(
                    mdates.num2date(v)
                )
            )
        )
    return fig


# --------------------------------------------------------------------------- #
# 7. hypotheses_forest
# --------------------------------------------------------------------------- #

FOREST_COLS = ("id", "short_name", "outcome", "gain_pct", "ci_lo_pct", "ci_hi_pct")
# resultado -> (chave do texto, cor, marcador, preenchido)
FOREST_STYLE = {
    "pass": ("forest_pass", PAL["ok"], "o", True),
    "shadow": ("forest_shadow", PAL["ok"], "D", True),
    "fail": ("forest_fail", PAL["alert"], "o", True),
    "descriptive": ("forest_desc", PAL["neutral"], "o", True),
    "pending": ("forest_pending", PAL["neutral"], "D", False),
}


def fig_hypotheses_forest(lang: str) -> plt.Figure | None:
    if not HYPOTHESES.exists():
        logger.warning("hypotheses_forest: %s ainda não existe (pending)", HYPOTHESES)
        return None
    df = pd.read_csv(HYPOTHESES)
    miss = [c for c in FOREST_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"hypotheses.csv sem as colunas {miss}")
    d = df.dropna(subset=["gain_pct", "ci_lo_pct", "ci_hi_pct"]).reset_index(drop=True)
    n = len(d)
    fig, ax = plt.subplots(figsize=(PAGE * 0.78, 0.125 * n + 0.9))
    for i, r in d.iterrows():
        _key, color, marker, filled = FOREST_STYLE[r["outcome"]]
        ax.plot([r["ci_lo_pct"], r["ci_hi_pct"]], [i, i], color=color, lw=1.0, zorder=3)
        ax.plot(
            r["gain_pct"], i, marker, color=color, ms=3.3, zorder=4,
            mfc=color if filled else "white", mew=0.8 if not filled else 0.3,
            mec=color if not filled else "white",
        )  # fmt: skip
    ax.axvline(0, color=PAL["graphite"], lw=0.8, zorder=2)
    ax.axvline(2, color=PAL["graphite"], lw=0.8, ls="--", zorder=2)
    ax.set_xscale("symlog", linthresh=5, linscale=1.0)
    # the axis widens to the widest interval in the ledger (H88's −44 %), never narrower
    lo = min(-26.0, float(d["ci_lo_pct"].min()) - 3)
    hi = max(66.0, float(d["ci_hi_pct"].max()) + 3)
    ticks = [t for t in (-40, -20, -10, -5, 0, 2, 5, 10, 20, 40, 60) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(num_fmt(lang, 0))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(lo, hi)
    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [
            f"{r['id']}  {str(r['short_name']).replace('_', ' ')}"
            for _, r in d.iterrows()
        ],
        fontsize=5.4,
    )
    ax.invert_yaxis()
    ax.set_ylim(n - 0.4, -0.8)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.grid(axis="x")
    ax.set_xlabel(tr(lang, "forest_x"))
    present = [k for k in FOREST_STYLE if (d["outcome"] == k).any()]
    handles = [
        Line2D(
            [], [], marker=FOREST_STYLE[k][2], ls="-", color=FOREST_STYLE[k][1],
            ms=3.6, mfc=FOREST_STYLE[k][1] if FOREST_STYLE[k][3] else "white",
        )
        for k in present
    ]  # fmt: skip
    names = [tr(lang, FOREST_STYLE[k][0]) for k in present]
    handles.append(Line2D([], [], color=PAL["graphite"], ls="--", lw=0.8))
    names.append(tr(lang, "forest_thr"))
    ax.legend(handles, names, loc="lower right", fontsize=6.3)
    return fig


# --------------------------------------------------------------------------- #
# 8. h81_breakdown
# --------------------------------------------------------------------------- #

H81_ORDER = ["ne_eol", "cacimbas", "malhadinha", "ne_sol"]
# NE solar: só há sol em 05–17 h; os blocos 00–05 (uma hora) e 18–23 (nenhuma)
# ficam fora.
H81_SKIP = {("ne_sol", "00-05"), ("ne_sol", "18-23")}


def fig_h81_breakdown(lang: str) -> plt.Figure | None:
    if not GATE.exists():
        logger.warning("h81_breakdown: %s não existe (pending)", GATE)
        return None
    res = json.loads(GATE.read_text())["results"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PAGE, 2.9),
        sharey=True,
        gridspec_kw={"width_ratios": [4, 3], "wspace": 0.06},
    )
    panels = (
        (axes[0], "by_block", ["00-05", "06-11", "12-17", "18-23"], "block"),
        (axes[1], "by_tercile", ["baixo", "médio", "alto"], "tercile"),
    )
    off = np.linspace(-0.27, 0.27, len(H81_ORDER))
    tercile_name = {"baixo": "low", "médio": "mid", "alto": "high"}
    for pi, (ax, key, cats, xlab) in enumerate(panels):
        for si, sid in enumerate(H81_ORDER):
            for ci, cat in enumerate(cats):
                if (sid, cat) in H81_SKIP:
                    continue
                pt, lo, hi = (v * 100 for v in res[sid][key][cat]["crps"])
                if not np.isfinite(pt):
                    continue
                x = ci + off[si]
                ax.errorbar(
                    x, pt, yerr=[[pt - lo], [hi - pt]], fmt="o", ms=3.4,
                    color=SERIES_COLOR[sid], mec="white", mew=0.3, elinewidth=1.0,
                    capsize=1.5, zorder=3,
                )  # fmt: skip
        ax.axhline(0, color=PAL["graphite"], lw=0.8, zorder=1)
        ax.axhline(2, color=PAL["graphite"], lw=0.8, ls="--", zorder=1)
        ax.set_xticks(range(len(cats)))
        if key == "by_block":
            ax.set_xticklabels([c.replace("-", "–") for c in cats])
        else:
            ax.set_xticklabels([tr(lang, tercile_name[c]) for c in cats])
        ax.set_xlim(-0.5, len(cats) - 0.5)
        ax.set_xlabel(tr(lang, xlab))
        ax.tick_params(axis="x", length=0)
        ax.grid(False)
        ax.grid(axis="y")
        panel_tag(ax, "(a)" if pi == 0 else "(b)")
    axes[0].set_ylabel(tr(lang, "h81_y"))
    axes[0].yaxis.set_major_formatter(num_fmt(lang, 0, sign=False))
    handles = [
        Line2D([], [], marker="o", ls="-", color=SERIES_COLOR[s], ms=3.6, lw=1.0)
        for s in H81_ORDER
    ]
    handles.append(Line2D([], [], color=PAL["graphite"], ls="--", lw=0.8))
    names = [tr(lang, s) for s in H81_ORDER] + [tr(lang, "h81_thr")]
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=5)
    return fig


# --------------------------------------------------------------------------- #
# 9. ons_vs_ours
# --------------------------------------------------------------------------- #

_SKILL = re.compile(
    r"([+\-−]\d,\d+)\**\s*[(\[]\s*([+\-−]?\d,\d+);\s*([+\-−]?\d,\d+)\s*[)\]]"
)


def _skill_cell(cell: str) -> tuple[float, float, float]:
    m = _SKILL.search(cell.replace("**", ""))
    if not m:
        raise ValueError(f"célula de skill não reconhecida: {cell!r}")
    return to_float(m.group(1)), to_float(m.group(2)), to_float(m.group(3))


@cache
def ons_table() -> dict[str, dict[str, tuple[float, float, float]]]:
    """{série: {'prev'|'prog': (skill, lo, hi)}} dos docs ons_compare*.md."""
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for row in md_rows(RESULTS / "ons_compare.md", ""):
        if (
            len(row) >= 12
            and row[1] == "com corte"
            and row[0] in ("Cacimbas", "Malhadinha")
        ):
            out[row[0].lower()] = {
                "prev": _skill_cell(row[8]),
                "prog": _skill_cell(row[11]),
            }
    ne = RESULTS / "ons_compare_ne.md"
    for row in md_rows(ne, ""):
        for tech, sid in (("Eólica", "ne_eol"), ("Solar", "ne_sol")):
            for ref in ("prev", "prog"):
                if row[0] == f"{tech} vs `{ref}`":
                    out.setdefault(sid, {})[ref] = _skill_cell(
                        row[3].replace("[", "(").replace("]", ")")
                    )
    missing = [s for s in SERIES if len(out.get(s, {})) != 2]
    if missing:
        raise ValueError(f"ons_compare: séries sem dado {missing}")
    return out


def fig_ons_vs_ours(lang: str) -> plt.Figure | None:
    tab = ons_table()
    order = ["ne_eol", "ne_sol", "cacimbas", "malhadinha"]
    fig, ax = plt.subplots(figsize=(COL * 1.55, 2.7))
    w = 0.36
    colors = {"prev": PAL["blue"], "prog": PAL["blue_dark"]}
    for i, sid in enumerate(order):
        for j, ref in enumerate(("prev", "prog")):
            v, lo, hi = (x * 100 for x in tab[sid][ref])
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=colors[ref], lw=0, zorder=2)
            ax.errorbar(
                x, v, yerr=[[v - lo], [hi - v]], color=PAL["graphite"], lw=0.8,
                capsize=1.6, capthick=0.8, zorder=3,
            )  # fmt: skip
            va, y = ("bottom", hi + 1.2) if v >= 0 else ("top", lo - 1.2)
            ax.text(x, y, dec(lang, v, 0, sign=True), ha="center", va=va, fontsize=6.3)
    ax.axhline(0, color=PAL["graphite"], lw=0.8, zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([tr(lang, s) for s in order])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-58, 66)
    ax.yaxis.set_major_formatter(num_fmt(lang, 0))
    ax.set_ylabel(tr(lang, "ons_y"))
    ax.legend(
        [Patch(fc=colors["prev"]), Patch(fc=colors["prog"])],
        [tr(lang, k).replace("\n", " ") for k in ("ons_prev", "ons_prog")],
        loc="upper right",
        fontsize=6.3,
    )
    return fig


# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #

FIGURES: dict[str, Callable[[str], plt.Figure | None]] = {
    "map_ne": fig_map_ne,
    "skill_by_series": fig_skill_by_series,
    "fan_week": fig_fan_week,
    "pit_reliability": fig_pit_reliability,
    "coverage_by_hour": fig_coverage_by_hour,
    "curtailment_growth": fig_curtailment_growth,
    "hypotheses_forest": fig_hypotheses_forest,
    "h81_breakdown": fig_h81_breakdown,
    "ons_vs_ours": fig_ons_vs_ours,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="subconjunto de: " + ", ".join(FIGURES))
    ap.add_argument("--png", type=Path, help="pasta para o PNG em pt (ex.: docs/img)")
    args = ap.parse_args(argv)
    unknown = [n for n in args.names if n not in FIGURES]
    if unknown:
        ap.error(f"figura desconhecida: {unknown}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # subsetting é ruidoso
    style()
    failed = 0
    for name in args.names or list(FIGURES):
        for lang in ("en", "pt"):
            try:
                fig = FIGURES[name](lang)
            except Exception:
                logger.exception("%s/%s: ERRO", lang, name)
                failed += 1
                continue
            if fig is None:
                print(f"{lang}/{name}: pending")
                continue
            print(f"{lang}/{name}: {save(fig, name, lang, args.png).relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
