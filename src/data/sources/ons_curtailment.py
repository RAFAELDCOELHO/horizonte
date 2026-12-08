"""ONS constrained-off (curtailment) open data — client + point-in-time features.

Datasets (CKAN ``dados.ons.org.br``, files on the ONS open-data S3 bucket), one CSV
per month, half-hourly, per plant, all subsystems (we keep ``id_subsistema == NE``):

    SOL  restricao_coff_fotovoltaica   .../restricao_coff_fotovoltaica_tm/
         RESTRICAO_COFF_FOTOVOLTAICA_{YYYY}_{MM}.csv   (from 2024-04)
    EOL  restricao_coff_eolica_usi     .../restricao_coff_eolica_tm/
         RESTRICAO_COFF_EOLICA_{YYYY}_{MM}.csv         (from 2021-10)

Columns used: ``din_instante`` (BRT = UTC-3, interval start), ``val_geracao``
(verified MW), ``val_geracaonaorealizadaapurada`` (MW not generated because of the
restriction, blank when the plant was not restricted), ``cod_razaorestricao``
(ONS data dictionary: ENE energy / CNF reliability, "confiabilidade" / REL
external unavailability). Only Tipo I, II-B and II-C plants are covered, i.e.
nearly the whole NE utility fleet (the dataset's summed ``val_geracao`` peaks
at 9.4 GW against 9.8 GW in ``geracao_usina_2``).

PUBLICATION LAG (measured 2026-10-13): the monthly file is rewritten once a day —
S3 ``Last-Modified`` 15:07 GMT (= 12:07 BRT) for the current month — and on that
run it already held every half hour up to the previous day 23:30. ``geracao_usina_2``
is rewritten in the same batch (15:04 GMT). The operational forecast already assumes
the previous day's ONS generation is out by D 12:40, so day D-1 curtailment is
assumed available at the D 13:00 issue with the same ~1 h margin
(``PUBLICATION_LAG_DAYS = 1``). Only a single day of timing was observed (CKAN keeps
the latest ``last_modified`` only), hence the conservative ``lag_days=2`` is also
supported and reported as a sensitivity. Older months are rewritten when ONS
reprocesses them (all of 2024-04..2026-05 on 2026-10-05), so a backtest sees the
*consolidated* vintage while a live run sees the first publication — a small
look-ahead that cannot be removed without archived vintages.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError, SourceError
from data.plants import Plant
from data.sources.ons import _RetryableStatusError
from models.forecasting import LeakageError

logger = logging.getLogger(__name__)

S3_BASE = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
# Plants report small negative MW at night (auxiliary load: -1.5 MW seen in 2026-08/09);
# clipped at 0 like the hourly ONS totals. Anything below this is a corrupt file.
NEGATIVE_TOLERANCE_MW = 5.0

# Blank ``val_geracaonaorealizadaapurada`` (GNRa) reads as 0 MW of cut. Source: ONS data
# dictionary v1.5 (DicionarioDados_RestricaoContrainedoff_UsiEolicas.pdf, p. 5, dataset
# restricao_coff_eolica_usi): GNRa = max(reference - verified generation, 0) "nos
# periodos em que houve limitacao"; it does not state what blank means, but
# val_geracaolimitada there is defined as "nulo = nao houve limitacao". Checked on our
# 10.37 M rows (2024-02..2026-10): the file carries every plant x half hour; a blank
# GNRa always has a blank cod_razaorestricao, and (NE, 2026-06..09) always a blank
# val_geracaolimitada and num_minutos_restricao, while the non-blank GNRa sums to
# exactly reference - generation.
# Generation, availability and reference are NOT filled: blank there is missing data.
CUT_BLANK_NOTE = "blank GNRa = no ONS limitation in that half hour"
PUBLICATION_LAG_DAYS = 1  # day D-1 (through 23:30) is out by D 12:07 BRT
FIRST_MONTH = {"sol": "2024-04", "eol": "2021-10"}
_FOLDER = {"sol": "restricao_coff_fotovoltaica_tm", "eol": "restricao_coff_eolica_tm"}
_STEM = {"sol": "RESTRICAO_COFF_FOTOVOLTAICA", "eol": "RESTRICAO_COFF_EOLICA"}

USECOLS: tuple[str, ...] = (
    "id_subsistema",
    "din_instante",
    "val_geracao",
    "val_geracaonaorealizadaapurada",
    "cod_razaorestricao",
)
FEATURES: tuple[str, ...] = (
    "cut_frac_last",
    "cut_frac_7d",
    "cut_frac_peak_last",
    "cut_frac_samehour_last",
)


class CurtailmentRow(BaseModel):
    """Trust-boundary contract for one half-hourly plant row (pydantic v2)."""

    model_config = ConfigDict(extra="ignore")

    id_subsistema: str
    din_instante: datetime
    val_geracao: float
    val_geracaonaorealizadaapurada: float | None = None
    cod_razaorestricao: str | None = None

    @field_validator("val_geracao", "val_geracaonaorealizadaapurada")
    @classmethod
    def _non_negative(cls, value: float | None) -> float | None:
        if value is not None and not np.isnan(value) and value < -NEGATIVE_TOLERANCE_MW:
            raise ValueError(f"MW below -{NEGATIVE_TOLERANCE_MW}")
        return value


def month_url(tech: str, month: pd.Period) -> str:
    name = f"{_STEM[tech]}_{month.year}_{month.month:02d}.csv"
    return f"{S3_BASE}/{_FOLDER[tech]}/{name}"


def month_path(root: Path, tech: str, month: pd.Period) -> Path:
    return root / f"{_STEM[tech]}_{month.year}_{month.month:02d}.csv"


def months(
    tech: str, through: pd.Timestamp, start: str | None = None
) -> list[pd.Period]:
    return list(pd.period_range(start or FIRST_MONTH[tech], through, freq="M"))


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, max=20),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _download(client: httpx.Client, url: str, dest: Path) -> None:
    part = dest.with_suffix(".part")
    with client.stream("GET", url) as response:
        if response.status_code == 429 or response.status_code >= 500:
            raise _RetryableStatusError(f"retryable status {response.status_code}")
        response.raise_for_status()
        with part.open("wb") as fh:
            for chunk in response.iter_bytes():
                fh.write(chunk)
    part.replace(dest)


def download_month(
    tech: str,
    month: pd.Period,
    root: Path,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> Path:
    """Stream one monthly CSV to ``root`` (skipped when present unless ``force``)."""
    dest = month_path(root, tech, month)
    if dest.exists() and not force:
        return dest
    root.mkdir(parents=True, exist_ok=True)
    owns = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        _download(client, month_url(tech, month), dest)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"ONS curtailment download failed: {exc}") from exc
    finally:
        if owns:
            client.close()
    return dest


def read_month(path: Path | str) -> pd.DataFrame:
    """NE half-hourly rows of one monthly CSV, validated and typed.

    Returns ``timestamp`` (UTC-3 aware, interval start), ``gen_mw`` and ``cut_mw``
    (0 when the plant was not restricted).
    """
    frame = pd.read_csv(path, sep=";", usecols=lambda c: c in USECOLS, low_memory=False)
    missing = set(USECOLS) - set(frame.columns)
    if missing:
        raise SourceError(f"{path}: missing columns {sorted(missing)}")
    frame = frame[frame["id_subsistema"] == "NE"].copy()
    # some months publish midnight as a bare date ("2026-02-02"): mixed ISO 8601
    frame["din_instante"] = pd.to_datetime(frame["din_instante"], format="ISO8601")
    sample = frame.head(200).astype(object)  # schema check on a sample
    for row in sample.where(sample.notna(), None).to_dict("records"):
        CurtailmentRow.model_validate(row)
    numeric = frame[["val_geracao", "val_geracaonaorealizadaapurada"]]
    if (numeric.fillna(0.0) < -NEGATIVE_TOLERANCE_MW).any().any():
        raise DataValidationError(f"{path}: MW below -{NEGATIVE_TOLERANCE_MW}")
    return pd.DataFrame(
        {
            "timestamp": frame["din_instante"].dt.tz_localize(FORTALEZA_TZ),
            "gen_mw": frame["val_geracao"].astype(float).clip(lower=0.0),
            # blank GNRa = period without ONS limitation (see CUT_BLANK_NOTE)
            "cut_mw": frame["val_geracaonaorealizadaapurada"]
            .fillna(0.0)
            .clip(lower=0.0),
        }
    )


def hourly_curtailment(halfhourly: pd.DataFrame) -> pd.DataFrame:
    """Fleet hourly mean MW: ``gen_mw``, ``cut_mw``, ``potential_mw``, ``cut_frac``.

    Plants are summed per half hour, then the two half hours of each clock hour are
    averaged (same convention as the ONS generation store: label = hour start).
    Hours with a single half hour are dropped, like partial days elsewhere.
    ``cut_frac`` = curtailed / (generated + curtailed), NaN when both are 0.
    """
    # min_count=1: a slot with no plant reporting stays NaN instead of a false 0 MW
    per_slot = halfhourly.groupby("timestamp")[["gen_mw", "cut_mw"]].sum(min_count=1)
    grouped = per_slot.groupby(per_slot.index.floor("h"))
    hourly = grouped.mean()[grouped.size() == 2]
    hourly["potential_mw"] = hourly["gen_mw"] + hourly["cut_mw"]
    hourly["cut_frac"] = (hourly["cut_mw"] / hourly["potential_mw"]).where(
        hourly["potential_mw"] > 0
    )
    hourly.index.name = "timestamp"
    return hourly


def load_hourly(
    tech: str,
    root: Path,
    month_list: Iterable[pd.Period],
) -> pd.DataFrame:
    parts = []
    for m in month_list:
        path = month_path(root, tech, m)
        if path.exists():
            parts.append(hourly_curtailment(read_month(path)))
        else:
            logger.warning("curtailment file for %s %s is missing: %s", tech, m, path)
    if not parts:
        raise SourceError(f"no curtailment files for {tech} under {root}")
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------- #
# Point-in-time features
# --------------------------------------------------------------------------- #


def _midnight(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day).normalize().tz_localize(None).tz_localize(FORTALEZA_TZ)


def publication_cutoff(issue_day: pd.Timestamp, lag_days: int) -> pd.Timestamp:
    """Newest hour label usable at the D 13:00 issue: (D - lag_days) 23:00."""
    return _midnight(issue_day) - pd.Timedelta(days=lag_days - 1, hours=1)


def _daily_table(hourly: pd.DataFrame) -> pd.DataFrame:
    day = hourly.index.floor("D")
    g = hourly.groupby(day)
    daily = pd.DataFrame(
        {
            "cut": g["cut_mw"].sum(),
            "pot": g["potential_mw"].sum(),
            "peak": g["cut_frac"].max(),
            "n": g.size(),
            "last_ts": hourly.index.to_series().groupby(day).max(),
        }
    )
    return daily[daily["n"] == 24]  # incomplete days would bias the fraction low


def curtailment_features(
    hourly: pd.DataFrame,
    issue_days: pd.DatetimeIndex,
    *,
    lag_days: int = PUBLICATION_LAG_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (issue day D, target hour) curtailment features + provenance.

    Let L = D - ``lag_days`` be the newest published day. Features:

    - ``cut_frac_last``: curtailed share of potential energy on day L;
    - ``cut_frac_7d``: same over days L-6..L;
    - ``cut_frac_peak_last``: highest hourly share on day L;
    - ``cut_frac_samehour_last``: hourly share at the target's clock hour on day L.

    The provenance frame holds, per feature, the newest source timestamp actually
    read; :func:`assert_curtailment_point_in_time` bounds it by
    :func:`publication_cutoff`.
    """
    days = pd.DatetimeIndex(issue_days).normalize()
    daily = _daily_table(hourly)
    daily.index = daily.index.tz_localize(None)
    last = days - pd.Timedelta(days=lag_days)

    d = daily.reindex(last)
    roll = daily[["cut", "pot"]].reindex(
        pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    )
    roll7 = roll.rolling(7, min_periods=7).sum().reindex(last)
    day_feat = pd.DataFrame(
        {
            "issue_date": days,
            "cut_frac_last": (d["cut"] / d["pot"]).where(d["pot"] > 0).to_numpy(),
            "cut_frac_7d": (roll7["cut"] / roll7["pot"])
            .where(roll7["pot"] > 0)
            .to_numpy(),
            "cut_frac_peak_last": d["peak"].to_numpy(),
        }
    )
    stamp = pd.Series(d["last_ts"].to_numpy(), index=days)
    prov_day = pd.DataFrame(
        {
            "issue_date": days,
            "cut_frac_last": stamp.to_numpy(),
            "cut_frac_7d": stamp.to_numpy(),
            "cut_frac_peak_last": stamp.to_numpy(),
        }
    )

    hours = pd.DataFrame({"hour": range(24)})
    feat = day_feat.merge(hours, how="cross")
    prov = prov_day.merge(hours, how="cross")
    same_ts = (
        feat["issue_date"].map(_midnight)
        - pd.Timedelta(days=lag_days)
        + pd.to_timedelta(feat["hour"], unit="h")
    )
    same_idx = pd.DatetimeIndex(same_ts)
    feat["cut_frac_samehour_last"] = hourly["cut_frac"].reindex(same_idx).to_numpy()
    prov["cut_frac_samehour_last"] = same_ts.where(same_idx.isin(hourly.index))
    return feat, prov.drop(columns=["issue_date", "hour"])


def assert_curtailment_point_in_time(
    issue_dates: pd.Series, provenance: pd.DataFrame, *, lag_days: int
) -> None:
    """Raise :class:`LeakageError` if any feature read data newer than published."""
    bound = issue_dates.map(lambda d: publication_cutoff(d, lag_days))
    leaked = [c for c in provenance.columns if (provenance[c] > bound).any()]
    if leaked:
        raise LeakageError(f"curtailment features use unpublished data: {leaked}")


def add_curtailment_features(
    frame: pd.DataFrame,
    hourly: pd.DataFrame,
    *,
    lag_days: int = PUBLICATION_LAG_DAYS,
) -> pd.DataFrame:
    """Return ``frame`` (a ``build_d1_frame`` output) plus the curtailment columns.

    Row order and index are preserved; fails closed through
    :func:`assert_curtailment_point_in_time`.
    """
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    feat, prov = curtailment_features(hourly, days, lag_days=lag_days)
    assert_curtailment_point_in_time(feat["issue_date"], prov, lag_days=lag_days)
    keys = frame[["issue_date", "hour"]].merge(
        feat, on=["issue_date", "hour"], how="left"
    )
    out = frame.copy()
    for column in FEATURES:
        out[column] = keys[column].to_numpy()
    return out


# --------------------------------------------------------------------------- #
# Per-plant half-hourly reader (plant ops report)
# --------------------------------------------------------------------------- #

# energy / reliability / external unavailability
REASONS: tuple[str, ...] = ("ENE", "CNF", "REL")
PLANT_USECOLS: tuple[str, ...] = (
    "nom_usina",
    "id_ons",
    "ceg",
    "din_instante",
    "val_geracao",
    "val_disponibilidade",
    "val_geracaoreferencia",
    "val_geracaonaorealizadaapurada",
    "cod_razaorestricao",
)
PLANT_COLUMNS: tuple[str, ...] = (
    "plant_id",
    "timestamp",
    "gen_mw",
    "avail_mw",
    "ref_mw",
    *(f"cut_{r.lower()}_mw" for r in REASONS),
    "cut_other_mw",
)


class PlantCurtailmentRow(BaseModel):
    """Trust-boundary contract for the per-plant columns of a constrained-off row."""

    model_config = ConfigDict(extra="ignore")

    nom_usina: str
    id_ons: str
    din_instante: datetime
    val_geracao: float
    val_geracaoreferencia: float | None = None
    val_geracaonaorealizadaapurada: float | None = None
    cod_razaorestricao: str | None = None

    @field_validator(
        "val_geracao", "val_geracaoreferencia", "val_geracaonaorealizadaapurada"
    )
    @classmethod
    def _non_negative(cls, value: float | None) -> float | None:
        if value is not None and not np.isnan(value) and value < -NEGATIVE_TOLERANCE_MW:
            raise ValueError(f"MW below -{NEGATIVE_TOLERANCE_MW}")
        return value


def read_plant_month(path: Path | str, plants: Iterable[Plant]) -> pd.DataFrame:
    """Half-hourly rows of ``plants`` from one monthly constrained-off CSV.

    A row belongs to a plant if its ``nom_usina``, ``id_ons`` or ``ceg`` is listed
    in the plant's ``ons_names`` / ``ons_ids`` / ``cegs`` (aliases are summed per
    instant, like :func:`data.plants.read_plant_month`). Returns ``plant_id``,
    ``timestamp`` (UTC-3, interval start), ``gen_mw``, ``avail_mw``, ``ref_mw`` and
    the curtailed MW split by ``cod_razaorestricao``: ``cut_ene_mw``,
    ``cut_cnf_mw``, ``cut_rel_mw`` and ``cut_other_mw`` (any other / blank code).
    Callers must pass plants of the file's technology (one file per tech).
    """
    raw = pd.read_csv(
        path,
        sep=";",
        usecols=lambda c: c in PLANT_USECOLS,
        dtype={"ceg": str, "id_ons": str},
        low_memory=False,
    )
    missing = set(PLANT_USECOLS) - set(raw.columns)
    if missing:
        raise SourceError(f"{path}: missing columns {sorted(missing)}")
    raw["din_instante"] = pd.to_datetime(raw["din_instante"], format="ISO8601")
    parts = []
    for plant in plants:
        hit = (
            raw["nom_usina"].isin(plant.ons_names)
            | raw["id_ons"].isin(plant.ons_ids)
            | raw["ceg"].isin(plant.cegs)
        )
        if not hit.any():
            continue
        rows = raw[hit].copy()
        sample = rows.head(200).astype(object)
        for rec in sample.where(sample.notna(), None).to_dict("records"):
            PlantCurtailmentRow.model_validate(rec)
        numeric = ["val_geracao", "val_geracaoreferencia"]
        numeric += ["val_geracaonaorealizadaapurada", "val_disponibilidade"]
        rows[numeric] = rows[numeric].apply(pd.to_numeric, errors="coerce")
        if (rows[numeric].fillna(0.0) < -NEGATIVE_TOLERANCE_MW).any().any():
            raise DataValidationError(f"{path}: MW below -{NEGATIVE_TOLERANCE_MW}")
        rows["reason"] = rows["cod_razaorestricao"].where(
            rows["cod_razaorestricao"].isin(REASONS), "OTHER"
        )
        cut = (
            # blank GNRa = period without ONS limitation (see CUT_BLANK_NOTE)
            rows.assign(cut=rows["val_geracaonaorealizadaapurada"].fillna(0.0))
            .pivot_table(
                index="din_instante",
                columns="reason",
                values="cut",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(columns=[*REASONS, "OTHER"], fill_value=0.0)
            .clip(lower=0.0)
        )
        base = (
            rows.assign(
                gen=rows["val_geracao"].clip(lower=0.0),  # validated non-null above
                avail=rows["val_disponibilidade"],
                ref=rows["val_geracaoreferencia"].clip(lower=0.0),
            )
            .groupby("din_instante")[["gen", "avail", "ref"]]
            # a blank availability / reference is missing data: stays NaN, not 0 MW
            .sum(min_count=1)
        )
        out = pd.DataFrame(
            {
                "plant_id": plant.id,
                "timestamp": base.index.tz_localize(FORTALEZA_TZ),
                "gen_mw": base["gen"].to_numpy(),
                "avail_mw": base["avail"].to_numpy(),
                "ref_mw": base["ref"].to_numpy(),
            }
        )
        for reason in (*REASONS, "OTHER"):
            out[f"cut_{reason.lower()}_mw"] = cut[reason].reindex(base.index).to_numpy()
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=list(PLANT_COLUMNS))
    return pd.concat(parts, ignore_index=True)[list(PLANT_COLUMNS)]


def load_plant_halfhourly(
    plants: Iterable[Plant], root: Path, month_list: Iterable[pd.Period]
) -> pd.DataFrame:
    """Concatenate :func:`read_plant_month` over the local monthly files.

    Each plant reads only the files of its own technology; later months win on
    duplicated instants (ONS reprocessing). Missing files are skipped.
    """
    plants = list(plants)
    parts = []
    for tech in ("sol", "eol"):
        group = [p for p in plants if p.tech == tech]
        for month in month_list:
            path = month_path(root, tech, month)
            if not group:
                continue
            if path.exists():
                parts.append(read_plant_month(path, group))
            else:
                logger.warning(
                    "curtailment file for %s %s is missing: %s", tech, month, path
                )
    if not parts:
        return pd.DataFrame(columns=list(PLANT_COLUMNS))
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(["plant_id", "timestamp"], keep="last")
    return out.sort_values(["plant_id", "timestamp"], ignore_index=True)
