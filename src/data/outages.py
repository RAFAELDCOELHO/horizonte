"""Agenda de paradas das usinas (``config/outages.toml``) e o desconto na previsao.

O TOML e editado a mao (formato no topo do arquivo).
Aqui ficam: a validacao (mensagens em portugues, uma por problema), os MW
indisponiveis por hora e o desconto aplicado a q10/q50/q90:

    fracao disponivel = (capacidade - MW indisponiveis) / capacidade
    q* = min(q * fracao, capacidade - MW indisponiveis)

A hora ``t`` (rotulo = inicio, como na ONS) cobre ``[t, t+1h)``; uma parada que
cobre so parte da hora desconta so essa parte. Sem parada nenhuma nas horas de
uma previsao, :func:`apply_outages` devolve o mesmo objeto (saida identica a de
antes da agenda existir).
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError
from data.plants import Plant

logger = logging.getLogger(__name__)

# Anchored at the repo root (src/data/outages.py -> parents[2]), not at the cwd: a
# script run from another directory must not read "no file" as "no outages".
OUTAGES_CONFIG = Path(__file__).resolve().parents[2] / "config" / "outages.toml"
OUTAGES_JSON = Path("data/forecasts/plants/outages.json")
SCHEMA_VERSION = 1
KINDS = ("programada", "forçada")
_KIND_ALIASES = {"forcada": "forçada", "forçada": "forçada", "programada": "programada"}
OUTAGE_COLUMNS = ("available_mw", "outage_mw")


class OutageError(DataValidationError):
    """A agenda de paradas tem erro; a mensagem diz qual e como corrigir."""


class Outage(BaseModel):
    """Uma parada. Datas em horario de Brasilia (UTC-3), sem fuso."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    usina: str
    inicio: datetime
    fim: datetime
    mw: float | None = Field(default=None, gt=0)
    maquinas: int | None = Field(default=None, ge=1)
    mw_por_maquina: float | None = Field(default=None, gt=0)
    tipo: Literal["programada", "forçada"]
    nota: str = ""
    # Ajuste informado (so o site: a linha tracejada); nunca entra na previsao
    # gravada nem no placar. Ver ``informed_series``.
    disponibilidade_pct: float | None = Field(default=None, ge=0, le=100)
    teto_mw: float | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _tipo(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("tipo"), str):
            tipo = data["tipo"].strip().lower()
            return {**data, "tipo": _KIND_ALIASES.get(tipo, tipo)}
        return data

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.inicio.tzinfo is not None or self.fim.tzinfo is not None:
            raise ValueError(
                "escreva inicio/fim em horario de Brasilia, sem fuso "
                "(ex.: 2026-10-20 07:00:00)"
            )
        if self.fim <= self.inicio:
            raise ValueError("'fim' tem de ser depois de 'inicio'")
        by_machine = self.maquinas is not None or self.mw_por_maquina is not None
        if self.mw is not None and by_machine:
            raise ValueError(
                "use 'mw' OU 'maquinas' + 'mw_por_maquina', nao os dois juntos"
            )
        if (
            self.mw is None
            and not (self.maquinas and self.mw_por_maquina)
            and not self.informed
        ):
            raise ValueError(
                "informe 'mw' (MW indisponiveis), 'maquinas' junto com "
                "'mw_por_maquina', ou so o ajuste informado "
                "('disponibilidade_pct' e/ou 'teto_mw')"
            )
        return self

    @property
    def informed(self) -> bool:
        """Tem ajuste informado (disponibilidade e/ou teto) para a linha tracejada."""
        return self.disponibilidade_pct is not None or self.teto_mw is not None

    @property
    def mw_unavailable(self) -> float:
        if self.mw is not None:
            return float(self.mw)
        return float(self.maquinas or 0) * float(self.mw_por_maquina or 0)

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.inicio).tz_localize(FORTALEZA_TZ)

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(self.fim).tz_localize(FORTALEZA_TZ)


def _fmt(when: datetime) -> str:
    return f"{when:%d/%m/%Y %H:%M}"


def _field_errors(index: int, plant: str, err: ValidationError) -> list[str]:
    out = []
    for e in err.errors():
        where = ".".join(str(p) for p in e["loc"])
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] == "extra_forbidden":
            msg = (
                "campo desconhecido (campos validos: usina, inicio, fim, mw, "
                "maquinas, mw_por_maquina, tipo, nota, disponibilidade_pct, "
                "teto_mw)"
            )
        elif e["type"] == "missing":
            msg = "campo obrigatorio ausente"
        out.append(f"parada #{index} ({plant}){': ' + where if where else ''}: {msg}")
    return out


def validate_schedule(
    outages: Sequence[Outage],
    plants: Sequence[Plant],
    numbers: Sequence[int] | None = None,
) -> list[str]:
    """Problemas entre paradas (usina, MW > capacidade, sobreposicao); [] se ok.

    ``numbers``: posicao de cada parada no arquivo (para a mensagem)."""
    cap = {p.id: p.capacity_mw for p in plants}
    errors: list[str] = []
    indexed = list(zip(numbers or range(1, len(outages) + 1), outages, strict=True))
    for i, o in indexed:
        if o.usina not in cap:
            errors.append(
                f"parada #{i}: usina '{o.usina}' nao existe em config/plants.toml "
                f"(usinas: {', '.join(sorted(cap))})"
            )
        elif o.mw_unavailable > cap[o.usina] + 1e-9:
            errors.append(
                f"parada #{i} ({o.usina}): {o.mw_unavailable:g} MW indisponiveis "
                f"passam da capacidade da usina ({cap[o.usina]:g} MW)"
            )
    for plant_id, capacity in cap.items():
        mine = [(i, o) for i, o in indexed if o.usina == plant_id]
        for a, (i, x) in enumerate(mine):
            for j, y in mine[a + 1 :]:
                if x.inicio >= y.fim or y.inicio >= x.fim:
                    continue
                if (
                    x.inicio,
                    x.fim,
                    x.mw_unavailable,
                    x.disponibilidade_pct,
                    x.teto_mw,
                ) == (
                    y.inicio,
                    y.fim,
                    y.mw_unavailable,
                    y.disponibilidade_pct,
                    y.teto_mw,
                ):
                    errors.append(
                        f"paradas #{i} e #{j} ({plant_id}) sao iguais; apague uma"
                    )
                    continue
                # Simultaneas so valem se a soma ainda cabe na usina. Basta
                # testar o inicio do trecho comum: so ai a soma muda.
                start = max(x.inicio, y.inicio)
                total = sum(
                    o.mw_unavailable for _, o in mine if o.inicio <= start < o.fim
                )
                if total > capacity + 1e-9:
                    errors.append(
                        f"paradas #{i} e #{j} ({plant_id}) se sobrepoem a partir de "
                        f"{_fmt(start)} e somam {total:g} MW, mais que a capacidade "
                        f"({capacity:g} MW); ajuste os horarios ou os MW"
                    )
    return errors


def parse_outages(data: Mapping[str, Any], plants: Sequence[Plant]) -> list[Outage]:
    """Valida o conteudo ja lido do TOML; levanta :class:`OutageError` com tudo."""
    extra = sorted(set(data) - {"parada"})
    if extra:
        raise OutageError(
            f"chave '{extra[0]}' desconhecida; cada parada comeca com [[parada]]"
        )
    entries = data.get("parada", [])
    if not isinstance(entries, list):
        raise OutageError("use [[parada]] (colchetes duplos) para cada parada")
    outages: list[Outage] = []
    numbers: list[int] = []
    errors: list[str] = []
    for i, entry in enumerate(entries, start=1):
        try:
            outages.append(Outage.model_validate(entry))
            numbers.append(i)
        except ValidationError as err:
            errors += _field_errors(i, str(entry.get("usina", "?")), err)
    errors += validate_schedule(outages, plants, numbers)
    if errors:
        raise OutageError("config/outages.toml invalido:\n  " + "\n  ".join(errors))
    return sorted(outages, key=lambda o: (o.usina, o.inicio, o.fim))


def load_outages(
    plants: Sequence[Plant], path: Path | str = OUTAGES_CONFIG
) -> list[Outage]:
    """Agenda validada; arquivo ausente = sem paradas."""
    target = Path(path)
    if not target.exists():
        logger.warning("%s nao existe: previsao emitida sem paradas", target)
        return []
    try:
        with target.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as err:
        raise OutageError(f"{target} nao e um TOML valido: {err}") from err
    return parse_outages(data, plants)


# --------------------------------------------------------------------------- #
# MW indisponiveis por hora e desconto
# --------------------------------------------------------------------------- #


def outage_mw(
    outages: Sequence[Outage], plant_id: str, hours: pd.DatetimeIndex
) -> np.ndarray:
    """MW indisponiveis (media da hora) em cada hora ``[t, t+1h)`` de ``hours``."""
    hours = pd.DatetimeIndex(hours)
    total = np.zeros(len(hours))
    if not len(hours):
        return total
    start = hours.tz_convert(FORTALEZA_TZ)
    end = start + pd.Timedelta(hours=1)
    for o in outages:
        if o.usina != plant_id:
            continue
        lo = np.maximum(start.to_numpy("datetime64[ns]"), o.start.to_datetime64())
        hi = np.minimum(end.to_numpy("datetime64[ns]"), o.end.to_datetime64())
        frac = np.clip((hi - lo) / np.timedelta64(1, "h"), 0.0, 1.0)
        total += frac * o.mw_unavailable
    return total


def apply_outages(
    frame: pd.DataFrame,
    outages: Sequence[Outage],
    plant: Plant,
    *,
    time_col: str = "target_time",
    cols: Sequence[str] = ("q10", "q50", "q90"),
    always: bool = False,
) -> pd.DataFrame:
    """Desconta as paradas de ``plant`` em ``frame`` (uma linha por hora-alvo).

    Sem MW indisponiveis em nenhuma linha (e ``always=False``) devolve ``frame``
    inalterado. Senao devolve copia com ``raw_q50`` (q50 sem desconto, se ainda
    nao existir), ``outage_mw`` e ``available_mw``; ``cols`` multiplicados pela
    fracao disponivel e limitados a ``available_mw``.
    """
    mw = np.minimum(
        outage_mw(outages, plant.id, pd.DatetimeIndex(frame[time_col])),
        plant.capacity_mw,
    )
    # A frame that already carries a discount (the official D+1 copied into the
    # week) only gets the increment between the old and the current schedule.
    has = "outage_mw" in frame.columns
    prior = frame["outage_mw"].to_numpy(float) if has else np.zeros(len(mw))
    if np.array_equal(mw, prior) and not (always and not has):
        return frame
    out = frame.copy()
    available = plant.capacity_mw - mw
    if "q50" in out.columns and "raw_q50" not in out.columns:
        out["raw_q50"] = out["q50"].to_numpy()
    out["outage_mw"] = mw
    out["available_mw"] = available
    # prior == capacity: the earlier pass already zeroed the output (0/0 would be
    # NaN); nothing is left to rescale, so the hour stays at 0.
    left = plant.capacity_mw - prior
    factor = np.divide(available, left, out=np.zeros_like(available), where=left > 0)
    factor = np.where(np.isnan(prior), 1.0, factor)  # unknown prior: neutral, not 0
    for col in cols:
        out[col] = np.minimum(out[col].to_numpy(float) * factor, available)
    return out


def fill_outage_defaults(frame: pd.DataFrame) -> pd.DataFrame:
    """Linhas sem parada de um arquivo que tem as colunas: ``outage_mw`` 0 e
    ``available_mw`` = ``capacity_mw`` (``raw_q50`` = ``q50``)."""
    if "outage_mw" not in frame.columns:
        return frame
    out = frame.copy()
    out["outage_mw"] = out["outage_mw"].fillna(0.0)
    out["available_mw"] = out["available_mw"].fillna(out["capacity_mw"])
    if "raw_q50" in out.columns:
        out["raw_q50"] = out["raw_q50"].fillna(out["q50"])
    return out


# --------------------------------------------------------------------------- #
# Payload para o site
# --------------------------------------------------------------------------- #


def _mwh_lost(
    outage: Outage, capacity: float, forecast: pd.DataFrame | None
) -> tuple[float | None, int]:
    """(MWh perdidos segundo a previsao sem desconto, horas de previsao cobertas)."""
    if forecast is None or forecast.empty:
        return None, 0
    hours = pd.DatetimeIndex(forecast["target_time"])
    mw = outage_mw([outage], outage.usina, hours)
    hit = mw > 0
    if not hit.any():
        return None, 0
    free = (
        forecast["raw_q50"] if "raw_q50" in forecast.columns else forecast["q50"]
    ).to_numpy(float)
    lost = float(np.sum(free[hit] * mw[hit] / capacity))
    if not np.isfinite(lost):  # NaN forecast: JSON gets null, never NaN
        return None, int(hit.sum())
    return round(lost, 1), int(hit.sum())


def outages_payload(
    outages: Sequence[Outage],
    plants: Sequence[Plant],
    forecast: pd.DataFrame | None,
    now: pd.Timestamp,
    *,
    maintenance: Mapping[str, Any] | None = None,
) -> dict:
    """``outages.json``: paradas ativas e futuras por usina + MWh que se perde.

    ``forecast``: previsao horaria (``plant_id``, ``target_time``, ``q50`` e, se
    houve desconto, ``raw_q50``). MWh perdido = soma, nas horas da parada com
    previsao, de q50 sem desconto x (MW indisponiveis / capacidade) = q50 sem
    desconto menos q50 com desconto. ``None`` se a previsao nao cobre a parada.
    """
    now = pd.Timestamp(now)
    out: dict = {
        "schema_version": SCHEMA_VERSION,
        "as_of": now.isoformat(),
        "n_active": 0,
        "n_upcoming": 0,
        "plants": {},
    }
    for plant in plants:
        # an informed-only entry (no MW) is not a stop: the site draws it apart
        mine = [
            o
            for o in outages
            if o.usina == plant.id and o.end > now and o.mw_unavailable > 0
        ]
        if not mine and not (maintenance or {}).get(plant.id):
            continue
        rows = (
            forecast[forecast["plant_id"] == plant.id]
            if forecast is not None and not forecast.empty
            else None
        )
        items = []
        for o in mine:
            lost, covered = _mwh_lost(o, plant.capacity_mw, rows)
            active = o.start <= now
            items.append(
                {
                    "state": "ativa" if active else "futura",
                    "kind": o.tipo,
                    "start": o.start.isoformat(),
                    "end": o.end.isoformat(),
                    "mw_unavailable": round(o.mw_unavailable, 3),
                    "machines": o.maquinas,
                    "mw_per_machine": o.mw_por_maquina,
                    "available_fraction_min": round(
                        1 - o.mw_unavailable / plant.capacity_mw, 4
                    ),
                    "note": o.nota,
                    **(
                        {
                            "disponibilidade_pct": o.disponibilidade_pct,
                            "teto_mw": o.teto_mw,
                        }
                        if o.informed
                        else {}
                    ),
                    "mwh_lost_forecast": lost,
                    "forecast_hours_covered": covered,
                }
            )
            out["n_active" if active else "n_upcoming"] += 1
        out["plants"][plant.id] = {
            "name": plant.name,
            "capacity_mw": plant.capacity_mw,
            "outages": items,
            "maintenance": (maintenance or {}).get(plant.id),
        }
    return out


__all__ = [
    "OUTAGES_CONFIG",
    "OUTAGES_JSON",
    "OUTAGE_COLUMNS",
    "Outage",
    "OutageError",
    "apply_outages",
    "fill_outage_defaults",
    "load_outages",
    "outage_mw",
    "outages_payload",
    "parse_outages",
    "validate_schedule",
]
