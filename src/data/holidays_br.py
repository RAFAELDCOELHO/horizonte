"""Brazilian national-holiday calendar features for the D+1 models.

Dates are fixed by law / the Gregorian Easter computus, so they are known years
ahead (no point-in-time risk). Carnival Mon/Tue, Good Friday and Corpus Christi
are *ponto facultativo* but behave as holidays for demand, hence included.
The flags describe the **target day** (D+1) in local time, like ``dow``.

State holidays (``state_holidays``, ``state_holiday_flag``, ``holiday_features(uf=)``)
are available but NOT used by production: ``scripts/experiments/state_holidays_d1.py``
found no gain beyond the placebo noise floor for the CE wind plants or the NE aggregate.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

import numpy as np
import pandas as pd

FEATURES = ("hol_today", "hol_eve", "hol_after", "hol_bridge")
_FIXED = {
    (1, 1): "confraternizacao",
    (4, 21): "tiradentes",
    (5, 1): "trabalho",
    (9, 7): "independencia",
    (10, 12): "nossa_senhora",
    (11, 2): "finados",
    (11, 15): "republica",
    (12, 25): "natal",
}
CONSCIENCIA_NEGRA_FROM = 2024  # Lei 14.759/2023


def easter(year: int) -> date:
    """Gregorian Easter (Meeus/Jones/Butcher algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def national_holidays(years: Iterable[int]) -> dict[date, str]:
    out: dict[date, str] = {}
    for year in years:
        for (month, day), name in _FIXED.items():
            out[date(year, month, day)] = name
        if year >= CONSCIENCIA_NEGRA_FROM:
            out[date(year, 11, 20)] = "consciencia_negra"
        pascoa = easter(year)
        for offset, name in ((-48, "carnaval"), (-47, "carnaval")):
            out[pascoa + timedelta(days=offset)] = name
        out[pascoa - timedelta(days=2)] = "sexta_santa"
        out[pascoa + timedelta(days=60)] = "corpus_christi"
    return out


# State holidays (feriado estadual, Lei federal 9.093/1995 art. 1o II: "data magna
# do Estado fixada em lei estadual"). Fixed dates, same every year. Checked in
# Jul 2026 against SECONDARY sources only (the legislative sites were unreachable);
# law numbers below are as cited there and must be re-read in the official text.
# Left out on purpose: municipal days and ponto facultativo (PE 24/06 São João,
# SE 24/06, PI 13/03 Jenipapo -- no state law found), AL 30/11 (law not found),
# MA Corpus Christi (Lei 11.539/2021, already in the national calendar).
STATE_HOLIDAYS: dict[str, dict[tuple[int, int], str]] = {
    "MA": {(7, 28): "adesao_independencia_ma"},  # Lei 2.457/1964
    "PI": {(10, 19): "dia_do_piaui"},  # Lei 176/1937 art. 1o
    "CE": {
        # ponto facultativo / religious day: NO state law found (Lei 18.390/2023
        # only lists it as a commemorative date). Kept because the study brief
        # asked for it; it is only 2 of the 4 test-period CE days.
        (3, 19): "sao_jose",
        (3, 25): "data_magna_ce",  # Constituição CE art. 18 §u (EC 73/2011)
    },
    "RN": {(10, 3): "martires_cunhau_uruacu"},  # Lei 8.913/2006
    "PB": {(8, 5): "fundacao_paraiba"},  # Lei 10.601/2015
    "PE": {(3, 6): "data_magna_pe"},  # Lei 16.241/2017 art. 49 (alepe.pe.gov.br)
    "AL": {
        (6, 24): "sao_joao_al",  # Lei 5.508/1993 (Decreto 86.020/2022 art. 1o X)
        (6, 29): "sao_pedro_al",  # Lei 5.509/1993
        (9, 16): "emancipacao_al",  # Lei 5.724/1995
    },
    "SE": {(7, 8): "emancipacao_se"},  # Constituição SE art. 269
    "BA": {(7, 2): "independencia_ba"},  # Constituição BA 1989
}


def state_holidays(uf: str, years: Iterable[int]) -> dict[date, str]:
    """Holidays of one state (``KeyError`` for a UF without a registry entry)."""
    return {
        date(year, month, day): name
        for year in years
        for (month, day), name in STATE_HOLIDAYS[uf].items()
    }


def state_holiday_flag(days: pd.DatetimeIndex, uf: str) -> np.ndarray:
    """0/1 per day: state holiday of ``uf`` (calendar, known ahead)."""
    days = pd.DatetimeIndex(days).normalize()
    years = range(int(days.year.min()), int(days.year.max()) + 1)
    hol = pd.DatetimeIndex(pd.to_datetime(sorted(state_holidays(uf, years))))
    return days.isin(hol).astype(int)


def ne_state_holiday_share(days: pd.DatetimeIndex) -> np.ndarray:
    """Share (0..1) of the 9 NE states in a state holiday on each day."""
    return np.mean([state_holiday_flag(days, uf) for uf in STATE_HOLIDAYS], axis=0)


def holiday_features(days: pd.DatetimeIndex, uf: str | None = None) -> pd.DataFrame:
    """0/1 flags per calendar day: holiday, eve, day after, and the Monday/Friday
    "bridge" next to a Tuesday/Thursday holiday (``enforcado``). With ``uf`` the
    state holidays of that UF count as holidays too."""
    days = pd.DatetimeIndex(days).normalize()
    years = range(int(days.year.min()) - 1, int(days.year.max()) + 2)
    dates = national_holidays(years) | (state_holidays(uf, years) if uf else {})
    hol = pd.DatetimeIndex(pd.to_datetime(sorted(dates)))
    today = days.isin(hol)
    dow = days.dayofweek
    eve = days.isin(hol - pd.Timedelta(days=1)) & ~today
    after = days.isin(hol + pd.Timedelta(days=1)) & ~today
    bridge = (
        ((dow == 0) & days.isin(hol - pd.Timedelta(days=1)))  # Mon, Tue holiday
        | ((dow == 4) & days.isin(hol + pd.Timedelta(days=1)))  # Fri, Thu holiday
    ) & ~today
    flags = [today, eve, after, bridge]
    return pd.DataFrame(
        {c: f.astype(int) for c, f in zip(FEATURES, flags, strict=True)}, index=days
    )


def add_holiday_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of a D+1 frame with the flags of its target day (local date)."""
    target_day = frame["target_time"].dt.tz_localize(None).dt.normalize()
    flags = holiday_features(pd.DatetimeIndex(target_day.unique()))
    out = frame.copy()
    out[list(FEATURES)] = flags.reindex(target_day).to_numpy()
    return out
