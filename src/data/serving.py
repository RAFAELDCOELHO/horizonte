"""Which recipe serves each NE series, and where the production recipe's rows are.

``config/serving.toml`` names, per NE tech, a shadow variant that is SERVED instead of
the production recipe (P) from a day ``since`` on: the user's decision of 2026-11-03,
retroactive proof (``docs/results/hypothesis_ledger.md``, "Desvio da política: promoção
por prova retroativa"). No block, no file = P, as always. Reverting = deleting the
block.

The locked log of a day where a recipe was configured carries ``recipe`` (``production``
or the variant served). On a day a variant was served, P's rows of that tech are kept
write-once in ``shadow/prod_legacy/D+1_<D>.parquet`` next to the log: P keeps being
issued and is what P's calibration history, the shadows built on P, the night product
and the scoreboard's incumbent read (:func:`p_rows`). The record of what was served is
the log's ``recipe`` column, never the date in the configuration.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERVING_PATH = ROOT / "config" / "serving.toml"
REGISTRY_PATH = (
    ROOT / "config" / "shadow.toml"
)  # the shadow variants (scripts/shadow.py)
TECHS = ("sol", "eol")
PRODUCTION = "production"  # the recipe of the monthly refit (P)
# P served a tech whose configured recipe could not issue that day (an input missing,
# a stale artifact, a mixed day with the climatology): still P's rows, said so
FALLBACK = "production_fallback"
P_RECIPES = (PRODUCTION, FALLBACK)
LEGACY = "prod_legacy"  # shadow folder of P's rows on the days another recipe served
RECIPE = "recipe"  # the log column


class ServingError(ValueError):
    """``config/serving.toml`` is malformed."""


def _active_shadows(registry: Path) -> dict[str, tuple[str, ...]]:
    """``{name: techs}`` of the active NE variants of ``config/shadow.toml``."""
    data = tomllib.loads(Path(registry).read_text("utf-8"))
    return {
        str(v["name"]): tuple(v.get("techs", TECHS))
        for v in data.get("variant", [])
        if v.get("status") == "active" and v.get("scope") == "ne"
    }


def load(
    path: Path | None = None,
    *,
    registry: Path | None = None,
    check_registry: bool = True,
) -> dict[str, tuple[str, pd.Timestamp]]:
    """``{tech: (variant, since)}``; an absent file is ``{}`` (P everywhere). Each
    variant must be an active NE shadow of that tech in ``config/shadow.toml``: a
    typo, a retired shadow or another tech's recipe is refused (ServingError).
    ``check_registry=False``: the site's read, which never opens the shadow registry
    (``tests/scripts/test_shadow.py``); the emission always checks."""
    path = Path(path or SERVING_PATH)
    if not path.exists():
        return {}
    try:
        blocks = tomllib.loads(path.read_text("utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ServingError(f"{path}: {exc}") from exc
    shadows = _active_shadows(Path(registry or REGISTRY_PATH)) if check_registry else {}
    out = {}
    for tech, block in blocks.items():
        if tech not in TECHS or not isinstance(block, dict):
            raise ServingError(f"{path}: [{tech}] is not one of {TECHS}")
        missing = [k for k in ("variant", "since") if k not in block]
        if missing:
            raise ServingError(f"{path}: [{tech}] lacks {missing}")
        variant = str(block["variant"])
        if check_registry and tech not in shadows.get(variant, ()):
            raise ServingError(
                f"{path}: [{tech}] {variant!r} is not an active NE shadow of {tech}"
            )
        out[tech] = (variant, pd.Timestamp(str(block["since"])))
    return out


def wanted(day: pd.Timestamp, path: Path | None = None) -> dict[str, str]:
    """``{tech: variant}`` configured to serve the issue of ``day``."""
    return {t: v for t, (v, since) in load(path).items() if since <= pd.Timestamp(day)}


def legacy_path(log_path: Path) -> Path:
    """Where P's rows of ``<root>/D+1_<D>.parquet`` are: in ``shadow/prod_legacy``."""
    log_path = Path(log_path)
    return log_path.parent / "shadow" / LEGACY / log_path.name


def served_techs(log: pd.DataFrame) -> list[str]:
    """The techs of a locked log served by a recipe other than P."""
    if RECIPE not in log:
        return []
    return sorted(log.loc[~log[RECIPE].isin(P_RECIPES), "tech"].unique())


def p_rows(log: pd.DataFrame, log_path: Path) -> pd.DataFrame:
    """P's rows of the locked log ``log`` (read from ``log_path``): the log itself
    where it served P, P's rows from :func:`legacy_path` for the techs it did not.
    The ``recipe`` column is dropped (P's rows are P's)."""
    techs = served_techs(log)
    if techs:
        legacy = pd.read_parquet(legacy_path(log_path))
        missing = sorted(set(techs) - set(legacy["tech"]))
        if missing:
            raise FileNotFoundError(
                f"{legacy_path(log_path)} lacks P's rows of {missing}"
            )
        log = pd.concat(  # the log's tech order: a replay compares row by row
            [
                src[src["tech"] == t]
                for t in log["tech"].unique()
                for src in [legacy if t in techs else log]
            ],
            ignore_index=True,
        )
    return log.drop(columns=RECIPE, errors="ignore")


def p_source(log: pd.DataFrame, log_path: Path, tech: str) -> Path:
    """The file P's rows of ``tech`` come from (provenance hashes name it)."""
    return legacy_path(log_path) if tech in served_techs(log) else Path(log_path)


def recipe_mix(frame: pd.DataFrame) -> dict[str, dict]:
    """Per tech of the locked logs ``frame`` (``issue_date``, ``tech``, ``recipe`` if
    any): issue days per recipe (no column or a null = P, an older log) and the first
    issue day a recipe other than P was served (``None``: never)."""
    recipe = frame[RECIPE].fillna(PRODUCTION) if RECIPE in frame else PRODUCTION
    days = frame.assign(_r=recipe).drop_duplicates(["issue_date", "tech"])
    out = {}
    for tech, part in days.groupby("tech", sort=False):
        served = part.loc[~part["_r"].isin(P_RECIPES), "issue_date"]
        out[str(tech)] = {
            "days": {
                str(k): int(v) for k, v in part["_r"].value_counts(sort=False).items()
            },
            "first_served": pd.Timestamp(served.min()) if len(served) else None,
        }
    return out


def issue_phrase(since: pd.Timestamp) -> str:
    """The public date of a switch: the issue day and the first target day."""
    since = pd.Timestamp(since)
    target = since + pd.Timedelta(days=1)
    return (
        f"a partir da previsão emitida em {since:%d/%m/%Y} "
        f"(dia {target:%d/%m} em diante)"
    )
