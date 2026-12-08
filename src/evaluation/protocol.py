"""Loader for the frozen evaluation protocol (``config/eval_protocol.toml``)."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path
from typing import Any

PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "config" / "eval_protocol.toml"

# Every dotted key the report and the promotion rule depend on.
REQUIRED_FIELDS = (
    "protocol.version",
    "protocol.frozen_on",
    "protocol.timezone",
    "series.ids",
    "holdout.development.start",
    "holdout.development.end",
    "holdout.development.status",
    "holdout.development.usable_for_promotion",
    "holdout.prospective.start",
    "holdout.prospective.status",
    "holdout.prospective.usable_for_promotion",
    "promotion.min_days",
    "promotion.primary_metric",
    "promotion.test",
    "promotion.multiplicity",
    "promotion.alpha",
    "promotion.comparisons",
    "metric.levels",
    "metric.distribution",
    "metric.solar_mask",
    "metric.dm_aggregation",
    "metric.dm_hac_lag_days",
    "metric.dm_horizon",
    "metric.pit_bins",
    "metric.ramp_quantile",
    "metric.ramp_horizon_hours",
    "metric.interval_alpha",
    "metric.issue_hour",
    "metric.lead_block_hours",
    "holm.promotion.promotes",
    "holm.descriptive.promotes",
    "report.baselines",
)


class ProtocolError(ValueError):
    """The protocol file is missing a required field."""


def sha256_of(path: Path | str = PROTOCOL_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol(path: Path | str = PROTOCOL_PATH) -> dict[str, Any]:
    """Parsed protocol; raises :class:`ProtocolError` naming every missing field."""
    data = tomllib.loads(Path(path).read_text())
    missing = []
    for dotted in REQUIRED_FIELDS:
        node: Any = data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                missing.append(dotted)
                break
            node = node[part]
    if missing:
        raise ProtocolError("eval protocol is missing: " + ", ".join(missing))
    return data


__all__ = ["PROTOCOL_PATH", "ProtocolError", "load_protocol", "sha256_of"]
