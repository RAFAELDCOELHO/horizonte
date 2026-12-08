"""Alert hook. The original service sent Slack, e-mail and GitHub-issue alerts
from here; this public copy only logs them (``operational_d1.alert_last_resort``
calls ``send``)."""

from __future__ import annotations

import logging

logger = logging.getLogger("notify")


def send(title: str, body: str = "", **_unused: object) -> bool:
    """Log the alert. Returns False: no channel delivered it."""
    logger.warning("ALERT %s\n%s", title, body)
    return False
