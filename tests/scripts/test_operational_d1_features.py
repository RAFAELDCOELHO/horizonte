"""``hol_today`` is a shared D+1 base feature (NE aggregate and per plant)."""

from __future__ import annotations

import operational_d1


def test_hol_today_is_a_base_feature_right_after_dow() -> None:
    features = operational_d1.BASE_FEATURES
    assert features.index("hol_today") == features.index("dow") + 1
