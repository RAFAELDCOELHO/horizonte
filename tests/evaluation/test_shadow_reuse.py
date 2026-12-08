"""``why_not_reusable``: the key of a shadow that is the active member itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.shadow_reuse import why_not_reusable
from models import d1_ensemble as de

CUT = pd.Timestamp("2026-09-30 23:00", tz="America/Fortaleza")
LIBS = {"numpy": np.__version__, "torch": "9.9"}


def _member(name: str = "ae", **meta) -> de.Member:
    base = {
        "name": name,
        "cfg": de.CONFIGS[name],
        "trained_through": str(CUT),
        "train_data_sha256": "h",
    }
    return de.Member(name, {}, {**base, **meta})


def _why(member: de.Member, libs=LIBS, sha: str = "h", cutoff=CUT):
    return why_not_reusable(member, libs, data_sha256=sha, cutoff=cutoff)


def test_a_member_with_the_same_data_cfg_cutoff_and_libs_is_reusable() -> None:
    assert _why(_member()) is None


@pytest.mark.parametrize(
    ("member", "kw", "why"),
    [
        (_member(train_data_sha256=None), {}, "não registra train_data_sha256"),
        (_member(), {"sha": "other"}, "dados de treino diferentes"),
        (_member(cfg={"k": 1}), {}, "configuração diferente"),
        (_member(), {"cutoff": CUT + pd.Timedelta(hours=1)}, "corte"),
        (_member(), {"libs": None}, "não registra as versões"),
        (_member(), {"libs": {**LIBS, "numpy": "0.0"}}, "versão de numpy"),
        (_member(), {"libs": {"torch": "9.9"}}, "versão de numpy"),
    ],
)
def test_anything_missing_or_different_forces_the_retrain(member, kw, why) -> None:
    assert why in (_why(member, **kw) or "")


def test_the_nets_also_need_the_torch_version(monkeypatch) -> None:
    monkeypatch.setattr("evaluation.shadow_reuse._torch_version", lambda: "9.9")
    assert _why(_member("nhits")) is None
    assert "versão de torch" in _why(_member("tft"), {**LIBS, "torch": "1.0"})
    assert "versão de torch" in _why(_member("nhits"), {"numpy": LIBS["numpy"]})
