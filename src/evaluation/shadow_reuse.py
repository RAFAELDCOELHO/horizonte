"""When the promotion gate's shadow would be the active artifact itself.

The gate retrains the candidate recipe with the cutoff at the active ensemble's
``trained_through`` (the same rows) and scores it against the active. If those rows,
the recipe and the libraries are what the active member was trained with, the retrained
member predicts exactly what the active one does (training is deterministic: same
seeds, one thread per seed), so the member is loaded, not retrained.

The key is the one the artifact records: ``train_data_sha256`` and ``cfg`` and
``trained_through`` of the member, ``libs`` (numpy, torch) of the manifest. An artifact
that lacks any of them, or any one that differs, is not reused: when in doubt, retrain.
The recipe's *code* is not in the key (a change in the training procedure that keeps
data, cfg and libraries needs a new ``SCHEMA`` in ``models.d1_ensemble``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from models import d1_ensemble as de
from models.d1 import train_data_sha256

NN_MEMBERS = ("nhits", "tft")


def member_data_sha256(
    train: pd.DataFrame,
    gen: pd.Series,
    pid: str,
    cutoff: pd.Timestamp,
    features: Sequence[str],
) -> str:
    """``train_data_sha256`` that ``de.fit_member(.., train, gen, pid, cutoff,
    features=features)`` would record, without fitting (same row filter and columns)."""
    ok = train["y"].notna() & (train["scale"] > 0)
    if features:
        ok &= train[list(features)].notna().all(axis=1)
    rows = train[ok & (train["target_time"] <= cutoff)]
    return train_data_sha256(
        rows,
        list(dict.fromkeys([*de.required_columns(pid), *features])),
        gen[gen.index <= cutoff] if len(gen) else gen,
    )


def _torch_version() -> str | None:
    if not de.torch_available():
        return None
    import torch

    return str(torch.__version__)


def why_not_reusable(
    member: de.Member,
    libs: Mapping[str, str] | None,
    *,
    data_sha256: str,
    cutoff: pd.Timestamp,
) -> str | None:
    """Why ``member`` is not the shadow of ``cutoff`` on rows hashing to
    ``data_sha256`` (``None``: it is). ``libs``: the manifest's library versions."""
    meta = member.meta
    if not meta.get("train_data_sha256"):
        return "o artefato ativo não registra train_data_sha256"
    if meta["train_data_sha256"] != data_sha256:
        return "dados de treino diferentes dos do ativo"
    if json.loads(json.dumps(de.CONFIGS[member.name])) != meta.get("cfg"):
        return "configuração diferente da do ativo"
    if pd.Timestamp(meta["trained_through"]) != pd.Timestamp(cutoff):
        return "corte de treino diferente do ativo"
    if not libs:
        return "o manifesto ativo não registra as versões das bibliotecas"
    now = {"numpy": np.__version__}
    if member.name in NN_MEMBERS:
        now["torch"] = _torch_version() or "n/d"
    for lib, version in now.items():
        if libs.get(lib) != version:
            return f"versão de {lib} diferente ({libs.get(lib)} -> {version})"
    return None
