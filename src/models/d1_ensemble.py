"""Wind D+1 ensemble promoted from tournament A (``docs/results/sota_tournament_a.md``).

Production = ``(1 - 0.8) x LightGBM + 0.8 x mean(Analog Ensemble, N-HiTS, TFT)``, every
member with its own recent-bias correction (``models.d1.recent_bias_correct``, history
of its own uncorrected medians) and the production conformal calibrator on top.

This module holds the three members (own PyTorch implementations; the experiment code in
``scripts/experiments/sota_a.py`` is the reference and a test pins both to the same
numbers), their artifacts and the mixture. Rules that make it safe to serve:

* ``torch`` is imported lazily: without it the Analog Ensemble still works and the
  neural members report themselves unavailable (``member_unavailable``).
* An artifact is a numpy ``.npz`` (no pickle, ``np.load(allow_pickle=False)``, weights
  rebuilt with ``load_state_dict`` from float32 arrays) whose sha256 is kept in a
  manifest ``<plant>_ensemble.json`` and checked on load. Weights are never retrained
  at serve time.
* Determinism: fixed seeds and one torch thread (fit and predict).
* Point in time: the past of a window ends at ``D-1 23:00`` (``GAP`` = 25 h before the
  first target), the same cut as the LightGBM; a window is built from the issue's own
  rows and the generation up to the cut only.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import multiprocessing
import os
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data import nwp_derived as nd
from data.io import write_bytes_atomic, write_text_atomic
from data.operational import obs_cutoff
from data.sources.open_meteo import NWP_MODEL
from models.d1 import QUANTILES, train_data_sha256

try:  # Load order matters: with torch's OpenMP runtime loaded first, LightGBM
    import lightgbm  # noqa: F401  segfaults on macOS. Importing it here comes first.
except ImportError:  # the ``models`` extra is absent: only the ensemble is affected
    pass

logger = logging.getLogger(__name__)

SCHEMA = 1
MEMBERS: tuple[str, ...] = ("ae", "nhits", "tft")
BLEND_W = 0.8  # weight of mean(members); the rest is the LightGBM production
MODELS: tuple[str, ...] = (NWP_MODEL, "ecmwf_ifs025", "icon_global")
Q3 = [f"q{q}" for q in QUANTILES]
TAUS = np.asarray(QUANTILES)

# Exact configurations of the winner (``data/processed/sota_a/final.json``).
CONFIGS: dict[str, dict[str, Any]] = {
    "ae": {
        "w": [0.849, 1.686, 0.465],
        "w_win": 1.0,
        "k": 150,
        "hw": 2,
        "center": "median",
    },
    "nhits": {
        "length": 168,
        "stride": 3,
        "lr": 0.003,
        "wd": 0.01,
        "dropout": 0.1,
        "batch": 64,
        "max_epochs": 60,
        "patience": 10,
        "seeds": 3,
        "hidden": 64,
        "layers": 2,
        "pools": [12, 4, 1],
        "freqs": [8, 4, 1],
    },
    "tft": {
        "length": 96,
        "stride": 24,
        "lr": 0.001,
        "wd": 0.0001,
        "dropout": 0.3,
        "batch": 64,
        "max_epochs": 60,
        "patience": 10,
        "seeds": 3,
        "d": 32,
        "heads": 2,
    },
}

HOR = 24
GAP = 25  # first target hour: 25 h after the last observed hour (D-1 23:00)
PAD = 200  # hours of past kept before the first target (>= max input length + GAP)
NN_COV = [
    "nwp_shortwave_radiation",
    "nwp_wind_speed_100m",
    "nwp_cloud_cover",
    "nwp_temperature_2m",
    "nwp_shortwave_radiation_next",
]
_CALENDAR = ["clearsky_ghi", "doy_sin", "doy_cos", "dow", "hol_today"]


class MemberError(RuntimeError):
    """A member cannot be loaded or served (the caller drops it and says why)."""


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 -- ImportError, or a broken native library
        return False
    return True


def _torch() -> Any:
    import torch

    return torch


def nn_cov_cols(pid: str) -> list[str]:
    """Future covariates: 5 NWP variables x 3 models + clear-sky GHI + calendar."""
    cols = []
    for tag in ("", "ifs_", "icon_"):
        for base in NN_COV:
            cols.append(base.replace("nwp_", f"nwp_{tag}", 1) + f"_{pid}")
    return cols + _CALENDAR


def ws_cols(pid: str) -> list[str]:
    return [nd.col(m, nd.WIND, pid) for m in MODELS]


def required_columns(pid: str) -> list[str]:
    """Frame columns the members read (the live frame must have them, all non-null)."""
    return list(
        dict.fromkeys(
            ["issue_date", "hour", "target_time", "y", "scale", *nn_cov_cols(pid)]
        )
    )


def finish(q: np.ndarray, scale: np.ndarray, capacity: float) -> np.ndarray:
    """Sort quantiles, back to MW, clip to [0, capacity] (domain rules)."""
    return np.clip(np.sort(q, axis=1) * scale[:, None], 0.0, capacity)


# --------------------------------------------------------------------------- #
# Mixture
# --------------------------------------------------------------------------- #


def blend_quantiles(
    prod: np.ndarray, members: Sequence[np.ndarray], w: float = BLEND_W
) -> np.ndarray:
    """``(1-w) prod + w mean(members)`` quantile by quantile, kept ordered. The mean is
    taken in sequence with a sort after each step, exactly as the tournament did."""
    cand = members[0]
    for i, other in enumerate(members[1:], start=1):
        m = 1.0 / (i + 1)
        cand = np.sort((1 - m) * cand + m * other, axis=1)
    return np.sort((1 - w) * prod + w * cand, axis=1)


def mix_rows(
    prod: np.ndarray, members: Mapping[str, np.ndarray], w: float = BLEND_W
) -> np.ndarray:
    """Row-wise mixture where a member may be NaN on some rows (the row then uses the
    members that exist; none -> the production row unchanged)."""
    out = prod.copy()
    names = [n for n in MEMBERS if n in members]
    if not names:
        return out
    ok = np.stack([np.isfinite(members[n]).all(axis=1) for n in names], axis=1)
    for pattern in {tuple(r) for r in ok}:
        rows = (ok == np.asarray(pattern)).all(axis=1)
        used = [members[n][rows] for n, p in zip(names, pattern, strict=True) if p]
        if used:
            out[rows] = blend_quantiles(prod[rows], used, w)
    return out


def ensemble_sha256(prod_sha: str, member_shas: Mapping[str, str]) -> str:
    """Identity of what actually ran: the LightGBM artifact plus the members used.

    This is the ``model_sha256`` of the locked log when the ensemble issues."""
    blob = json.dumps(
        {"prod": prod_sha, "w": BLEND_W, "members": dict(sorted(member_shas.items()))},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Windows (shared by training and serving)
# --------------------------------------------------------------------------- #


class Timeline:
    """Hourly arrays of covariates / targets / generation of one plant, by time, from
    which any 24 h target window and its past (cut = first target - 25 h) is cut."""

    def __init__(self, rows: pd.DataFrame, gen: pd.Series, pid: str):
        cov = nn_cov_cols(pid)
        t = pd.DatetimeIndex(rows["target_time"])
        start, end = t.min() - pd.Timedelta(hours=PAD), t.max()
        self.idx = pd.date_range(start, end, freq="1h")
        self.pos = pd.Series(np.arange(len(self.idx)), index=self.idx)
        p = self.pos.reindex(t).to_numpy()
        n, f = len(self.idx), len(cov) + 2
        self.F = np.full((n, f), np.nan)
        self.F[p, : len(cov)] = rows[cov].to_numpy(float)
        hour = rows["hour"].to_numpy()
        self.F[p, len(cov)] = np.sin(2 * np.pi * hour / 24)
        self.F[p, len(cov) + 1] = np.cos(2 * np.pi * hour / 24)
        self.Y = np.full(n, np.nan)
        self.Y[p] = rows["y"].to_numpy(float)
        self.S = np.full(n, np.nan)
        self.S[p] = rows["scale"].to_numpy(float)
        g = gen.reindex(self.idx)
        # A missing past hour is 0 here only to keep the array finite: ``G_ok`` marks
        # it, and serving (``past_ok`` -> NaN row) and training (``train_starts``)
        # both refuse every window whose past reads one, so no 0 reaches a net as MW.
        self.G_ok = np.isfinite(g.to_numpy(float))
        self.G = g.fillna(0.0).to_numpy(float)
        hod = self.idx.hour.to_numpy()
        self.tod = np.stack(
            [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1
        )
        self.hod = hod

    def windows(self, starts: np.ndarray, length: int) -> dict[str, np.ndarray]:
        """Samples starting at integer positions ``starts`` (first target hour)."""
        ar = np.arange(HOR)
        w = starts[:, None] + ar[None, :]
        y, s = self.Y[w], self.S[w]
        scale = np.nanmedian(np.where(np.isfinite(s), s, np.nan), axis=1)
        last = starts - GAP
        pw = last[:, None] - np.arange(length - 1, -1, -1)[None, :]
        return {
            "fut": self.F[w],  # (n, 24, F) raw, NaN where missing
            "y": y / scale[:, None],
            "ym": np.isfinite(y) & np.isfinite(self.F[w]).all(axis=2),
            "past": self.G[pw] / scale[:, None],
            "past_ok": self.G_ok[pw].all(axis=1),  # no hour of the past was invented
            "ptod": self.tod[pw],
            "scale": scale,
            "last_obs_pos": last,
        }


def train_starts(
    tl: Timeline,
    rows: pd.DataFrame,
    cutoff: pd.Timestamp,
    stride: int,
    length: int,
) -> np.ndarray:
    """Window starts with 24 targets all <= ``cutoff``, >= 12 valid hours and a past of
    ``length`` hours with no missing generation hour (never trained on a made-up 0)."""
    first = tl.pos[pd.DatetimeIndex(rows["target_time"]).min()]
    last = tl.pos[min(cutoff, tl.idx[-1])] - HOR + 1
    cand = np.arange(first, last + 1)
    cand = cand[(tl.hod[cand] % stride) == 0]
    w = tl.windows(cand, length)
    return cand[(w["ym"].sum(axis=1) >= 12) & w["past_ok"]]


def eval_starts(tl: Timeline, days: pd.DatetimeIndex) -> np.ndarray:
    """One window per issue day D (first target D+1 00:00)."""
    first_t = (days + pd.Timedelta(days=1)).tz_localize(tl.idx.tz)
    starts = tl.pos.reindex(first_t).to_numpy()
    if not np.isfinite(starts).all():
        raise MemberError("an issue day has no 00:00 row")
    return starts.astype(int)


def complete_rows(rows: pd.DataFrame, pid: str) -> pd.Series:
    """Rows the members can serve: all inputs present and the issue day has its 24 h."""
    ok = rows[required_columns(pid)].drop(columns="y").notna().all(axis=1)
    full = ok.groupby(rows["issue_date"]).transform("sum") == HOR
    return ok & full


# --------------------------------------------------------------------------- #
# Deep models: architectures (copy of the tournament code)
# --------------------------------------------------------------------------- #


def build_net(kind: str, hp: Mapping[str, Any], n_fut: int) -> Any:
    torch = _torch()
    nn, fn = torch.nn, torch.nn.functional
    Module: Any = nn.Module  # noqa: N806  Any base: torch is imported lazily

    class NHiTSBlock(Module):
        def __init__(self, length: int, pool: int, freq: int) -> None:
            super().__init__()
            self.length, self.freq = length, freq
            self.pool = nn.MaxPool1d(pool, pool, ceil_mode=True)
            n_in = -(-length // pool) + HOR * n_fut
            self.n_back = max(length // freq, 2)
            self.n_fore = -(-HOR // freq)
            h, drop = hp["hidden"], hp["dropout"]
            layers: list[Any] = []
            for i in range(hp["layers"]):
                layers += [
                    nn.Linear(n_in if i == 0 else h, h),
                    nn.ReLU(),
                    nn.Dropout(drop),
                ]
            self.mlp = nn.Sequential(*layers)
            self.back = nn.Linear(h, self.n_back)
            self.fore = nn.Linear(h, self.n_fore * 3)

        def forward(self, resid: Any, fut: Any) -> Any:
            z = self.pool(resid.unsqueeze(1)).squeeze(1)
            h = self.mlp(torch.cat([z, fut.flatten(1)], dim=1))
            back = fn.interpolate(
                self.back(h).unsqueeze(1), size=self.length, mode="linear"
            ).squeeze(1)
            fore = self.fore(h).view(-1, self.n_fore, 3).transpose(1, 2)
            fore = fn.interpolate(fore, size=HOR, mode="linear").transpose(1, 2)
            return back, fore

    class NHiTS(Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                NHiTSBlock(hp["length"], pl, fr)
                for pl, fr in zip(hp["pools"], hp["freqs"], strict=True)
            )

        def forward(self, past: Any, ptod: Any, fut: Any) -> Any:
            resid, out = past, 0.0
            for blk in self.blocks:
                back, fore = blk(resid, fut)
                resid = resid - back
                out = out + fore
            return out

    class GRN(Module):
        def __init__(self, d_in: int, d_hid: int, d_out: int, drop: float) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d_in, d_hid), nn.Linear(d_hid, d_hid)
            self.glu = nn.Linear(d_hid, 2 * d_out)
            self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
            self.norm, self.drop = nn.LayerNorm(d_out), nn.Dropout(drop)

        def forward(self, x: Any) -> Any:
            h = self.fc2(fn.elu(self.fc1(x)))
            return self.norm(self.skip(x) + fn.glu(self.glu(self.drop(h)), dim=-1))

    class VSN(Module):
        """Variable selection: scalar inputs -> d-dim embeddings, softmax weights from a
        GRN on the flattened embeddings, one GRN shared by the variables."""

        def __init__(self, n_vars: int, d: int, drop: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(n_vars, d) * 0.5)
            self.b = nn.Parameter(torch.zeros(n_vars, d))
            self.sel = GRN(n_vars * d, d, n_vars, drop)
            self.var = GRN(d, d, d, drop)

        def forward(self, x: Any) -> Any:  # (B, T, n)
            e = x.unsqueeze(-1) * self.w + self.b
            wt = torch.softmax(self.sel(e.flatten(2)), dim=-1)
            return (self.var(e) * wt.unsqueeze(-1)).sum(dim=2)

    class Gate(Module):
        def __init__(self, d: int, drop: float) -> None:
            super().__init__()
            self.glu, self.norm, self.drop = (
                nn.Linear(d, 2 * d),
                nn.LayerNorm(d),
                nn.Dropout(drop),
            )

        def forward(self, x: Any, skip: Any) -> Any:
            return self.norm(skip + fn.glu(self.glu(self.drop(x)), dim=-1))

    class TFT(Module):
        def __init__(self) -> None:
            super().__init__()
            d, drop = hp["d"], hp["dropout"]
            self.vsn_p, self.vsn_f = VSN(3, d, drop), VSN(n_fut, d, drop)
            self.enc, self.dec = (
                nn.LSTM(d, d, batch_first=True),
                nn.LSTM(d, d, batch_first=True),
            )
            self.g1, self.enrich = Gate(d, drop), GRN(d, d, d, drop)
            self.attn = nn.MultiheadAttention(
                d, hp["heads"], dropout=drop, batch_first=True
            )
            self.g2, self.ff, self.g3 = Gate(d, drop), GRN(d, d, d, drop), Gate(d, drop)
            self.out = nn.Linear(d, 3)

        def forward(self, past: Any, ptod: Any, fut: Any) -> Any:
            pe = self.vsn_p(torch.cat([past.unsqueeze(-1), ptod], dim=-1))
            fe = self.vsn_f(fut)
            he, state = self.enc(pe)
            hd, _ = self.dec(fe, state)
            seq_in, seq_out = torch.cat([pe, fe], 1), torch.cat([he, hd], 1)
            x = self.enrich(self.g1(seq_out, seq_in))
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            a, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
            x = self.ff(self.g2(a, x))
            x = self.g3(x, seq_in)
            return self.out(x[:, -HOR:])

    return NHiTS() if kind == "nhits" else TFT()


def _pinball(pred: Any, y: Any, mask: Any) -> Any:
    torch = _torch()
    e = y.unsqueeze(-1) - pred
    taus = torch.tensor(QUANTILES, dtype=pred.dtype)
    loss = torch.maximum(taus * e, (taus - 1.0) * e).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def _tensors(
    w: dict[str, np.ndarray], mu: np.ndarray, sd: np.ndarray
) -> dict[str, Any]:
    torch = _torch()
    fut = np.where(np.isfinite(w["fut"]), (w["fut"] - mu) / sd, 0.0)
    return {
        "past": torch.tensor(w["past"], dtype=torch.float32),
        "ptod": torch.tensor(w["ptod"], dtype=torch.float32),
        "fut": torch.tensor(fut, dtype=torch.float32),
        "y": torch.tensor(np.nan_to_num(w["y"]), dtype=torch.float32),
        "m": torch.tensor(w["ym"], dtype=torch.float32),
    }


def _fit_net(
    kind: str,
    hp: Mapping[str, Any],
    tr: dict[str, Any],
    va: dict[str, Any] | None,
    *,
    seed: int,
    epochs: int | None,
) -> tuple[Any, int]:
    """Train; with ``va`` returns the best epoch (early stopping), else ``epochs``."""
    torch = _torch()
    torch.manual_seed(seed)
    net = build_net(kind, hp, tr["fut"].shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    n = len(tr["y"])
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, bad = float("inf"), 0, 0
    max_ep = epochs if epochs else hp["max_epochs"]
    for ep in range(1, max_ep + 1):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, hp["batch"]):
            b = perm[i : i + hp["batch"]]
            if len(b) < 2:
                continue
            opt.zero_grad()
            pred = net(tr["past"][b], tr["ptod"][b], tr["fut"][b])
            loss = _pinball(pred, tr["y"][b], tr["m"][b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if va is not None and epochs is None:
            net.eval()
            with torch.no_grad():
                v = float(
                    _pinball(net(va["past"], va["ptod"], va["fut"]), va["y"], va["m"])
                )
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
    return net, (best_ep or max_ep)


# --------------------------------------------------------------------------- #
# Members: fit, predict
# --------------------------------------------------------------------------- #


@dataclass
class Member:
    """One trained member: numeric ``arrays`` (what is serialized) + JSON ``meta``."""

    name: str
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def cfg(self) -> dict[str, Any]:
        cfg: dict[str, Any] = self.meta["cfg"]
        return cfg

    @property
    def trained_through(self) -> str:
        trained_through: str = self.meta["trained_through"]
        return trained_through


def member_unavailable(name: str) -> str | None:
    """Why ``name`` cannot run in this process (``None`` = it can)."""
    if name != "ae" and not torch_available():
        return "torch unavailable"
    return None


def _ae_matrix(rows: pd.DataFrame, pid: str) -> dict[str, np.ndarray]:
    """Analog descriptors: wind 100 m of each model at h-1, h, h+1 (edge replicated
    from the centre where the neighbour row does not exist), from the row's own NWP
    vintage."""
    cols = ws_cols(pid)
    di = pd.factorize(rows["issue_date"], sort=True)[0]
    cube = np.full((di.max() + 1, 24, len(cols)), np.nan)
    cube[di, rows["hour"].to_numpy()] = rows[cols].to_numpy(float)
    hour = rows["hour"].to_numpy()
    centre = cube[di, hour]
    prev = cube[di, np.clip(hour - 1, 0, 23)]
    nxt = cube[di, np.clip(hour + 1, 0, 23)]
    prev = np.where(np.isnan(prev) | (hour == 0)[:, None], centre, prev)
    nxt = np.where(np.isnan(nxt) | (hour == 23)[:, None], centre, nxt)
    return {"ws": np.stack([prev, centre, nxt], axis=2), "hour": hour}


def _fit_ae(train: pd.DataFrame, pid: str) -> dict[str, np.ndarray]:
    usable = train[train["y"].notna() & (train["scale"] > 0)]
    a = _ae_matrix(usable, pid)
    return {
        "ws": a["ws"],
        "hour": a["hour"].astype(np.int8),
        "y": (usable["y"] / usable["scale"]).to_numpy(float),
    }


def _ae_d2(pb_rows: np.ndarray, pa: np.ndarray) -> np.ndarray:
    """Squared distances, each (row, analog) pair summed on its own, so a pair gets the
    same bits whatever else is in the matrix. The BLAS form ``|b|^2 + |a|^2 - 2 b.a``
    rounds by the product's blocking: on the Linux runners (OpenBLAS) the hour window
    and the full pool row broke exact ties differently (CI 41848163141, 2026-11-04)."""
    # ponytail: rows x analogs x 9 floats in memory; chunk the rows if a backtest must
    return ((pb_rows[:, None, :] - pa[None, :, :]) ** 2).sum(axis=2)


def _ae_pick_full(
    rows: np.ndarray,
    pb: np.ndarray,
    pa: np.ndarray,
    a_hour: np.ndarray,
    h: int,
    hw: int,
    k: int,
) -> np.ndarray:
    """Brute-force k nearest analogs of ``rows`` (all of hour ``h``): d2 over the whole
    pool, +inf outside the hour window, argpartition on the full row."""
    d2 = _ae_d2(pb[rows], pa)
    hdiff = np.abs(h - a_hour)
    d2 = np.where(np.minimum(hdiff, 24 - hdiff) <= hw, d2, np.inf)
    return np.argpartition(d2, k - 1, axis=1)[:, :k]


def _predict_ae(
    arrays: Mapping[str, np.ndarray],
    rows: pd.DataFrame,
    pid: str,
    cfg: Mapping[str, Any],
    capacity: float,
) -> np.ndarray:
    b = _ae_matrix(rows, pid)
    a_ws, a_hour, ytr = arrays["ws"], arrays["hour"].astype(np.int64), arrays["y"]
    sd = a_ws[:, :, 1].std(axis=0)  # per model, from the pool (training only)
    w = np.asarray(cfg["w"], float)[:, None]
    win = np.sqrt(cfg["w_win"] / 2.0)
    coef = np.sqrt(w[:, 0]) / sd

    def phi(ws_cube: np.ndarray) -> np.ndarray:
        ws = ws_cube * coef[None, :, None]
        ws = np.stack([ws[:, :, 0] * win, ws[:, :, 1], ws[:, :, 2] * win], axis=2)
        return ws.reshape(len(ws), -1)

    pa, pb = phi(a_ws), phi(b["ws"])
    k = min(cfg["k"], len(ytr))
    q = np.empty((len(pb), len(TAUS)))
    for h in range(24):  # same d2 as the full n x P matrix, only on the hour window
        rows_h = np.flatnonzero(b["hour"] == h)
        if rows_h.size == 0:
            continue
        hdiff = np.abs(h - a_hour)
        cand = np.flatnonzero(np.minimum(hdiff, 24 - hdiff) <= cfg["hw"])
        if len(cand) <= k:  # the brute force would pick +inf entries: not worth it
            idx = _ae_pick_full(rows_h, pb, pa, a_hour, h, cfg["hw"], k)
            q[rows_h] = np.quantile(ytr[idx], TAUS, axis=1).T
            continue
        d2 = _ae_d2(pb[rows_h], pa[cand])
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        # A tie across the k-th place is broken by argpartition's position in the
        # row, which depends on the row's length: those rows (and NaN ones) are
        # redone on the full pool row, as the brute force would.
        kth = np.take_along_axis(d2, idx[:, -1:], axis=1)
        sel = (np.take_along_axis(d2, idx, axis=1) == kth).sum(axis=1)
        odd = np.flatnonzero(((d2 == kth).sum(axis=1) != sel) | np.isnan(kth[:, 0]))
        idx = cand[idx]
        if odd.size:
            idx[odd] = _ae_pick_full(rows_h[odd], pb, pa, a_hour, h, cfg["hw"], k)
        q[rows_h] = np.quantile(ytr[idx], TAUS, axis=1).T
    return finish(q, rows["scale"].to_numpy(float), capacity)


def _seed_job(
    kind: str, hp: Mapping[str, Any], t_all: dict[str, Any], s: int, epochs: int
) -> dict[str, np.ndarray]:
    """Seed ``s`` on every window, as the arrays of its state_dict. One thread, so a
    worker computes exactly what the serial loop does (the seeds are independent:
    each sets its own torch seed and generator)."""
    _torch().set_num_threads(1)
    net = _fit_net(kind, hp, t_all, None, seed=1 + s, epochs=epochs)[0]
    return {
        f"net{s}__{key}": tensor.detach().numpy().astype(np.float32)
        for key, tensor in net.state_dict().items()
    }


def _nn_workers(n_seeds: int) -> int:
    """min(seeds, cpus); ``D1_NN_WORKERS`` forces a count (1 = the serial loop)."""
    want = os.environ.get("D1_NN_WORKERS")
    return max(1, min(n_seeds, int(want) if want else os.cpu_count() or 1))


def _train_seeds(
    kind: str, hp: Mapping[str, Any], t_all: dict[str, Any], epochs: int
) -> list[dict[str, np.ndarray]]:
    """The ``seeds`` refits, one process each (spawn: torch is not fork-safe; threads
    would share torch's global RNG). Bit-identical to the serial loop; if the pool
    cannot run, the serial loop runs instead and the result is the same."""
    n_seeds = hp["seeds"]
    workers = _nn_workers(n_seeds)
    if workers > 1:
        try:
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                futs = [
                    pool.submit(_seed_job, kind, hp, t_all, s, epochs)
                    for s in range(n_seeds)
                ]
                return [f.result() for f in futs]
        except Exception as exc:  # no multiprocessing here, or a worker died
            logger.warning(
                "%s: seed workers failed (%r); training in series", kind, exc
            )
    return [_seed_job(kind, hp, t_all, s, epochs) for s in range(n_seeds)]


def _fit_nn(
    kind: str,
    train: pd.DataFrame,
    gen: pd.Series,
    pid: str,
    cutoff: pd.Timestamp,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Probe (seed 0, last 28 days as early-stopping set) for the epoch count, then
    ``seeds`` refits on every window ending at the cut."""
    torch = _torch()
    torch.set_num_threads(1)
    hp = CONFIGS[kind]
    tl = Timeline(train, gen, pid)
    starts = train_starts(tl, train, cutoff, hp["stride"], hp["length"])
    span = (train["target_time"].max() - train["target_time"].min()).days
    hold = max(5, min(28, span // 4))
    cut = cutoff - pd.Timedelta(days=hold)
    s_fit = starts[tl.idx[starts + HOR - 1] <= cut]
    s_val = starts[tl.idx[starts] > cut]
    wf, wv, wa = (tl.windows(s, hp["length"]) for s in (s_fit, s_val, starts))
    used = np.unique((starts[:, None] + np.arange(HOR))[wa["ym"]])
    mu, sd = np.nanmean(tl.F[used], axis=0), np.nanstd(tl.F[used], axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    t_fit, t_val, t_all = (_tensors(w, mu, sd) for w in (wf, wv, wa))
    _, best = _fit_net(kind, hp, t_fit, t_val, seed=0, epochs=None)
    epochs = max(5, int(round(best * 1.1)))
    arrays: dict[str, np.ndarray] = {"mu": mu, "sd": sd}
    for part in _train_seeds(kind, hp, t_all, epochs):
        arrays.update(part)
    n_fut = t_all["fut"].shape[2]
    return arrays, {"epochs": epochs, "n_fut": n_fut, "torch": torch.__version__}


def fit_member(
    name: str,
    train: pd.DataFrame,
    gen: pd.Series,
    pid: str,
    cutoff: pd.Timestamp,
    *,
    features: Sequence[str] = (),
) -> Member:
    """Train ``name`` on the rows of ``train`` (targets <= ``cutoff`` = D-1 23:00 of the
    month's first issue day). ``features``: the production feature list; a row with a
    missing one or no target is not a training row (the tournament's row filter)."""
    ok = train["y"].notna() & (train["scale"] > 0)  # y / scale needs a scale
    if features:
        ok &= train[list(features)].notna().all(axis=1)
    train = train[ok & (train["target_time"] <= cutoff)]
    if train.empty:
        raise MemberError(f"{name}: no training rows")
    extra: dict[str, Any]
    if name == "ae":
        arrays, extra = _fit_ae(train, pid), {}
    else:
        arrays, extra = _fit_nn(name, train, gen, pid, cutoff)
    bad = [
        k for k, v in arrays.items() if v.dtype.kind == "f" and not np.isfinite(v).all()
    ]
    if bad:  # never write an artifact that cannot predict
        raise MemberError(f"{name}: training produced non-finite values in {bad[:3]}")
    meta = {
        "schema": SCHEMA,
        "name": name,
        "plant_id": pid,
        "cfg": CONFIGS[name],
        "trained_through": str(cutoff),
        "n_train_rows": int(len(train)),
        # the rows and columns it read, plus the generation the nets take as past
        "train_data_sha256": train_data_sha256(
            train,
            list(dict.fromkeys([*required_columns(pid), *features])),
            gen[gen.index <= cutoff] if len(gen) else gen,
        ),
        **extra,
    }
    return Member(name, arrays, meta)


def predict_member(
    member: Member,
    rows: pd.DataFrame,
    gen: pd.Series,
    pid: str,
    capacity: float,
) -> pd.DataFrame:
    """Raw q0.1/q0.5/q0.9 (MW, ordered, clipped) of ``rows`` (one or more whole issue
    days); NaN for rows the member cannot serve. ``gen`` must end at the cut of the
    first issue day (nothing past D-1 23:00 of the earliest day is read, but a
    caller issuing day D passes the series up to ``obs_cutoff(D)``)."""
    out = pd.DataFrame(np.nan, index=rows.index, columns=Q3)
    ok = complete_rows(rows, pid)
    if not ok.any():
        return out
    sub = rows[ok]
    if member.name == "ae":
        q = _predict_ae(member.arrays, sub, pid, member.cfg, capacity)
    else:
        why = member_unavailable(member.name)
        if why:
            raise MemberError(why)
        q = _predict_nn(member, sub, gen, pid, capacity)
    out.loc[ok.to_numpy(), Q3] = q
    return out


def _predict_nn(
    member: Member, rows: pd.DataFrame, gen: pd.Series, pid: str, capacity: float
) -> np.ndarray:
    torch = _torch()
    torch.set_num_threads(1)
    hp = member.cfg
    tl = Timeline(rows, gen, pid)
    days = pd.DatetimeIndex(sorted(rows["issue_date"].unique()))
    starts = eval_starts(tl, days)
    di = pd.Series(np.arange(len(days)), index=days).reindex(rows["issue_date"])
    win = tl.windows(starts, hp["length"])
    te = _tensors(win, member.arrays["mu"], member.arrays["sd"])
    outs = []
    for s in range(hp["seeds"]):
        net = build_net(member.name, hp, int(member.meta["n_fut"]))
        prefix = f"net{s}__"
        state = {
            k[len(prefix) :]: torch.from_numpy(v.copy())
            for k, v in member.arrays.items()
            if k.startswith(prefix)
        }
        net.load_state_dict(state, strict=True)
        net.eval()
        with torch.no_grad():
            outs.append(net(te["past"], te["ptod"], te["fut"]).numpy())
    q = np.mean(outs, axis=0)
    qrow = q[di.to_numpy(), rows["hour"].to_numpy()]
    out = finish(qrow, rows["scale"].to_numpy(float), capacity)
    # A past hour the series lacks is not 0 MW: that issue day's rows are NaN, so
    # the mixture (``mix_rows``) / ``_mix_members`` serve it without this member.
    bad = ~win["past_ok"][di.to_numpy()]
    if bad.any():
        logger.warning(
            "%s: %d issue day(s) with a hole in the past generation window -- member "
            "NaN there",
            pid,
            len({d for d, b in zip(rows["issue_date"], bad, strict=True) if b}),
        )
        out[bad] = np.nan
    return out


def fit_predict_month(
    train: pd.DataFrame,
    test: pd.DataFrame,
    gen: pd.Series,
    pid: str,
    capacity: float,
    cutoff: pd.Timestamp,
    features: Sequence[str],
    names: Sequence[str] = MEMBERS,
) -> dict[str, pd.DataFrame]:
    """Walk-forward step: fit every member as the monthly refit does, predict the
    month's issue days with the same ``predict_member`` the daily issue uses."""
    out = {}
    for name in names:
        member = fit_member(name, train, gen, pid, cutoff, features=features)
        out[name] = predict_member(member, test, gen, pid, capacity)
    return out


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #

_META_KEY = "__meta__"


def manifest_path(models_dir: Path, plant_id: str) -> Path:
    return Path(models_dir) / f"{plant_id}_ensemble.json"


def member_path(models_dir: Path, plant_id: str, name: str) -> Path:
    return Path(models_dir) / f"{plant_id}_ens_{name}.npz"


def save_member(member: Member, path: Path) -> str:
    """Write ``member`` as a deterministic ``.npz`` (fixed zip timestamps); return the
    sha256 of the file."""
    buf = io.BytesIO()
    entries = {
        **member.arrays,
        _META_KEY: np.array(json.dumps(member.meta, sort_keys=True)),
    }
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for key in sorted(entries):
            raw = io.BytesIO()
            np.lib.format.write_array(
                raw, np.ascontiguousarray(entries[key]), allow_pickle=False
            )
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, raw.getvalue())
    data = buf.getvalue()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, data)
    return hashlib.sha256(data).hexdigest()


def load_member(path: Path, expected_sha: str) -> Member:
    """Inverse of :func:`save_member`; refuses a file whose sha256 differs from the
    manifest's. No pickle is ever loaded."""
    path = Path(path)
    if not path.exists():
        raise MemberError(f"{path.name} missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise MemberError(f"{path.name} sha256 differs from the manifest")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
        meta = json.loads(arrays.pop(_META_KEY).item())
    except Exception as exc:  # noqa: BLE001 -- any unreadable artifact is invalid
        raise MemberError(f"{path.name} unreadable: {exc}") from exc
    if meta.get("schema") != SCHEMA:
        raise MemberError(f"{path.name} schema {meta.get('schema')} != {SCHEMA}")
    meta["sha256"] = expected_sha  # the identity ``ensemble_sha256`` is built from
    return Member(meta["name"], arrays, meta)


def save_ensemble(
    members: Mapping[str, Member],
    models_dir: Path,
    plant_id: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Write every member and the manifest; return the manifest."""
    entries = {}
    for name, member in members.items():
        path = member_path(models_dir, plant_id, name)
        entries[name] = {"file": path.name, "sha256": save_member(member, path)}
    manifest = {"schema": SCHEMA, "plant_id": plant_id, "members": entries, **extra}
    write_text_atomic(
        manifest_path(models_dir, plant_id),
        json.dumps(manifest, indent=1, sort_keys=True) + "\n",
    )
    return manifest


def load_ensemble(
    models_dir: Path, plant_id: str
) -> tuple[dict[str, Member], dict[str, str]]:
    """``(members that load and can run here, {name: reason} of the others)``."""
    path = manifest_path(models_dir, plant_id)
    try:
        manifest = json.loads(path.read_text())
        entries = manifest["members"]
    except (OSError, ValueError, KeyError) as exc:
        return {}, {n: f"manifest {path.name} unusable: {exc}" for n in MEMBERS}
    members: dict[str, Member] = {}
    skipped: dict[str, str] = {}
    for name in MEMBERS:
        try:
            if name not in entries:
                raise MemberError("not in the manifest")
            why = member_unavailable(name)
            if why:
                raise MemberError(why)
            members[name] = load_member(
                Path(models_dir) / entries[name]["file"], entries[name]["sha256"]
            )
        except MemberError as exc:
            skipped[name] = str(exc)
    return members, skipped


def ensemble_cutoff_ok(member: Member, day: pd.Timestamp) -> bool:
    """A replay of ``day`` must not use a member trained on its future."""
    return bool(pd.Timestamp(member.trained_through) <= obs_cutoff(day))
