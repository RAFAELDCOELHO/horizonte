"""The nets' seeds train in spawn workers; the result must equal the serial loop's."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from test_d1_ensemble import CAP, CUT, FEATURES, PID, TINY, make_rows, split

from models import d1_ensemble as de

pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, cfg in TINY.items():
        monkeypatch.setitem(de.CONFIGS, name, cfg)


@pytest.fixture(scope="module")
def data():
    return make_rows()


def _fit(name, data):
    rows, gen = data
    train, today = split(rows)
    return (
        de.fit_member(name, train, gen, PID, CUT, features=FEATURES),
        train,
        today,
        gen,
    )


@pytest.mark.parametrize("name", ["nhits", "tft"])
def test_parallel_seeds_equal_the_serial_loop_bit_for_bit(
    name,
    data,
    monkeypatch,
) -> None:
    monkeypatch.setenv("D1_NN_WORKERS", "1")
    serial, _, today, gen = _fit(name, data)
    monkeypatch.setenv("D1_NN_WORKERS", "2")
    parallel, _, _, _ = _fit(name, data)
    assert serial.arrays.keys() == parallel.arrays.keys()
    assert any(k.startswith("net1__") for k in parallel.arrays)  # the second seed ran
    assert all(
        np.array_equal(serial.arrays[k], parallel.arrays[k]) for k in serial.arrays
    )
    assert serial.meta["epochs"] == parallel.meta["epochs"]
    assert np.array_equal(
        de.predict_member(serial, today, gen, PID, CAP),
        de.predict_member(parallel, today, gen, PID, CAP),
    )


def test_a_pool_that_cannot_start_falls_back_to_the_same_serial_result(
    data,
    monkeypatch,
    caplog,
) -> None:
    monkeypatch.setenv("D1_NN_WORKERS", "1")
    serial, *_ = _fit("tft", data)

    def broken(*a, **k):
        raise OSError("no multiprocessing here")

    monkeypatch.setenv("D1_NN_WORKERS", "2")
    monkeypatch.setattr(de, "ProcessPoolExecutor", broken)
    with caplog.at_level(logging.WARNING, logger=de.logger.name):
        fallback, *_ = _fit("tft", data)
    assert "training in series" in caplog.text
    assert all(
        np.array_equal(serial.arrays[k], fallback.arrays[k]) for k in serial.arrays
    )


def test_the_worker_count_is_capped_by_seeds_and_forced_by_the_env(monkeypatch) -> None:
    monkeypatch.delenv("D1_NN_WORKERS", raising=False)
    assert 1 <= de._nn_workers(3) <= 3
    monkeypatch.setenv("D1_NN_WORKERS", "1")
    assert de._nn_workers(3) == 1
    monkeypatch.setenv("D1_NN_WORKERS", "99")
    assert de._nn_workers(3) == 3
