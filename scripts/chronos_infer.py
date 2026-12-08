#!/usr/bin/env python
"""Child process of the ``ne_chronos_c9`` shadow (docs/results/ne_chronos_shadow.md,
H126): one Chronos-2 zero-shot call, isolated from the emission.

    python scripts/chronos_infer.py <input.npz> <output.npy> <weights_dir>

``input.npz``: ``target`` (CONTEXT,), ``past`` (k, CONTEXT), ``future`` (k, HORIZON) and
``names`` (k,). Writes the (3, HORIZON) quantiles 0.1 / 0.5 / 0.9 in MW. Runs on its own
process so that a native crash (a segfault is not an exception) or a hang cannot take
the issue down; the parent checks the exit code, the time limit and the shape.
"""

from __future__ import annotations

import sys

# torch before anything else: with another OpenMP runtime loaded first (LightGBM's) the
# first Chronos-2 call segfaults on macOS (H123). This process imports nothing else.
import torch  # isort: skip

THREADS = 2
LEVELS = [0.1, 0.5, 0.9]


def main(argv: list[str]) -> int:
    import numpy as np
    from chronos import Chronos2Pipeline

    src, dst, weights = argv
    torch.set_num_threads(THREADS)
    data = np.load(src, allow_pickle=False)
    names = [str(n) for n in data["names"]]
    inp: dict = {"target": data["target"]}
    if names:
        inp["past_covariates"] = dict(zip(names, data["past"], strict=True))
        inp["future_covariates"] = dict(zip(names, data["future"], strict=True))
    horizon = int(data["horizon"])
    pipe = Chronos2Pipeline.from_pretrained(weights, device_map="cpu")
    q, _ = pipe.predict_quantiles(
        [inp], prediction_length=horizon, quantile_levels=LEVELS
    )
    np.save(dst, q[0][0].numpy().T)  # (horizon, 3) -> (3, horizon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
