"""Cross-cutting utilities: seeding, threading, and timing.

All provided — students never modify this module.
"""

import gc
import random
import time
from typing import Callable, NamedTuple

import numpy as np
import torch


class TimingResult(NamedTuple):
    """Wall-clock timing summary in seconds (see :func:`timeit`)."""

    median: float
    mean: float
    std: float


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch global RNGs from *seed*.

    Call this once at the start of a run (before building the model or
    dataloaders) to make the run reproducible.  The DataLoader uses a
    *local* generator (see ``cnns.data.make_loader``) seeded from
    ``cfg.seed`` so that shuffling does not couple to the global state.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def use_single_thread() -> None:
    """Pin PyTorch inter-op and intra-op parallelism to one thread.

    Call before any timing experiment to make wall-clock measurements
    reproducible and comparable across machines.  Has no effect on
    GPU computation.
    """
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def timeit(
    fn: Callable[[], None],
    *,
    warmup: int = 3,
    n: int = 10,
) -> TimingResult:
    """Time *fn* with warm-up, discarding the first *warmup* calls.

    Reports both the median and the mean.  The median is robust to the
    occasional slow pass caused by OS scheduling or background load, so it is
    the more reproducible run-to-run summary; the mean is kept alongside it
    because a large mean-vs-median gap is a useful signal of outlier passes.
    Garbage collection is disabled during the timed loop to keep collection
    pauses from landing inside a measured pass.

    Parameters
    ----------
    fn:
        Zero-argument callable to time.
    warmup:
        Number of calls to discard before timing starts.
    n:
        Number of timed calls.

    Returns
    -------
    TimingResult
        ``(median, mean, std)`` of wall-clock time in seconds over *n* calls.
    """
    for _ in range(warmup):
        fn()
    times: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    finally:
        if gc_was_enabled:
            gc.enable()
    arr = np.array(times)
    return TimingResult(float(np.median(arr)), float(arr.mean()), float(arr.std()))
