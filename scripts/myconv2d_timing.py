"""Time MyConv2d against nn.Conv2d — compiled and uncompiled.

Methodology
-----------
- Single-threaded (``use_single_thread``): removes multi-core variance so
  wall-clock measurements are reproducible and comparable across machines.
- ``WARMUP`` warmup passes per variant: absorbs ``torch.compile`` trace time
  and cache cold-start; these calls are discarded from measurements.
- ``N`` timed passes per variant; report mean ± std in milliseconds.
- Efficiency threshold k (student_time ≤ k · reference_time): set in Wave 7.
  # TODO(tune): k=3.0

Note: ``torch.compile`` emits compilation logs on the first warmup call.
That is expected; warmup absorbs compile time before measurements begin.

Output: printed timing table.  Figure (timing bars) is deferred to
Phase-3 plotting (``plot_timing``).
"""

# TODO(tune): adjust WARMUP and N after measuring on representative hardware.
WARMUP: int = 10  # warmup passes per variant  # TODO(tune)
N: int = 100  # timed passes per variant    # TODO(tune)

# Input dimensions — small enough to run on CPU without long wait.
BATCH: int = 4
IN_CH: int = 16
OUT_CH: int = 32
KERNEL: int = 3
SPATIAL: int = 32  # H = W = SPATIAL

import json
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn

from cnns.myconv2d import MyConv2d, compile_module
from cnns.utils import seed_everything, timeit, use_single_thread

_FIGURES = Path(__file__).resolve().parents[1] / "results" / "figures"


def main() -> None:
    use_single_thread()
    seed_everything(0)

    # Shared input tensor — identical for all four variants.
    x = torch.randn(BATCH, IN_CH, SPATIAL, SPATIAL)

    # Build MyConv2d and native nn.Conv2d with the same weights so any
    # timing difference is not confounded by different parameter values.
    my_conv = MyConv2d(IN_CH, OUT_CH, KERNEL, padding=1, bias=True)
    native_conv = nn.Conv2d(IN_CH, OUT_CH, KERNEL, padding=1, bias=True)
    with torch.no_grad():
        native_conv.weight.copy_(my_conv.weight)
        if native_conv.bias is not None and my_conv.bias is not None:
            native_conv.bias.copy_(my_conv.bias)

    my_conv_c = compile_module(my_conv)
    native_conv_c = compile_module(native_conv)

    variants: list[tuple[str, nn.Module]] = [
        ("myconv2d", my_conv),
        ("myconv2d_compiled", my_conv_c),
        ("conv2d", native_conv),
        ("conv2d_compiled", native_conv_c),
    ]

    # Runner factory: closes over x, captures m at call time.
    def make_runner(m: nn.Module) -> Callable[[], None]:
        def _run() -> None:
            m(x)

        return _run

    print(f"\nMyConv2d timing — batch={BATCH}  in={IN_CH}  out={OUT_CH}  kernel={KERNEL}×{KERNEL}  spatial={SPATIAL}×{SPATIAL}")
    print(f"Warmup passes: {WARMUP}   Timed passes: {N}")
    print("-" * 70)
    print(f"{'Variant':<24}  {'Median (ms)':>11}  {'Mean (ms)':>11}  {'Std (ms)':>10}")
    print("-" * 70)

    results: dict[str, dict[str, float]] = {}
    for name, module in variants:
        module.eval()
        with torch.no_grad():
            t = timeit(make_runner(module), warmup=WARMUP, n=N)
        median_ms = t.median * 1_000
        mean_ms = t.mean * 1_000
        std_ms = t.std * 1_000
        results[name] = {"median_ms": median_ms, "mean_ms": mean_ms, "std_ms": std_ms}
        print(f"{name:<24}  {median_ms:>11.3f}  {mean_ms:>11.3f}  {std_ms:>10.3f}")

    print("-" * 70)

    fastest = min(results, key=lambda k: results[k]["median_ms"])
    print(f"\nFastest variant: {fastest}")

    my_median = results["myconv2d"]["median_ms"]
    ref_median = results["conv2d"]["median_ms"]
    if ref_median > 0:
        ratio = my_median / ref_median
        print(f"MyConv2d / nn.Conv2d ratio: {ratio:.2f}×")

    # Save data for the Phase-3 timing figure (scripts/plot.py timing).
    _FIGURES.mkdir(parents=True, exist_ok=True)
    out_path = _FIGURES / "timing.json"
    with open(out_path, "w") as fh:
        json.dump({"variants": results}, fh, indent=2)
    print(f"Saved timing data → {out_path}")


if __name__ == "__main__":
    main()
