"""plot_timing — grouped bar chart of MyConv2d timing variants (Task A).

Reads the JSON written by ``scripts/myconv2d_timing.py``:
``{"variants": {name: {"median_ms": float, "mean_ms": float, "std_ms": float}}}``.
"""

from __future__ import annotations

import json
from pathlib import Path

from cnns.plotting.style import color, finalize, new_fig


def plot_timing(data_path: str | Path, *, out: str | Path, title: str | None = None) -> Path:
    """Grouped bar chart of per-variant forward time (ms).

    Two clusters are drawn side by side: the **Mean** times (with std error
    bars) and the **Median** times (no error bars).  Within each cluster one
    bar per variant is drawn, colored consistently so the same color denotes
    the same variant in both clusters; a legend maps colors to variant names.
    """
    with open(Path(data_path)) as fh:
        variants = json.load(fh)["variants"]

    names = list(variants)
    n = len(names)
    medians = [variants[nm]["median_ms"] for nm in names]
    means = [variants[nm].get("mean_ms", variants[nm]["median_ms"]) for nm in names]
    stds = [variants[nm].get("std_ms", 0.0) for nm in names]

    fig, ax = new_fig()
    group_centers = [0.0, 1.0]  # Mean cluster, Median cluster
    total_width = 0.8
    width = total_width / n
    offsets = [(i - (n - 1) / 2) * width for i in range(n)]

    for i, nm in enumerate(names):
        c = color(i)
        ax.bar(group_centers[0] + offsets[i], means[i], width=width, yerr=stds[i], capsize=4, color=c, label=nm)
        ax.bar(group_centers[1] + offsets[i], medians[i], width=width, color=c)

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["Mean (± std)", "Median"])
    ax.set_ylabel("time / forward (ms)")
    ax.legend()
    return finalize(fig, Path(out), title=title or "MyConv2d timing")
