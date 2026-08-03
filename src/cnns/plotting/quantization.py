"""plot_quantization — grouped bars for fp32 vs int8 PTQ configs (Task F).

Reads the JSON written by ``scripts/quantize_demo.py``:
``{"configs": [{"label", "accuracy", "latency_ms", "size_mb"}, ...]}``.
"""

from __future__ import annotations

import json
from pathlib import Path

from cnns.plotting.style import PALETTE, finalize, new_fig


def plot_quantization(data_path: str | Path, *, out: str | Path, title: str | None = None) -> Path:
    """Three side-by-side panels: accuracy, latency, and size per config."""
    with open(Path(data_path)) as fh:
        configs = json.load(fh)["configs"]

    labels = [c["label"] for c in configs]
    fields = [("accuracy", "top-1 acc"), ("latency_ms", "latency (ms)"), ("size_mb", "size (MB)")]

    # One shared figure with three subplots.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    for ax, (key, ylabel) in zip(axes, fields):
        vals = [c[key] for c in configs]
        ax.bar(range(len(labels)), vals, color=PALETTE[: len(labels)])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle="--")
    return finalize(fig, Path(out), title=title or "Quantization: fp32 vs int8")
