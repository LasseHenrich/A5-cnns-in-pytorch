"""plot_lr_sweep — loss-vs-LR range-test curve (Task B).

Reads the JSON written by ``scripts/lr_sweep.py``: ``{"lr": [...], "loss": [...]}``.
"""

from __future__ import annotations

import json
from pathlib import Path

from cnns.plotting.style import color, finalize, new_fig


def plot_lr_sweep(data_path: str | Path, *, out: str | Path, title: str | None = None) -> Path:
    """Plot smoothed loss against learning rate on a log-x axis."""
    with open(Path(data_path)) as fh:
        data = json.load(fh)
    lrs, losses = data["lr"], data["loss"]

    fig, ax = new_fig()
    ax.plot(lrs, losses, "-", color=color(0))
    if lrs:
        best = min(range(len(losses)), key=lambda i: losses[i])
        ax.axvline(lrs[best], color=color(1), linestyle="--", label=f"min loss @ lr={lrs[best]:.2e}")
        ax.legend(fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("smoothed loss")
    return finalize(fig, Path(out), title=title or "LR range test")
