"""Shared figure style: a colorblind-friendly palette and helpers.

Every plotter uses ``new_fig`` / ``finalize`` so figures look uniform.  This is
the only place ``matplotlib`` defaults are configured.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; never opens a window
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colorblind-friendly palette.
PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
]

_DPI = 150


def color(i: int) -> str:
    """Return the i-th palette color (wraps around)."""
    return PALETTE[i % len(PALETTE)]


def new_fig(figsize: tuple[float, float] = (7.0, 4.5)) -> tuple[Any, Any]:
    """Return a ``(fig, ax)`` with the shared style applied."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(True, alpha=0.3, linestyle="--")
    return fig, ax


def new_stacked_fig(
    height_ratios: Sequence[float] = (3.0, 1.0),
    figsize: tuple[float, float] = (7.0, 5.2),
) -> tuple[Any, Any]:
    """Return ``(fig, axes)`` — vertically stacked panels sharing the x-axis.

    Used when a metric on a wildly different scale (e.g. the learning-rate
    schedule) deserves its own strip beneath the main curves rather than a
    crowded extra y-axis.  Inner x tick labels are hidden so only the bottom
    panel carries them.
    """
    fig, axes = plt.subplots(
        len(height_ratios),
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": list(height_ratios)},
    )
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    return fig, axes


def finalize(fig: Any, out: Path, *, title: str | None = None) -> Path:
    """Apply the title, save to *out* at the shared DPI, and close the figure."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out
