"""plot_layer_profile_heatmap — per-layer metric heatmap from metrics.json per_layer.

Serves Task D (vanishing-gradient profile) and Task E (plain-vs-residual
comparison).  Reads ``per_layer.<name>.<metric>`` histories and plots the
full per-epoch history as a layer-by-epoch heatmap.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator

from cnns.plotting.style import finalize, new_fig, new_stacked_fig

_ZERO_FLOOR = 1e-12


def _default_log_scale(metric: str) -> bool:
    """Only gradient norms default to a log scale.

    Gradient norms span many orders of magnitude (that collapse is the
    vanishing-gradient signature itself); weight norms and update ratios stay
    within a much narrower band and are more legible — and get more than one
    identifiable tick label — on a linear scale.
    """
    return "grad_norm" in metric


def _panel_title(metric: str) -> str:
    return f"Per-layer {metric.replace('_', ' ')}"


def _load_per_layer_history(run_dir: Path, metric: str) -> tuple[list[str], list[list[float]]]:
    """Return (names, histories) with the full per-epoch history per layer.

    ``names`` preserves ``named_parameters`` (architecture) order.
    """
    with open(Path(run_dir) / "metrics.json") as fh:
        data = json.load(fh)
    per_layer = data.get("per_layer", {})
    names: list[str] = []
    histories: list[list[float]] = []
    for name, metrics in per_layer.items():
        if metric in metrics and metrics[metric]:
            names.append(name)
            histories.append(metrics[metric])
    return names, histories


def _stage_prefix(name: str) -> str:
    """Top-level architectural prefix: ``stages.0.1.conv.weight`` -> ``stages.0``."""
    parts = name.split(".")
    if parts[0] == "stages" and len(parts) > 1:
        return ".".join(parts[:2])
    return parts[0]


def _stage_boundaries(names: Sequence[str]) -> list[float]:
    """x-positions (between-layer) where the architectural stage changes."""
    boundaries = []
    for i in range(1, len(names)):
        if _stage_prefix(names[i]) != _stage_prefix(names[i - 1]):
            boundaries.append(i - 0.5)
    return boundaries


def plot_layer_profile_heatmap(
    run: str | Path,
    metric: str | Sequence[str],
    *,
    out: str | Path,
    label: str | None = None,
    weight_only: bool = True,
    log_scale: bool | None = None,
    title: str | None = None,
) -> Path:
    """Heatmap of *metric* over (epoch, layer) for a single run.

    ``metric`` may be a single metric name (e.g. ``"grad_norm"``) or a
    sequence of metric names (e.g. ``("grad_norm", "weight_norm",
    "update_ratio")``).  Multiple metrics stack as separate heatmap panels,
    one above the other, each with its own title and color scale — the
    metrics live on very different ranges, so sharing one colorbar would
    wash out all but one of them.

    Rows are epochs (``origin="lower"`` so epoch 0 is at the bottom), columns
    are layers in architecture order and always shown as integer indices.
    Layer histories are truncated to the shortest common length before
    stacking, since different parameters can have ragged history lengths in
    ``metrics.json``.  ``log_scale`` defaults to ``None``, which picks a log
    color scale for gradient-norm panels and a linear scale for everything
    else; pass ``True``/``False`` to force one scale across all panels.
    """
    metrics = [metric] if isinstance(metric, str) else list(metric)
    if len(metrics) == 1:
        fig, ax = new_fig()
        axes = [ax]
    else:
        fig, axes = new_stacked_fig(
            height_ratios=[1.0] * len(metrics),
            figsize=(7.5, 2.4 * len(metrics) + 1.5),
        )

    for m, ax in zip(metrics, axes):
        names, histories = _load_per_layer_history(Path(run), m)
        if weight_only:
            kept = [i for i, n in enumerate(names) if n.endswith(".weight")]
            if kept:
                names = [names[i] for i in kept]
                histories = [histories[i] for i in kept]

        if names:
            n_epochs = min(len(h) for h in histories)
            use_log = _default_log_scale(m) if log_scale is None else log_scale
            norm: LogNorm | Normalize
            if use_log:
                arr = np.array([[max(h[e], _ZERO_FLOOR) for h in histories] for e in range(n_epochs)])
                norm = LogNorm(vmin=arr.min(), vmax=arr.max())
            else:
                arr = np.array([[h[e] for h in histories] for e in range(n_epochs)])
                norm = Normalize(vmin=arr.min(), vmax=arr.max())
            im = ax.imshow(arr, aspect="auto", origin="lower", norm=norm, cmap="viridis")
            fig.colorbar(im, ax=ax, label=m)
            for x in _stage_boundaries(names):
                ax.axvline(x, color="white", linestyle="--", linewidth=0.6, alpha=0.6)

        ax.set_ylabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(metrics) > 1:
            ax.set_title(_panel_title(m))

    axes[-1].set_xlabel("layer index (input → output)")
    if len(metrics) > 1:
        default_title = label
    else:
        default_title = f"Per-layer {metrics[0]} over training"
        if label:
            default_title += f" — {label}"
    return finalize(fig, Path(out), title=title if title is not None else default_title)
