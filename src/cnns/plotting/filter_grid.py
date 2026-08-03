"""plot_filter_grid — first-layer filter grids for several models (Task H).

Reads a torch-saved dict ``{label: {"rgb": Tensor[3, H, W], "luminance":
Tensor[3, H, W]}}`` written by ``scripts/feature_vis.py`` (grids built with
``analysis.first_layer_grid`` / ``analysis.first_layer_luminance_grid``).
"""

from __future__ import annotations

from pathlib import Path

import torch

from cnns.plotting.style import finalize

_ROWS = (("rgb", "RGB"), ("luminance", "Luminance"))


def plot_filter_grid(data_path: str | Path, *, out: str | Path, title: str | None = None) -> Path:
    """Render each model's RGB and luminance first-layer filter grids.

    Two rows (RGB, luminance) by one column per model.  The RGB row shows
    whether filters have coherent colour structure or per-pixel noise;
    the luminance row makes small 3x3 oriented/edge structure legible once
    colour is out of the way.
    """
    import matplotlib.pyplot as plt

    grids: dict[str, dict[str, torch.Tensor]] = torch.load(Path(data_path), weights_only=True)
    labels = list(grids)

    fig, axes = plt.subplots(len(_ROWS), len(labels), figsize=(4.0 * len(labels), 4.0 * len(_ROWS)))
    axes = axes.reshape(len(_ROWS), len(labels))  # normalize shape for the len(labels) == 1 case
    for row, (key, row_label) in enumerate(_ROWS):
        for col, label in enumerate(labels):
            ax = axes[row, col]
            img = grids[label][key].permute(1, 2, 0).clamp(0, 1).numpy()  # [H, W, 3]
            ax.imshow(img)
            ax.axis("off")
            if row == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=10)
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
    return finalize(fig, Path(out), title=title or "First-layer filters")
