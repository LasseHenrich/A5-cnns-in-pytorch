"""Visualize first-layer conv filters of three models (Task H demo).

Provided script.  Renders the first-conv kernels of:

1. the pretrained **ResNet18** (ImageNet) — textbook Gabor / colour detectors,
2. the student's **trained TinyCNN** (``tiny-cos.pt``) — smaller-scale
   learned structure,
3. an **untrained TinyCNN** (random init) — structureless noise (control).

The polished filter-grid figure is a Phase-3 plotting item (``plot_filter_grid``);
this script computes the grids and reports a learned-vs-noise summary statistic.

Run after ``make train-tiny-cos`` (needs ``tiny-cos.pt``); ResNet18 weights
download once, then load from cache::

    uv run python scripts/feature_vis.py
"""

from __future__ import annotations

from pathlib import Path

import torch

from cnns.analysis import first_layer_grid, first_layer_luminance_grid
from cnns.models import TinyCNN
from cnns.transfer import load_pretrained_resnet18
from cnns.utils import seed_everything

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def _trained_tiny(path: Path) -> TinyCNN:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyCNN(num_classes=10)
    model.load_state_dict(bundle["model_state"])
    model.eval()
    return model


def _first_conv_std(model: torch.nn.Module) -> float:
    """Std of the first conv weights — a rough learned-structure proxy."""
    import torch.nn as nn

    conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    return float(conv.weight.detach().std())


def main() -> None:
    seed_everything(0)
    model_path = _RESULTS_ROOT / "models" / "tiny-cos.pt"
    if not model_path.exists():
        raise SystemExit(f"{model_path} not found. Run 'make train-tiny-cos' first.")

    print("Loading models (ResNet18 weights download once, then cached) …")
    resnet = load_pretrained_resnet18(num_classes=None)
    trained = _trained_tiny(model_path)
    seed_everything(0)
    untrained = TinyCNN(num_classes=10)

    models = [
        ("ResNet18 (pretrained)", resnet),
        ("TinyCNN (trained)", trained),
        ("TinyCNN (untrained)", untrained),
    ]

    print(f"\n{'model':<26}{'grid shape':>18}{'first-conv std':>16}")
    print("-" * 60)
    grids = {}
    for label, model in models:
        grid = first_layer_grid(model)
        grids[label] = {"rgb": grid, "luminance": first_layer_luminance_grid(model)}
        print(f"{label:<26}{str(tuple(grid.shape)):>18}{_first_conv_std(model):>16.4f}")

    # Save grids for the Phase-3 filter-grid figure (scripts/plot.py filter-grid).
    fig_dir = _RESULTS_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    torch.save(grids, fig_dir / "filters.pt")
    print(f"\nSaved filter grids → {fig_dir / 'filters.pt'}")

    print(
        "\nView the grids (Phase-3 figure) to compare: ResNet18 shows clean\n"
        "oriented-edge / colour detectors, the trained TinyCNN smaller learned\n"
        "structure, and the untrained TinyCNN noise."
    )


if __name__ == "__main__":
    main()
