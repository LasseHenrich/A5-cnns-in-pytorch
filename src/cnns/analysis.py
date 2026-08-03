"""First-layer filter visualization helpers (Task H) — all provided, no student code.

Task H is analysis-only: the student runs the demos, reads the figures, and
records interpretations in ``answers.py``.  These routines are the provided
machinery.

Functions
---------
first_layer_grid(model) -> Tensor
    Extract a model's first conv kernels and arrange them into a normalized
    RGB image grid for display (each filter min-max scaled to [0, 1]).
first_layer_luminance_grid(model) -> Tensor
    Same kernels collapsed to grayscale luminance — a 3x3 stem's oriented
    structure is easy to miss as a tiny RGB swatch but shows up clearly once
    colour is out of the way.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def first_layer_grid(model: nn.Module, *, padding: int = 1) -> Tensor:
    """Return a normalized image grid of *model*'s first conv kernels.

    Finds the first ``nn.Conv2d`` (TinyCNN's ``stem.conv``, ResNet18's
    ``conv1``), min-max scales each filter independently to ``[0, 1]`` for
    display, and tiles them into a single ``[3, H, W]`` grid.  The first conv's
    kernels live in RGB pixel space, so they render as little colour images —
    trained nets show oriented edge / colour detectors, untrained nets noise.
    """
    from torchvision.utils import make_grid

    first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    w = first_conv.weight.detach().clone()  # [out, in, k, k]

    # Per-filter min-max normalization to [0, 1] so each kernel is visible.
    mins = w.amin(dim=(1, 2, 3), keepdim=True)
    maxs = w.amax(dim=(1, 2, 3), keepdim=True)
    w = (w - mins) / (maxs - mins + 1e-8)

    nrow = int(w.shape[0] ** 0.5 + 0.999)  # roughly square grid
    return make_grid(w, nrow=nrow, padding=padding)


_LUMINANCE_WEIGHTS = (0.2989, 0.5870, 0.1140)  # ITU-R BT.601


def first_layer_luminance_grid(model: nn.Module, *, padding: int = 1) -> Tensor:
    """Return a grayscale-luminance image grid of *model*'s first conv kernels.

    Collapses each filter's RGB weights to a single luminance channel (ITU-R
    BT.601 weights), then min-max scales each filter independently to
    ``[0, 1]``.  A 3x3 stem's oriented edge structure is easy to miss once
    it's smeared across three colour channels in a tiny swatch; dropping
    colour makes that spatial structure the whole picture.
    """
    from torchvision.utils import make_grid

    first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    w = first_conv.weight.detach().clone()  # [out, in, k, k]

    weights = torch.tensor(_LUMINANCE_WEIGHTS, dtype=w.dtype).view(1, 3, 1, 1)
    lum = (w * weights).sum(dim=1, keepdim=True)  # [out, 1, k, k]

    mins = lum.amin(dim=(2, 3), keepdim=True)
    maxs = lum.amax(dim=(2, 3), keepdim=True)
    lum = (lum - mins) / (maxs - mins + 1e-8)
    lum = lum.repeat(1, 3, 1, 1)  # fake RGB so make_grid/imshow render it plainly

    nrow = int(lum.shape[0] ** 0.5 + 0.999)  # roughly square grid
    return make_grid(lum, nrow=nrow, padding=padding)
