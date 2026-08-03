"""Data transforms for the CIFAR-10 training pipeline.

Exports
-------
AddGaussianNoise
    Custom transform that adds isotropic Gaussian noise to a float tensor.
build_transforms(cfg, *, train) -> Callable
    Assemble the full image transform pipeline from a ``TrainConfig``.

Pipeline order (train=True)
---------------------------
Images arrive as uint8 ``[3, 32, 32]`` tensors from ``CIFARSubset``; the
pipeline uses ``torchvision.transforms.v2`` tensor ops throughout (no PIL).

1. Geometric augments — **train only:**
   ``RandomCrop(32, padding=4)``, ``RandomHorizontalFlip``
2. Convert uint8 [0, 255] → float32 [0, 1]:
   ``v2.ToDtype(torch.float32, scale=True)``
3. Gaussian noise — **train only** (when ``noise_std > 0``):
   ``AddGaussianNoise(std=cfg.noise_std)``
4. Normalize with train-only channel statistics (when ``normalize=True``):
   ``v2.Normalize(mean, std)``

Eval pipeline (``train=False``): steps 2 and 4 only — always deterministic.
Augmentation (crop, flip, noise) **never** appears in the eval pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor
from torchvision.transforms import v2

from cnns.config import TrainConfig

# Path to the saved train-only normalization statistics.
# transforms.py lives at  src/cnns/transforms.py  →  parents[2] = assignment root
_STATS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "cifar-subset" / "stats.json"


class AddGaussianNoise:
    """Add isotropic Gaussian noise to a float image tensor.

    Follows the ``torchvision`` transform convention: a callable that takes
    and returns a ``Tensor``.  ``std == 0`` is an identity (no-op) so the
    same code path handles both the "noise on" and "noise off" cases.

    The noise is drawn with ``torch.randn_like``, which reads from the
    worker-seeded global RNG, keeping it consistent with torchvision's
    built-in random transforms (see ``data.py`` ``worker_init_fn``).

    Parameters
    ----------
    std:
        Standard deviation of the noise.  ``0.0`` ⇒ identity.
    mean:
        Mean of the noise distribution.  Default: ``0.0``.
    """

    def __init__(self, std: float, mean: float = 0.0) -> None:
        self.std = std
        self.mean = mean

    def __call__(self, x: Tensor) -> Tensor:
        # ------ WRITE YOUR CODE HERE ------
        pass


def build_transforms(cfg: TrainConfig, *, train: bool) -> Callable:
    """Build the image transform pipeline from *cfg*.

    Images arrive as uint8 ``[3, 32, 32]`` tensors from ``CIFARSubset``.
    The pipeline is assembled using ``torchvision.transforms.v2`` tensor ops
    so no PIL conversion is needed.

    **Canonical pipeline order:**

    1. Geometric augments (train only):
       ``RandomCrop(32, padding=4)``, then ``RandomHorizontalFlip``
    2. Convert uint8 → float32 [0, 1]: ``v2.ToDtype(torch.float32, scale=True)``
    3. Gaussian noise (train only, when ``cfg.noise_std > 0``):
       ``AddGaussianNoise(std=cfg.noise_std)``
    4. Normalize with train-only stats (when ``cfg.normalize=True``):
       ``v2.Normalize(mean, std)`` loaded from ``stats.json``

    **Eval pipeline** (``train=False``): steps 2 and 4 only — deterministic.

    Parameters
    ----------
    cfg:
        Training configuration with the Task C transform flags
        (``normalize``, ``random_crop``, ``random_flip``, ``noise_std``).
    train:
        ``True`` → include augmentation transforms.
        ``False`` → deterministic eval pipeline (normalize only).

    Returns
    -------
    Callable
        A ``torchvision.transforms.v2.Compose`` pipeline.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass


# ---------------------------------------------------------------------------
# EuroSAT upscale transform (Task G) — provided
# ---------------------------------------------------------------------------

# ImageNet statistics: the Task G backbone is an ImageNet-pretrained ResNet18,
# so EuroSAT inputs are normalized with ImageNet mean/std (not EuroSAT stats) —
# the network expects the distribution it was trained on.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def build_eurosat_transform() -> Callable:
    """Return the EuroSAT eval transform: upscale 64→224 + ImageNet normalize.

    ResNet18 expects ImageNet-scale inputs, so the 64×64 EuroSAT tiles are
    upscaled to 224×224.  Provided for Task G (caching and fine-tuning both use
    it); deterministic, so it doubles as the eval pipeline for both transfer
    paths.  Input: uint8 ``[3, 64, 64]`` tensors from ``EuroSATSubset``.
    """
    return v2.Compose(
        [
            v2.Resize((224, 224), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )
