"""Smoke tests for cnns.analysis (Task H provided helpers).

Task H has no student solution region — these tests only guard the provided
helpers (``first_layer_grid``, ``first_layer_luminance_grid``) so they don't
silently break.  They are NOT part of any graded student surface (Task H's
graded artifact is the ``answers.py`` observation set).

All seeded synthetic; no CIFAR / ResNet download.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cnns.analysis import first_layer_grid, first_layer_luminance_grid
from cnns.models.convnet import TinyCNN
from cnns.utils import seed_everything


class TestFirstLayerGrid:
    def test_tinycnn_returns_tensor_grid(self) -> None:
        seed_everything(0)
        grid = first_layer_grid(TinyCNN(num_classes=10))
        assert isinstance(grid, torch.Tensor)
        assert grid.ndim == 3 and grid.shape[0] == 3  # [3, H, W] RGB grid

    def test_resnet_shaped_first_conv(self) -> None:
        """Works on a ResNet18-shaped first conv (64 7x7 filters)."""
        seed_everything(0)
        model = nn.Sequential(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3))
        grid = first_layer_grid(model)
        assert grid.ndim == 3 and grid.shape[0] == 3

    def test_grid_values_in_unit_range(self) -> None:
        """Per-filter min-max scaling keeps grid values in [0, 1]."""
        seed_everything(0)
        grid = first_layer_grid(TinyCNN(num_classes=10))
        assert grid.min() >= 0.0 and grid.max() <= 1.0 + 1e-6


class TestFirstLayerLuminanceGrid:
    def test_tinycnn_returns_tensor_grid(self) -> None:
        seed_everything(0)
        grid = first_layer_luminance_grid(TinyCNN(num_classes=10))
        assert isinstance(grid, torch.Tensor)
        assert grid.ndim == 3 and grid.shape[0] == 3  # [3, H, W] grid (grayscale repeated)

    def test_resnet_shaped_first_conv(self) -> None:
        """Works on a ResNet18-shaped first conv (64 7x7 filters)."""
        seed_everything(0)
        model = nn.Sequential(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3))
        grid = first_layer_luminance_grid(model)
        assert grid.ndim == 3 and grid.shape[0] == 3

    def test_grid_values_in_unit_range(self) -> None:
        """Per-filter min-max scaling keeps grid values in [0, 1]."""
        seed_everything(0)
        grid = first_layer_luminance_grid(TinyCNN(num_classes=10))
        assert grid.min() >= 0.0 and grid.max() <= 1.0 + 1e-6

    def test_grid_is_grayscale(self) -> None:
        """Luminance collapse means the three display channels are identical."""
        seed_everything(0)
        grid = first_layer_luminance_grid(TinyCNN(num_classes=10))
        assert torch.allclose(grid[0], grid[1]) and torch.allclose(grid[1], grid[2])
