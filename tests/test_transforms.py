"""Tests for cnns.transforms: AddGaussianNoise and build_transforms.

Structure (per repo-spec-tests.md):
  - Smoke tests: provided in full; run without CIFAR data.
  - Correctness tests: seeded deterministic verdicts; no CIFAR data download
    required for the structural tests; normalization tests are skipped if
    stats.json is absent (run 'make data' first).

All tests:
  - Use seeded synthetic tensors (no CIFAR download needed except for
    the normalize-correctness test).
  - Use num_workers=0 for strict determinism.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import Tensor

from cnns.config import TrainConfig
from cnns.transforms import AddGaussianNoise, build_transforms
from cnns.utils import seed_everything

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

_STATS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "cifar-subset" / "stats.json"
_HAS_STATS = _STATS_PATH.exists()

requires_data = pytest.mark.skipif(not _HAS_STATS, reason="stats.json not found; run 'make data' first")


# A uint8 [3, 32, 32] tensor that mimics a CIFARSubset image.
def _uint8_image(seed: int = 0) -> Tensor:
    seed_everything(seed)
    return torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)


# A float [3, 32, 32] tensor in [0, 1] that mimics a pre-converted image.
def _float_image(seed: int = 0) -> Tensor:
    seed_everything(seed)
    return torch.rand(3, 32, 32)


# ---------------------------------------------------------------------------
# Smoke tests (provided in full)
# ---------------------------------------------------------------------------


class TestSmoke:
    """Basic smoke tests: transforms run and return the right types/shapes."""

    def test_gaussian_noise_shape(self) -> None:
        """AddGaussianNoise(0.1) returns a Tensor of the same shape."""
        x = _float_image(seed=1)
        out = AddGaussianNoise(0.1)(x)
        assert isinstance(out, Tensor)
        assert out.shape == x.shape

    def test_gaussian_noise_zero_is_identity(self) -> None:
        """AddGaussianNoise(0.0) returns x unchanged (identity)."""
        x = _float_image(seed=2)
        out = AddGaussianNoise(0.0)(x)
        assert torch.allclose(out, x)

    def test_build_transforms_eval_runs(self) -> None:
        """build_transforms(cfg, train=False) runs on a uint8 image."""
        cfg = TrainConfig(normalize=False)
        t = build_transforms(cfg, train=False)
        x = _uint8_image(seed=3)
        out = t(x)
        assert isinstance(out, Tensor)
        assert out.shape == x.shape


# ---------------------------------------------------------------------------
# Correctness: AddGaussianNoise
# ---------------------------------------------------------------------------


class TestAddGaussianNoise:
    """Seeded correctness verdicts for AddGaussianNoise."""

    def test_noise_matches_expected(self) -> None:
        pass

    def test_noise_with_nonzero_mean(self) -> None:
        pass

    def test_zero_std_identity(self) -> None:
        pass

    def test_noise_changes_values(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness: build_transforms — structure and ordering
# ---------------------------------------------------------------------------


class TestBuildTransforms:
    """Correctness verdicts for build_transforms pipeline structure."""

    def test_eval_float_conversion(self) -> None:
        pass

    def test_eval_is_deterministic(self) -> None:
        pass

    def test_eval_no_augmentation(self) -> None:
        pass

    def test_train_noise_differs_from_eval(self) -> None:
        pass

    def test_augmentation_train_only(self) -> None:
        pass

    def test_train_reproducible_with_seed(self) -> None:
        pass

    @requires_data
    def test_normalize_matches_stats(self) -> None:
        pass

    @requires_data
    def test_full_train_pipeline_seeded(self) -> None:
        pass
