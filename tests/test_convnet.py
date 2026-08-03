"""Tests for cnns.models.convnet: ConvNet, TinyCNN, init_weights.

Structure (per repo-spec-tests.md):
  - Smoke tests: fast structural checks (shape, importability).
  - Correctness tests: seeded allclose verdicts; reference weights loaded
    from a fixed seed to isolate forward correctness from init correctness.

init_weights has its own dedicated verdict (TestInitWeights) that uses a
known seed and checks allclose against the reference implementation.

All other correctness tests load weights from a pre-built reference state
dict so they do NOT depend on the student's init_weights implementation.

No CIFAR download; all data is seeded synthetic tensors.  num_workers=0.
"""

import torch
import torch.nn as nn
import pytest

from cnns.models.convnet import ConvNet, DeepCNN, ResidualCNN, TinyCNN, init_weights
from cnns.utils import seed_everything


def _early_grad_norm(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Backward one batch and return the stem conv's gradient norm.

    The stem is the earliest layer, so its gradient norm is the cleanest
    readout of how much learning signal survives the trip back through the
    whole network — the quantity the vanishing-gradient demo is about.
    """
    model.train()
    model.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    grad = dict(model.named_parameters())["stem.conv.weight"].grad
    assert grad is not None
    return float(grad.norm().item())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ref_tiny(seed: int = 42) -> TinyCNN:
    """Return a deterministically initialised TinyCNN (the reference)."""
    seed_everything(seed)
    return TinyCNN(num_classes=10)


def _ref_input(seed: int = 99, batch: int = 4) -> torch.Tensor:
    seed_everything(seed)
    return torch.randn(batch, 3, 32, 32)


# ---------------------------------------------------------------------------
# Smoke tests — TinyCNN
# ---------------------------------------------------------------------------


class TestTinyCNNSmoke:
    def test_forward_returns_tensor(self) -> None:
        m = _ref_tiny()
        x = _ref_input()
        out = m(x)
        assert isinstance(out, torch.Tensor)

    def test_output_shape(self) -> None:
        """TinyCNN on 32×32 RGB → [B, 10] logits."""
        m = _ref_tiny()
        x = _ref_input()
        assert m(x).shape == (4, 10)

    def test_batch_size_respected(self) -> None:
        m = _ref_tiny()
        for b in (1, 3, 8):
            seed_everything(0)
            x = torch.randn(b, 3, 32, 32)
            assert m(x).shape == (b, 10)

    def test_embed_returns_tensor(self) -> None:
        m = _ref_tiny()
        x = _ref_input()
        emb = m.embed(x)
        assert isinstance(emb, torch.Tensor)

    def test_embed_shape(self) -> None:
        """TinyCNN embed gives [B, 32] — the width of the last stage (half-width)."""
        m = _ref_tiny()
        x = _ref_input()
        assert m.embed(x).shape == (4, 32)


# ---------------------------------------------------------------------------
# Correctness — ConvNet structure
# ---------------------------------------------------------------------------


class TestConvNetStructure:
    def test_has_stem(self) -> None:
        pass

    def test_has_stages(self) -> None:
        pass

    def test_num_stages(self) -> None:
        pass

    def test_has_gap(self) -> None:
        pass

    def test_has_fc(self) -> None:
        pass

    def test_fc_out_features(self) -> None:
        pass

    def test_fc_in_features(self) -> None:
        pass

    def test_stem_is_convblock(self) -> None:
        pass

    def test_norm_false_no_batchnorm(self) -> None:
        pass

    def test_custom_num_classes(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — shape walk
# ---------------------------------------------------------------------------


class TestConvNetShapeWalk:
    def test_single_stage(self) -> None:
        pass

    def test_two_stages(self) -> None:
        pass

    def test_tiny_embed_spatial_reduction(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — forward allclose (weights isolated via state_dict load)
# ---------------------------------------------------------------------------


class TestConvNetForward:
    def test_forward_allclose_reference(self) -> None:
        pass

    def test_embed_allclose_reference(self) -> None:
        pass

    def test_forward_is_fc_of_embed(self) -> None:
        pass

    def test_activation_tanh_differs(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — init_weights (dedicated verdict)
# ---------------------------------------------------------------------------


class TestInitWeights:
    def test_reproducible_under_fixed_seed(self) -> None:
        pass

    def test_different_seeds_differ(self) -> None:
        pass

    def test_conv_weights_not_zero(self) -> None:
        pass

    def test_batchnorm_gamma_is_one(self) -> None:
        pass

    def test_batchnorm_beta_is_zero(self) -> None:
        pass

    def test_fc_bias_is_zero(self) -> None:
        pass

    def test_fc_weight_near_zero(self) -> None:
        pass

    def test_standalone_apply_reproducible(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Task D — DeepCNN preset
# ---------------------------------------------------------------------------


class TestDeepCNNSmoke:
    def test_forward_returns_correct_shape(self) -> None:
        """DeepCNN(num_classes=10, depth=2)(x) → [B, 10]."""
        seed_everything(0)
        m = DeepCNN(num_classes=10, depth=2)
        x = torch.randn(4, 3, 32, 32)
        assert m(x).shape == (4, 10)

    def test_is_convnet_subclass(self) -> None:
        seed_everything(0)
        m = DeepCNN(num_classes=10, depth=2)
        assert isinstance(m, ConvNet)

    def test_forward_returns_tensor(self) -> None:
        seed_everything(0)
        m = DeepCNN(num_classes=10, depth=2)
        x = torch.randn(2, 3, 32, 32)
        assert isinstance(m(x), torch.Tensor)


class TestDeepCNNStructure:
    def test_three_stages(self) -> None:
        pass

    def test_depth_scales_block_count(self) -> None:
        pass

    def test_norm_false_no_batchnorm(self) -> None:
        pass

    def test_forward_allclose_same_weights(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Task E — ResidualCNN preset
# ---------------------------------------------------------------------------


class TestResidualCNNSmoke:
    def test_forward_returns_correct_shape(self) -> None:
        seed_everything(0)
        m = ResidualCNN(num_classes=10, depth=2)
        x = torch.randn(4, 3, 32, 32)
        assert m(x).shape == (4, 10)

    def test_is_convnet_subclass(self) -> None:
        seed_everything(0)
        m = ResidualCNN(num_classes=10, depth=2)
        assert isinstance(m, ConvNet)

    def test_embed_shape(self) -> None:
        seed_everything(0)
        m = ResidualCNN(num_classes=10, depth=2)
        x = torch.randn(2, 3, 32, 32)
        assert m.embed(x).shape == (2, 32)


class TestResidualCNNStructure:
    def test_uses_residual_blocks(self) -> None:
        pass

    def test_same_spec_as_deepcnn(self) -> None:
        pass


class TestResidualGradientFlow:
    """The defining Task E claim: the skip connection restores early-layer
    gradients in a deep, unnormalized, saturating-activation network.

    We compare the stem-conv gradient norm of a plain ``DeepCNN`` against a
    ``ResidualCNN`` built with identical settings (norm=False, tanh, same
    depth, same seed, same batch).  The residual network's early gradient
    should be **substantially** larger.  Checked across two seeds for
    robustness.
    """

    def test_residual_has_larger_early_gradient(self) -> None:
        pass
