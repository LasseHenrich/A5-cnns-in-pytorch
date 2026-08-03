"""Tests for cnns.models.blocks: make_activation and ConvBlock.

Structure (per repo-spec-tests.md):
  - Smoke tests: provided in full; catch import/shape errors immediately.
  - Correctness tests: seeded allclose verdicts against the reference.

All tests use seeded synthetic tensors; no CIFAR download needed.
num_workers=0 throughout (DataLoader is not used here, but the principle applies).
"""

import torch
import torch.nn as nn
import pytest

from cnns.models.blocks import ConvBlock, ResidualBlock, make_activation
from cnns.utils import seed_everything


# ---------------------------------------------------------------------------
# Smoke tests — make_activation
# ---------------------------------------------------------------------------


class TestMakeActivationSmoke:
    def test_relu_returns_module(self) -> None:
        act = make_activation("relu")
        assert isinstance(act, nn.Module)

    def test_tanh_returns_module(self) -> None:
        act = make_activation("tanh")
        assert isinstance(act, nn.Module)

    def test_sigmoid_returns_module(self) -> None:
        act = make_activation("sigmoid")
        assert isinstance(act, nn.Module)

    def test_unknown_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown activation"):
            make_activation("gelu")


# ---------------------------------------------------------------------------
# Correctness — make_activation
# ---------------------------------------------------------------------------


class TestMakeActivationCorrectness:
    def test_relu_type(self) -> None:
        pass

    def test_tanh_type(self) -> None:
        pass

    def test_sigmoid_type(self) -> None:
        pass

    def test_relu_clamps_negatives(self) -> None:
        pass

    def test_tanh_range(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Smoke tests — ConvBlock
# ---------------------------------------------------------------------------


class TestConvBlockSmoke:
    def test_forward_returns_tensor(self) -> None:
        seed_everything(0)
        b = ConvBlock(3, 8)
        x = torch.randn(2, 3, 8, 8)
        out = b(x)
        assert isinstance(out, torch.Tensor)

    def test_output_shape_preserved(self) -> None:
        """3×3 conv with padding=1 preserves spatial dimensions."""
        seed_everything(0)
        b = ConvBlock(3, 8)
        x = torch.randn(2, 3, 16, 16)
        out = b(x)
        assert out.shape == (2, 8, 16, 16)

    def test_channel_change(self) -> None:
        seed_everything(0)
        b = ConvBlock(3, 32)
        x = torch.randn(4, 3, 8, 8)
        assert b(x).shape == (4, 32, 8, 8)

    def test_batch_size_respected(self) -> None:
        seed_everything(0)
        b = ConvBlock(8, 16)
        x = torch.randn(7, 8, 4, 4)
        assert b(x).shape[0] == 7


# ---------------------------------------------------------------------------
# Correctness — ConvBlock structure
# ---------------------------------------------------------------------------


class TestConvBlockStructure:
    def test_has_named_submodule_conv(self) -> None:
        pass

    def test_has_named_submodule_norm(self) -> None:
        pass

    def test_has_named_submodule_act(self) -> None:
        pass

    def test_norm_true_gives_batchnorm(self) -> None:
        pass

    def test_norm_false_gives_identity(self) -> None:
        pass

    def test_bias_absent_when_norm_true(self) -> None:
        pass

    def test_bias_present_when_norm_false(self) -> None:
        pass

    def test_conv_kernel_size_3(self) -> None:
        pass

    def test_conv_padding_1(self) -> None:
        pass

    def test_activation_relu_type(self) -> None:
        pass

    def test_activation_tanh_type(self) -> None:
        pass

    def test_activation_sigmoid_type(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — ConvBlock forward (allclose against reference)
# ---------------------------------------------------------------------------


class TestConvBlockForward:
    def _ref_block(self, seed: int = 42, **kw) -> ConvBlock:
        """Build a ConvBlock with a fixed seed (acts as the reference)."""
        seed_everything(seed)
        return ConvBlock(3, 8, **kw)

    def test_forward_deterministic_same_seed(self) -> None:
        pass

    def test_forward_allclose_loaded_state(self) -> None:
        pass

    def test_no_norm_forward_allclose(self) -> None:
        pass

    def test_tanh_activation_forward_allclose(self) -> None:
        pass

    def test_norm_affects_output(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Smoke tests — ResidualBlock (Task E)
# ---------------------------------------------------------------------------


class TestResidualBlockSmoke:
    def test_forward_returns_tensor(self) -> None:
        seed_everything(0)
        b = ResidualBlock(8, 8)
        x = torch.randn(2, 8, 8, 8)
        assert isinstance(b(x), torch.Tensor)

    def test_output_shape_matched_channels(self) -> None:
        seed_everything(0)
        b = ResidualBlock(8, 8)
        x = torch.randn(2, 8, 16, 16)
        assert b(x).shape == (2, 8, 16, 16)

    def test_output_shape_changed_channels(self) -> None:
        """First-block-of-stage case: in != out, 1x1 shortcut projects."""
        seed_everything(0)
        b = ResidualBlock(8, 16)
        x = torch.randn(2, 8, 16, 16)
        assert b(x).shape == (2, 16, 16, 16)


# ---------------------------------------------------------------------------
# Correctness — ResidualBlock structure
# ---------------------------------------------------------------------------


class TestResidualBlockStructure:
    def test_has_conv_norm_act(self) -> None:
        pass

    def test_shortcut_identity_when_matched(self) -> None:
        pass

    def test_shortcut_projection_when_unmatched(self) -> None:
        pass

    def test_projection_shortcut_is_1x1(self) -> None:
        pass

    def test_main_conv_is_3x3(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — ResidualBlock skip connection (the defining behaviour)
# ---------------------------------------------------------------------------


class TestResidualSkip:
    def test_add_happens_before_activation(self) -> None:
        pass

    def test_skip_changes_output_vs_plain(self) -> None:
        pass

    def test_forward_allclose_loaded_state(self) -> None:
        pass
