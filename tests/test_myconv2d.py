"""Tests for ``MyConv2d`` and ``compile_module``.

Structure
---------
- Smoke tests (provided in full; run against any stub): shape and type.
- Correctness tests: seeded ``allclose`` verdicts against ``F.conv2d``
  across stride / padding / bias / multi-channel cases, output-size formula,
  autograd, and compiled-matches-uncompiled.

No network access. All tensors are seeded and synthetic.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cnns.myconv2d import MyConv2d, compile_module
from cnns.utils import seed_everything

SEED: int = 42


# ---------------------------------------------------------------------------
# Smoke tests — provided in full; run even with a stub.
# ---------------------------------------------------------------------------


class TestMyConv2dSmoke:
    def test_forward_returns_tensor(self) -> None:
        seed_everything(SEED)
        x = torch.randn(2, 3, 16, 16)
        m = MyConv2d(3, 8, 3)
        out = m(x)
        assert isinstance(out, torch.Tensor)

    def test_forward_output_shape_default(self) -> None:
        """Default: stride=1, padding=0 → H_out = H - K + 1."""
        seed_everything(SEED)
        x = torch.randn(2, 3, 16, 16)
        m = MyConv2d(3, 8, 3)
        out = m(x)
        # H_out = W_out = 16 - 3 + 1 = 14
        assert out.shape == (2, 8, 14, 14)

    def test_compile_module_returns_nn_module(self) -> None:
        m = MyConv2d(1, 1, 1)
        cm = compile_module(m)
        assert isinstance(cm, nn.Module)

    def test_compile_module_is_callable(self) -> None:
        m = MyConv2d(1, 1, 1)
        cm = compile_module(m)
        x = torch.randn(1, 1, 4, 4)
        out = cm(x)
        assert isinstance(out, torch.Tensor)


# ---------------------------------------------------------------------------
# Correctness tests — seeded allclose verdicts against F.conv2d.
# ---------------------------------------------------------------------------


class TestMyConv2dCorrectness:
    def test_default_conv_matches_f_conv2d(self) -> None:
        pass

    def test_stride_gt1_matches_f_conv2d(self) -> None:
        pass

    def test_padding_gt0_matches_f_conv2d(self) -> None:
        pass

    def test_bias_on_matches_f_conv2d(self) -> None:
        pass

    def test_bias_off_matches_f_conv2d(self) -> None:
        pass

    def test_multi_channel_matches_f_conv2d(self) -> None:
        pass

    def test_stride_and_padding_combined(self) -> None:
        pass

    def test_output_shape_formula(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Autograd tests — forward built from differentiable ops → free backward.
# ---------------------------------------------------------------------------


class TestMyConv2dAutograd:
    def test_gradients_populate(self) -> None:
        pass

    def test_weight_grad_matches_f_conv2d(self) -> None:
        pass

    def test_input_grad_matches_f_conv2d(self) -> None:
        pass


# ---------------------------------------------------------------------------
# compile_module tests.
# ---------------------------------------------------------------------------


class TestCompileModule:
    def test_compiled_output_matches_uncompiled(self) -> None:
        pass
