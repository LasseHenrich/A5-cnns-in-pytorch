"""``MyConv2d`` — a from-scratch 2-D cross-correlation layer.

The instructor ``src/`` tree holds the complete implementation; the release
process strips the bodies of the student-fill regions to produce the stub.

Student regions (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``MyConv2d.forward``
  - ``compile_module``

Provided region:
  - ``MyConv2d.__init__`` (parameter registration; matches ``nn.Conv2d`` init)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MyConv2d(nn.Module):
    """2-D cross-correlation layer with an ``nn.Conv2d``-compatible interface.

    Implements the same forward computation as ``nn.Conv2d`` — cross-
    correlation (no kernel flip) with learnable weights and optional bias —
    built entirely from differentiable PyTorch ops so autograd supplies the
    backward pass for free.

    Scope: ``stride``, ``padding``, and ``bias`` only.
    ``groups``, ``dilation``, and non-square kernels are out of scope.

    Parameters
    ----------
    in_channels:
        Number of channels in the input feature map.
    out_channels:
        Number of output channels (i.e., number of filters).
    kernel_size:
        Spatial size of each square filter (K × K).
    stride:
        Step size of the sliding window (default 1).
    padding:
        Number of zero-padding rows/columns added to all four sides (default 0).
    bias:
        If ``True`` (default), a learnable bias ``[out_channels]`` is added
        to each output channel.

    Attributes
    ----------
    weight : nn.Parameter
        Filter bank of shape ``[out_channels, in_channels, K, K]``.
    bias : nn.Parameter or None
        Bias of shape ``[out_channels]``, or ``None`` if ``bias=False``.
    """

    weight: nn.Parameter
    bias: nn.Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Weight: [out_channels, in_channels, K, K] — same layout as nn.Conv2d.
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

        # Kaiming uniform initialization, matching nn.Conv2d's default.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the cross-correlation of *x* with the learned filters.

        Parameters
        ----------
        x:
            Input tensor of shape ``[B, C_in, H, W]``.

        Returns
        -------
        Tensor
            Output of shape ``[B, C_out, H_out, W_out]`` where
            ``H_out = (H + 2·padding − kernel_size) // stride + 1``.
        """
        # ------ WRITE YOUR CODE HERE ------
        pass


def compile_module(module: nn.Module) -> nn.Module:
    """Return a ``torch.compile``-d version of *module*.

    The compiled module has the same interface and produces numerically
    identical outputs, but may run faster after the first call (which
    triggers JIT tracing/compilation and should be used as a warmup pass,
    not included in timing measurements).

    Parameters
    ----------
    module:
        Any ``nn.Module`` to compile.

    Returns
    -------
    nn.Module
        The compiled module, callable with the same interface as *module*.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass
