"""ConvBlock and activation factory for the CNN architecture.

``make_activation`` is provided infrastructure; ``ConvBlock`` contains the
two student-fill regions.

Provided:
  - ``make_activation``: maps a name string to an ``nn.Module`` activation.

Student regions (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``ConvBlock.__init__``: register ``self.conv``, ``self.norm``, ``self.act``.
  - ``ConvBlock.forward``: apply them in order (Conv → Norm → Act).
"""

import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Provided helper — maps activation name to module
# ---------------------------------------------------------------------------


def make_activation(name: str) -> nn.Module:
    """Return an activation module for the given *name*.

    Accepted values: ``"relu"``, ``"tanh"``, ``"sigmoid"``.
    The set covers the three activations used across Tasks B–E.

    Raises
    ------
    ValueError
        If *name* is not one of the accepted values.
    """
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation {name!r}. Expected one of: 'relu', 'tanh', 'sigmoid'.")


# ---------------------------------------------------------------------------
# ConvBlock — Task B student region
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    """Single convolutional unit: Conv2d → Norm → Activation.

    Each component is a **named submodule** (``self.conv``, ``self.norm``,
    ``self.act``), not a functional call.  Named submodules are required for:

    - Weight initialization via ``model.apply`` (visits every registered module).
    - Quantization fusion (Task F): ``fuse_modules`` needs fully-qualified names
      such as ``"stem.conv"``, ``"stem.norm"``, ``"stem.act"``.

    Parameters
    ----------
    in_channels:
        Input feature-map channels.
    out_channels:
        Output feature-map channels.
    norm:
        If ``True`` (default), use ``nn.BatchNorm2d``; otherwise ``nn.Identity``.
        Also controls the conv bias: BatchNorm makes a conv bias redundant, so
        ``bias = not norm``.
    activation:
        Name of the activation function (passed to ``make_activation``).
        Default ``"relu"``; Tasks D/E use ``"tanh"`` and ``"sigmoid"`` to
        demonstrate vanishing gradients.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        norm: bool = True,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        # ------ WRITE YOUR CODE HERE ------
        pass

    def forward(self, x: Tensor) -> Tensor:
        """Apply Conv → Norm → Activation and return the result."""
        # ------ WRITE YOUR CODE HERE ------
        pass


# ---------------------------------------------------------------------------
# ResidualBlock — Task E student region
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Conv → Norm core plus a skip connection added before the activation.

    ::

        x ──► conv ──► norm ──► (+) ──► act ──► out
        │                        ▲
        └────── shortcut ────────┘

    The add happens **before** the final activation (standard post-activation
    ResNet ordering), so a plain ``ConvBlock`` and a ``ResidualBlock`` differ
    by exactly one edge — the ``+ shortcut(x)`` term.  Note that with this
    ordering the skip is still gated by the outer activation, so against a
    saturating activation the skip *alone* does not cure vanishing gradients;
    Task E toggles normalization on the residual net to show that
    normalization is what actually restores gradient flow.

    Shortcut
    --------
    - When ``in_channels == out_channels`` the shortcut is ``nn.Identity``.
    - When the channel count changes (the first block of a stage) the shortcut
      is a 1×1 projection conv (plus norm) so the addition is shape-compatible.

    Parameters mirror ``ConvBlock`` exactly (``norm``, ``activation``), so the
    block drops into ``ConvNet`` via the ``block=`` argument with no other
    change.  BatchNorm γ keeps its standard init of 1 (the zero-γ "start as
    identity" trick is deliberately left off — see the Task E prompt).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        norm: bool = True,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        # ------ WRITE YOUR CODE HERE ------
        pass

    def forward(self, x: Tensor) -> Tensor:
        """Apply Conv → Norm, add the shortcut, then activate."""
        # ------ WRITE YOUR CODE HERE ------
        pass
