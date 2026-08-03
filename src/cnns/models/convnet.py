"""ConvNet container, named presets, and weight initializer.

Provided:
  - ``ConvNet.embed``: penultimate activation vector (post-GAP, pre-FC);
    used by Task G (transfer).

Student regions (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``init_weights``: Kaiming/BN/Linear initialization recipe.
  - ``ConvNet.__init__``: assemble stem, stages with between-stage pooling,
    global average pool, and FC head.
  - ``ConvNet.forward``: call ``embed`` then the FC classifier.
  - ``TinyCNN.__init__``: thin preset with the fixed three-stage spec.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torch import Tensor

from cnns.models.blocks import ConvBlock, ResidualBlock  # noqa: F401

# Type alias for the stage specification used by ConvNet.
StageSpec = list[tuple[int, int]]  # [(out_channels, num_blocks), ...]


# ---------------------------------------------------------------------------
# Weight initialization — Task B student region
# ---------------------------------------------------------------------------


def init_weights(module: nn.Module) -> None:
    """Initialize module weights using the pinned A5 recipe.

    Apply with ``model.apply(init_weights)`` after the architecture is built;
    ``apply`` visits submodules depth-first (leaves first, then parents) so
    every parameter tensor is reached exactly once.

    The recipe is **fully pinned** — conv mode, gain, linear std, and the
    order of apply calls are all fixed — so a seeded ``init_weights`` is an
    ``allclose``-reproducible artifact.

    Recipe
    ------
    - ``nn.Conv2d``      — ``kaiming_normal_``, ``mode="fan_out"``,
                           ``nonlinearity="relu"``; bias ``zeros_`` if present.
    - ``nn.BatchNorm2d`` — weight (γ) ``ones_``, bias (β) ``zeros_``.
    - ``nn.Linear``      — weight ``normal_(mean=0, std=0.01)``; bias ``zeros_``.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass


# ---------------------------------------------------------------------------
# ConvNet container — Task B student region
# ---------------------------------------------------------------------------


class ConvNet(nn.Module):
    """Configurable CNN: stem → stages → global-average-pool → linear head.

    Architecture summary
    --------------------
    - **Stem**: one ``ConvBlock(in_channels, stem_channels)`` (3×3, same-pad);
      spatial size is preserved.
    - **Stages**: a sequence of stages, each a ``nn.Sequential`` of
      ``num_blocks`` blocks at a fixed channel width.  A ``MaxPool2d(2)``
      is inserted **between** consecutive stages (not after the last).
    - **Head**: ``AdaptiveAvgPool2d(1)`` → flatten → ``nn.Linear`` classifer.

    After the architecture is assembled, ``init_weights`` is applied to every
    submodule via ``self.apply(init_weights)``.

    Shape walk for TinyCNN with a 32×32 input
    ------------------------------------------

        stem(8 ch, 32×32)
        → stage0(8 ch, 32×32) → MaxPool2d → (8 ch, 16×16)
        → stage1(16 ch, 16×16) → MaxPool2d → (16 ch, 8×8)
        → stage2(32 ch,  8×8)
        → AdaptiveAvgPool2d(1)  → [B, 32, 1, 1]
        → flatten               → [B, 32]
        → fc                    → [B, num_classes]

    Parameters
    ----------
    stages:
        ``[(out_channels, num_blocks), ...]``.  The first block in each stage
        maps from the previous stage's width; the rest keep that stage's width.
    num_classes:
        Number of output logits.
    in_channels:
        Channels of the input tensor (3 for RGB CIFAR images).
    stem_channels:
        Output channels of the stem block.
    block:
        Block class used for every block in stem and stages.  Defaults to
        ``ConvBlock``; Task E substitutes ``ResidualBlock`` for
        ``ResidualCNN``.
    norm:
        Passed to every block; ``True`` enables ``BatchNorm2d``.
    activation:
        Activation name passed to every block.
    """

    def __init__(
        self,
        stages: StageSpec,
        *,
        num_classes: int,
        in_channels: int = 3,
        stem_channels: int = 16,
        block: type[nn.Module] = ConvBlock,
        norm: bool = True,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        # ------ WRITE YOUR CODE HERE ------
        pass

    # ------------------------------------------------------------------
    # PROVIDED — embed: penultimate representation (post-GAP, pre-FC)
    # ------------------------------------------------------------------

    def embed(self, x: Tensor) -> Tensor:
        """Return the post-GAP embedding vector of shape ``[B, last_width]``.

        This is the penultimate representation: stem → stages → global average
        pool → flatten.  It does **not** include the final FC classifier, so
        it is the natural access point for:

        - Task G (transfer / linear probing): cache these vectors, then train
          a cheap linear head on top.

        Provided — students use this method in ``forward`` rather than
        re-implementing the feature-extraction pipeline.
        """
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.stages) - 1:
                x = self.downsample(x)
        x = self.gap(x)
        return x.flatten(1)

    def forward(self, x: Tensor) -> Tensor:
        """Run the full network and return logits of shape ``[B, num_classes]``."""
        # ------ WRITE YOUR CODE HERE ------
        pass


# ---------------------------------------------------------------------------
# Named presets — thin subclasses that fix the stage spec
# ---------------------------------------------------------------------------


class TinyCNN(ConvNet):
    """Three-stage preset: ``[(8, 1), (16, 1), (32, 1)]``, ``stem_channels=8``.

    A lightweight baseline (~7k parameters on 32×32 RGB input) that trains in
    a few minutes on CPU.  Every later task's demo uses or extends this preset.
    Accuracy is typically ~45–50% on the CIFAR subset (slightly lower than
    the wider variant because of the reduced capacity).

    The ``depth`` config field is **ignored** for ``TinyCNN`` (its spec is
    hardcoded).  Passing ``--depth N`` with ``--model tiny`` is a silent
    no-op architecturally but still perturbs the config hash.
    """

    def __init__(self, num_classes: int, **kw: Any) -> None:
        # ------ WRITE YOUR CODE HERE ------
        pass


class DeepCNN(ConvNet):
    """Three-stage deep preset: ``[(8, depth), (16, depth), (32, depth)]``, ``stem_channels=8``.

    Designed to expose the vanishing-gradient pathology when trained with
    ``norm=False`` and a saturating activation (``"tanh"`` / ``"sigmoid"``).
    Early-layer gradient norms collapse relative to late layers as depth grows.
    At depth 6 this is approximately 68k parameters and trains in ~7–8 s/epoch
    on CPU — roughly 3.4× faster than the full-width variant.

    Parameters
    ----------
    num_classes:
        Number of output logits.
    depth:
        Number of ``ConvBlock``s per stage.  Defaults to 6 for direct
        instantiation; when built through ``train_cnn.py`` the value comes
        from ``cfg.depth`` (default ``1``), so **always pass ``--depth``
        explicitly** on the CLI for the demo targets.
    **kw:
        Forwarded to ``ConvNet``: ``norm``, ``activation``, etc.
    """

    def __init__(self, num_classes: int, depth: int = 6, **kw: Any) -> None:
        # ------ WRITE YOUR CODE HERE ------
        pass


class ResidualCNN(ConvNet):
    """Residual counterpart of ``DeepCNN``: ``[(8, depth), (16, depth), (32, depth)]``, ``stem_channels=8``.

    Identical stage spec to ``DeepCNN`` — **only the block type differs**
    (``ResidualBlock`` instead of ``ConvBlock``).  That single change is the
    entire point of the Task D↔E comparison: rerun the same deep, unnormalized,
    saturating-activation setting and watch the skip connections restore early-
    layer gradient flow.

    Parameters
    ----------
    num_classes:
        Number of output logits.
    depth:
        Number of ``ResidualBlock``s per stage.  Defaults to 6 for direct
        instantiation; through ``train_cnn.py`` the value comes from
        ``cfg.depth`` (default ``1``), so **always pass ``--depth`` explicitly**
        on the CLI for the demo targets — same footgun as ``DeepCNN``.
    **kw:
        Forwarded to ``ConvNet``: ``norm``, ``activation``, etc.  Keep these
        identical to the Task D run so the residual edge is the only variable.
    """

    def __init__(self, num_classes: int, depth: int = 6, **kw: Any) -> None:
        # ------ WRITE YOUR CODE HERE ------
        pass
