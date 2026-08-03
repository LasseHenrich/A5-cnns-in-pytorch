"""Transfer learning: frozen linear probe on pretrained vs random features (Task G).

Both probes reuse the Task B ``train`` loop; no new training loop is written.
The backbone is **never trained** — it is run once to cache embeddings, then a
linear head learns on those fixed vectors.  That keeps the whole task tractable
on CPU (no per-epoch backbone forward, no fine-tuning).

Provided:
  - ``load_pretrained_resnet18``: torchvision ResNet18 with ImageNet weights;
    ``num_classes=None`` returns the backbone (fc → Identity, 512-dim
    embeddings) for caching, an int returns the full model with a fresh head.
  - ``load_random_resnet18``: the same architecture with **random** (untrained)
    weights, used as the baseline — its features never saw ImageNet, so probing
    them shows how much the pretraining actually bought.

Student regions (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``cache_embeddings``: run the frozen backbone once, collect detached
    penultimate vectors + labels.
  - ``train_linear_head``: train a linear classifier on the cached embeddings
    (the frozen-backbone path) via the Task B loop.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from cnns.config import TrainConfig
from cnns.data import make_loader
from cnns.train import train


# ---------------------------------------------------------------------------
# PROVIDED — pretrained ResNet18 helper
# ---------------------------------------------------------------------------


def load_pretrained_resnet18(num_classes: int | None = None) -> nn.Module:
    """Return a torchvision ResNet18 with ImageNet weights.

    ``num_classes is None`` → the **backbone**: the final ``fc`` is replaced by
    ``nn.Identity`` so ``model(x)`` yields the 512-dim penultimate embedding
    (used for caching).  An integer → the **full model** with a fresh
    ``nn.Linear(512, num_classes)`` head (not needed for this task; Task H
    reuses this helper).

    The first call downloads the ImageNet weights (~45 MB) and torchvision
    caches them under ``TORCH_HOME``; every later call loads from disk with no
    network access.  Provided — the download and head surgery are plumbing.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features  # 512 for ResNet18
    if num_classes is None:
        model.fc = nn.Identity()
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


def load_random_resnet18(num_classes: int | None = None) -> nn.Module:
    """Return a ResNet18 with **random** (untrained) weights — the baseline.

    Same architecture as :func:`load_pretrained_resnet18` but ``weights=None``,
    so the features never saw ImageNet.  Probing these random features is the
    control: whatever accuracy it reaches comes from the architecture + a
    trained linear head alone, so the pretrained-minus-random gap is what the
    ImageNet pretraining actually bought.  No download — the weights are freshly
    initialized.  Provided — plumbing, mirrors the pretrained helper.
    """
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    in_features = model.fc.in_features  # 512 for ResNet18
    if num_classes is None:
        model.fc = nn.Identity()
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# cache_embeddings — Task G student region
# ---------------------------------------------------------------------------


def cache_embeddings(
    embedder: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Run the frozen *embedder* over *loader* once and return cached vectors.

    Returns ``(embeddings [N, D], labels [N])``.  The backbone forward is the
    expensive part of frozen transfer and never changes while the backbone is
    frozen, so computing the embeddings **once** lets the head train on the
    cached tensors with no backbone forward per epoch.

    The embeddings come back **detached** (no autograd graph): they are fixed
    inputs to the head.  Run in ``eval()`` mode under ``torch.no_grad()``.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass


# ---------------------------------------------------------------------------
# train_linear_head — Task G student region
# ---------------------------------------------------------------------------


def train_linear_head(
    train_emb: Tensor,
    train_labels: Tensor,
    val_emb: Tensor,
    val_labels: Tensor,
    cfg: TrainConfig,
    run_dir: Path,
    tag: str,
) -> tuple[nn.Module, dict]:
    """Train a linear classifier on cached embeddings (the frozen probe).

    Wraps the cached ``(embeddings, labels)`` in ``TensorDataset`` + a loader,
    builds an ``nn.Linear(D, num_classes)`` head, and **delegates to the Task B
    ``train`` loop** — the loop is general, so the frozen probe is simply
    "train a linear model on cached vectors".  The backbone is not in this loop
    (only its cached outputs), which is exactly why it is fast and why backbone
    weights cannot change here.

    Returns ``(trained head, metrics history)``.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass
