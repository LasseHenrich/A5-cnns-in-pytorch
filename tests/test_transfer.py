"""Tests for cnns.transfer: cache_embeddings, train_linear_head.

Structure (per repo-spec-tests.md):
  - Smoke tests: provided in full; tiny seeded stand-ins, no ResNet download.
  - Correctness tests: seeded verdicts on caching and linear-head training.

As in Task B, grading uses **small seeded stand-in models and synthetic data**,
never the real ResNet18 — so tests are fast, deterministic, and need no
torchvision-weights download.  num_workers=0 throughout.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cnns.config import TrainConfig
from cnns.transfer import cache_embeddings, train_linear_head
from cnns.utils import seed_everything

_DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Stand-in models and data
# ---------------------------------------------------------------------------


class _StubBackbone(nn.Module):
    """Deterministic stand-in embedder: flatten → linear → [B, D]."""

    def __init__(self, in_dim: int = 3 * 8 * 8, out_dim: int = 16) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.flatten(x))


def _image_loader(n: int = 16, seed: int = 0) -> DataLoader:
    seed_everything(seed)
    ds = TensorDataset(torch.randn(n, 3, 8, 8), torch.randint(0, 3, (n,)))
    return DataLoader(ds, batch_size=4)


def _cfg(**kw: object) -> TrainConfig:
    base: dict = {"epochs": 2, "batch_size": 4, "num_workers": 0, "lr": 0.1, "scheduler": "none"}
    base.update(kw)
    return TrainConfig(**base)  # type: ignore[arg-type]


def _run_dir(tmp_path: Path) -> Path:
    """A run dir whose layout matches what ``train`` expects."""
    rd = tmp_path / "results" / "runs" / "run1"
    rd.mkdir(parents=True, exist_ok=True)
    (tmp_path / "results" / "models").mkdir(parents=True, exist_ok=True)
    return rd


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------


class TestCacheEmbeddingsSmoke:
    def test_returns_embeddings_and_labels(self) -> None:
        seed_everything(0)
        backbone = _StubBackbone()
        emb, lab = cache_embeddings(backbone, _image_loader(), _DEVICE)
        assert emb.shape == (16, 16)
        assert lab.shape == (16,)

    def test_embeddings_are_detached(self) -> None:
        seed_everything(0)
        emb, _ = cache_embeddings(_StubBackbone(), _image_loader(), _DEVICE)
        assert emb.requires_grad is False


class TestTrainLinearHeadSmoke:
    def test_returns_head_and_history(self, tmp_path: Path) -> None:
        seed_everything(0)
        emb = torch.randn(16, 16)
        lab = torch.randint(0, 3, (16,))
        head, hist = train_linear_head(emb, lab, emb, lab, _cfg(), _run_dir(tmp_path), "probe")
        assert isinstance(head, nn.Linear)
        assert "train_loss" in hist and len(hist["train_loss"]) == 2


# ---------------------------------------------------------------------------
# Correctness — cache_embeddings
# ---------------------------------------------------------------------------


class TestCacheEmbeddings:
    def test_matches_direct_forward(self) -> None:
        pass

    def test_label_order_preserved(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — train_linear_head
# ---------------------------------------------------------------------------


class TestTrainLinearHead:
    def test_deterministic_first_epoch_loss(self, tmp_path: Path) -> None:
        pass

    def test_head_dimensions(self, tmp_path: Path) -> None:
        pass
