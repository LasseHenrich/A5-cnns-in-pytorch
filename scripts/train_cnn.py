"""Train a CNN on the CIFAR-10 subset.

Student-written: the argparse arguments and the glue that assembles objects
and calls ``cnns.train.train``.  All training logic lives in ``cnns/``; this
script is thin glue per ``docs/repo-spec-scripts.md``.

Usage example
-------------
::

    uv run python scripts/train_cnn.py \\
        --model tiny --epochs 10 --scheduler cosine --tag tiny-cos

Student region
--------------
The ``run`` assembly logic and the ``main`` argument parser are
student-written (``### BEGIN SOLUTION`` / ``### END SOLUTION``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from cnns.config import TrainConfig
from cnns.data import CIFARSubset, _worker_init_fn, stratified_train_subset
from cnns.models import DeepCNN, ResidualCNN, TinyCNN
from cnns.run import config_hash, init_run
from cnns.train import train
from cnns.transforms import build_transforms
from cnns.utils import seed_everything

# ---------------------------------------------------------------------------
# Helpers (logic above arg parsing, per repo-spec-scripts.md)
# ---------------------------------------------------------------------------

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def _build_model(cfg: TrainConfig) -> nn.Module:
    """Construct the model specified by *cfg.model*.

    Task D adds DeepCNN; Task E adds ResidualCNN.
    """
    kw: dict = {"norm": cfg.norm, "activation": cfg.activation}
    if cfg.model == "tiny":
        return TinyCNN(num_classes=10, **kw)
    elif cfg.model == "deep":
        return DeepCNN(num_classes=10, depth=cfg.depth, **kw)
    elif cfg.model == "residual":
        return ResidualCNN(num_classes=10, depth=cfg.depth, **kw)
    raise ValueError(f"Unknown model {cfg.model!r}. Expected: 'tiny', 'deep', or 'residual'.")


def _basic_transform(x: Tensor) -> Tensor:
    """Convert uint8 image tensor to float in [0, 1].

    Task B uses this minimal transform.  Task C replaces it with
    ``build_transforms(cfg, train=True/False)`` which adds normalization,
    random crop, random flip, and optional Gaussian noise.
    """
    return x.float() / 255.0


# ---------------------------------------------------------------------------
# Script logic + argument parsing
# ---------------------------------------------------------------------------


def run(cfg: TrainConfig, tag: str | None, *, eval_train_clean: bool = False) -> None:
    """Assemble objects from *cfg* and run training.

    *tag* names ``results/models/<tag>.pt``; when ``None`` it defaults to
    the config hash.

    Parameters
    ----------
    eval_train_clean:
        When ``True``, attach an additional eval loader that evaluates the
        (sub-setted) training images through the deterministic eval transform
        (no augmentation).  This produces ``train_clean_loss`` /
        ``train_clean_acc`` columns in ``metrics.json``, enabling the
        de-confounded ``|val - train_clean|`` overfitting gap (Task C).
        This flag is **not** stored in *cfg* and does **not** affect the
        run-identity hash.
    """
    ### BEGIN SOLUTION
    ### END SOLUTION


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a CNN on the CIFAR-10 subset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ### BEGIN SOLUTION
    ### END SOLUTION


if __name__ == "__main__":
    main()
