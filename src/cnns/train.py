"""Training loop: ``run_epoch`` (one pass) and ``train`` (full orchestration).

Both functions are student-written (Task B).  Later tasks extend them:
Task D adds per-layer gradient/weight norm tracking inside ``run_epoch``.

Student regions (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``run_epoch``: forward + optional backward, accumulate loss/acc, return dict.
  - ``train``: per-epoch orchestration — LR logging, train/val passes,
    scheduler step, metrics, checkpoint saving.

Provided infrastructure called from within these regions:
  - ``cnns.run.make_scheduler``    — constructs the LR scheduler from config.
  - ``cnns.run.append_metrics``    — appends one epoch's scalars to metrics.json.
  - ``cnns.run.save_bundle``       — writes a checkpoint dict via torch.save.
"""

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from cnns.config import TrainConfig
from cnns.run import append_metrics, make_scheduler, save_bundle


# ---------------------------------------------------------------------------
# run_epoch — Task B student region
# ---------------------------------------------------------------------------


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: Optimizer | None,
    device: torch.device,
    *,
    track: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one pass over *loader* and return averaged loss and accuracy.

    Parameters
    ----------
    model:
        The network to evaluate or update.
    loader:
        DataLoader yielding ``(images, labels)`` batches.
    loss_fn:
        Loss function, e.g. ``nn.CrossEntropyLoss()``.
    optimizer:
        SGD / Adam instance for a **training** pass, or ``None`` for an
        **evaluation** pass.  When ``None``, the function runs under
        ``torch.no_grad()`` and does **not** update parameters.
    device:
        Target compute device; tensors are moved here before the forward pass.
    track:
        Subset of ``{"grad_norm", "weight_norm", "update_ratio"}`` to record
        per layer during the **training** pass (ignored during eval).  Defaults
        to ``()`` — empty means no per-layer work, and the return dict is
        byte-identical to the Task B behaviour.

    Returns
    -------
    dict with keys ``"loss"`` and ``"acc"`` — both **plain Python floats**
    (not tensors).  Returning raw tensors would hold the autograd graph alive
    across batches, leaking memory on GPU.

    When *track* is non-empty and an optimizer is present, the dict also
    contains ``"per_layer"``: a mapping from each ``model.named_parameters()``
    qualified name to a sub-dict of the requested metrics averaged over the
    epoch's batches.  All values are plain Python floats.

    GPU best practices applied here
    --------------------------------
    - ``model.train()`` / ``model.eval()``  — BatchNorm and Dropout behave
      differently in each mode; always toggle explicitly.
    - ``optimizer.zero_grad(set_to_none=True)``  — setting gradients to
      ``None`` rather than zero avoids a write pass over parameter memory.
    - ``torch.no_grad()``  — disables gradient tracking for the eval pass,
      saving memory and compute.
    - ``.to(device, non_blocking=True)``  — overlaps host-to-device transfer
      with compute when ``pin_memory=True`` in the DataLoader.
    - ``loss.item()``  — detaches the scalar from the autograd graph before
      accumulation; accumulating the live tensor leaks the graph for every
      batch.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass


# ---------------------------------------------------------------------------
# train — Task B student region
# ---------------------------------------------------------------------------


def train(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    optimizer: Optimizer,
    loss_fn: nn.Module,
    cfg: TrainConfig,
    run_dir: Path,
    tag: str,
) -> dict:
    """Train *model* for ``cfg.epochs`` epochs and return the metrics history.

    Each epoch follows this sequence (the order is **pinned** — the grader
    checks the ``lr`` history via ``allclose``):

    1. **Log the LR** for this epoch — read from the optimizer param group
       *before* any scheduler step, so ``lr[0]`` is the base LR and the
       history length equals ``cfg.epochs``.
    2. **Train pass** — ``run_epoch(model, train_loader, ..., optimizer, ...)``.
    3. **Eval passes** — one ``run_epoch(model, loader, ..., None, ...)`` per
       entry in *eval_loaders*, ``"val"`` first.  Each eval pass runs under
       ``model.eval()`` / ``no_grad`` and draws no RNG, keeping the training
       trajectory and ``lr`` history unchanged.
    4. **Scheduler step** — ``scheduler.step()`` once, *after* all passes.
    5. **Append metrics** — write this epoch's scalars to ``metrics.json``.
    6. **Save last.pt** — full resumable bundle, every epoch.
    7. **Save best.pt** — model-only bundle, only when ``val`` loss improves.

    Parameters
    ----------
    model:
        Network to train (already on the correct device and initialized).
    train_loader:
        DataLoader for the augmented training split.
    eval_loaders:
        Mapping from eval-set name to its DataLoader.  ``"val"`` is a
        **required** key used for best.pt / early-stop logic.  Any additional
        keys (e.g. ``"train_clean"``) yield ``{name}_loss`` / ``{name}_acc``
        columns in the metrics history.
    optimizer:
        Optimizer configured with ``cfg.lr``, ``cfg.momentum``, etc.
    loss_fn:
        ``nn.CrossEntropyLoss()`` (or any per-sample loss module).
    cfg:
        Training configuration; supplies ``epochs``, ``scheduler``, etc.
    run_dir:
        Run directory created by ``init_run(cfg, results_root)``; receives
        ``config.yaml``, ``metrics.json``, and ``last.pt``.
    tag:
        Human-readable name for the promoted model artifact, e.g.
        ``"tiny-cos"``.  Written to ``results/models/<tag>.pt``.

    Returns
    -------
    dict
        Metrics history: at minimum ``{"train_loss": [...], "val_loss": [...],
        "train_acc": [...], "val_acc": [...], "lr": [...]}``.
        When extra eval loaders are supplied (e.g. ``"train_clean"``), the
        history also contains ``{name}_loss`` / ``{name}_acc`` lists.
        Every list has length ``cfg.epochs``.

    Checkpoint contents
    -------------------
    ``last.pt`` (run directory, every epoch, resumable)::

        {"epoch": int, "model_state": ..., "optim_state": ...,
         "scheduler_state": ... | None, "rng_state": ...}

    ``results/models/<tag>.pt`` (best val-loss, inference-only)::

        {"epoch": int, "model_state": ..., "val_loss": float}
    """
    # ------ WRITE YOUR CODE HERE ------
    pass
