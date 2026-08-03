"""Leslie-Smith LR range test for the student's TinyCNN.

**Provided** — students do not modify this script.

Runs a few hundred training batches while exponentially increasing the
learning rate each batch, recording smoothed loss against LR.  The resulting
loss-vs-LR curve reveals the usable LR band: loss falls as LR increases into
the useful range, then diverges once LR is too large.  A good base LR sits
just below the minimum-loss point.

The figure (loss vs LR) is a Phase-3 plotting item; this script computes
and saves the sweep data to ``results/figures/lr-sweep.json``.

Usage
-----
::

    uv run python scripts/lr_sweep.py [--start-lr 1e-6] [--end-lr 1]
                                       [--num-steps 200] [--seed 0]
                                       [--tag lr-sweep]

Connection to scheduling
------------------------
After running this sweep the student knows a good **base** LR; the
``train-tiny-cos`` demo then uses ``--scheduler cosine`` to anneal from that
base down to near zero over the full run.  Find the LR, then schedule it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from cnns.config import TrainConfig
from cnns.data import CIFARSubset, make_loader
from cnns.models import TinyCNN
from cnns.utils import seed_everything

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


# ---------------------------------------------------------------------------
# LR sweep logic
# ---------------------------------------------------------------------------


def _basic_transform(x: Tensor) -> Tensor:
    return x.float() / 255.0


def run_lr_sweep(
    model: nn.Module,
    loader,
    loss_fn: nn.Module,
    device: torch.device,
    start_lr: float,
    end_lr: float,
    num_steps: int,
) -> tuple[list[float], list[float]]:
    """Run an LR range test and return ``(lrs, smoothed_losses)``.

    Each step:

    1. Forward + backward one batch.
    2. Record the current LR and the EMA-smoothed loss.
    3. Multiply the LR by the exponential factor for the next step.

    Parameters
    ----------
    model:
        A freshly initialised model (not pre-trained); sweep starts from
        random weights so the curve is as reproducible as possible.
    loader:
        Training DataLoader.  The iterator is restarted after exhaustion.
    loss_fn:
        ``CrossEntropyLoss`` or similar.
    device:
        Compute device.
    start_lr / end_lr:
        LR range to sweep.
    num_steps:
        Number of batch steps.  200 steps is plenty for a clear curve.

    Returns
    -------
    (lrs, smoothed_losses)
        Both lists have length ``<= num_steps`` (may be shorter if the loss
        exploded early).
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=start_lr, momentum=0.9, weight_decay=5e-4)

    factor = (end_lr / start_lr) ** (1.0 / num_steps)
    lrs: list[float] = []
    losses: list[float] = []
    avg_loss = 0.0
    beta = 0.98  # EMA smoothing coefficient

    data_iter = iter(loader)
    for step in range(num_steps):
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, labels = next(data_iter)

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        raw_loss = loss.item()

        # Exponential moving average with bias correction
        avg_loss = beta * avg_loss + (1 - beta) * raw_loss
        smooth_loss = avg_loss / (1 - beta ** (step + 1))

        lrs.append(current_lr)
        losses.append(smooth_loss)

        # Stop early if loss explodes (> 4× the running minimum)
        if step > 10 and smooth_loss > 4 * min(losses):
            print(f"  Loss exploded at step {step} (lr={current_lr:.2e}). Stopping early.")
            break

        # Exponentially increase LR for the next step
        for pg in optimizer.param_groups:
            pg["lr"] *= factor

    return lrs, losses


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="LR range test (Leslie Smith).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-lr", type=float, default=1e-6)
    parser.add_argument("--end-lr", type=float, default=1.0)
    parser.add_argument("--num-steps", type=int, default=200)  # TODO(tune)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tag", type=str, default="lr-sweep")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fresh model for the sweep (do NOT load a pre-trained checkpoint)
    model = TinyCNN(num_classes=10).to(device)

    cfg = TrainConfig(seed=args.seed, batch_size=args.batch_size, num_workers=args.num_workers)
    ds = CIFARSubset("train", transform=_basic_transform)
    loader = make_loader(ds, cfg, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()

    print(f"LR range test: {args.start_lr:.1e} → {args.end_lr:.1e} over {args.num_steps} steps")
    lrs, losses = run_lr_sweep(model, loader, loss_fn, device, args.start_lr, args.end_lr, args.num_steps)

    # Save sweep data for Phase-3 plotting
    out_dir = _RESULTS_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}.json"
    with open(out_path, "w") as fh:
        json.dump({"lr": lrs, "loss": losses}, fh, indent=2)

    print(f"Saved → {out_path}")
    if losses:
        min_loss_idx = losses.index(min(losses))
        best_lr = lrs[min_loss_idx]
        print(f"  Min smoothed loss : {min(losses):.4f} at lr={best_lr:.2e}")
        print(f"  Suggested base LR : {best_lr / 10:.2e} – {best_lr:.2e}")


if __name__ == "__main__":
    main()
