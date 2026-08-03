"""Transfer learning on EuroSAT: frozen probe on pretrained vs random features (Task G demo).

Provided script.  Runs two frozen linear probes on the EuroSAT subset and
records accuracy/loss across epochs for each:

1. **Pretrained probe** — ``cache_embeddings`` over train/val with the
   ImageNet-pretrained backbone (once), then ``train_linear_head`` on the cache.
2. **Random probe** — the same, but with a **random** (untrained) backbone as
   the baseline.

The backbone is never trained in either run — it is run once to cache
embeddings and the linear head learns on those fixed vectors, so the whole demo
is tractable on CPU.  The student observes: pretrained features transfer to
EuroSAT (a domain shift from ImageNet) far better than random features, while
caching leaves the probe accuracy unchanged and the head trains fast (no
per-epoch backbone forward).

Run after ``make data-eurosat`` (needs internet once for EuroSAT + the ResNet18
ImageNet weights; offline thereafter)::

    uv run python scripts/transfer_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cnns.config import TrainConfig
from cnns.data import EuroSATSubset, make_loader
from cnns.run import init_run
from cnns.transfer import (
    cache_embeddings,
    load_pretrained_resnet18,
    load_random_resnet18,
    train_linear_head,
)
from cnns.transforms import build_eurosat_transform
from cnns.utils import seed_everything

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def best_val_acc(history: dict) -> float:
    return max(history["val_acc"]) if history.get("val_acc") else float("nan")


def run_probe(device: torch.device, cfg: TrainConfig, backbone: torch.nn.Module, tag: str) -> dict:
    """Cache embeddings with a frozen *backbone*, then train a linear head."""
    tf = build_eurosat_transform()
    train_loader = make_loader(EuroSATSubset("train", transform=tf), cfg, shuffle=False)
    val_loader = make_loader(EuroSATSubset("val", transform=tf), cfg, shuffle=False)

    backbone = backbone.to(device)
    train_emb, train_lab = cache_embeddings(backbone, train_loader, device)
    val_emb, val_lab = cache_embeddings(backbone, val_loader, device)

    run_dir = init_run(cfg, _RESULTS_ROOT, tag)
    _, history = train_linear_head(train_emb, train_lab, val_emb, val_lab, cfg, run_dir, tag)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="EuroSAT transfer: frozen probe on pretrained vs random features.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--probe-epochs", type=int, default=15)  # TODO(tune)
    parser.add_argument("--probe-lr", type=float, default=0.1)  # TODO(tune)
    args = parser.parse_args()

    seed_everything(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    common = {"dataset": "eurosat-subset", "batch_size": args.batch_size, "num_workers": args.num_workers, "seed": args.seed}
    probe_cfg = TrainConfig(epochs=args.probe_epochs, lr=args.probe_lr, scheduler="none", **common)

    print("[1/2] Frozen probe on PRETRAINED features (cached embeddings) …")
    pretrained_hist = run_probe(device, probe_cfg, load_pretrained_resnet18(num_classes=None), "transfer-pretrained")

    print("\n[2/2] Frozen probe on RANDOM features (baseline, cached embeddings) …")
    seed_everything(args.seed)  # re-seed so the random backbone init is reproducible
    random_hist = run_probe(device, probe_cfg, load_random_resnet18(num_classes=None), "transfer-random")

    print("\n=== EuroSAT transfer summary (best val accuracy) ===")
    print(f"  pretrained-features probe : {best_val_acc(pretrained_hist):.3f}")
    print(f"  random-features probe     : {best_val_acc(random_hist):.3f}")
    print(
        "\nExpect the pretrained-features probe to beat the random-features\n"
        "baseline by a wide margin (ImageNet features transfer to EuroSAT), while\n"
        "both train fast per epoch — the backbone is cached, not trained."
    )


if __name__ == "__main__":
    main()
