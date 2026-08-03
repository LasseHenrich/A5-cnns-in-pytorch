"""Leakage demo: train-only vs. all-data normalization statistics.

Provided script — no solution markers.

Demonstrates the data leakage that occurs when normalization statistics are
computed over *all* splits (train + val + test) instead of train only.

What is the leakage?
--------------------
Normalization statistics (per-channel mean and std) summarize the pixel
distribution of the images you feed them.  If you include val and test images
in that computation, information about the evaluation sets has influenced
your preprocessing pipeline.  The model's inputs are then calibrated to the
full dataset, including examples the model is supposedly being evaluated on
"blind."  The effect is subtle (the numbers are similar but not identical),
but the methodological error is real: the evaluation is no longer clean.

The correct pipeline always computes statistics on **train data only** and
applies the same fixed statistics at eval time.

Usage
-----
::

    uv run python scripts/leakage_demo.py
"""

from __future__ import annotations

import torch

from cnns.data import CIFARSubset, channel_stats


def main() -> None:
    # Load the raw uint8 image tensors for each split.
    train_ds = CIFARSubset("train")
    val_ds = CIFARSubset("val")
    test_ds = CIFARSubset("test")

    # Correct: train-only statistics (what the pipeline should use).
    mean_train, std_train = channel_stats(train_ds.images)

    # Leaky: statistics computed over all splits combined.
    all_images = torch.cat([train_ds.images, val_ds.images, test_ds.images], dim=0)
    mean_all, std_all = channel_stats(all_images)

    print("=" * 60)
    print("Normalization statistics: train-only vs. all-data (leaky)")
    print("=" * 60)
    print()
    print(f"{'':20s}  {'R':>10s}  {'G':>10s}  {'B':>10s}")
    print("-" * 56)
    print(f"{'Train-only mean':20s}  {mean_train[0]:10.6f}  {mean_train[1]:10.6f}  {mean_train[2]:10.6f}")
    print(f"{'All-data   mean':20s}  {mean_all[0]:10.6f}  {mean_all[1]:10.6f}  {mean_all[2]:10.6f}")
    print(f"{'Difference (mean)':20s}  {(mean_all - mean_train)[0]:10.6f}  {(mean_all - mean_train)[1]:10.6f}  {(mean_all - mean_train)[2]:10.6f}")
    print()
    print(f"{'Train-only std':20s}  {std_train[0]:10.6f}  {std_train[1]:10.6f}  {std_train[2]:10.6f}")
    print(f"{'All-data   std':20s}  {std_all[0]:10.6f}  {std_all[1]:10.6f}  {std_all[2]:10.6f}")
    print(f"{'Difference (std)':20s}  {(std_all - std_train)[0]:10.6f}  {(std_all - std_train)[1]:10.6f}  {(std_all - std_train)[2]:10.6f}")
    print()
    print("Stats are equal?", torch.allclose(mean_train, mean_all) and torch.allclose(std_train, std_all))
    print()
    print("Key point: the numbers differ.  Using all-data stats leaks val/test")
    print("information into your preprocessing — the evaluation is not blind.")
    print("Always compute statistics on the training split only.")


if __name__ == "__main__":
    main()
