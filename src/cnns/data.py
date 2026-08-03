"""CIFAR-10 subset dataset, DataLoader construction, and channel statistics.

All provided — students never modify this module.

Modules and classes
-------------------
CIFARSubset
    Map-style Dataset that loads a pre-built ``.pt`` split from disk.
make_loader(ds, cfg, *, shuffle) -> DataLoader
    Wraps a dataset with seeded, deterministic DataLoader settings.
channel_stats(images) -> (mean, std)
    Per-channel mean and std for a uint8 ``[N, 3, H, W]`` tensor.
prepare_cifar_subset(raw_root, out_root)
    Download CIFAR-10 and write the processed split files.
EuroSATSubset
    Map-style Dataset for the EuroSAT subset (Task G transfer learning).
prepare_eurosat_subset(raw_root, out_root)
    Download EuroSAT and write the processed split files.
"""

import json
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from cnns.config import TrainConfig

# Root of the data directory, relative to this module's location.
# data.py lives at  <assignment>/src/cnns/data.py
# parents[2]     =  <assignment>/
_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

# Fixed seed for subset selection — NOT the run seed.  Every student gets
# the identical train/val/test split regardless of TrainConfig.seed.
_SUBSET_SEED: int = 42

# torchvision.datasets.CIFAR10's fixed label order (0-9); labels in the
# processed subset come from that dataset, so this order matches them.
CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


# ---------------------------------------------------------------------------
# CIFARSubset Dataset
# ---------------------------------------------------------------------------


class CIFARSubset(Dataset):
    """Map-style Dataset for the CIFAR-10 processed subset.

    Parameters
    ----------
    split:
        One of ``"train"``, ``"val"``, or ``"test"``.
    transform:
        Optional callable applied to each image tensor (uint8 ``[3, 32, 32]``)
        before it is returned.  Task C's ``build_transforms`` produces this.
    """

    def __init__(
        self,
        split: str,
        transform: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        path = _DATA_ROOT / "processed" / "cifar-subset" / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"CIFAR subset not found at {path}. Run 'make data' first.")
        bundle = torch.load(path, weights_only=True)
        self.images: Tensor = bundle["images"]  # uint8 [N, 3, 32, 32]
        self.labels: Tensor = bundle["labels"]  # int64 [N]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        img = self.images[i]  # uint8 [3, 32, 32]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


# ---------------------------------------------------------------------------
# DataLoader construction
# ---------------------------------------------------------------------------


def _worker_init_fn(worker_id: int) -> None:  # noqa: ARG001
    """Per-worker RNG seeding for deterministic augmentation.

    ``torch.initial_seed()`` returns the seed uv gave this worker (derived
    from the DataLoader's generator seed + worker_id), so every worker gets
    a unique, run-reproducible RNG state.  We propagate this to NumPy and
    Python's ``random`` so that any augmentation drawing from those RNGs is
    also deterministic.

    Note: torchvision transforms (RandomCrop, RandomHorizontalFlip) and
    ``AddGaussianNoise`` read the global torch RNG, which this function seeds.
    """
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def stratified_train_subset(ds: "CIFARSubset", n_total: int) -> Dataset:
    """Return a deterministically stratified subsample of *ds*.

    Draws exactly ``n_total // n_classes`` images per class using the fixed
    ``_SUBSET_SEED`` (same seed used by ``prepare_cifar_subset``), so the
    subset is reproducible across runs and independent of ``TrainConfig.seed``.
    Indices within each class are sorted before inclusion, giving a stable order.

    Parameters
    ----------
    ds:
        A ``CIFARSubset`` instance (must expose a ``.labels`` int64 tensor).
    n_total:
        Total images to keep.  Must be divisible by the number of classes
        (10 for CIFAR-10).

    Returns
    -------
    ``torch.utils.data.Subset`` wrapping *ds* with the selected indices.
    """
    from torch.utils.data import Subset

    labels = ds.labels.numpy()
    classes = sorted(np.unique(labels).tolist())
    n_per_class = n_total // len(classes)
    rng = np.random.default_rng(_SUBSET_SEED)
    indices: list[int] = []
    for c in classes:
        idx = np.where(labels == c)[0]
        selected = rng.choice(idx, size=n_per_class, replace=False)
        selected.sort()
        indices.extend(int(i) for i in selected)
    return Subset(ds, indices)


def make_loader(
    ds: Dataset,
    cfg: TrainConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    """Return a DataLoader with seeded, deterministic settings from *cfg*.

    Parameters
    ----------
    ds:
        The dataset to wrap.
    cfg:
        Provides ``batch_size``, ``num_workers``, ``pin_memory``, and ``seed``.
    shuffle:
        Whether to shuffle the dataset each epoch.  Use ``True`` for training,
        ``False`` for val/test.

    Notes
    -----
    Shuffling uses a *local* ``torch.Generator`` seeded from ``cfg.seed`` so
    it does not couple to or disturb the global RNG.  Workers are seeded via
    ``_worker_init_fn`` so augmentation transforms are reproducible.
    """
    generator: torch.Generator | None = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(cfg.seed)

    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        generator=generator,
        worker_init_fn=_worker_init_fn if cfg.num_workers > 0 else None,
    )


# ---------------------------------------------------------------------------
# Channel statistics
# ---------------------------------------------------------------------------


def channel_stats(images: Tensor) -> tuple[Tensor, Tensor]:
    """Compute per-channel mean and standard deviation.

    Parameters
    ----------
    images:
        uint8 tensor of shape ``[N, 3, H, W]``.

    Returns
    -------
    (mean, std)
        Both have shape ``[3]`` and values in ``[0, 1]`` (normalised by 255).
    """
    x = images.float() / 255.0
    mean = x.mean(dim=(0, 2, 3))
    std = x.std(dim=(0, 2, 3))
    return mean, std


# ---------------------------------------------------------------------------
# Seeded subset construction helpers
# ---------------------------------------------------------------------------


def _stratified_sample(
    images: np.ndarray,
    labels: np.ndarray,
    n_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a stratified sample of exactly *n_per_class* images per class.

    Images are drawn without replacement within each class using *rng*.
    The returned arrays preserve class ordering (class 0 first, then 1, …).
    """
    classes = sorted(np.unique(labels).tolist())
    chosen_imgs: list[np.ndarray] = []
    chosen_lbls: list[np.ndarray] = []
    for c in classes:
        idx = np.where(labels == c)[0]
        selected = rng.choice(idx, size=n_per_class, replace=False)
        selected.sort()
        chosen_imgs.append(images[selected])
        chosen_lbls.append(labels[selected])
    return np.concatenate(chosen_imgs), np.concatenate(chosen_lbls)


def prepare_cifar_subset(raw_root: Path, out_root: Path) -> None:
    """Download CIFAR-10 and write the processed subset to *out_root*.

    Idempotent: if *out_root/train.pt* already exists, this is a no-op.

    Split sizes (per class, 10 classes total)
    -----------------------------------------
    train : 500  images drawn from the CIFAR-10 training split
    val   : 100  images from the same training split, disjoint from train
    test  : 100  images from the CIFAR-10 test split

    Parameters
    ----------
    raw_root:
        Directory for the torchvision CIFAR-10 download (``data/raw``).
    out_root:
        Output directory for the ``.pt`` split files (``data/processed/cifar-subset``).
    """
    import torchvision  # local import: not needed at module-load time

    if (out_root / "train.pt").exists():
        print(f"CIFAR subset already exists at {out_root}. Skipping.")
        return

    print("Downloading CIFAR-10 …")
    train_ds = torchvision.datasets.CIFAR10(root=str(raw_root), train=True, download=True)
    test_ds = torchvision.datasets.CIFAR10(root=str(raw_root), train=False, download=True)

    rng = np.random.default_rng(_SUBSET_SEED)

    # CIFAR-10 stores images as numpy [N, 32, 32, 3] (HWC)
    train_imgs = np.array(train_ds.data)  # [50000, 32, 32, 3]
    train_lbls = np.array(train_ds.targets)  # [50000]
    test_imgs = np.array(test_ds.data)  # [10000, 32, 32, 3]
    test_lbls = np.array(test_ds.targets)  # [10000]

    N_TRAIN, N_VAL, N_TEST = 500, 100, 100

    # --- Train + Val from CIFAR training split (disjoint by construction) ---
    # Draw N_TRAIN + N_VAL images per class at once, then slice.
    classes = sorted(np.unique(train_lbls).tolist())
    tr_imgs_list: list[np.ndarray] = []
    tr_lbls_list: list[np.ndarray] = []
    va_imgs_list: list[np.ndarray] = []
    va_lbls_list: list[np.ndarray] = []

    for c in classes:
        cidx = np.where(train_lbls == c)[0]
        chosen = rng.choice(cidx, size=N_TRAIN + N_VAL, replace=False)
        tr_imgs_list.append(train_imgs[chosen[:N_TRAIN]])
        tr_lbls_list.append(train_lbls[chosen[:N_TRAIN]])
        va_imgs_list.append(train_imgs[chosen[N_TRAIN:]])
        va_lbls_list.append(train_lbls[chosen[N_TRAIN:]])

    # --- Test from CIFAR test split ---
    te_imgs, te_lbls = _stratified_sample(test_imgs, test_lbls, N_TEST, rng)

    tr_imgs = np.concatenate(tr_imgs_list)
    tr_lbls = np.concatenate(tr_lbls_list)
    va_imgs = np.concatenate(va_imgs_list)
    va_lbls = np.concatenate(va_lbls_list)

    def _to_bundle(imgs: np.ndarray, lbls: np.ndarray) -> dict[str, Tensor]:
        # Convert HWC → CHW and keep as uint8
        t = torch.from_numpy(imgs.copy()).permute(0, 3, 1, 2)  # [N, 3, 32, 32]
        return {"images": t, "labels": torch.from_numpy(lbls.copy()).long()}

    out_root.mkdir(parents=True, exist_ok=True)
    torch.save(_to_bundle(tr_imgs, tr_lbls), out_root / "train.pt")
    torch.save(_to_bundle(va_imgs, va_lbls), out_root / "val.pt")
    torch.save(_to_bundle(te_imgs, te_lbls), out_root / "test.pt")

    # Channel stats from training images only (val/test must not leak in)
    mean, std = channel_stats(_to_bundle(tr_imgs, tr_lbls)["images"])
    with open(out_root / "stats.json", "w") as fh:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, fh, indent=2)

    print(f"Saved CIFAR subset → {out_root}")
    print(f"  train : {len(tr_lbls):5d} images")
    print(f"  val   : {len(va_lbls):5d} images")
    print(f"  test  : {len(te_lbls):5d} images")
    print(f"  mean  : {[f'{v:.4f}' for v in mean.tolist()]}")
    print(f"  std   : {[f'{v:.4f}' for v in std.tolist()]}")


# ---------------------------------------------------------------------------
# EuroSATSubset Dataset (Task G) — provided
# ---------------------------------------------------------------------------


class EuroSATSubset(Dataset):
    """Map-style Dataset for the EuroSAT processed subset (Task G).

    Mirrors ``CIFARSubset`` but loads 64×64 RGB satellite tiles from the
    ``eurosat-subset`` directory.  The 64→224 upscale that ResNet18 needs lives
    in ``transforms.build_eurosat_transform`` (passed as ``transform``), not in
    storage, so the saved tiles stay small.

    Parameters
    ----------
    split:
        One of ``"train"``, ``"val"``, or ``"test"``.
    transform:
        Optional callable applied to each uint8 ``[3, 64, 64]`` image tensor.
    """

    def __init__(
        self,
        split: str,
        transform: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        path = _DATA_ROOT / "processed" / "eurosat-subset" / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"EuroSAT subset not found at {path}. Run 'make data-eurosat' first.")
        bundle = torch.load(path, weights_only=True)
        self.images: Tensor = bundle["images"]  # uint8 [N, 3, 64, 64]
        self.labels: Tensor = bundle["labels"]  # int64 [N]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        img = self.images[i]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


# EuroSAT subset sizes per class (10 classes).  Kept modest so caching the
# backbone embeddings is quick on CPU; widen later if the frozen probe saturates.
_EUROSAT_N_TRAIN, _EUROSAT_N_VAL, _EUROSAT_N_TEST = 150, 50, 50


def prepare_eurosat_subset(raw_root: Path, out_root: Path) -> None:
    """Download EuroSAT and write a stratified processed subset to *out_root*.

    Idempotent: if *out_root/train.pt* already exists, this is a no-op.
    EuroSAT ships as a single labeled set (10 classes, 27 000 RGB 64×64 tiles);
    we draw a disjoint, class-balanced train/val/test split with a fixed seed.

    Parameters
    ----------
    raw_root:
        Directory for the torchvision EuroSAT download (``data/raw``).
    out_root:
        Output directory (``data/processed/eurosat-subset``).
    """
    import torchvision

    if (out_root / "train.pt").exists():
        print(f"EuroSAT subset already exists at {out_root}. Skipping.")
        return

    print("Downloading EuroSAT …")
    ds = torchvision.datasets.EuroSAT(root=str(raw_root), download=True)
    targets = np.array(ds.targets)

    rng = np.random.default_rng(_SUBSET_SEED)
    n_total = _EUROSAT_N_TRAIN + _EUROSAT_N_VAL + _EUROSAT_N_TEST

    def _load(indices: np.ndarray) -> dict[str, Tensor]:
        imgs = np.stack([np.asarray(ds[i][0]) for i in indices])  # [N, 64, 64, 3] HWC uint8
        lbls = targets[indices]
        t = torch.from_numpy(imgs.copy()).permute(0, 3, 1, 2).contiguous()  # [N, 3, 64, 64]
        return {"images": t, "labels": torch.from_numpy(lbls.copy()).long()}

    tr_idx, va_idx, te_idx = [], [], []
    for c in sorted(np.unique(targets).tolist()):
        cidx = np.where(targets == c)[0]
        chosen = rng.choice(cidx, size=n_total, replace=False)
        chosen.sort()
        tr_idx.append(chosen[:_EUROSAT_N_TRAIN])
        va_idx.append(chosen[_EUROSAT_N_TRAIN : _EUROSAT_N_TRAIN + _EUROSAT_N_VAL])
        te_idx.append(chosen[_EUROSAT_N_TRAIN + _EUROSAT_N_VAL :])

    out_root.mkdir(parents=True, exist_ok=True)
    tr_bundle = _load(np.concatenate(tr_idx))
    torch.save(tr_bundle, out_root / "train.pt")
    torch.save(_load(np.concatenate(va_idx)), out_root / "val.pt")
    torch.save(_load(np.concatenate(te_idx)), out_root / "test.pt")

    # Channel stats from training images only (informational; the transform
    # normalizes with ImageNet stats for the pretrained backbone).
    mean, std = channel_stats(tr_bundle["images"])
    with open(out_root / "stats.json", "w") as fh:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, fh, indent=2)

    print(f"Saved EuroSAT subset → {out_root}")
    print(f"  train : {len(tr_bundle['labels']):5d} images")
