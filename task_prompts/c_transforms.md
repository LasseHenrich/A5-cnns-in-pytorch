# Task C — Data Transforms and Regularization

In this task you add **data augmentation** and **input normalization** to the training pipeline from Task B. You will write a custom transform, assemble the transform pipeline from configuration flags, and observe how augmentation acts as a regularizer. You will also see a common methodological mistake — computing normalization statistics the wrong way.

This is a lighter task: no new model and no new training machinery, just the input pipeline and two short demos.

## Background

### Transforms and `Compose`

A **transform** is a callable that takes one image and returns a modified image. `torchvision` provides many (cropping, flipping, normalizing, …) and lets you chain them with `Compose([t1, t2, ...])`, which applies them in order. The pipeline is applied to each image as it is loaded, inside the dataset.

In this assignment the images are stored as `uint8` tensors of shape `[3, 32, 32]`, so we use the tensor-based `torchvision.transforms.v2` operations (no PIL conversion needed).

### Augmentation is a regularizer (and is train-only)

**Augmentation** means applying small random changes — a random crop, a horizontal flip, a little noise — to each training image every time it is seen. This enlarges the effective training set and makes the model invariant to those changes, which **reduces overfitting**: the gap between training accuracy and validation accuracy shrinks. Augmentation often *lowers* raw training accuracy slightly while *improving* validation accuracy — that is the regularization trade-off.

Augmentation is random, so it belongs to **training only**. The validation and test pipelines must be **deterministic** — the same image always transforms the same way — so that evaluation is stable. The eval pipeline therefore does normalization only, never the random augments.

### Normalization

**Normalization** rescales each channel to zero mean and unit standard deviation using precomputed per-channel statistics. This is deterministic preprocessing, applied in both training and evaluation. It is **off by default** (Task B's pipeline was raw `[0,1]` floats) and turned on with `--normalize`; the demo below shows what it buys you.

### Why normalize the input

Zero-mean, unit-variance inputs make the loss surface better conditioned, so gradient descent takes more uniform steps across channels and typically **converges faster and more stably**. But how much this helps depends on whether the network already normalizes *internally* with **BatchNorm** — so the demo trains a **2×2 grid** of otherwise-identical networks, toggling input normalization (`--normalize`) against BatchNorm (`--no-norm`):

|  | raw `[0,1]` input | `--normalize` |
|---|---|---|
| **BatchNorm on** | `train-tiny-cos` (baseline) | `norm-on` |
| **BatchNorm off** | `norm-nobn-off` | `norm-nobn-on` |

Reading the grid tells the whole story:

- **With BatchNorm** (top row), input normalization barely matters by the end: BatchNorm re-centers activations inside the network, so it already does most of what input normalization would. You still see the normalized run reach lower `val_loss` / higher `val_acc` in the **first few epochs**, but the two curves converge by the final epoch.
- **Without BatchNorm** (bottom row), input normalization matters a great deal: the raw-input run trains much more slowly and ends at a substantially lower accuracy, while the normalized run climbs faster and finishes well ahead. The gap between the two bottom-row curves stays wide through the final epoch — far larger than the top-row pair, which converge together.

The takeaway: **BatchNorm substitutes for input normalization.** Input normalization is most valuable when the network has no internal normalization; once BatchNorm is present, its marginal benefit shrinks to an early-epoch head start.

**Where the statistics come from — the leakage lesson.** Once you decide to normalize, the per-channel mean and std must be computed from the **training data only**. Computing them over the validation or test set leaks information about your evaluation data into the model's preprocessing, giving optimistic, untrustworthy results — a subtle but real form of **data leakage**. The provided `stats.json` was computed from the training split only; `make demo-c-leakage` shows how the numbers differ when you (wrongly) include all the splits.

### A note on randomness

`torchvision`'s random transforms (`RandomCrop`, `RandomHorizontalFlip`) draw from PyTorch's global random number generator and take no explicit generator argument, so they are made reproducible by per-worker seeding in the data loader (already set up for you). Your `AddGaussianNoise` uses `torch.randn_like`, which reads from that same seeded generator, so it stays reproducible too. You do not need to manage any of this — just be aware that the noise is reproducible given the run seed.

### Transform order

Order matters. The canonical order is: geometric augments (crop, flip) first, **then** convert to a float tensor, **then** add noise, **then** normalize. Geometric changes happen on the raw image; noise is added to the float image before normalization. Use exactly this order.

### Measuring the gap without the augmentation confound

The usual overfitting signal is the gap between training and validation loss. But once training uses augmentation, that comparison is unfair: `train_loss` is computed on **augmented** images (crops, flips, noise), which are harder than the clean validation images, so an augmented run's `train_loss` can rise even as it generalizes better. Comparing `train_loss` to `val_loss` then conflates "harder training inputs" with "less overfitting."

To de-confound this, the demos also evaluate the (sub-setted) training images a second time through the **eval** transform (no augmentation). This adds an extra eval loader that reports `train_clean_loss` / `train_clean_acc` in `metrics.json`, so `|val_loss - train_clean_loss|` measures the real generalization gap without the augmentation confound.

The demos also subsample the training split to a small, class-balanced (**stratified**) subset, so `TinyCNN` overfits within a modest number of epochs and the regularization effect is visible.

## What to Implement

### `src/cnns/transforms.py` — `AddGaussianNoise.__call__`

The constructor is provided. Implement `__call__(self, x)`: return `x` with added Gaussian noise, `x + torch.randn_like(x) * self.std + self.mean`. If `self.std == 0`, return `x` unchanged (a no-op).

### `src/cnns/transforms.py` — `build_transforms(cfg, *, train)`

Return a `torchvision.transforms.v2.Compose` assembled from the config flags, in this order:
1. **(train only)** if `cfg.random_crop`: `RandomCrop(32, padding=4)`; if `cfg.random_flip`: `RandomHorizontalFlip()`.
2. Convert `uint8 → float32 [0,1]` with `v2.ToDtype(torch.float32, scale=True)`.
3. **(train only)** if `cfg.noise_std > 0`: `AddGaussianNoise(std=cfg.noise_std)`.
4. If `cfg.normalize`: `v2.Normalize(mean, std)` using the train-only statistics from `stats.json`.

When `train=False`, include only steps 2 and 4 — a deterministic eval pipeline.

### `src/cnns/config.py` — new fields

Add five fields to `TrainConfig`: `normalize: bool = False`, `random_crop: bool = False`, `random_flip: bool = False`, `noise_std: float = 0.0`, `train_limit: int = 0`. The defaults must make a default run behave **exactly like Task B**: raw `[0,1]` float inputs (no normalization), no augmentation, full training set. Normalization is therefore **opt-in** — a plain `train_cnn.py` run is not normalized unless you pass `--normalize`. This keeps a run's result independent of which task's code you have implemented: the same command produces the same inputs before and after Task C.

### `scripts/train_cnn.py` — flags and wiring

Add a command-line flag for each new `TrainConfig` field, store them in the config, and pass `build_transforms(cfg, train=True)` to the training dataset and `build_transforms(cfg, train=False)` to the validation dataset:

- `--normalize` / `--no-normalize` (bool, default `False` — normalization is opt-in)
- `--random-crop` (store-true flag, default `False`)
- `--random-flip` (store-true flag, default `False`)
- `--noise-std` (float, default `0.0`)
- `--train-limit` (int, default `0` — `0` means use the full training split; a positive value must be divisible by the number of classes (10) and stratifies the training subset to that many images total)

Also add `--eval-train-clean` (store-true flag, default `False`). Unlike the flags above, this is **not** a `TrainConfig` field — it does not affect the run-identity hash. When set, it attaches the extra eval loader described above (the same, sub-setted training images run through the eval transform), so `train()` also reports `train_clean_loss` / `train_clean_acc`.

## Running the demos

- `make norm-on`, `make norm-nobn-off`, `make norm-nobn-on` train three cells of the normalization 2×2 (the fourth, the raw-input BatchNorm baseline, is the existing `train-tiny-cos` run). Each mirrors `train-tiny-cos`'s config (`TinyCNN`, 30 epochs, cosine) and differs only in the `--normalize` / `--no-norm` flags, so input normalization and BatchNorm are the only variables.
- `make demo-c-norm` runs the full normalization demo: all four 2×2 runs above (it pulls in `train-tiny-cos` as well), then builds the normalization figures (`fig-c-norm`).
- `make demo-c-leakage` prints the channel statistics computed the right way (train only) and the wrong way (all splits) so you can see they differ.
- `make reg-clean` trains the dedicated Task C clean baseline: `TinyCNN`, no augmentation, on the 250-image stratified subset, with `--eval-train-clean`. Task C uses its own baseline rather than the Task B `train-tiny-cos` run, because Task C trains on a much smaller, subsetted split. All the `reg-*` ablation runs pass `--normalize`, so input normalization is held fixed and augmentation is the only variable between them.
- `make demo-c-reg` runs the full regularization demo: the `reg-clean` baseline plus one run per augmentation on the same 250-image subset — each augmentation alone (`reg-crop`, `reg-flip`, `reg-noise`) and all combined (`reg-all`) — then builds the three regularization figures (`fig-c-gap`, `fig-c-loss`, `fig-c-acc`). Each augmentation is its own target too, so you can re-run a single technique in isolation.
- `make demo-c` runs the three sub-demos above (`demo-c-norm`, `demo-c-leakage`, `demo-c-reg`), then calls `make fig-c` to rebuild every Task C figure listed below.
- `make fig-c-norm-loss` and `make fig-c-norm-acc` overlay all four normalization runs' loss (`train_loss`, `val_loss`, `lr`) and accuracy (`train_acc`, `val_acc`, `lr`) in `results/figures/fig-c-norm-loss.png` and `results/figures/fig-c-norm-acc.png` (color = run, line style = metric); `make fig-c-norm` builds both. Compare the spread of the two BatchNorm-off curves against the near-overlap of the two BatchNorm-on curves.
- `make fig-c-gap` overlays the **de-confounded overfitting gap** `cleangap_loss` (`|val_loss - train_clean_loss|`) of the clean baseline against the four augmented runs (crop, flip, noise, all) in `results/figures/fig-c-gap.png`. A smaller gap means less overfitting, so this shows how much each technique closes the gap.
- `make fig-c-loss` and `make fig-c-acc` are companions to `fig-c-gap` showing the **raw** train/validation loss (`results/figures/fig-c-loss.png`) and accuracy (`results/figures/fig-c-acc.png`) curves — not the gap — for the same five regularization runs, so you can see the underlying training dynamics behind the gap plot.
- `make fig-c` regenerates **all** Task C figures at once: the two normalization plots (`fig-c-norm-loss`, `fig-c-norm-acc`) and the three regularization plots (`fig-c-gap`, `fig-c-loss`, `fig-c-acc`).

After running, record your observations in `answers.py`:
- `c_reg_observations` and `c_strongest_regularizer` — readings of the ablation (which transform most reduces the train/validation gap).
- `c_leakage_observations` — readings of the leakage demo.
- `c_norm_observations` — readings of the normalization 2×2 (`fig-c-norm-loss`/`fig-c-norm-acc`): whether normalized input converges faster early, whether BatchNorm absorbs its benefit, and whether input normalization matters much more without BatchNorm.

## Deliverables

- Implement `AddGaussianNoise.__call__` and `build_transforms` in `src/cnns/transforms.py`, add the five config fields, and add the six flags + wiring in `scripts/train_cnn.py`.
- Run `make test-c` and confirm the tests pass.
- Run `make demo-c`, then fill in the Task C answers in `answers.py`.
- Run `make submit-c` to generate `submission.json` and upload it on the course webpage.
