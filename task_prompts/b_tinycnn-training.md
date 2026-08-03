# Task B — TinyCNN and the Training Loop

In this task you build your first convolutional network and write the training loop that drives it. This is the core of the assignment: every later task reuses the model and the loop you write here.

You will assemble a CNN from small reusable pieces, write the per-epoch training routine, and wire it all together in a script that trains a real network on a subset of CIFAR-10.

## Background

### Modules compose into networks

In PyTorch a network is an `nn.Module`. A module registers **submodules** and **parameters** in its `__init__`, and defines computation in `forward`. When you assign `self.conv = nn.Conv2d(...)`, PyTorch automatically tracks that submodule's parameters, so calling `model.parameters()` (used by the optimizer) finds everything. Calling `model(x)` runs `forward(x)`.

### The CNN we build

The network has three parts:

- A **stem**: one convolutional block that maps the 3 input (RGB) channels to a small number of feature channels, keeping the spatial size.
- A sequence of **stages**: each stage is several convolutional blocks at one channel width. Between stages a `MaxPool2d(2)` halves the spatial size, and the channel width grows.
- A **head**: a global average pool (`AdaptiveAvgPool2d(1)`) collapses each channel to a single number, then a `Linear` layer maps that vector to one logit per class.

A **convolutional block** is `Conv2d → Normalization → Activation`. Using BatchNorm normalizes activations during training and makes deep networks train more stably; the activation (ReLU by default) adds nonlinearity. When BatchNorm is present the conv's bias is redundant (BatchNorm re-centers anyway), so the conv is built with `bias=False`.

The shape walk for `TinyCNN` (stages `[(8,1),(16,1),(32,1)]`) on a 32×32 image:

```
stem (8ch, 32×32)
→ stage0 (8ch, 32×32) → MaxPool → (8ch, 16×16)
→ stage1 (16ch, 16×16) → MaxPool → (16ch,  8×8)
→ stage2 (32ch,  8×8)
→ global average pool → [B, 32]   (this vector is the "embedding")
→ linear head → [B, num_classes]
```

The post-pool, pre-head vector is the network's **embedding** of the image. We provide a method `embed(x)` that returns it; `forward` is then just `self.fc(self.embed(x))`. Later tasks reuse `embed` directly.

### Weight initialization

A network's starting weights matter: too large and activations explode, too small and the signal (and its gradients) shrink to nothing as they pass through many layers. **Kaiming (He) initialization** scales the random weights by the layer's fan so the signal variance is preserved through depth. You write `init_weights`, applied to every submodule via `model.apply(init_weights)`. The **exact recipe** (so your initialization is reproducible) is:

- `nn.Conv2d`: `nn.init.kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")`; bias (if any) set to zero.
- `nn.BatchNorm2d`: weight (γ) set to one, bias (β) set to zero.
- `nn.Linear`: `nn.init.normal_(weight, mean=0.0, std=0.01)`; bias set to zero.

(We use the ReLU gain for every conv, the common default — `model.apply` reaches each conv on its own, so the same rule applies uniformly across all models, which keeps later comparisons fair.)

### The training loop

Supervised training repeats one step per batch:

```
forward:  logits = model(images)
loss:     L = loss_fn(logits, labels)
zero_grad: clear old gradients
backward:  L.backward()        # autograd fills each parameter's .grad
step:      optimizer.step()    # nudge each parameter down its gradient
```

The order matters: you must zero the gradients before `backward` (gradients accumulate by default), and `step` after `backward`. Use `nn.CrossEntropyLoss`, which takes **raw logits** (it applies softmax internally — do not softmax yourself). Accuracy is the fraction of rows where `logits.argmax(dim=1)` equals the label.

**Train vs eval.** Call `model.train()` before a training pass and `model.eval()` before an evaluation pass — BatchNorm behaves differently in each. An evaluation pass must run under `torch.no_grad()` and must **not** call `optimizer.step()`.

**Evaluation sets.** Rather than a single validation loader, `train` takes a *dict* of evaluation loaders keyed by name, `dict[str, DataLoader]`, and runs an evaluation pass over each one every epoch. One key, `"val"`, is required: it is the primary set, used to decide which epoch's model is "best" (lowest `"val"` loss) and gets promoted to `results/models/<tag>.pt`. Each eval set `name` contributes two series to the history, `{name}_loss` and `{name}_acc`. In this task you pass just `{"val": val_loader}`, so the history carries `val_loss`/`val_acc` as before; later tasks add extra sets — Task C evaluates the training data a second time through the eval pipeline (no augmentation) to measure the train/validation gap without augmentation confounding it.

### Saving a run

Each run writes to a run directory (created by the provided `init_run`):
- `metrics.json` — the per-epoch history of loss, accuracy, and learning rate.
- `last.pt` — a full resumable checkpoint (model + optimizer + scheduler + RNG state), saved every epoch.

The best model so far (lowest validation loss) is promoted to `results/models/<tag>.pt` — a smaller, inference-only bundle. Later tasks load a trained model by this stable `tag` name.

### Learning-rate schedules

Training usually works best if the learning rate (LR) starts large (to move fast) and shrinks over time (to settle). A **scheduler** does this. We support two: **cosine** annealing (smoothly decays the LR to near zero over `epochs`) and **step** decay (multiplies the LR by `lr_gamma` every `lr_step_size` epochs). The provided `make_scheduler(optimizer, cfg)` builds the right one (or returns `None` when `cfg.scheduler == "none"`).

The scheduler steps **once per epoch**, after the train and validation passes. Record the LR you actually trained with: read it from the optimizer **before** stepping the scheduler, so the first entry in your `lr` history is the base LR and the history has exactly `epochs` entries. (This order is checked, so follow it.)

### GPU best practices

A GPU only helps if you keep it fed and don't make it wait. Even though grading runs on CPU, write the loop so it would benefit from a GPU. Each habit below addresses one part of that:

- **Move tensors to the device.** A GPU can only operate on data in its own memory. `tensor.to(device)` returns a copy on the target device (a no-op on CPU); move the model once at setup and every batch each step. `non_blocking=True` lets the CPU→GPU copy run asynchronously so the CPU can launch the next op instead of stalling — but this only overlaps when the source is in pinned memory (see below).
- **Clear gradients.** PyTorch *accumulates* gradients (each `backward()` adds into `.grad`), so clear them every step. `optimizer.zero_grad(set_to_none=True)` resets each `.grad` to `None` rather than writing a zero-tensor — one less kernel per parameter and slightly less memory.
- **Disable autograd for eval.** The validation pass never calls `backward()`, so wrap it in `torch.no_grad()`: PyTorch then skips recording operations and storing the intermediates backprop would need, saving time and memory. (This is separate from `model.eval()`, which only changes BatchNorm/Dropout — you want both.)
- **Extract scalars before accumulating.** A live loss tensor still references its whole computation graph. Accumulating it (`total += loss`) keeps every batch's graph alive for the epoch; call `.item()` first to copy out a plain Python float, detached from the graph, so the graph can be freed.

The prompt's tests check that some of these are present, but cannot verify all of them are used correctly — see the note at the end.

### Feeding the GPU: the DataLoader

A `DataLoader` wraps a dataset and yields it one **batch** at a time. You construct the train and val loaders yourself in `scripts/train_cnn.py`, reading the settings off your `TrainConfig`. Four arguments matter here; the first two exist to keep a GPU busy:

- **`num_workers`** — how many subprocesses load and preprocess data in parallel. With `0` (the default) data is loaded in the main process, so the GPU idles while each batch is read and transformed. With `>0`, workers prepare upcoming batches while the GPU works on the current one. We leave the default at `0`: this exercise assumes most students run on CPU, where the dataset is small and already in memory, so worker subprocesses tend to cost more in spawn/IPC overhead than they save. If you have a GPU, raising this can help keep it fed.
- **`pin_memory`** — whether to load each batch into *page-locked* CPU memory. This makes the CPU→GPU copy faster and is what lets `.to(device, non_blocking=True)` actually overlap the transfer with computation. It only helps when transferring to a GPU.
- **`generator`** — for the train loader (`shuffle=True`), pass a *local* `torch.Generator` seeded from `cfg.seed`. Shuffling through a local generator makes the batch order reproducible without coupling to or disturbing the global RNG. The val loader does not shuffle, so it needs no generator.
- **`worker_init_fn`** — when `num_workers > 0`, each worker is a separate process with its own RNG; pass the provided `_worker_init_fn` (from `cnns.data`) so per-worker augmentation stays reproducible. Pass `None` when `num_workers == 0`.

Together the first two form a pipeline: workers prepare batches into pinned memory and `non_blocking=True` copies each to the GPU asynchronously, so the GPU computes on one batch while the next is already on its way. The last two are what make a run **reproducible** — the same `cfg.seed` yields the same batch order and the same augmentation, every time.

## What to Implement

### `src/cnns/models/blocks.py` — `ConvBlock`

- `__init__(self, in_channels, out_channels, *, norm=True, activation="relu")`: register `self.conv` (a 3×3 `nn.Conv2d` with `padding=1` and `bias=not norm`), `self.norm` (`nn.BatchNorm2d(out_channels)` if `norm` else `nn.Identity()`), and `self.act` (call the provided `make_activation(activation)`).
- `forward(self, x)`: apply conv, then norm, then activation, and return the result.

### `src/cnns/models/convnet.py` — `ConvNet`, `init_weights`, `TinyCNN`

- `init_weights(module)`: the recipe above.
- `ConvNet.__init__`: build the stem (one block, `in_channels → stem_channels`), the stages (each a `nn.Sequential` of blocks; the first block of a stage changes the width, the rest keep it), a single `MaxPool2d(2)` applied between stages, the `AdaptiveAvgPool2d(1)`, and the `nn.Linear` head. Then call `self.apply(init_weights)`. (`embed` is provided — your `forward` should call it.)
- `ConvNet.forward`: return the logits (apply the head to `embed(x)`).
- `TinyCNN.__init__`: call `super().__init__` with the stage spec `[(8, 1), (16, 1), (32, 1)]` and `stem_channels=8`.

### `src/cnns/train.py` — `run_epoch`, `train`

- `run_epoch(model, loader, loss_fn, optimizer, device)`: run one pass. When `optimizer` is given, do a training step per batch (`zero_grad → forward → loss → backward → step`); when `optimizer is None`, run an evaluation pass under `no_grad()` with no parameter update. Accumulate loss and accuracy and return `{"loss": float, "acc": float}` as plain Python floats.
- `train(model, train_loader, eval_loaders, optimizer, loss_fn, cfg, run_dir, tag)`: `eval_loaders` is a `dict[str, DataLoader]` with a required `"val"` key. Build the scheduler with `make_scheduler`; for each epoch, log the LR (before stepping), run the train pass, then an evaluation pass over each loader in `eval_loaders` (writing `{name}_loss`/`{name}_acc` to the history), step the scheduler (if any), append the epoch's scalars to `metrics.json` (via `append_metrics`), save `last.pt` every epoch and `results/models/<tag>.pt` whenever the `"val"` loss improves (via `save_bundle`). Return the metrics history dict.

### `scripts/train_cnn.py` — wiring

Fill in the argparse arguments and the glue that builds a `TrainConfig` from them, seeds everything (`seed_everything`), builds the model from the config, wraps `CIFARSubset` splits in `DataLoader`s you construct yourself (with the four arguments above), builds the `SGD` optimizer and `CrossEntropyLoss`, calls `init_run`, and runs `train` (passing the validation loader as the eval-set dict `{"val": val_loader}`).

Add one CLI flag per `TrainConfig` field, matching its default exactly — the Makefile targets below rely on these defaults whenever a flag is not passed, so a mismatch means a demo fails to run even if your training logic is correct:

- `--seed` (int, default `0`)
- `--epochs` (int, default `10`)
- `--batch-size` (int, default `128`)
- `--num-workers` (int, default `0`)
- `--pin-memory` / `--no-pin-memory` (bool, default `True`)
- `--model` (str: `tiny`, `deep`, or `residual`; default `"tiny"`)
- `--depth` (int, default `1`; blocks per stage, used by `deep`/`residual` in later tasks)
- `--norm` / `--no-norm` (bool, default `True`)
- `--activation` (str: `relu`, `tanh`, or `sigmoid`; default `"relu"`)
- `--lr` (float, default `0.1`)
- `--momentum` (float, default `0.9`)
- `--weight-decay` (float, default `5e-4`)
- `--scheduler` (str: `none`, `cosine`, or `step`; default `"none"`)
- `--lr-step-size` (int, default `10`; StepLR only)
- `--lr-gamma` (float, default `0.1`; StepLR only)
- `--tag` (str, default `None` — names `results/models/<tag>.pt`; when omitted, defaults to the config hash)

## The learning-rate range test

Before you train, you need a good **base** learning rate — the one the cosine schedule anneals down from. Guessing wastes runs: too small and training crawls, too large and it diverges. The **LR range test** (Leslie Smith) finds the usable band cheaply, in a few hundred batches rather than a full training run.

The test (`scripts/lr_sweep.py`, provided — you do not modify it) trains a *fresh* `TinyCNN` for a couple hundred batches while **exponentially increasing** the learning rate every batch, from a tiny value up to a large one. After each batch it records the current LR and an EMA-smoothed loss, and it stops early if the loss explodes. The result is a loss-vs-LR curve, saved to `results/figures/lr-sweep.json`.

Reading the curve tells you the band:

- At very small LRs the loss barely moves — the steps are too tiny to make progress.
- As the LR grows into the useful range the loss falls steadily; this is the band you want to train in.
- Past some point the loss turns and shoots up — the LR is now too large and training diverges.

A good base LR sits **just below** the point of steepest descent / minimum loss (roughly the minimum-loss LR divided by ~10, up to that LR), safely inside the falling region and clear of the divergence. The script prints this suggested range when it finishes. You then feed that base LR to `train-tiny-cos`, whose cosine schedule decays it toward zero over the run: **find the LR, then schedule it.**

You will read this curve off `results/figures/fig-b-lrsweep.png` to fill in `b_lr_observations` and `b_usable_lr_band_upper` in `answers.py`.

## Running the demos

- `make train-tiny-cos` trains `TinyCNN` on the CIFAR subset with a cosine schedule and saves it as `tiny-cos`. (Run `make data` first if you have not already.)
- `make train-tiny-step` trains the same `TinyCNN` with a step schedule instead, saved as `tiny-step`, so you can compare the two `lr` histories.
- `make lr-sweep` runs the learning-rate range test (provided) and saves the loss-vs-LR data.
- `make fig-b` draws the training curves (`results/figures/fig-b.png`) from the latest run.
- `make fig-b-lrsweep` draws the LR-range-test plot (`results/figures/fig-b-lrsweep.png`) from the sweep data.
- `make fig-b-schedule` overlays the cosine and step `lr` histories (`results/figures/fig-b-schedule.png`).
- `make demo-b` runs all of the above (`train-tiny-cos`, `train-tiny-step`, `lr-sweep`, then `fig-b`, `fig-b-lrsweep`, and `fig-b-schedule`).

After running, record your observations in `answers.py`:
- `b_lr_observations` and `b_usable_lr_band_upper` — readings of the LR range test.
- `b_train_observations` and `b_best_epoch_is_before_last` — readings of the training curves.
- `b_schedule_observations` — readings of the `lr` history (how cosine vs step behaves).

## Deliverables

- Implement `ConvBlock`, `ConvNet`, `init_weights`, `TinyCNN`, `run_epoch`, `train`, and the `train_cnn.py` wiring.
- Run `make test-b` and confirm the tests pass.
- Run `make demo-b`, then fill in the Task B answers in `answers.py`.
- Run `make submit-b` to generate `submission.json` and upload it on the course webpage.
