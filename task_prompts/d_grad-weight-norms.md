# Task D — Per-Layer Gradient and Weight Norms

In this task you instrument the training loop to record, **for each layer**, how large its gradients and weights are, and how big a step the optimizer takes. You then build a deep network and watch its early-layer gradients shrink toward zero — the **vanishing-gradient** problem. This sets up Task E, where residual connections fix it.

## Background

### Gradient norms diagnose training health

During backpropagation, each parameter `W` gets a gradient `∂L/∂W` — the direction and size of the change that would most reduce the loss. The **norm** of that gradient (its overall magnitude, `W.grad.norm()`) tells you how strong a learning signal the layer is receiving. If a layer's gradient norm is tiny, that layer is barely learning.

### Vanishing gradients

In a deep network, backpropagation multiplies many small numbers together as the gradient flows from the output back toward the input. With enough layers — especially without normalization, and with **saturating** activations like `tanh` or `sigmoid` whose slopes are near zero over much of their range — these products shrink toward zero. The result: **early layers receive far smaller gradients than late layers**, so they hardly train at all. This is the vanishing-gradient problem. BatchNorm is one fix (it keeps activations well-scaled); residual connections (Task E) are another.

### Two more diagnostics

- **Weight norm** (`W.norm()`): the overall size of a layer's weights. Useful for spotting weights that blow up or collapse.
- **Update-to-weight ratio** (`‖ΔW‖ / ‖W‖`): how big the optimizer's step was relative to the weights themselves. A healthy layer sits around `1e-3`; much larger means unstable training, much smaller means a stalled layer.

### How to compute them, and where in the loop

You iterate over `model.named_parameters()`, which yields `(name, parameter)` pairs with names like `stem.conv.weight` and `stages.0.0.conv.weight`. For each parameter:
- **gradient norm:** read `p.grad.norm()` **after** `loss.backward()` (the gradient only exists then) and **before** the gradients are cleared.
- **weight norm:** read `p.detach().norm()`.
- **update ratio:** save a copy of `p` **before** `optimizer.step()`, then after the step compute `(p - p_before).norm() / p_before.norm()`.

Use `.detach()` and `.item()` so these measurements do not interfere with training or keep the computation graph alive. Average each metric over the epoch's batches, giving one number per parameter per epoch, stored in `metrics.json` under a `per_layer` section keyed by the parameter name.

Tracking is **opt-in** (it adds work every batch) and happens **only in the training pass** (the validation pass has no gradients and takes no step).

## What to Implement

### `src/cnns/models/convnet.py` — `DeepCNN`

Add the `DeepCNN` preset: a `ConvNet` with stage spec `[(16, depth), (32, depth), (64, depth)]`, i.e. `depth` blocks per stage. The extra depth is what makes the vanishing-gradient effect visible.

### `src/cnns/train.py` — extend `run_epoch`

Add a keyword-only argument `track: Sequence[str] = ()` — a subset of `{"grad_norm", "weight_norm", "update_ratio"}`. When `track` is empty (the default), behave exactly as in Task B. When it is non-empty and an optimizer is present, compute the requested per-parameter metrics each batch as described above, average them over the epoch, and return them under a `"per_layer"` key: `{parameter_name: {metric_name: value}}` with plain-float values. Do not track during the evaluation pass.

### `src/cnns/train.py` — extend `train`

Build the `track` tuple from the config flags and pass it to the **training** `run_epoch` call. Append the returned `per_layer` values into `metrics.json` (the provided `append_metrics` already nests them correctly).

### `src/cnns/config.py` — new fields

Add `track_grad_norms: bool = False`, `track_weight_norms: bool = False`, `track_update_ratios: bool = False`.

### `scripts/train_cnn.py` — flags

Add three store-true flags, each defaulting to `False` (matching the config fields above): `--track-grad-norms`, `--track-weight-norms`, `--track-update-ratios`. Also add a `deep` option to the model builder (`--model deep`, using the existing `--depth` flag from Task B for blocks per stage).

## Running the demo

`make deep-vanishing` trains a deep, unnormalized network with a saturating activation and gradient-norm tracking on. Look at the `per_layer` gradient norms in the run's `metrics.json`: the early-stage layers have gradient norms **orders of magnitude smaller** than the late-stage layers — the vanishing-gradient signature.

`make fig-d` draws a heatmap of each tracked metric (gradient norm, weight norm, update ratio) over (epoch, layer) from the latest run (`results/figures/fig-d.png`). `make demo-d` runs both steps (`deep-vanishing`, then `fig-d`).

After running, record your observations in `answers.py`:
- `d_grad_observations` — true/false readings (e.g. whether early layers have smaller gradient norms, whether removing BatchNorm worsens the effect).
- `d_smallest_grad_region` — where the gradient is smallest (`"early"`, `"middle"`, or `"late"`).

## Deliverables

- Implement `DeepCNN`, the `run_epoch` tracking branch, the `train` wiring, the three config fields, and the three CLI flags.
- Run `make test-d` and confirm the tests pass.
- Run `make demo-d`, then fill in the Task D answers in `answers.py`.
- Run `make submit-d` to generate `submission.json` and upload it on the course webpage.
