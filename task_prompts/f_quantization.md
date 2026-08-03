# Task F — Static Post-Training Quantization

In this task you take the trained float CNN from Task B and **quantize** it to int8 — representing its weights and activations with 8-bit integers instead of 32-bit floats. Quantization makes a model roughly 4× smaller on disk and, on supported CPUs, faster to run, at the cost of a small drop in accuracy. The whole quantization pipeline is provided except for its one real concept: the **calibration loop**, which you write. No training happens in this task.

## Background

### What quantization is

A trained model stores weights as float32 and computes activations in float32. Quantization maps those values onto a small set of **int8** levels (256 of them) using a `scale` and `zero_point` that translate between the integer grid and the real numbers. The payoff: ~4× smaller weights, and integer arithmetic that is faster than float on CPUs with an int8 backend.

### Three flavors, and which this is

- **Dynamic PTQ** quantizes weights ahead of time but activations on the fly during inference.
- **Static PTQ** (this task) quantizes *both* weights and activations ahead of time. Because activations are quantized in advance, it must know their numeric ranges before inference — which is why it needs a calibration step.
- **Quantization-aware training (QAT)** simulates quantization *during* training so the model adapts to it.

### The static-PTQ workflow

The provided pipeline runs six steps; you should understand each even though you only write step 5:

1. **Mark the boundary.** A `QuantStub` converts the incoming float tensor to int8 at the network's entry; a `DeQuantStub` converts the final tensor back to float. (Provided as `QuantizableConvNet`.)
2. **Set a qconfig** — picks the int8 observer and scheme.
3. **Fuse** each Conv→BatchNorm→ReLU triple into a single op (provided as `fuse_convnet`). Fusion folds BatchNorm into the convolution and is what makes the int8 conv fast and accurate; it must happen in `eval()` mode.
4. **`prepare`** — inserts *observers* that watch activations and record their min/max.
5. **Calibrate** — *you write this*: run representative data through the prepared model so the observers see realistic activation ranges.
6. **`convert`** — swaps the float ops for int8 ops using the observed ranges.

### What calibration does, and why

`prepare` has placed observers in the model, but they start out empty. Calibration **feeds data forward** so the observers record the actual range of activations the network produces. Without representative data, the int8 activation ranges would be wrong and accuracy would collapse. Calibration uses **unlabeled** data — no loss, no backward pass — in `eval()` mode under `torch.no_grad()`: it *observes*, it does not train. This is the conceptual heart of static PTQ: weights have known values, but activation ranges must be *measured*.

### Per-tensor vs per-channel weight quantization

int8 needs a `scale` mapping floats to 256 levels. **Per-tensor** uses one scale for an entire weight tensor; **per-channel** uses one scale per output filter, so a single wide-ranging filter can't force a coarse scale onto all the others. Per-channel is the modern default and on large models usually recovers more accuracy at negligible cost — which is exactly why the per-channel (`"x86"`) qconfig differs from the per-tensor (`"qnnpack"`) one. On a model as small as this one, though, the two schemes differ by less than run-to-run noise, so don't be surprised if per-tensor edges ahead in your bars. The demo compares both; your `calibrate` is identical for each.

### Why a plain model

A residual block's `out = act(conv(x) + shortcut(x))` contains a tensor add, which a bare `+` hides from the quantizer. Making it quant-aware needs extra machinery, so Task F quantizes a **plain** `ConvNet` (the `tiny-cos.pt` from Task B), whose blocks are just fusable Conv→BN→ReLU. That shows the speed-up and accuracy drop fully without dragging quantization into Task E.

## What to Implement

### `src/cnns/quantize.py` — `calibrate`

```python
def calibrate(prepared_model, loader, device, *, num_batches=10) -> None:
```

Set `prepared_model.eval()`, wrap the loop in `torch.no_grad()`, and push `num_batches` of inputs from `loader` through the model (`prepared_model(images.to(device))`). **Ignore the labels** — calibration only observes activations. Return nothing; the effect is the observers' recorded ranges. The `QuantizableConvNet` wrapper and `fuse_convnet` helper are provided in the same module; you do not modify them.

## Running the demo

`make quantize-demo` loads `results/models/tiny-cos.pt`, runs the full PTQ pipeline (calling your `calibrate`), and prints a table comparing **fp32**, **int8 per-tensor**, and **int8 per-channel** on top-1 accuracy, average single-thread inference latency, and on-disk size.

`make fig-f` draws the accuracy/size/latency comparison (`results/figures/fig-f.png`) from that table. `make demo-f` runs both steps (`quantize-demo`, then `fig-f`).

> **Prerequisite:** run `make data` and `make train-tiny-cos` first so `tiny-cos.pt` exists.

You should see int8 models clearly smaller than fp32 (roughly 2–4×; the ratio is lower for tiny models, whose non-weight buffers and per-channel scales add fixed overhead) with only a small accuracy change. Per-channel is *usually at least as accurate* as per-tensor on large models, but on this tiny CNN the difference is within noise, so either may come out ahead. Report what your bars show, not what the theory predicts. The **latency** column is hardware-dependent — int8 may or may not be faster than fp32 on your CPU, depending on its int8 backend — so read size and accuracy as the reliable signals.

After running, record your observations in `answers.py`:

- `f_quant_observations` — true/false readings (e.g. whether int8 reduces model size, whether quantization is lossless, whether calibration needs labels, whether calibration needs representative data, whether per-channel recovers more accuracy than per-tensor).
- `f_accuracy_change` — int8 (per-channel) vs fp32 accuracy: `"improved"`, `"slightly_lower"`, or `"much_lower"`.

Latency is observed only — it is not part of the answers, because whether int8 is faster depends on your hardware.

## Deliverables

- Implement `calibrate`.
- Run `make test-f` and confirm the tests pass.
- Run `make demo-f`, then fill in the Task F answers in `answers.py`.
- Run `make submit-f` to generate `submission.json` and upload it on the course webpage.
