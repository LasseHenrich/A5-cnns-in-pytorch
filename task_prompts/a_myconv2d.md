# Task A — MyConv2d

In this task you implement a 2D convolution layer from scratch in PyTorch, then measure how fast it runs compared to PyTorch's built-in version. This is the first building block of the assignment and introduces three ideas you will use repeatedly: what a convolution computes, how PyTorch's autograd gives you the backward pass for free, and how to measure inference speed honestly.

## Background

### What a convolution layer computes

A convolutional layer slides a small window — a **filter** (also called a **kernel**) — across an image and computes a weighted sum at each position. One filter is a small stack of weights of shape `[in_channels, K, K]`: it covers every input channel over a `K × K` spatial patch. A layer has `out_channels` such filters, so its full weight tensor has shape `[out_channels, in_channels, K, K]`.

For an input `x` of shape `[B, in_channels, H, W]` (batch, channels, height, width), the output value at batch `b`, output channel `oc`, position `(i, j)` is:

```
out[b, oc, i, j] = bias[oc] + Σ_ic Σ_ki Σ_kj  x_pad[b, ic, i·S + ki, j·S + kj] · W[oc, ic, ki, kj]
```

where the sums run over input channels `ic` and the `K × K` kernel offsets `(ki, kj)`, `S` is the **stride** (how far the window moves each step), and `x_pad` is `x` with `padding` zeros added on every side. The output spatial size is:

```
H_out = (H + 2·padding − K) // stride + 1      (same formula for W_out)
```

```
 input (padded)              one output pixel
 ┌───────────────┐           is the sum of the
 │ . . . . . . . │           K×K window times
 │ . ┌─────┐ . . │  ─────►    the filter weights,
 │ . │ K×K │ . . │            over all input
 │ . └─────┘ . . │            channels, plus bias.
 │ . . . . . . . │
 └───────────────┘
```

**Important:** PyTorch's `nn.Conv2d` does **cross-correlation**, not the textbook "flip-the-kernel" convolution. Cross-correlation is the formula above — no kernel flip. Implement cross-correlation so your layer matches `nn.Conv2d` exactly.

### Autograd gives you backward for free

You only implement the **forward** pass. As long as you build it out of differentiable PyTorch operations (multiplication, addition, reshaping, matrix multiply, `unfold`, …), PyTorch's **autograd** records the operations and can compute all the gradients automatically when you call `.backward()`. You never write the backward pass by hand. Conceptually, backward computes the gradient of the loss with respect to the layer's input and its weights — but autograd does this for you.

### torch.compile

`torch.compile(module)` returns an optimized version of a module. The **first** call is slow because it traces and compiles the computation graph; subsequent calls run faster. This is why timing must discard the first few "warmup" calls.

### Measuring speed honestly

Timing on a computer is noisy. To get a fair measurement we: pin PyTorch to a single thread (`torch.set_num_threads(1)`) so results don't depend on core count; run a few **warmup** passes and throw them away (so compilation and cache effects don't pollute the numbers); then time many passes and summarize them. We report two summaries per variant: the **mean** (the average, paired with its **standard deviation** to show the spread) and the **median** (the middle value). The median is more robust to occasional slow passes — a single hiccup (e.g. the OS scheduling something else) inflates the mean but barely moves the median — so comparing the two tells you how skewed the measurements are. Crucially, there is no absolute speed target — every machine is different — so any requirement is expressed **relative to a baseline measured on your own machine**.

## What to Implement

All your work is in `src/cnns/myconv2d.py`. The constructor `MyConv2d.__init__` is already written for you (it registers the `weight` and `bias` parameters); you fill in two regions marked with `### BEGIN SOLUTION` / `### END SOLUTION`.

### `MyConv2d.forward(self, x)`

- **Input:** a tensor `x` of shape `[B, in_channels, H, W]`.
- **Returns:** the cross-correlation output of shape `[B, out_channels, H_out, W_out]`, using `self.weight`, `self.bias` (which is `None` when the layer was built with `bias=False`), `self.stride`, and `self.padding`.
- Match `nn.Conv2d` semantics exactly: cross-correlation (no kernel flip), the output-size formula above, bias added per output channel.
- **Scope:** handle `stride`, `padding`, and `bias`. You do **not** need to handle `groups`, `dilation`, or non-square kernels.

**Constraints:**
- Build the forward pass only from **differentiable** PyTorch operations so autograd supplies the backward pass.
- You may **not** call a built-in convolution — `torch.nn.functional.conv2d`, `nn.Conv2d`, `torch.conv2d`, or any alias. The whole point is to implement it yourself, and this is checked automatically.
- **Efficiency matters and is graded.** A correct solution that loops in Python over every output pixel will be far too slow. Think about how to turn the sliding window into a single matrix multiply: the operation that extracts all the sliding `K × K` patches at once is **im2col**, available in PyTorch as `torch.nn.functional.unfold`. Combined with a reshape of the weights and a matrix multiply, this gives a fast, fully vectorized forward. (You are allowed small loops over the `K × K` kernel offsets if you prefer, but not a loop over every spatial position.)

### `compile_module(module)`

Return a `torch.compile`-d version of the given module. This is a one-liner that introduces the `torch.compile` API.

## Running the timing demo

`make demo-a` runs `scripts/myconv2d_timing.py`, which times four variants on identical inputs and weights — your `MyConv2d`, a compiled `MyConv2d`, PyTorch's `nn.Conv2d`, and a compiled `nn.Conv2d` — and prints a table of median, mean, and std times. Run it and look at the numbers. You are **not** expected to beat the native `nn.Conv2d`; the goal is to see how much a from-scratch implementation gives up, and what `torch.compile` buys.

`make fig-a` turns that data into a grouped bar chart (`results/figures/fig-a.png`): a **Mean** cluster (with std error bars) next to a **Median** cluster, with one color per variant in both clusters. Comparing a variant's mean bar to its median bar shows how skewed its timings were. (`make demo-a` runs this figure step automatically after the timing script, so you only need `make fig-a` separately to redraw the chart from existing data.)

After running it, record your observations in `answers.py`:
- `a_observations` — a dictionary of true/false readings of the timing table (for example, whether compiling your `MyConv2d` speeds it up, and whether `torch.compile` makes it fully match native speed).
- `a_fastest_variant` — which of the four variants was fastest.

Because these are read off your own machine's timing, the questions are about the qualitative ordering, not exact numbers.

## Deliverables

- Implement `forward` and `compile_module` in `src/cnns/myconv2d.py`.
- Run `make test-a` and confirm the tests pass.
- Run `make demo-a`, then fill in `a_observations` and `a_fastest_variant` in `answers.py`.
- Run `make submit-a` to generate `submission.json` and upload it on the course webpage.
