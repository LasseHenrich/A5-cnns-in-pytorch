# Task E — Residual Connections, and Why They Need Normalization

This task is the payoff to Task D. There you built a deep network and watched its early-layer gradients vanish, then saw that **BatchNorm** tames the collapse. Here you add the one new architectural idea of the assignment — the **residual (skip) connection** — and run the gradient instrumentation again.

The tempting story is that a skip connection is a second, independent fix for vanishing gradients: add the input back and the gradient flows straight through. That story is *incomplete*, and the demo is built to show why. You will run the residual network **twice** — once with normalization off and once with it on — and discover that the skip connection **alone** does not rescue a deep saturating network. Skip connections and normalization are **partners**: the skip provides an additive gradient path, but normalization is what keeps that path from being throttled layer by layer. Modern ResNets ship with both for exactly this reason.

## Background

### The residual connection

A residual block computes `out = act(F(x) + x)`, where `F` is the usual Conv → Norm core. Instead of returning `act(F(x))` like `ConvBlock`, it **adds the input back** before the final activation. The extra `+ x` edge is the *skip connection* (or *shortcut*): it carries the input forward unchanged, alongside the transformed path.

### The additive gradient path — and its catch

In Task D you saw that backpropagation through a deep stack multiplies many Jacobian factors together, so the gradient shrinks toward zero by the time it reaches the early layers. A skip connection gives the gradient a *second, additive* path. Differentiate the block output with respect to its input:

```
d/dx  act(F(x) + x)  =  act'(F(x) + x) · (F'(x) + 1)
```

The `+ 1` inside the second factor is the skip: it adds a constant-1 route alongside `F'(x)`, so the term in parentheses never collapses to zero the way a plain `F'(x)` can. That is the additive highway everyone talks about.

**But look at the outer factor.** The whole product — highway included — is still multiplied by `act'(F(x) + x)`, the derivative of the block's final activation. With a **saturating** activation like sigmoid, `act'` is at most `0.25` everywhere. So each residual block still contributes a factor of at most `0.25`, and a stack of `2·depth` blocks still decays like `0.25^(2·depth)` — the exact vanishing wall from Task D. The skip fixed the *inner* term but the *outer* activation gate throttles the highway anyway.

A truly clean `+ 1` highway (activation applied *inside* `F`, so the identity path bypasses it entirely — the "pre-activation" ResNet ordering) would dodge that gate. We deliberately use the standard **post-activation** ordering here, both because it is the classic form and because a clean highway *without* normalization sends the forward pass exploding to NaN instead. The point of the task is precisely that the skip is not a standalone fix.

### What actually rescues the gradients: normalization

In this task you will confirm directly that **normalization**, not the skip, is what restores gradient flow: the *same* residual network vanishes with `--no-norm` and recovers once BatchNorm is switched on. BatchNorm fixes the vanishing here through two complementary mechanisms, one on each pass:

- **Forward pass — it keeps the activation off its flat regions.** BatchNorm standardizes each channel's pre-activations to roughly zero mean and unit variance across the batch. For a sigmoid, that keeps the inputs clustered near 0, where the slope is *largest* (`sigmoid'(0) = 0.25`), instead of drifting out to ±large values where the sigmoid saturates and its derivative collapses toward 0. Without normalization, a deep stack lets activations wander into the flat tails and the per-layer `act'` factor becomes far smaller than even `0.25`; normalization pins it near its maximum. So the multiplicative chain from Task D is built from the *biggest* factors the activation can offer rather than the smallest.
- **Backward pass — it re-normalizes the gradient's scale.** The BatchNorm backward pass divides the incoming gradient by the same batch standard deviation `σ` it used to scale the forward activations (and subtracts the batch-mean component). That rescaling re-normalizes the gradient's magnitude at *every* block, so instead of each layer multiplying the gradient by some sub-1 factor that compounds to zero over depth, the scale is reset layer by layer. The `0.25^(2·depth)` decay is interrupted at each block rather than allowed to run the whole depth of the network.

Together these break the multiplicative collapse: the forward mechanism makes each factor as large as the activation permits, and the backward mechanism stops the surviving factors from compounding. That is why a plain deep network *with* BatchNorm (Task D) already recovers, and why the residual network needs BatchNorm on to recover here.

### The dilemma — when do residual connections actually help?

Be honest about what this demo shows and what it does not. At the depth used here (6 blocks per stage), **BatchNorm alone fixes the vanishing gradients** — a plain deep network with BatchNorm on recovers essentially as well as the residual one, and the residual net with BatchNorm *off* still vanishes. So this experiment cannot isolate a unique benefit of the skip connection: normalization is doing the work, and the skip is along for the ride. The reframed lesson — skips and normalization are partners — is deliberately narrow for this reason.

So when *do* residual connections earn their keep? Their real payoff appears in a regime this assignment does not reach: **very deep** networks (ResNet-50/101/152, hundreds of layers). There, even with BatchNorm, plain stacks hit the **degradation problem** — adding more layers makes *training* accuracy get *worse*, and not from overfitting. The optimizer simply struggles to learn near-identity mappings through many nonlinear layers, so the extra depth becomes a liability. The skip connection fixes this by making the identity map the block's *default*: each block starts close to passing its input straight through and only has to learn a small residual correction on top. That keeps networks optimizable at depths where a plain stack — BatchNorm or not — would fail to train. That benefit is about **trainability/optimization at extreme depth**, which is distinct from the raw gradient-magnitude preservation you are measuring at depth 6.

The honest summary: at depth 6 with a saturating activation, normalization is the fix and the skip does not add a measurable gradient-flow benefit; residual connections become indispensable much deeper, where they let networks train that would otherwise degrade. This assignment demonstrates the first fact and asks you to take the second on the literature's authority.

### Matched vs projection shortcut

The add `F(x) + x` only works when `F(x)` and `x` have the same shape.

- **Matched channels** (`in_channels == out_channels`): the shortcut is a literal `nn.Identity()` — `x` is added unchanged.
- **Changed channels** (the first block of a stage, where the width grows): `x` has the wrong number of channels, so the shortcut is a **1×1 convolution** (plus norm) that projects `x` to the output width. The 1×1 conv is the cheapest way to fix the channel count for the addition.

Provide a `self.shortcut` submodule that is `nn.Identity()` in the matched case and the 1×1 projection otherwise, so `forward` can call `self.shortcut(x)` uniformly.

### Ordering

The add happens **before** the final activation: `act(norm(conv(x)) + shortcut(x))`, the standard post-activation ResNet ordering. Keep everything else identical to `ConvBlock`. The `+ shortcut(x)` edge is the only *structural* difference from a `ConvBlock`; whether that edge helps, and how much, depends on the rest of the recipe — which is the whole lesson of the two-run comparison below.

### Aside — the zero-init trick we are *not* using

There is a well-known accelerator for very deep ResNets: initialize each block's BatchNorm weight (γ) to **0** instead of 1. With our Conv → Norm → Act ordering, a zero γ makes the conv branch output 0 at initialization, so the block starts as `act(0 + shortcut(x))` — a near-identity map. A network of identity maps passes signal and gradients straight through from the very first step. We deliberately leave this **off** (γ keeps its standard init of 1) so that the only thing changing between this task's two runs is the presence of normalization, not the initialization scheme. (Turn the trick on only if you later want to teach init-based stabilization as its own topic.)

## What to Implement

### `src/cnns/models/blocks.py` — `ResidualBlock`

Same `__init__` signature as `ConvBlock` (`in_channels`, `out_channels`, keyword-only `norm=True`, `activation="relu"`). Register the same `self.conv` (3×3, `padding=1`, `bias=not norm`), `self.norm` (`BatchNorm2d` if `norm` else `Identity`), and `self.act`. Additionally register `self.shortcut`: `nn.Identity()` when `in_channels == out_channels`, otherwise a 1×1 conv (plus norm) projecting to `out_channels`. Implement `forward` as `act(norm(conv(x)) + shortcut(x))`.

### `src/cnns/models/convnet.py` — `ResidualCNN`

Add the `ResidualCNN` preset: a thin `ConvNet` subclass with the **same** stage spec as `DeepCNN` — `[(8, depth), (16, depth), (32, depth)]`, `stem_channels=8` — passing `block=ResidualBlock`. Only the block type differs from `DeepCNN`; that is what makes the D↔E comparison clean.

### Config / CLI — nothing new

A residual run is just `--model residual` (already a valid `--model` value). The two runs in this task differ only by the `--no-norm` flag (BatchNorm off vs on) at the same `--depth` and `--activation`. No new config fields, no new flags.

## Running the demo

The task runs the residual network **twice**, changing only whether normalization is on:

- `make residual-nonorm` trains `ResidualCNN` with the **same** settings as Task D's `deep-vanishing` run — same explicit `--depth` (required; the config default is 1, which would build a 1-block-per-stage net and show nothing), `--no-norm`, the same saturating activation, a constant learning rate, and gradient tracking on — tagged `residual-nonorm`. This is the *skip alone* run.
- `make residual-fix` trains the **same** `ResidualCNN` but with BatchNorm **on** (drop `--no-norm`), everything else identical — tagged `residual-fix`. This is the *skip + normalization* run.

Compare the `per_layer` gradient norms across three runs: Task D's `deep-vanishing` (plain, no norm), `residual-nonorm` (skip, no norm), and `residual-fix` (skip + norm).

- `residual-nonorm` still shows the early-layer gradient collapse — the skip connection **alone** does not overcome the saturating activation.
- `residual-fix` shows healthy early-layer gradients — adding normalization is what restores the flow.

`make fig-e` draws a heatmap of each tracked metric (gradient norm, weight norm, update ratio) over (epoch, layer) for the `residual-fix` run (`results/figures/fig-e.png`); pass `RUN=results/runs/<residual-nonorm>` to render the skip-alone run's heatmap instead, so you can see the collapse-vs-recovery contrast side by side. `make demo-e` runs the full sequence (`deep-vanishing`, `residual-nonorm`, `residual-fix`, then `fig-e`).

After running, record your observations in `answers.py`:

- `e_residual_observations` — true/false readings comparing the three runs (e.g. whether the skip connection *alone* restores early-layer gradients, whether adding normalization restores them, which factor is doing the work).
- `e_region_most_helped` — which region benefits most when normalization is added to the residual net (`"early"`, `"middle"`, or `"late"`).

## Deliverables

- Implement `ResidualBlock` (`__init__` and `forward`) and the `ResidualCNN` preset.
- Run `make test-e` and confirm the tests pass.
- Run `make demo-e`, compare the two residual gradient profiles against Task D's, then fill in the Task E answers in `answers.py`.
- Run `make submit-e` to generate `submission.json` and upload it on the course webpage.
