# Task G — Transfer Learning (Frozen Linear Probe: Pretrained vs Random Features)

In this task you reuse a network that was pretrained on ImageNet — a large, general image dataset — and adapt it to a new, smaller task: classifying **EuroSAT** satellite imagery. You do this with a **frozen-backbone linear probe**: freeze the network, run it once to extract features, and train only a new linear classifier on those fixed features. To see what the pretraining actually bought, you run the *same* probe twice — once on the **pretrained** backbone and once on a **random** (untrained) backbone as a baseline. Because EuroSAT is a *domain shift* from ImageNet, this is a clean measurement of how well general features transfer. The whole task runs the backbone only to cache features and never trains it, so it stays fast even on a CPU. Both probes reuse the Task B `train` loop; you write no new training loop.

## Background

### What transfer learning is

Training a deep network from scratch needs a lot of data and compute. Transfer learning instead **reuses the features** a network already learned on a big dataset (here, ImageNet) and adapts them to a new task. A pretrained ResNet18 has already learned general visual features — edges, textures, shapes — in its early layers; those transfer to many tasks.

### The frozen linear probe

A **frozen-backbone linear probe** freezes the whole pretrained network and trains only a new linear classifier on top of its fixed output features. It is cheap and fast — the features can't adapt to the new task, but you're only asking whether the *existing* features are already good enough to separate the new classes with a linear boundary. This "linear probe accuracy" is the standard way representation-learning research measures how good a set of features is.

### The random-feature baseline

How much of the probe's accuracy comes from **ImageNet pretraining**, and how much from just having a deep architecture plus a trained linear head? To find out you run the identical probe on a **random** (untrained) ResNet18 — same architecture, weights never trained. Its features never saw ImageNet, so whatever accuracy it reaches is the control. The **pretrained-minus-random gap** is what the pretraining actually bought. (Random conv features are not worthless — they still beat chance — but they should fall well short of pretrained features.)

### Embeddings and caching

The **embedding** is the network's learned representation of an image — the penultimate vector, just before the final classifier (512-dim for ResNet18). Because the backbone is frozen, its embedding for a given image is **always the same**. That means you can run the expensive backbone **once**, cache the embeddings, and then train the linear head on those cached vectors — no backbone forward per epoch. This is the core efficiency idea of frozen transfer, and it is what keeps this task tractable on CPU. Caching is valid *only* because the backbone is frozen: if it were training, its embeddings would change every epoch and the cache would be stale.

### Domain shift — why EuroSAT

EuroSAT is satellite imagery, which is **out-of-distribution** for ImageNet (photos of objects, animals, scenes). The pretrained features transfer only *partly* — but even partial transfer is far better than random features, which is exactly the gap this task measures. That contrast is why EuroSAT was chosen: on an in-distribution dataset the pretrained probe would be near-perfect and the story less interesting.

### The 64→224 upscale

ResNet18 expects ImageNet-scale inputs, so the 64×64 EuroSAT tiles are upscaled to 224×224 (and normalized with ImageNet statistics) by the provided transform. Both probes use the same transform.

## What to Implement

Two functions in `src/cnns/transfer.py`. Both reuse provided infrastructure (`load_pretrained_resnet18`, `load_random_resnet18`, the Task B `train` loop, `make_loader`). The two backbone loaders are **provided** — `load_pretrained_resnet18(num_classes=None)` and `load_random_resnet18(num_classes=None)` each return a 512-dim backbone (`fc → Identity`) for caching.

### `cache_embeddings(embedder, loader, device) -> (embeddings, labels)`

Run the frozen `embedder` over `loader` **once** in `eval()` mode under `torch.no_grad()`. Concatenate the penultimate embeddings (`[N, 512]`) and labels (`[N]`) and return them. The embeddings must be **detached** — they are fixed inputs to the head, not part of any autograd graph.

### `train_linear_head(train_emb, train_labels, val_emb, val_labels, cfg, run_dir, tag) -> (head, history)`

Wrap the cached `(embeddings, labels)` in a `TensorDataset` and a loader (`make_loader`), build an `nn.Linear(D, num_classes)` head and an SGD optimizer from `cfg`, and **call the Task B `train`**. The backbone is not in this loop at all — only its cached outputs — which is why it is fast. The same function serves both the pretrained and the random probe; only the cached features differ.

### Config / CLI — nothing new

No new `TrainConfig` fields. The `dataset="eurosat-subset"` value already exists, and the backbone is passed in as a module. The provided `transfer_demo.py` builds the configs for both runs.

## Running the demo

`make data-eurosat` downloads and builds the EuroSAT subset (needs internet once; the ResNet18 ImageNet weights also download once and are cached). Then `make transfer-demo` (also `make demo-g`) runs two configurations and reports best validation accuracy for each:

1. **Pretrained probe** — cache pretrained-backbone embeddings, then train the linear head.
2. **Random probe** — the same, on a random (untrained) backbone.

You should see the pretrained-features probe beat the random-features baseline by a wide margin (feature transfer under domain shift), while both train fast per epoch (cached embeddings, no backbone forward).

`make fig-g` overlays the validation accuracy/loss curves of the two probe runs (`results/figures/fig-g.png`), located by their run tags (`transfer-pretrained`, `transfer-random`). `make demo-g` runs both steps (`transfer-demo`, then `fig-g`).

After running, record your observations in `answers.py`:

- `g_transfer_observations` — true/false readings (e.g. whether the pretrained-features probe beats the random-features baseline, whether the random-features probe still beats chance, whether caching changes the probe's accuracy, whether the probe trains fast with no backbone forward per epoch).
- `g_better_feature_source` — `"pretrained"` or `"random"`.

## Deliverables

- Implement `cache_embeddings` and `train_linear_head`.
- Run `make test-g` and confirm the tests pass.
- Run `make data-eurosat`, then `make demo-g`, then fill in the Task G answers in `answers.py`.
- Run `make submit-g` to generate `submission.json` and upload it on the course webpage.
