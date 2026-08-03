# Task H — Feature Visualization

This is the interpretability capstone — the one task where you **read** networks instead of building them. There is **no code to write**. You run an analysis on trained models, look at the results, and record your interpretations in `answers.py`. The analysis routines are all provided. You compare three models: a **pretrained ResNet18** (ImageNet), your **trained TinyCNN** (`tiny-cos.pt` from Task B), and an **untrained TinyCNN** (random init, as a control).

> **Grading (read this first):** Task H's only graded artifact is the `answers.py` observation set, hashed against a reference reading of the figures. There is no student solution code, so there are no correctness tests on your work — passing Task H certifies your *interpretation*, not any implementation.

## Background

### First-layer filters as learned feature detectors

The first convolution operates directly on the RGB pixels, so its kernels can be viewed as little colour images. Trained networks learn recognizable structure in this layer: oriented **edge detectors**, **colour-opponent** blobs, and frequency/texture detectors (Gabor-like). ResNet18's 7×7 ImageNet filters are the textbook clean example; your CIFAR-trained TinyCNN's 3×3 stem shows a smaller-scale version. An **untrained** network's first-layer filters are just structureless noise — the contrast is direct evidence that learning happened.

Only the **first** layer is directly viewable this way: its kernels live in pixel space. Deeper kernels operate on abstract channels, not RGB, so they don't render as natural images.

## Running the demos

Prerequisites: `make data` (CIFAR test subset) and `make train-tiny-cos` (`tiny-cos.pt`); the ResNet18 ImageNet weights download once and are then cached (offline thereafter).

### `make feature-vis`

Renders the first-layer filter grids of the pretrained ResNet18, the trained TinyCNN, and an untrained TinyCNN, each as two rows: the filters in their native **RGB** colour, and a **luminance** (grayscale) version of the same filters. ResNet18's 7×7 kernels are large enough that clean edge/colour detectors are visible directly in RGB; the TinyCNN's smaller 3×3 kernels are harder to read as tiny colour swatches, so the luminance row strips out colour and makes their oriented/edge structure legible. The untrained TinyCNN should look like noise in both rows — with the RGB row showing incoherent per-pixel colour jitter (no consistent hue across a filter) rather than the trained filters' smoother colour structure.

### `make fig-h-filters`

`make fig-h-filters` saves the first-layer filter grid (`results/figures/fig-h-filters.png`).

(`make demo-h` runs both of the above: `feature-vis`, then `fig-h-filters`.)

## Recording your interpretation (`answers.py`)

This is the entire graded deliverable. After viewing the filter-visualization analysis, fill in:

- `h_filter_observations` — true/false readings of the filter grids (e.g. whether ResNet18's filters resemble edge/colour detectors, whether the trained TinyCNN shows learned structure, whether the untrained filters show clear oriented structure, whether first-layer kernels operate directly on RGB pixels, whether deeper kernels are equally easy to visualize).

The questions are qualitative/structural on purpose — the *direction* (trained ≠ untrained) is robust and not sensitive to seed or machine.

## Deliverables

- Run `make test-h` to confirm the provided helpers import and run.
- Run `make demo-h`, study the analysis, and fill in the Task H answers in `answers.py`.
- Run `make submit-h` to generate `submission.json` and upload it on the course webpage.
