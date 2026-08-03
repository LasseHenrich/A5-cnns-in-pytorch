# Assignment 5 — CNNs in PyTorch

Build and train convolutional neural networks from the ground up using PyTorch,
then explore regularization, normalization, quantization, and transfer learning.

## Setup

```bash
make install
```

## Tasks

Read the prompt files in `task_prompts/` in order.

| Prompt | Topic | Files to implement |
|--------|-------|--------------------|
| `a_myconv2d.md` | Manual Conv2d forward pass | `src/cnns/myconv2d.py` |
| `b_convnet.md` | ConvNet, TinyCNN, training loop | `src/cnns/models/blocks.py`, `src/cnns/models/convnet.py`, `src/cnns/train.py`, `scripts/train_cnn.py` |
| `c_transforms.md` | Data augmentation and normalization | `src/cnns/transforms.py` |
| `d_norms.md` | Gradient and weight norm tracking | edits to `src/cnns/train.py`, `src/cnns/config.py` |
| `e_residual.md` | Residual connections | edits to `src/cnns/models/blocks.py`, `src/cnns/models/convnet.py` |
| `f_quantize.md` | Post-training quantization | `src/cnns/quantize.py` |
| `g_transfer.md` | Transfer learning on EuroSAT | `src/cnns/transfer.py` |
| `h_analysis.md` | Filter visualization | (provided scripts) |

## Data

```bash
make data          # Download CIFAR-10 and build the processed subset
make data-eurosat  # Download EuroSAT subset (Task G)
```

## Running tests

```bash
make test-a   # Task A: MyConv2d
make test-b   # Task B: ConvNet + training
make test-c   # Task C: transforms
make test-d   # Task D: norm tracking
make test-e   # Task E: residual
make test-f   # Task F: quantization
make test-g   # Task G: transfer learning
make test     # All tests
```

## Submitting

```bash
make submit-a   # submit Task A
make submit-b   # submit Task B
make submit     # submit all tasks
```

This writes `submission.json`, which you upload to the course webpage.

## Reference mode

A compiled reference implementation is included in `src_reference/`. You
can use it to run demos and tests without having implemented anything.

```bash
make use-reference   # switch src/ to the reference implementation
make use-student     # switch back to your own implementation
```
