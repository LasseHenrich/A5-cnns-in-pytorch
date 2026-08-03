"""Training configuration dataclass for A5-cnns-in-pytorch.

``TrainConfig`` is a flat, immutable dataclass: every field has a default
so a config is always constructible and adding fields later never breaks
existing call sites.  Later tasks append new fields below the marked
comment; the hash-stability rule in ``run.py`` ensures adding a field
with its default does not change the hash of any existing run.

Provided scaffold — students append fields, never modify existing ones.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    # --- run / reproducibility -------------------------------------------
    seed: int = 0
    epochs: int = 10

    # --- data ------------------------------------------------------------
    dataset: str = "cifar-subset"  # cifar-subset | eurosat-subset
    batch_size: int = 128
    num_workers: int = 0
    pin_memory: bool = True

    # --- model -----------------------------------------------------------
    model: str = "tiny"  # tiny | deep | residual
    depth: int = 1  # blocks per stage (deep / residual)
    norm: bool = True  # batch-norm in conv blocks
    activation: str = "relu"  # relu | tanh | sigmoid

    # --- optimization ----------------------------------------------------
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "none"  # none | cosine | step
    lr_step_size: int = 10  # step scheduler: epochs between LR drops
    lr_gamma: float = 0.1  # step scheduler: multiplicative decay

    # ------ WRITE YOUR CODE HERE ------
    pass

    # ------ WRITE YOUR CODE HERE ------
    pass

    # Task G appends: transfer-learning fields (dataset mode, frozen linear probe)
