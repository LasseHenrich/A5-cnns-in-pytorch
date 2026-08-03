"""Static post-training quantization (PTQ) for a trained float ``ConvNet``.

Task F.  Only the calibration loop is student-written; the rest of the PTQ
pipeline is provided here so the student meets one concept at a time.

Provided:
  - ``QuantizableConvNet``: ``QuantStub``/``DeQuantStub`` wrapper that marks the
    int8 boundary around a trained float ``ConvNet`` (pass-through in float
    mode, so wrapping a checkpoint changes nothing until prepare/convert).
  - ``fuse_convnet``: walks the stem and every block and fuses each
    Conv→BN→ReLU triple by qualified name, so no module names are hand-listed.

Student region (wrapped in ``# ------ WRITE YOUR CODE HERE ------
pass``):
  - ``calibrate``: feed representative data through the *prepared* model so its
    observers record activation ranges.  No labels, no loss, no backward.

The full eager-mode static-PTQ workflow (steps the demo script drives):
  wrap → set qconfig → fuse → prepare (insert observers) → **calibrate**
  (this module's student piece) → convert (swap to int8 ops).
"""

from __future__ import annotations

import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from cnns.models.convnet import ConvNet


# ---------------------------------------------------------------------------
# PROVIDED — QuantStub/DeQuantStub wrapper
# ---------------------------------------------------------------------------


class QuantizableConvNet(nn.Module):
    """Wrap a trained float ``ConvNet`` with quant/dequant stubs.

    ``QuantStub`` converts the incoming float tensor to int8 at the network's
    entry; ``DeQuantStub`` converts the final tensor back to float.  Together
    they declare "everything between us runs quantized".  In float mode both
    stubs are pass-throughs, so wrapping a trained checkpoint is numerically a
    no-op until ``prepare``/``convert`` are applied.

    Provided — the wrapper is the teaching artifact of Task F, but the student
    does not write it.
    """

    def __init__(self, model: ConvNet) -> None:
        super().__init__()
        self.quant = tq.QuantStub()
        self.model = model
        self.dequant = tq.DeQuantStub()

    def forward(self, x: Tensor) -> Tensor:
        return self.dequant(self.model(self.quant(x)))


# ---------------------------------------------------------------------------
# PROVIDED — Conv→BN→ReLU fusion by qualified name
# ---------------------------------------------------------------------------


def fuse_convnet(qmodel: QuantizableConvNet) -> None:
    """Fuse every Conv→BN→ReLU block in *qmodel* in place (eval mode required).

    Walks the wrapped model's modules and, for each block exposing ``conv`` /
    ``norm`` / ``act`` children with ``norm`` a ``BatchNorm2d`` and ``act`` a
    ``ReLU``, fuses the triple into a single op.  Fusion folds BatchNorm into
    the convolution and yields one int8 Conv-ReLU kernel — required in eval
    mode before ``convert``.

    Builds the fully-qualified name list automatically (e.g.
    ``"model.stem.conv"``, ``"model.stages.0.0.conv"``), so neither the student
    nor the wrapper hand-lists module names.  Blocks whose ``norm``/``act`` are
    not a BN/ReLU pair (e.g. ``norm=False`` or a non-ReLU activation) are left
    unfused; the plain ``ConvNet`` quantized in Task F uses BN+ReLU throughout.
    """
    qmodel.eval()
    triples: list[list[str]] = []
    for name, module in qmodel.named_modules():
        conv = getattr(module, "conv", None)
        norm = getattr(module, "norm", None)
        act = getattr(module, "act", None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d) and isinstance(act, nn.ReLU):
            triples.append([f"{name}.conv", f"{name}.norm", f"{name}.act"])
    if triples:
        tq.fuse_modules(qmodel, triples, inplace=True)


# ---------------------------------------------------------------------------
# calibrate — Task F student region
# ---------------------------------------------------------------------------


def calibrate(
    prepared_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_batches: int = 10,
) -> None:
    """Run representative data through a *prepared* model to fix int8 ranges.

    Static PTQ quantizes **activations** ahead of inference, so it must know
    their numeric range.  ``prepare`` has already inserted observers into
    *prepared_model*; calibration simply feeds data forward so those observers
    record realistic min/max activation values.  The subsequent ``convert``
    reads those ranges to build the int8 ops.

    Parameters
    ----------
    prepared_model:
        A model returned by ``torch.ao.quantization.prepare`` — observers are
        already in place.
    loader:
        DataLoader of representative inputs.  **Labels are ignored** —
        calibration observes activations only; it does not compute a loss.
    device:
        Device to run the forward passes on.
    num_batches:
        How many batches to push through.  A few hundred images is plenty;
        more makes calibration slower without improving the ranges much.

    Returns nothing — its only effect is the observers' recorded ranges.

    Notes
    -----
    Calibration is **inference**, not training: run in ``eval()`` mode and under
    ``torch.no_grad()`` so no gradients are formed and no parameters change.
    """
    # ------ WRITE YOUR CODE HERE ------
    pass
