"""Tests for cnns.quantize: the static-PTQ pipeline and student calibrate.

Structure (per repo-spec-tests.md):
  - Smoke tests: provided in full; run on a tiny synthetic model, no CIFAR.
  - Correctness tests: seeded verdicts on calibration behavior, end-to-end
    determinism, that quantization happened, and accuracy retention.

All tests use seeded synthetic tensors and a small fixed ConvNet — no CIFAR
download and no trained checkpoint are needed.  num_workers=0 throughout.

The eager-mode ``torch.ao.quantization`` API emits a DeprecationWarning in this
torch build but is still functional; warnings are filtered at module scope.
"""

from __future__ import annotations

import copy
import warnings

import pytest
import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cnns.models.convnet import ConvNet
from cnns.quantize import QuantizableConvNet, calibrate, fuse_convnet
from cnns.utils import seed_everything

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

_BACKEND = "x86" if "x86" in torch.backends.quantized.supported_engines else "qnnpack"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _small_net(seed: int = 0) -> ConvNet:
    """A small plain ConvNet (BN + ReLU throughout) suitable for PTQ."""
    seed_everything(seed)
    net = ConvNet([(16, 1), (32, 1)], num_classes=10, stem_channels=16)
    net.eval()
    return net


def _calib_loader(n: int = 32, seed: int = 1) -> DataLoader:
    seed_everything(seed)
    ds = TensorDataset(torch.randn(n, 3, 32, 32), torch.randint(0, 10, (n,)))
    return DataLoader(ds, batch_size=8)


def _prepare(net: ConvNet, backend: str = _BACKEND) -> QuantizableConvNet:
    """Wrap → set qconfig → fuse → prepare.  Returns the prepared model."""
    torch.backends.quantized.engine = backend
    q = QuantizableConvNet(copy.deepcopy(net))
    q.eval()
    q.qconfig = tq.get_default_qconfig(backend)
    fuse_convnet(q)
    tq.prepare(q, inplace=True)
    return q


def _quantize(net: ConvNet, backend: str = _BACKEND) -> nn.Module:
    """Full pipeline through convert, calibrating with the student loop."""
    q = _prepare(net, backend)
    calibrate(q, _calib_loader(), torch.device("cpu"), num_batches=2)
    tq.convert(q, inplace=True)
    return q


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------


class TestQuantizeSmoke:
    def test_calibrate_returns_none(self) -> None:
        q = _prepare(_small_net())
        out = calibrate(q, _calib_loader(), torch.device("cpu"), num_batches=2)  # type: ignore[func-returns-value]
        assert out is None

    def test_pipeline_forward_shape(self) -> None:
        q = _quantize(_small_net())
        out = q(torch.randn(4, 3, 32, 32))
        assert out.shape == (4, 10)

    def test_wrapper_is_passthrough_in_float(self) -> None:
        """In float mode QuantStub/DeQuantStub do nothing — wrapping is a no-op."""
        net = _small_net()
        q = QuantizableConvNet(copy.deepcopy(net))
        q.eval()
        x = torch.randn(2, 3, 32, 32)
        assert torch.allclose(net(x), q(x), atol=1e-6)


# ---------------------------------------------------------------------------
# Correctness — calibration behavior
# ---------------------------------------------------------------------------


class TestCalibrationBehavior:
    def test_observers_record_valid_range(self) -> None:
        pass

    def test_calibrate_leaves_weights_unchanged(self) -> None:
        pass

    def test_calibrate_uses_no_grad(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — conversion and determinism
# ---------------------------------------------------------------------------


class TestConversion:
    def test_converted_weight_is_int8(self) -> None:
        pass

    def test_end_to_end_deterministic(self) -> None:
        pass

    def test_accuracy_retained(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — fusion
# ---------------------------------------------------------------------------


class TestFusion:
    def test_fuse_collapses_conv_bn_relu(self) -> None:
        pass

    def test_fuse_preserves_forward(self) -> None:
        pass
