"""Quantize the trained TinyCNN and compare fp32 vs int8 (Task F demo).

Provided script.  Loads ``results/models/tiny-cos.pt`` (from Task B's
``make train-tiny-cos``), runs static PTQ via the student's ``calibrate``, and
reports, across three configurations — **fp32**, **int8 per-tensor weights**,
and **int8 per-channel weights** — top-1 accuracy, average single-thread
inference latency (Task A methodology), and on-disk model size.

The two int8 configs differ only by the provided qconfig (per-tensor
``qnnpack`` vs per-channel ``x86``); the student's ``calibrate`` is identical
for both.  Latency is hardware-dependent (needs an int8 CPU backend); size and
accuracy are machine-stable.

Run after ``make data`` and ``make train-tiny-cos``::

    uv run python scripts/quantize_demo.py
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import warnings
from pathlib import Path


warnings.filterwarnings("ignore", message="torch.ao.quantization is deprecated")
warnings.filterwarnings("ignore", message=".*pin_memory.*not supported on MPS.*")
warnings.filterwarnings("ignore", message=".*reduce_range will be deprecated.*")

import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch.utils.data import DataLoader

from cnns.config import TrainConfig
from cnns.data import CIFARSubset, make_loader
from cnns.models import TinyCNN
from cnns.quantize import QuantizableConvNet, calibrate, fuse_convnet
from cnns.transforms import build_transforms
from cnns.utils import seed_everything, timeit, use_single_thread

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def load_trained_tiny(path: Path) -> TinyCNN:
    """Rebuild TinyCNN and load the trained float weights from *path*."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyCNN(num_classes=10)
    model.load_state_dict(bundle["model_state"])
    model.eval()
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return top-1 accuracy of *model* on *loader*."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        logits = model(images.to(device))
        correct += int((logits.argmax(1).cpu() == labels).sum())
        total += labels.numel()
    return correct / max(total, 1)


def state_dict_size_mb(model: nn.Module) -> float:
    """Serialize *model*'s state_dict to a temp file and return its size (MB)."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=True) as fh:
        torch.save(model.state_dict(), fh.name)
        return Path(fh.name).stat().st_size / 1e6


def pick_qengine() -> str:
    """Return a runtime int8 qengine supported on this CPU.

    The qengine is the kernel library that executes the int8 ops; it is
    platform-specific and independent of the per-tensor/per-channel *qconfig*.
    x86 CPUs build ``x86``/``fbgemm``; Apple-Silicon/ARM builds only
    ``qnnpack``.  ``qnnpack`` executes per-channel weights fine, so both demo
    configs run on either platform.
    """
    supported = torch.backends.quantized.supported_engines
    for candidate in ("x86", "fbgemm", "qnnpack"):
        if candidate in supported:
            return candidate
    raise SystemExit(f"No int8 qengine available; supported: {supported}")


def quantize_model(
    float_model: TinyCNN,
    calib_loader: DataLoader,
    qconfig_backend: str,
) -> nn.Module:
    """Run the full static-PTQ pipeline and return the converted int8 model.

    *qconfig_backend* selects only the qconfig (observer scheme): ``"qnnpack"``
    (per-tensor weights) or ``"x86"`` (per-channel weights).  The runtime
    qengine is chosen separately in ``main`` via ``pick_qengine`` so this works
    on both x86 and Apple-Silicon CPUs.  Calibration uses the student's loop.
    """
    qmodel = QuantizableConvNet(copy.deepcopy(float_model))
    qmodel.eval()
    qmodel.qconfig = tq.get_default_qconfig(qconfig_backend)
    fuse_convnet(qmodel)
    tq.prepare(qmodel, inplace=True)
    calibrate(qmodel, calib_loader, torch.device("cpu"), num_batches=10)
    tq.convert(qmodel, inplace=True)
    return qmodel


def latency_ms(model: nn.Module, example: torch.Tensor) -> float:
    """Median single-image inference latency in milliseconds (Task A timing)."""
    model.eval()

    def _run() -> None:
        with torch.no_grad():
            model(example)

    return timeit(_run, warmup=5, n=30).median * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description="fp32 vs int8 PTQ comparison for TinyCNN.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-path", type=str, default=str(_RESULTS_ROOT / "models" / "tiny-cos.pt"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    use_single_thread()
    seed_everything(args.seed)

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"{model_path} not found. Run 'make train-tiny-cos' first.")

    # Eval-pipeline data (normalize only — no augmentation) for accuracy + calibration.
    cfg = TrainConfig(batch_size=args.batch_size, num_workers=0)
    eval_tf = build_transforms(cfg, train=False)
    test_loader = make_loader(CIFARSubset("test", transform=eval_tf), cfg, shuffle=False)
    calib_loader = make_loader(CIFARSubset("train", transform=eval_tf), cfg, shuffle=False)

    device = torch.device("cpu")
    fp32 = load_trained_tiny(model_path)
    example = torch.zeros(1, 3, 32, 32)

    engine = pick_qengine()
    torch.backends.quantized.engine = engine

    print(f"Building int8 models (static PTQ via student calibrate, qengine={engine})...\n")
    int8_pt = quantize_model(fp32, calib_loader, qconfig_backend="qnnpack")  # per-tensor weights
    int8_pc = quantize_model(fp32, calib_loader, qconfig_backend="x86")  # per-channel weights

    rows = [
        ("fp32 (baseline)", fp32),
        ("int8 per-tensor", int8_pt),
        ("int8 per-channel", int8_pc),
    ]

    print(f"{'config':<20}{'top-1 acc':>12}{'latency/img':>16}{'size (MB)':>12}")
    print("-" * 60)
    records = []
    for label, model in rows:
        acc = evaluate(model, test_loader, device)
        lat = latency_ms(model, example)
        size = state_dict_size_mb(model)
        print(f"{label:<20}{acc:>11.3f}{lat:>14.2f}ms{size:>12.3f}")
        records.append({"label": label, "accuracy": acc, "latency_ms": lat, "size_mb": size})

    # Save data for the Phase-3 quantization figure (scripts/plot.py quantization).
    fig_dir = _RESULTS_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(fig_dir / "quantization.json", "w") as fh:
        json.dump({"configs": records}, fh, indent=2)

    print(
        "\nNotes: size reduction is guaranteed; the latency win depends on the\n"
        "CPU int8 backend and may be small on older CPUs. Per-channel weights\n"
        "(x86) typically recover more accuracy than per-tensor (qnnpack)."
    )


if __name__ == "__main__":
    main()
