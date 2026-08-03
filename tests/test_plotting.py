"""Smoke tests for cnns.plotting (provided figures — not graded).

Each plotter runs on tiny synthetic input and writes a non-empty PNG without
error, using the Agg backend (set in cnns.plotting.style).  Tests call the
plotter functions directly, not via the dispatcher.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def _write_metrics(run_dir: Path, data: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "metrics.json", "w") as fh:
        json.dump(data, fh)
    return run_dir


def _nonempty(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def test_plot_curves(tmp_path: Path) -> None:
    from cnns.plotting.curves import plot_curves

    run = _write_metrics(tmp_path / "r1", {"train_loss": [2.0, 1.5, 1.0], "val_loss": [2.1, 1.7, 1.3]})
    out = plot_curves([(run, "run1")], ["train_loss", "val_loss"], out=tmp_path / "curves.png")
    assert _nonempty(out)


def test_plot_curves_gap_loss(tmp_path: Path) -> None:
    """gap_loss derived metric renders without error."""
    from cnns.plotting.curves import plot_curves

    run = _write_metrics(
        tmp_path / "r_gap",
        {"train_loss": [2.0, 1.5, 1.0], "val_loss": [2.1, 1.7, 1.3]},
    )
    out = plot_curves([(run, "run1")], ["gap_loss"], out=tmp_path / "gap.png")
    assert _nonempty(out)


def test_plot_curves_cleangap_loss(tmp_path: Path) -> None:
    """cleangap_loss de-confounded derived metric renders without error."""
    from cnns.plotting.curves import plot_curves

    run = _write_metrics(
        tmp_path / "r_cleangap",
        {
            "train_clean_loss": [1.8, 1.2, 0.7],
            "val_loss": [2.1, 1.7, 1.3],
        },
    )
    out = plot_curves([(run, "run1")], ["cleangap_loss"], out=tmp_path / "cleangap.png")
    assert _nonempty(out)


def test_plot_curves_lr_only(tmp_path: Path) -> None:
    """lr-only metrics list (e.g. comparing schedules) renders without error."""
    from cnns.plotting.curves import plot_curves

    run = _write_metrics(tmp_path / "r_lr", {"lr": [0.1, 0.1, 0.01, 0.01]})
    out = plot_curves([(run, "run1")], ["lr"], out=tmp_path / "lr_only.png")
    assert _nonempty(out)


def test_plot_layer_profile_heatmap(tmp_path: Path) -> None:
    from cnns.plotting.layer_profiles import plot_layer_profile_heatmap

    metrics = {
        "per_layer": {
            "stem.conv.weight": {"grad_norm": [0.2, 0.15, 0.1]},
            "stages.0.0.conv.weight": {"grad_norm": [0.1, 0.05]},  # shorter
            "fc.weight": {"grad_norm": [0.5, 0.4, 0.3]},
        }
    }
    run = _write_metrics(tmp_path / "r1", metrics)
    out = plot_layer_profile_heatmap(run, "grad_norm", out=tmp_path / "heatmap.png")
    assert _nonempty(out)


def test_plot_layer_profile_heatmap_multi_metric(tmp_path: Path) -> None:
    """Multiple metrics stack into one figure, one heatmap panel per metric."""
    from cnns.plotting.layer_profiles import plot_layer_profile_heatmap

    metrics = {
        "per_layer": {
            "stem.conv.weight": {
                "grad_norm": [0.2, 0.15, 0.1],
                "weight_norm": [1.2, 1.15, 1.1],
                "update_ratio": [1e-3, 9e-4, 8e-4],
            },
            "fc.weight": {
                "grad_norm": [0.5, 0.4, 0.3],
                "weight_norm": [2.0, 1.95, 1.9],
                "update_ratio": [2e-3, 1.8e-3, 1.5e-3],
            },
        }
    }
    run = _write_metrics(tmp_path / "r3", metrics)
    out = plot_layer_profile_heatmap(
        run,
        ["grad_norm", "weight_norm", "update_ratio"],
        out=tmp_path / "heatmap_multi.png",
    )
    assert _nonempty(out)


def test_plot_layer_profile_heatmap_zero_value(tmp_path: Path) -> None:
    """A zero grad_norm entry must not crash the LogNorm colormap."""
    from cnns.plotting.layer_profiles import plot_layer_profile_heatmap

    metrics = {
        "per_layer": {
            "stem.conv.weight": {"grad_norm": [0.2, 0.0, 0.1]},
            "fc.weight": {"grad_norm": [0.5, 0.4, 0.3]},
        }
    }
    run = _write_metrics(tmp_path / "r2", metrics)
    out = plot_layer_profile_heatmap(run, "grad_norm", out=tmp_path / "heatmap_zero.png")
    assert _nonempty(out)


def test_plot_timing(tmp_path: Path) -> None:
    from cnns.plotting.timing import plot_timing

    data = {"variants": {"myconv2d": {"median_ms": 6.7, "std_ms": 0.2}, "conv2d": {"median_ms": 1.0, "std_ms": 0.1}}}
    p = tmp_path / "timing.json"
    p.write_text(json.dumps(data))
    out = plot_timing(p, out=tmp_path / "timing.png")
    assert _nonempty(out)


def test_plot_lr_sweep(tmp_path: Path) -> None:
    from cnns.plotting.lr_sweep import plot_lr_sweep

    p = tmp_path / "lr.json"
    p.write_text(json.dumps({"lr": [1e-3, 1e-2, 1e-1], "loss": [2.0, 1.0, 1.5]}))
    out = plot_lr_sweep(p, out=tmp_path / "lr.png")
    assert _nonempty(out)


def test_plot_quantization(tmp_path: Path) -> None:
    from cnns.plotting.quantization import plot_quantization

    data = {
        "configs": [
            {"label": "fp32", "accuracy": 0.55, "latency_ms": 0.34, "size_mb": 0.117},
            {"label": "int8-pc", "accuracy": 0.53, "latency_ms": 0.26, "size_mb": 0.040},
        ]
    }
    p = tmp_path / "q.json"
    p.write_text(json.dumps(data))
    out = plot_quantization(p, out=tmp_path / "q.png")
    assert _nonempty(out)


def test_plot_filter_grid(tmp_path: Path) -> None:
    from cnns.plotting.filter_grid import plot_filter_grid

    p = tmp_path / "filters.pt"
    torch.save(
        {
            "ResNet18": {"rgb": torch.rand(3, 32, 32), "luminance": torch.rand(3, 32, 32)},
            "TinyCNN": {"rgb": torch.rand(3, 16, 16), "luminance": torch.rand(3, 16, 16)},
        },
        p,
    )
    out = plot_filter_grid(p, out=tmp_path / "filters.png")
    assert _nonempty(out)


def test_plot_filter_grid_single_model(tmp_path: Path) -> None:
    """A single-model column shouldn't break axes indexing (2D reshape guard)."""
    from cnns.plotting.filter_grid import plot_filter_grid

    p = tmp_path / "filters.pt"
    torch.save({"TinyCNN": {"rgb": torch.rand(3, 16, 16), "luminance": torch.rand(3, 16, 16)}}, p)
    out = plot_filter_grid(p, out=tmp_path / "filters.png")
    assert _nonempty(out)
