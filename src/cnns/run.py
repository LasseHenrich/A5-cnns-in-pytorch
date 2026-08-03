"""Run infrastructure: config hashing, run directories, checkpointing, schedulers.

All provided — students never modify this module.

Key functions
-------------
config_hash(cfg)
    8-hex-digit SHA-256 of the canonical (non-default-field) JSON; stable
    across config growth because added fields at their default are excluded.

init_run(cfg, results_root) -> Path
    Creates ``results_root/runs/YYYYMMDDThhmmss-<hash>/`` and writes
    ``config.yaml`` (full resolved config).

save_bundle(path, bundle) / load_bundle(path)
    Thin wrappers around ``torch.save`` / ``torch.load`` with consistent
    ``weights_only`` semantics.

append_metrics(run_dir, metrics)
    Merge a per-epoch metric dict into ``run_dir/metrics.json``.

make_scheduler(optimizer, cfg) -> scheduler | None
    Maps ``cfg.scheduler`` in {none, cosine, step} to the corresponding
    ``torch.optim.lr_scheduler`` (or ``None``).
"""

import hashlib
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml  # type: ignore[import-untyped]

from cnns.config import TrainConfig


# ---------------------------------------------------------------------------
# Config hashing
# ---------------------------------------------------------------------------


def _canonical(cfg: TrainConfig) -> str:
    """Return a JSON string of the non-default fields, sorted by key.

    Used only for computing the run-name hash; see ``config_hash``.
    """
    defaults = {f.name: f.default for f in fields(cfg)}
    non_default = {f.name: getattr(cfg, f.name) for f in fields(cfg) if getattr(cfg, f.name) != defaults[f.name]}
    return json.dumps(non_default, sort_keys=True, separators=(",", ":"))


def config_hash(cfg: TrainConfig) -> str:
    """8-hex-digit SHA-256 of the canonical non-default-field representation.

    Two configs that differ only in fields still at their default value
    produce the same hash, so adding a field with a default never changes
    the identity of existing runs.
    """
    return hashlib.sha256(_canonical(cfg).encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------


def init_run(cfg: TrainConfig, results_root: Path, tag: str | None = None) -> Path:
    """Create a timestamped run directory and write ``config.yaml``.

    Parameters
    ----------
    cfg:
        The training configuration for this run.
    results_root:
        Root of the results tree (typically ``<assignment>/results``).
    tag:
        Optional run label; when given it is appended to the directory name
        so runs can be located by tag (e.g. overlaying an ablation sweep).

    Returns
    -------
    Path
        ``results_root/runs/YYYYMMDDThhmmss-<hash>[-<tag>]/``
    """
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_name = f"{timestamp}-{config_hash(cfg)}"
    if tag is not None:
        run_name = f"{run_name}-{tag}"
    run_dir = results_root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config_dict = {f.name: getattr(cfg, f.name) for f in fields(cfg)}
    with open(run_dir / "config.yaml", "w") as fh:
        yaml.dump(config_dict, fh, default_flow_style=False, sort_keys=True)

    return run_dir


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------


def save_bundle(path: Path, bundle: dict[str, Any]) -> None:
    """Save *bundle* to *path* using ``torch.save``.

    Creates parent directories if they do not exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, path)


def load_bundle(path: Path) -> dict[str, Any]:
    """Load and return a bundle previously saved with ``save_bundle``."""
    return torch.load(path, weights_only=False)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def append_metrics(run_dir: Path, epoch_metrics: dict[str, Any]) -> None:
    """Append per-epoch scalar metrics to ``run_dir/metrics.json``.

    *epoch_metrics* maps metric name to a scalar (float/int) or, for
    ``per_layer``, to a nested dict ``{param_name: {metric_name: value}}``.
    Top-level scalars are accumulated into lists (one entry per call);
    ``per_layer`` entries are accumulated the same way under their nested keys.
    """
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as fh:
            store: dict[str, Any] = json.load(fh)
    else:
        store = {}

    for key, value in epoch_metrics.items():
        if key == "per_layer":
            # value: {param_name: {metric_name: scalar}}
            if "per_layer" not in store:
                store["per_layer"] = {}
            for param, param_metrics in value.items():
                if param not in store["per_layer"]:
                    store["per_layer"][param] = {}
                for mname, mval in param_metrics.items():
                    if mname not in store["per_layer"][param]:
                        store["per_layer"][param][mname] = []
                    store["per_layer"][param][mname].append(mval)
        else:
            if key not in store:
                store[key] = []
            store[key].append(value)

    with open(metrics_path, "w") as fh:
        json.dump(store, fh, indent=2)


# ---------------------------------------------------------------------------
# Scheduler factory
# ---------------------------------------------------------------------------


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Return an LR scheduler for *optimizer* based on *cfg.scheduler*.

    Returns ``None`` when ``cfg.scheduler == "none"``.

    Supported values
    ----------------
    ``"none"``
        No scheduler; constant learning rate.
    ``"cosine"``
        ``CosineAnnealingLR`` with ``T_max=cfg.epochs``.
    ``"step"``
        ``StepLR`` with ``step_size=cfg.lr_step_size`` and
        ``gamma=cfg.lr_gamma``.
    """
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.lr_step_size,
            gamma=cfg.lr_gamma,
        )
    raise ValueError(f"Unknown scheduler {cfg.scheduler!r}. Expected one of: 'none', 'cosine', 'step'.")
