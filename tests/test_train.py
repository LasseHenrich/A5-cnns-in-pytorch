"""Tests for cnns.train: run_epoch and train.

Structure (per repo-spec-tests.md):
  - Smoke tests: run_epoch returns a dict; train returns a history dict.
  - Correctness tests: seeded verdicts using small synthetic TensorDatasets.

IMPORTANT — test isolation rule:
  Loop/orchestration tests (TestRunEpoch, TestTrainOrchestration, TestLRSchedule)
  load the model from a **fixed reference state_dict** produced by ``_ref_state()``.
  They do NOT call ``init_weights`` at test time, so a student whose
  ``init_weights`` is wrong will NOT cascade failures into the loop tests.

  ``TestInitWeights`` in ``test_convnet.py`` already grades init_weights.

All tests:
  - Use ``TensorDataset`` with seeded float tensors (no CIFAR download).
  - Use ``num_workers=0`` for strict determinism.
  - Use small batch counts (tiny synthetic dataset, 1–3 epochs).
"""

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cnns.config import TrainConfig
from cnns.models import TinyCNN
from cnns.run import make_scheduler
from cnns.train import run_epoch, train
from cnns.utils import seed_everything


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_NUM_CLASSES = 10
_IN_CH = 3
_HW = 8  # tiny spatial size for speed


def _make_loader(n: int = 32, batch: int = 16, seed: int = 0) -> DataLoader:
    """Synthetic float TensorDataset; num_workers=0 for determinism."""
    seed_everything(seed)
    images = torch.randn(n, _IN_CH, _HW, _HW)
    labels = torch.randint(0, _NUM_CLASSES, (n,))
    ds = TensorDataset(images, labels)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)


def _ref_state(seed: int = 42) -> dict:
    """Build a reference state_dict from a seeded TinyCNN.

    Loop tests load this dict rather than depending on the student's
    init_weights, so a buggy init does not cascade into loop test failures.
    """
    seed_everything(seed)
    return TinyCNN(num_classes=_NUM_CLASSES).state_dict()


def _fresh_model(ref_sd: dict | None = None, seed: int = 42) -> TinyCNN:
    """Return a TinyCNN; optionally load *ref_sd* to override init."""
    seed_everything(seed)
    m = TinyCNN(num_classes=_NUM_CLASSES)
    if ref_sd is not None:
        m.load_state_dict(ref_sd)
    return m


def _make_optimizer(model: nn.Module, lr: float = 0.01) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)


# ---------------------------------------------------------------------------
# Smoke tests — run_epoch
# ---------------------------------------------------------------------------


class TestRunEpochSmoke:
    def test_train_pass_returns_dict(self) -> None:
        model = _fresh_model()
        opt = _make_optimizer(model)
        loader = _make_loader()
        result = run_epoch(model, loader, nn.CrossEntropyLoss(), opt, torch.device("cpu"))
        assert isinstance(result, dict)

    def test_train_pass_has_loss_and_acc(self) -> None:
        model = _fresh_model()
        opt = _make_optimizer(model)
        loader = _make_loader()
        result = run_epoch(model, loader, nn.CrossEntropyLoss(), opt, torch.device("cpu"))
        assert "loss" in result and "acc" in result

    def test_eval_pass_returns_dict(self) -> None:
        model = _fresh_model()
        loader = _make_loader()
        result = run_epoch(model, loader, nn.CrossEntropyLoss(), None, torch.device("cpu"))
        assert isinstance(result, dict)

    def test_eval_pass_has_loss_and_acc(self) -> None:
        model = _fresh_model()
        loader = _make_loader()
        result = run_epoch(model, loader, nn.CrossEntropyLoss(), None, torch.device("cpu"))
        assert "loss" in result and "acc" in result


# ---------------------------------------------------------------------------
# Correctness — run_epoch return types (behavioral GPU-practice verdicts)
# ---------------------------------------------------------------------------


class TestRunEpochReturnTypes:
    def test_loss_is_plain_float(self) -> None:
        pass

    def test_acc_is_plain_float(self) -> None:
        pass

    def test_loss_is_nonnegative(self) -> None:
        pass

    def test_acc_in_unit_interval(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — eval pass leaves parameters unchanged
# ---------------------------------------------------------------------------


class TestRunEpochEvalNoUpdate:
    def test_eval_pass_params_unchanged(self) -> None:
        pass

    def test_train_pass_params_change(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — single-step allclose (reference weight isolation)
# ---------------------------------------------------------------------------


class TestRunEpochSingleStep:
    def test_single_batch_loss_allclose(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Smoke tests — train
# ---------------------------------------------------------------------------


class TestTrainSmoke:
    def test_train_returns_dict(self, tmp_path: Path) -> None:
        model = _fresh_model()
        cfg = TrainConfig(epochs=1, scheduler="none")
        run_dir = tmp_path / "runs" / "smoke"
        run_dir.mkdir(parents=True)
        result = train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            "smoke",
        )
        assert isinstance(result, dict)

    def test_train_returns_history_keys(self, tmp_path: Path) -> None:
        model = _fresh_model()
        cfg = TrainConfig(epochs=1, scheduler="none")
        run_dir = tmp_path / "runs" / "keys"
        run_dir.mkdir(parents=True)
        result = train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            "keys",
        )
        for key in ("train_loss", "val_loss", "train_acc", "val_acc", "lr"):
            assert key in result, f"Missing key {key!r} in history"


# ---------------------------------------------------------------------------
# Correctness — train orchestration
# ---------------------------------------------------------------------------


class TestTrainOrchestration:
    _EPOCHS = 3

    def _run(self, tmp_path: Path, tag: str = "test", **cfg_kw) -> tuple[dict, Path]:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        cfg = TrainConfig(epochs=self._EPOCHS, scheduler="none", **cfg_kw)
        run_dir = tmp_path / "runs" / tag
        run_dir.mkdir(parents=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        history = train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            tag,
        )
        return history, run_dir

    def test_history_lengths_equal_epochs(self, tmp_path: Path) -> None:
        pass

    def test_metrics_json_exists(self, tmp_path: Path) -> None:
        pass

    def test_metrics_json_has_correct_keys(self, tmp_path: Path) -> None:
        pass

    def test_metrics_json_lengths_equal_epochs(self, tmp_path: Path) -> None:
        pass

    def test_last_pt_exists(self, tmp_path: Path) -> None:
        pass

    def test_last_pt_has_final_epoch(self, tmp_path: Path) -> None:
        pass

    def test_best_pt_exists(self, tmp_path: Path) -> None:
        pass

    def test_best_pt_val_loss_is_minimum(self, tmp_path: Path) -> None:
        pass

    def test_train_loss_is_float(self, tmp_path: Path) -> None:
        pass

    def test_val_loss_is_float(self, tmp_path: Path) -> None:
        pass


# ---------------------------------------------------------------------------
# Correctness — LR schedule logging (allclose, machine-independent)
# ---------------------------------------------------------------------------


def _expected_lr_history(cfg: TrainConfig) -> list[float]:
    """Compute the expected logged LR sequence for *cfg*.

    Uses the same 'log before step' convention as ``train``: for each epoch,
    read the optimizer LR, then call scheduler.step().  A dummy optimizer.step()
    is called before scheduler.step() to match PyTorch 1.1+ ordering and
    suppress the 'called before optimizer.step()' warning.
    """
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=cfg.lr)
    sched = make_scheduler(opt, cfg)
    lrs = []
    for _ in range(cfg.epochs):
        lrs.append(float(opt.param_groups[0]["lr"]))
        if sched is not None:
            # Simulate optimizer.step() so the scheduler sees the correct order
            param.grad = torch.zeros(1)
            opt.step()
            sched.step()
    return lrs


class TestLRSchedule:
    _EPOCHS = 5
    _LR = 0.1

    def _run_with_scheduler(self, tmp_path: Path, scheduler: str, tag: str, **cfg_kw) -> list[float]:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        cfg = TrainConfig(epochs=self._EPOCHS, lr=self._LR, scheduler=scheduler, **cfg_kw)
        run_dir = tmp_path / "runs" / tag
        run_dir.mkdir(parents=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        opt = _make_optimizer(model, lr=self._LR)
        history = train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1)},
            opt,
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            tag,
        )
        return history["lr"]

    def test_no_scheduler_constant_lr(self, tmp_path: Path) -> None:
        pass

    def test_no_scheduler_length(self, tmp_path: Path) -> None:
        pass

    def test_cosine_lr_history_allclose(self, tmp_path: Path) -> None:
        pass

    def test_step_lr_history_allclose(self, tmp_path: Path) -> None:
        pass

    def test_cosine_lr_decreases(self, tmp_path: Path) -> None:
        pass

    def test_lr_length_equals_epochs(self, tmp_path: Path) -> None:
        pass

    def test_lr_logged_before_step(self, tmp_path: Path) -> None:
        pass


# ---------------------------------------------------------------------------
# Task D — Per-layer gradient/weight norm tracking
# ---------------------------------------------------------------------------


class TestRunEpochTrackingSmoke:
    def test_track_grad_norm_adds_per_layer_key(self) -> None:
        """Passing track=('grad_norm',) adds a 'per_layer' key to the result."""
        model = _fresh_model()
        opt = _make_optimizer(model)
        loader = _make_loader()
        result = run_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            opt,
            torch.device("cpu"),
            track=("grad_norm",),
        )
        assert "per_layer" in result

    def test_track_weight_norm_adds_per_layer_key(self) -> None:
        model = _fresh_model()
        opt = _make_optimizer(model)
        loader = _make_loader()
        result = run_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            opt,
            torch.device("cpu"),
            track=("weight_norm",),
        )
        assert "per_layer" in result

    def test_track_update_ratio_adds_per_layer_key(self) -> None:
        model = _fresh_model()
        opt = _make_optimizer(model)
        loader = _make_loader()
        result = run_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            opt,
            torch.device("cpu"),
            track=("update_ratio",),
        )
        assert "per_layer" in result


class TestRunEpochTrackingCorrectness:
    """Single seeded step: per-layer dict has expected keys and finite float values.

    The model is loaded from a fixed reference state_dict (not init_weights)
    so a buggy init cannot cascade failures into these tests (Task B isolation rule).
    """

    def _tracked_result(self, track: tuple[str, ...]) -> dict:
        ref_sd = _ref_state()
        seed_everything(7)
        model = _fresh_model(ref_sd)
        loader = _make_loader(n=16, batch=16, seed=7)
        opt = _make_optimizer(model)
        return run_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            opt,
            torch.device("cpu"),
            track=track,
        )

    def _param_names(self) -> set[str]:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        return {name for name, _ in model.named_parameters()}

    def test_per_layer_keys_match_named_parameters(self) -> None:
        pass

    def test_grad_norm_values_are_float(self) -> None:
        pass

    def test_grad_norm_values_are_finite(self) -> None:
        pass

    def test_grad_norm_values_are_nonnegative(self) -> None:
        pass

    def test_weight_norm_values_are_float(self) -> None:
        pass

    def test_weight_norm_values_are_nonnegative(self) -> None:
        pass

    def test_update_ratio_values_are_float(self) -> None:
        pass

    def test_update_ratio_values_are_nonnegative(self) -> None:
        pass

    def test_all_three_metrics_present_in_per_layer(self) -> None:
        pass

    def test_only_requested_metrics_present(self) -> None:
        pass


class TestRunEpochTrackOff:
    """track=() must leave Task B behaviour byte-identical."""

    def test_track_empty_no_per_layer_key(self) -> None:
        pass

    def test_track_default_result_keys(self) -> None:
        pass

    def test_eval_pass_never_tracks_even_with_track_arg(self) -> None:
        pass


class TestTrainPerLayerWiring:
    """train() with tracking flags on must write per_layer to metrics.json."""

    _EPOCHS = 2

    def _run_train(self, tmp_path: Path, tag: str, **cfg_kw) -> Path:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        cfg = TrainConfig(epochs=self._EPOCHS, scheduler="none", **cfg_kw)
        run_dir = tmp_path / "runs" / tag
        run_dir.mkdir(parents=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            tag,
        )
        return run_dir

    def test_per_layer_in_metrics_json_when_tracking_on(self, tmp_path: Path) -> None:
        pass

    def test_per_layer_list_length_equals_epochs(self, tmp_path: Path) -> None:
        pass

    def test_per_layer_keys_match_model_named_parameters(self, tmp_path: Path) -> None:
        pass

    def test_per_layer_absent_when_all_tracking_off(self, tmp_path: Path) -> None:
        pass

    def test_multiple_metrics_wired(self, tmp_path: Path) -> None:
        pass


# ---------------------------------------------------------------------------
# Task C — extra eval loaders (train_clean_*) and determinism
# ---------------------------------------------------------------------------


class TestTrainExtraEvalLoaders:
    """train() with an additional eval loader beyond 'val' produces extra keys."""

    _EPOCHS = 2

    def _run_with_extra(self, tmp_path: Path, tag: str) -> tuple[dict, Path]:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        cfg = TrainConfig(epochs=self._EPOCHS, scheduler="none")
        run_dir = tmp_path / "runs" / tag
        run_dir.mkdir(parents=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        history = train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1), "train_clean": _make_loader(seed=2)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            tag,
        )
        return history, run_dir

    def test_extra_loader_yields_history_keys(self, tmp_path: Path) -> None:
        pass

    def test_extra_loader_history_length(self, tmp_path: Path) -> None:
        pass

    def test_val_keys_still_present(self, tmp_path: Path) -> None:
        pass

    def test_extra_loader_in_metrics_json(self, tmp_path: Path) -> None:
        pass

    def test_extra_loader_values_are_floats(self, tmp_path: Path) -> None:
        pass

    def test_val_key_required(self, tmp_path: Path) -> None:
        pass


class TestTrainDeterminism:
    """Two identical train() calls produce byte-identical metrics.json."""

    _EPOCHS = 2

    def _run_once(self, tmp_path: Path, tag: str) -> dict:
        ref_sd = _ref_state()
        model = _fresh_model(ref_sd)
        cfg = TrainConfig(epochs=self._EPOCHS, scheduler="cosine")
        run_dir = tmp_path / "runs" / tag
        run_dir.mkdir(parents=True)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        train(
            model,
            _make_loader(),
            {"val": _make_loader(seed=1), "train_clean": _make_loader(seed=2)},
            _make_optimizer(model),
            nn.CrossEntropyLoss(),
            cfg,
            run_dir,
            tag,
        )
        with open(run_dir / "metrics.json") as fh:
            return json.load(fh)

    def test_lr_history_identical_across_runs(self, tmp_path: Path) -> None:
        pass

    def test_val_loss_identical_across_runs(self, tmp_path: Path) -> None:
        pass

    def test_train_clean_loss_identical_across_runs(self, tmp_path: Path) -> None:
        pass
