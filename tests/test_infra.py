"""Smoke/correctness tests for the provided infrastructure (Wave 0).

Covers: config_hash / _canonical, channel_stats, make_scheduler,
init_run, save_bundle / load_bundle.

No network access; all data is seeded and synthetic.
Uses num_workers=0 throughout.
"""

import json
from pathlib import Path

import pytest
import torch

from cnns.config import TrainConfig
from cnns.data import channel_stats
from cnns.run import (
    _canonical,
    append_metrics,
    config_hash,
    init_run,
    load_bundle,
    make_scheduler,
    save_bundle,
)
from cnns.utils import seed_everything


# ---------------------------------------------------------------------------
# config_hash / _canonical
# ---------------------------------------------------------------------------


class TestConfigHash:
    def test_deterministic(self) -> None:
        cfg = TrainConfig(seed=7, lr=0.01)
        assert config_hash(cfg) == config_hash(cfg)

    def test_excludes_defaults(self) -> None:
        """Fields at their default are excluded; the two hashes are equal."""
        cfg_a = TrainConfig(lr=0.01)  # seed defaults to 0
        cfg_b = TrainConfig(lr=0.01, seed=0)  # explicitly at default
        assert config_hash(cfg_a) == config_hash(cfg_b)

    def test_non_default_changes_hash(self) -> None:
        cfg_a = TrainConfig(lr=0.01)
        cfg_b = TrainConfig(lr=0.02)
        assert config_hash(cfg_a) != config_hash(cfg_b)

    def test_all_defaults_gives_empty_canonical(self) -> None:
        cfg = TrainConfig()  # everything at default
        canon = _canonical(cfg)
        data = json.loads(canon)
        assert data == {}

    def test_canonical_keys_sorted(self) -> None:
        cfg = TrainConfig(lr=0.05, epochs=5, seed=1)
        data = json.loads(_canonical(cfg))
        keys = list(data.keys())
        assert keys == sorted(keys)

    def test_canonical_excludes_default_seed(self) -> None:
        cfg = TrainConfig(lr=0.05)  # seed=0 is the default
        data = json.loads(_canonical(cfg))
        assert "seed" not in data

    def test_canonical_includes_non_default_seed(self) -> None:
        cfg = TrainConfig(seed=99)
        data = json.loads(_canonical(cfg))
        assert data.get("seed") == 99

    def test_hash_length_is_8(self) -> None:
        assert len(config_hash(TrainConfig())) == 8

    def test_hash_is_hex(self) -> None:
        h = config_hash(TrainConfig(lr=0.5))
        int(h, 16)  # raises ValueError if not valid hex


# ---------------------------------------------------------------------------
# channel_stats
# ---------------------------------------------------------------------------


class TestChannelStats:
    def test_output_shapes(self) -> None:
        seed_everything(0)
        imgs = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8)
        mean, std = channel_stats(imgs)
        assert mean.shape == (3,)
        assert std.shape == (3,)

    def test_mean_in_unit_interval(self) -> None:
        seed_everything(1)
        imgs = torch.randint(0, 256, (50, 3, 16, 16), dtype=torch.uint8)
        mean, std = channel_stats(imgs)
        assert (mean >= 0).all() and (mean <= 1).all()

    def test_std_nonnegative(self) -> None:
        seed_everything(2)
        imgs = torch.randint(0, 256, (50, 3, 16, 16), dtype=torch.uint8)
        _, std = channel_stats(imgs)
        assert (std >= 0).all()

    def test_constant_image(self) -> None:
        """All pixels 255 → mean 1.0, std 0.0 per channel."""
        imgs = torch.full((4, 3, 8, 8), 255, dtype=torch.uint8)
        mean, std = channel_stats(imgs)
        assert torch.allclose(mean, torch.ones(3))
        assert torch.allclose(std, torch.zeros(3))

    def test_zero_image(self) -> None:
        """All pixels 0 → mean 0.0, std 0.0."""
        imgs = torch.zeros(4, 3, 8, 8, dtype=torch.uint8)
        mean, std = channel_stats(imgs)
        assert torch.allclose(mean, torch.zeros(3))
        assert torch.allclose(std, torch.zeros(3))


# ---------------------------------------------------------------------------
# make_scheduler
# ---------------------------------------------------------------------------


class TestMakeScheduler:
    @staticmethod
    def _make_opt(lr: float = 0.1) -> torch.optim.Optimizer:
        param = torch.nn.Parameter(torch.zeros(1))
        return torch.optim.SGD([param], lr=lr)

    def test_none_returns_none(self) -> None:
        cfg = TrainConfig(scheduler="none")
        assert make_scheduler(self._make_opt(), cfg) is None

    def test_cosine_returns_cosine(self) -> None:
        cfg = TrainConfig(scheduler="cosine", epochs=10)
        sched = make_scheduler(self._make_opt(), cfg)
        assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_step_returns_steplr(self) -> None:
        cfg = TrainConfig(scheduler="step", lr_step_size=5, lr_gamma=0.5)
        sched = make_scheduler(self._make_opt(), cfg)
        assert isinstance(sched, torch.optim.lr_scheduler.StepLR)

    def test_unknown_scheduler_raises(self) -> None:
        cfg = TrainConfig(scheduler="invalid")
        with pytest.raises(ValueError, match="Unknown scheduler"):
            make_scheduler(self._make_opt(), cfg)

    def test_cosine_decreases_lr(self) -> None:
        """Over a full cosine period the LR starts high, dips, then recovers."""
        cfg = TrainConfig(scheduler="cosine", epochs=10, lr=0.1)
        opt = self._make_opt(cfg.lr)
        sched = make_scheduler(opt, cfg)
        assert sched is not None
        start_lr = opt.param_groups[0]["lr"]
        # After 5 steps we should be below the start
        for _ in range(5):
            sched.step()
        assert opt.param_groups[0]["lr"] < start_lr

    def test_step_decays_on_schedule(self) -> None:
        """StepLR halves the LR after lr_step_size steps."""
        cfg = TrainConfig(scheduler="step", lr=0.1, lr_step_size=2, lr_gamma=0.5)
        opt = self._make_opt(cfg.lr)
        sched = make_scheduler(opt, cfg)
        assert sched is not None
        sched.step()
        sched.step()
        assert abs(opt.param_groups[0]["lr"] - 0.05) < 1e-7


# ---------------------------------------------------------------------------
# init_run
# ---------------------------------------------------------------------------


class TestInitRun:
    def test_creates_run_dir(self, tmp_path: Path) -> None:
        cfg = TrainConfig(seed=42, lr=0.01)
        run_dir = init_run(cfg, tmp_path)
        assert run_dir.exists() and run_dir.is_dir()

    def test_config_yaml_exists(self, tmp_path: Path) -> None:
        cfg = TrainConfig(seed=42, lr=0.01)
        run_dir = init_run(cfg, tmp_path)
        assert (run_dir / "config.yaml").exists()

    def test_config_yaml_roundtrips(self, tmp_path: Path) -> None:
        import yaml  # type: ignore[import-untyped]

        cfg = TrainConfig(seed=7, lr=0.05, epochs=3)
        run_dir = init_run(cfg, tmp_path)
        with open(run_dir / "config.yaml") as fh:
            saved = yaml.safe_load(fh)
        assert saved["seed"] == 7
        assert abs(saved["lr"] - 0.05) < 1e-9
        assert saved["epochs"] == 3

    def test_run_name_ends_with_hash(self, tmp_path: Path) -> None:
        cfg = TrainConfig(lr=0.05)
        run_dir = init_run(cfg, tmp_path)
        assert run_dir.name.endswith(config_hash(cfg))

    def test_run_dir_under_runs_subdir(self, tmp_path: Path) -> None:
        cfg = TrainConfig()
        run_dir = init_run(cfg, tmp_path)
        assert run_dir.parent == tmp_path / "runs"


# ---------------------------------------------------------------------------
# save_bundle / load_bundle
# ---------------------------------------------------------------------------


class TestBundleRoundtrip:
    def test_simple_dict(self, tmp_path: Path) -> None:
        seed_everything(0)
        model = torch.nn.Linear(4, 2)
        bundle = {
            "epoch": 3,
            "model_state": model.state_dict(),
            "val_loss": 0.42,
        }
        path = tmp_path / "test.pt"
        save_bundle(path, bundle)
        loaded = load_bundle(path)
        assert loaded["epoch"] == 3
        assert abs(loaded["val_loss"] - 0.42) < 1e-6

    def test_model_state_keys_preserved(self, tmp_path: Path) -> None:
        seed_everything(1)
        model = torch.nn.Linear(8, 4)
        bundle = {"model_state": model.state_dict()}
        path = tmp_path / "weights.pt"
        save_bundle(path, bundle)
        loaded = load_bundle(path)
        assert set(loaded["model_state"].keys()) == set(bundle["model_state"].keys())

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "nested" / "bundle.pt"
        save_bundle(path, {"x": 1})
        assert path.exists()

    def test_tensor_values_preserved(self, tmp_path: Path) -> None:
        seed_everything(2)
        t = torch.randn(3, 4)
        save_bundle(tmp_path / "t.pt", {"tensor": t})
        loaded = load_bundle(tmp_path / "t.pt")
        assert torch.allclose(loaded["tensor"], t)


# ---------------------------------------------------------------------------
# append_metrics
# ---------------------------------------------------------------------------


class TestAppendMetrics:
    def test_creates_file(self, tmp_path: Path) -> None:
        append_metrics(tmp_path, {"train_loss": 2.3, "val_loss": 2.1})
        assert (tmp_path / "metrics.json").exists()

    def test_accumulates_scalars(self, tmp_path: Path) -> None:
        append_metrics(tmp_path, {"train_loss": 2.3})
        append_metrics(tmp_path, {"train_loss": 1.8})
        with open(tmp_path / "metrics.json") as fh:
            data = json.load(fh)
        assert data["train_loss"] == [2.3, 1.8]

    def test_per_layer_accumulated(self, tmp_path: Path) -> None:
        pl = {"stem.conv.weight": {"grad_norm": 0.5}}
        append_metrics(tmp_path, {"per_layer": pl})
        pl2 = {"stem.conv.weight": {"grad_norm": 0.4}}
        append_metrics(tmp_path, {"per_layer": pl2})
        with open(tmp_path / "metrics.json") as fh:
            data = json.load(fh)
        assert data["per_layer"]["stem.conv.weight"]["grad_norm"] == [0.5, 0.4]
