"""Regression tests for core, callbacks, CLI, and training fixes."""

from __future__ import annotations

import inspect
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pytorch_lightning as pl
import timm
import torch
import torchmetrics
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autotimm.callbacks.json_progress import (
    JsonProgressCallback,
    _build_confusion_data,
    _emit,
    _evaluate_on_loader,
)
from autotimm.cli import interpret_cli
from autotimm.core.backbone import (
    BackboneConfig,
    FeatureBackboneConfig,
    _validate_timm_model_name,
    create_backbone,
    create_feature_backbone,
)
from autotimm.core.loggers import LoggerConfig, LoggerManager
from autotimm.core.metrics import MetricConfig, MetricManager
from autotimm.core.utils import seed_everything
from autotimm.training.trainer import AutoTrainer, TunerConfig


# ===========================================================================
# 1. core/backbone.py
# ===========================================================================


class TestBackboneRegressions:
    """Regressions for drop_path_rate, timm/ normalization, and validation."""

    @pytest.mark.parametrize("model_name", ["vgg16", "densenet121", "inception_v3"])
    def test_create_backbone_without_drop_path_rate_support(self, model_name):
        cfg = BackboneConfig(model_name=model_name, pretrained=False, num_classes=0)
        backbone = create_backbone(cfg)
        assert isinstance(backbone, nn.Module)
        assert backbone.num_features > 0

    @pytest.mark.parametrize("model_name", ["vgg16", "densenet121", "inception_v3"])
    def test_create_feature_backbone_without_drop_path_rate_support(self, model_name):
        cfg = FeatureBackboneConfig(model_name=model_name, pretrained=False)
        backbone = create_feature_backbone(cfg)
        assert isinstance(backbone, nn.Module)
        assert len(backbone.feature_info.channels()) == 4

    def test_nonzero_drop_path_rate_is_passed_through(self, monkeypatch):
        captured: list[tuple[str, dict[str, Any]]] = []

        def fake_create_model(name, **kwargs):
            captured.append((name, kwargs))
            return nn.Identity()

        monkeypatch.setattr(timm, "create_model", fake_create_model)

        create_backbone(
            BackboneConfig(model_name="resnet18", pretrained=False, drop_path_rate=0.0)
        )
        assert "drop_path_rate" not in captured[-1][1]

        create_backbone(
            BackboneConfig(model_name="resnet18", pretrained=False, drop_path_rate=0.2)
        )
        assert captured[-1][1]["drop_path_rate"] == 0.2

        create_feature_backbone(
            FeatureBackboneConfig(
                model_name="resnet18", pretrained=False, drop_path_rate=0.15
            )
        )
        assert captured[-1][1]["drop_path_rate"] == 0.15

    def test_timm_prefix_normalized_to_hf_hub(self, monkeypatch):
        captured: list[str] = []

        def fake_create_model(name, **kwargs):
            captured.append(name)
            return nn.Identity()

        monkeypatch.setattr(timm, "create_model", fake_create_model)

        create_backbone(
            BackboneConfig(model_name="timm/resnet18.a1_in1k", pretrained=False)
        )
        assert captured[-1] == "hf-hub:timm/resnet18.a1_in1k"

        create_feature_backbone(
            FeatureBackboneConfig(model_name="timm/resnet18.a1_in1k", pretrained=False)
        )
        assert captured[-1] == "hf-hub:timm/resnet18.a1_in1k"

    def test_validate_allows_local_dir_and_deprecated_aliases(self):
        # local-dir: and local_dir: prefixes must be allowed
        _validate_timm_model_name("local-dir:/tmp/my_model")
        _validate_timm_model_name("local_dir:/tmp/my_model")

        # Deprecated timm aliases must be accepted via timm.is_model()
        _validate_timm_model_name("xception")
        _validate_timm_model_name("convnext_tiny_in22ft1k")

        # Unknown names still raise ValueError
        with pytest.raises(ValueError, match="not found in timm"):
            _validate_timm_model_name("nonexistent_backbone_xyz_999")


# ===========================================================================
# 2. core/metrics.py
# ===========================================================================


class _KwargsOnlyNumClassesMetric(torchmetrics.Metric):
    """Custom metric accepting num_classes via **kwargs but rejecting num_labels."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        if "num_labels" in kwargs:
            raise ValueError("Unexpected keyword argument: num_labels")
        if "num_classes" not in kwargs:
            raise TypeError("Missing required num_classes")
        self.num_classes = kwargs["num_classes"]

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    def compute(self) -> torch.Tensor:
        return torch.tensor(0.0)


class TestMetricsRegressions:
    """Regressions for selective auto-injected kwarg dropping and segmentation metrics."""

    def test_multiclass_accuracy_keeps_num_classes(self):
        from torchmetrics.classification import MulticlassAccuracy

        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="acc",
                    backend="torchmetrics",
                    metric_class="MulticlassAccuracy",
                    params={},
                    stages=["val"],
                )
            ],
            num_classes=7,
        )
        metric = mgr.get_val_metrics()["acc"]
        assert isinstance(metric, MulticlassAccuracy)
        assert metric.num_classes == 7

    def test_multiclass_f1_keeps_num_classes(self):
        from torchmetrics.classification import MulticlassF1Score

        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="f1",
                    backend="torchmetrics",
                    metric_class="MulticlassF1Score",
                    params={},
                    stages=["val"],
                )
            ],
            num_classes=7,
        )
        metric = mgr.get_val_metrics()["f1"]
        assert isinstance(metric, MulticlassF1Score)
        assert metric.num_classes == 7

    def test_multilabel_accuracy_keeps_num_labels(self):
        from torchmetrics.classification import MultilabelAccuracy

        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="ml_acc",
                    backend="torchmetrics",
                    metric_class="MultilabelAccuracy",
                    params={},
                    stages=["val"],
                )
            ],
            num_classes=5,
        )
        metric = mgr.get_val_metrics()["ml_acc"]
        assert isinstance(metric, MultilabelAccuracy)
        assert metric.num_labels == 5

    def test_accuracy_and_jaccard_factory_metrics(self):
        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="mc_acc",
                    backend="torchmetrics",
                    metric_class="Accuracy",
                    params={"task": "multiclass"},
                    stages=["val"],
                ),
                MetricConfig(
                    name="ml_acc",
                    backend="torchmetrics",
                    metric_class="Accuracy",
                    params={"task": "multilabel"},
                    stages=["val"],
                ),
                MetricConfig(
                    name="iou",
                    backend="torchmetrics",
                    metric_class="JaccardIndex",
                    params={"task": "multiclass"},
                    stages=["val"],
                ),
                MetricConfig(
                    name="map",
                    backend="torchmetrics",
                    metric_class="MeanAveragePrecision",
                    params={"box_format": "xyxy"},
                    stages=["val"],
                ),
            ],
            num_classes=6,
        )
        val_metrics = mgr.get_val_metrics()
        assert val_metrics["mc_acc"].num_classes == 6
        assert val_metrics["ml_acc"].num_labels == 6
        assert val_metrics["iou"].num_classes == 6
        assert isinstance(
            val_metrics["map"], torchmetrics.detection.MeanAveragePrecision
        )

    @pytest.mark.parametrize(
        "metric_class", ["MeanIoU", "DiceScore", "GeneralizedDiceScore"]
    )
    def test_torchmetrics_segmentation_metrics_discovered(self, metric_class):
        import torchmetrics.segmentation as tm_seg

        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="seg",
                    backend="torchmetrics",
                    metric_class=metric_class,
                    params={},
                    stages=["val"],
                )
            ],
            num_classes=4,
        )
        metric = mgr.get_val_metrics()["seg"]
        assert isinstance(metric, getattr(tm_seg, metric_class))
        assert metric.num_classes == 4

    def test_custom_kwargs_only_metric_drops_only_rejected_key(self):
        mgr = MetricManager(
            configs=[
                MetricConfig(
                    name="custom",
                    backend="custom",
                    metric_class=f"{__name__}._KwargsOnlyNumClassesMetric",
                    params={},
                    stages=["val"],
                )
            ],
            num_classes=9,
        )
        metric = mgr.get_val_metrics()["custom"]
        assert isinstance(metric, _KwargsOnlyNumClassesMetric)
        assert metric.num_classes == 9


# ===========================================================================
# 3. core/loggers.py
# ===========================================================================


class TestLoggersRegressions:
    """Regressions for helpful ImportError on missing logger backends."""

    @pytest.mark.parametrize(
        ("backend", "cls_name", "params", "expected_msg"),
        [
            (
                "mlflow",
                "MLFlowLogger",
                {"experiment_name": "exp"},
                "pip install mlflow",
            ),
            (
                "wandb",
                "WandbLogger",
                {"project": "proj"},
                "pip install wandb",
            ),
            (
                "tensorboard",
                "TensorBoardLogger",
                {"save_dir": "/tmp/tb"},
                "pip install tensorboard",
            ),
        ],
    )
    def test_missing_backend_dependency_raises_helpful_import_error(
        self, monkeypatch, backend, cls_name, params, expected_msg
    ):
        import pytorch_lightning.loggers as pl_loggers

        def _raise_missing(**kwargs):
            raise ModuleNotFoundError(f"No module named '{backend}'")

        monkeypatch.setattr(pl_loggers, cls_name, _raise_missing)

        with pytest.raises(ImportError, match=expected_msg):
            LoggerManager(configs=[LoggerConfig(backend=backend, params=params)])


# ===========================================================================
# 4. core/utils.py
# ===========================================================================


class TestSeedEverythingRegressions:
    """Regressions for resetting deterministic algorithms flag."""

    def test_deterministic_false_resets_global_pytorch_determinism(self):
        try:
            seed_everything(42, deterministic=True)
            assert torch.are_deterministic_algorithms_enabled() is True

            seed_everything(42, deterministic=False)
            assert torch.are_deterministic_algorithms_enabled() is False
            assert torch.backends.cudnn.deterministic is False
            assert torch.backends.cudnn.benchmark is True
        finally:
            torch.use_deterministic_algorithms(False)


# ===========================================================================
# 5. training/trainer.py
# ===========================================================================


class _TinyValLossModule(pl.LightningModule):
    def __init__(self, val_loss_value: float = 0.1234):
        super().__init__()
        self.layer = nn.Linear(4, 2)
        self._val_loss_value = val_loss_value

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.cross_entropy(self(x), y)
        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        self.log(
            "val/loss",
            torch.tensor(self._val_loss_value),
            prog_bar=False,
            on_epoch=True,
        )

    def test_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.cross_entropy(self(x), y)
        self.log("test/loss", loss)
        return {"preds": self(x).argmax(dim=-1), "targets": y}

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


class TestAutoTrainerRegressions:
    """Regressions for AutoTrainer checkpointing, test(), tuning, and config."""

    def test_best_checkpoint_formats_real_metric_value_without_subdirectory(
        self, tmp_path
    ):
        X = torch.randn(8, 4)
        y = torch.randint(0, 2, (8,))
        loader = DataLoader(TensorDataset(X, y), batch_size=4)

        model = _TinyValLossModule(val_loss_value=0.1234)
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            tuner_config=False,
            default_root_dir=str(tmp_path),
            checkpoint_monitor="val/loss",
            checkpoint_mode="min",
        )
        trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)

        ckpt_dir = tmp_path / "checkpoints"
        ckpts = list(ckpt_dir.glob("*.ckpt"))
        assert len(ckpts) == 1
        assert ckpts[0].name == "best-0-0.1234.ckpt"
        # Ensure no nested subdirectory like "val/" was created inside checkpoints/
        assert not (ckpt_dir / "val").exists()

    def test_test_signature_matches_pl_trainer_and_forwards_weights_only(
        self, monkeypatch
    ):
        sig = inspect.signature(AutoTrainer.test)
        assert list(sig.parameters.keys()) == [
            "self",
            "model",
            "dataloaders",
            "ckpt_path",
            "verbose",
            "datamodule",
            "weights_only",
        ]
        fit_sig = inspect.signature(AutoTrainer.fit)
        assert "weights_only" in fit_sig.parameters

        fit_calls: list[dict[str, Any]] = []
        test_calls: list[dict[str, Any]] = []

        def fake_super_fit(self, *args, **kwargs):
            fit_calls.append(kwargs)

        def fake_super_test(self, *args, **kwargs):
            test_calls.append(kwargs)
            return []

        monkeypatch.setattr(pl.Trainer, "fit", fake_super_fit)
        monkeypatch.setattr(pl.Trainer, "test", fake_super_test)

        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            tuner_config=False,
        )
        model = _TinyValLossModule()
        trainer.fit(model, weights_only=False)
        assert fit_calls[-1]["weights_only"] is False

        trainer.test(model, ckpt_path=None, weights_only=True)
        assert test_calls[-1]["weights_only"] is True

    def test_unfitted_trainer_test_does_not_load_stale_cwd_checkpoint(
        self, tmp_path, monkeypatch
    ):
        # Create a stale checkpoint in CWD/checkpoints/
        stale_dir = tmp_path / "checkpoints"
        stale_dir.mkdir()
        stale_ckpt = stale_dir / "best-0-0.0100.ckpt"
        stale_ckpt.write_bytes(b"not a valid checkpoint")

        monkeypatch.chdir(tmp_path)

        # Default default_root_dir="." with freshly passed model must NOT load stale ckpt
        trainer_default = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            tuner_config=False,
        )
        model = _TinyValLossModule()
        resolved = trainer_default._resolve_best_ckpt_path(model=model)
        assert resolved is None

        # Explicit default_root_dir SHOULD still discover disk checkpoint for CLI test-after-fit
        trainer_explicit = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            tuner_config=False,
            default_root_dir=str(tmp_path),
        )
        resolved_explicit = trainer_explicit._resolve_best_ckpt_path(model=model)
        assert resolved_explicit == str(stale_ckpt)

        # Explicit ModelCheckpoint(dirpath=...) SHOULD also discover disk checkpoint
        cb = pl.callbacks.ModelCheckpoint(
            dirpath=str(stale_dir), monitor="val/loss", mode="min"
        )
        trainer_explicit_cb = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            tuner_config=False,
            callbacks=[cb],
        )
        assert trainer_explicit_cb._resolve_best_ckpt_path(model=model) == str(
            stale_ckpt
        )

    def test_deterministic_forwarded_including_warn(self):
        try:
            AutoTrainer(
                max_epochs=1,
                accelerator="cpu",
                logger=False,
                enable_checkpointing=False,
                tuner_config=False,
                deterministic=True,
            )
            assert torch.are_deterministic_algorithms_enabled() is True
            assert torch.is_deterministic_algorithms_warn_only_enabled() is False

            AutoTrainer(
                max_epochs=1,
                accelerator="cpu",
                logger=False,
                enable_checkpointing=False,
                tuner_config=False,
                deterministic="warn",
            )
            assert torch.are_deterministic_algorithms_enabled() is True
            assert torch.is_deterministic_algorithms_warn_only_enabled() is True
        finally:
            torch.use_deterministic_algorithms(False)

    def test_fit_skips_tuning_when_resuming_from_ckpt_path(self, monkeypatch):
        tuning_called = False

        def fake_run_tuning(self, *args, **kwargs):
            nonlocal tuning_called
            tuning_called = True

        monkeypatch.setattr(AutoTrainer, "_run_tuning", fake_run_tuning)
        monkeypatch.setattr(pl.Trainer, "fit", lambda self, *a, **kw: None)

        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            tuner_config=TunerConfig(auto_lr=True, auto_batch_size=False),
        )
        model = _TinyValLossModule()

        trainer.fit(model, ckpt_path="resume.ckpt")
        assert tuning_called is False

        trainer.fit(model, ckpt_path=None)
        assert tuning_called is True

    def test_default_auto_batch_size_disabled_on_cpu_and_multi_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

        # Single GPU auto -> enabled
        # Patch pl.Trainer.__init__ so we don't try to initialize non-existent CUDA devices
        monkeypatch.setattr(pl.Trainer, "__init__", lambda self, **kw: None)

        t_single = AutoTrainer(accelerator="auto", devices="auto")
        assert t_single.tuner_config.auto_batch_size is True

        # CPU accelerator -> disabled even when CUDA is available
        t_cpu = AutoTrainer(accelerator="cpu", devices=1)
        assert t_cpu.tuner_config.auto_batch_size is False

        # devices > 1 -> disabled
        t_multi_int = AutoTrainer(accelerator="gpu", devices=2)
        assert t_multi_int.tuner_config.auto_batch_size is False

        # devices as list of >1 -> disabled
        t_multi_list = AutoTrainer(accelerator="gpu", devices=[0, 1])
        assert t_multi_list.tuner_config.auto_batch_size is False

        # strategy="ddp" -> disabled
        t_ddp = AutoTrainer(accelerator="gpu", devices=1, strategy="ddp")
        assert t_ddp.tuner_config.auto_batch_size is False

        # devices="auto" with device_count() > 1 -> disabled
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        t_auto_multi = AutoTrainer(accelerator="auto", devices="auto")
        assert t_auto_multi.tuner_config.auto_batch_size is False

    def test_devices_annotation_accepts_list_of_int(self):
        sig = inspect.signature(AutoTrainer.__init__)
        ann = str(sig.parameters["devices"].annotation)
        assert "list[int]" in ann

    def test_single_callback_accepted(self):
        cb = pl.callbacks.EarlyStopping(monitor="val/loss")
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            tuner_config=False,
            callbacks=cb,
        )
        assert cb in trainer.callbacks


# ===========================================================================
# 6. callbacks/json_progress.py
# ===========================================================================


class _DummyTrainer:
    def __init__(
        self,
        *,
        is_global_zero: bool = True,
        sanity_checking: bool = False,
        is_tuning: bool = False,
        num_test_batches: list[int] | None = None,
        datamodule: Any = None,
        lightning_module: Any = None,
    ):
        self.is_global_zero = is_global_zero
        self.sanity_checking = sanity_checking
        self._is_tuning = is_tuning
        self.max_epochs = 2
        self.current_epoch = 0
        self.global_step = 1
        self.estimated_stepping_batches = 10
        self.fast_dev_run = False
        self.callback_metrics = {"val/loss": torch.tensor(0.5)}
        self.num_test_batches = (
            num_test_batches if num_test_batches is not None else [5]
        )
        self.datamodule = datamodule
        self.lightning_module = lightning_module


class TestJsonProgressRegressions:
    """Regressions for JsonProgressCallback safety, RFC 8259 JSON, and DDP guards."""

    def test_emit_every_n_steps_validation(self):
        with pytest.raises(ValueError, match="emit_every_n_steps"):
            JsonProgressCallback(emit_every_n_steps=0)
        with pytest.raises(ValueError, match="emit_every_n_steps"):
            JsonProgressCallback(emit_every_n_steps=-3)

    def test_emit_sanitizes_nan_inf_and_creates_parent_dirs(self, tmp_path, capsys):
        log_path = tmp_path / "nested" / "sub" / "progress.ndjson"
        _emit(
            {
                "event": "epoch_end",
                "loss": float("nan"),
                "pos_inf": float("inf"),
                "neg_inf": float("-inf"),
                "nested": {
                    "t_nan": torch.tensor(float("nan")),
                    "arr": [1.0, float("inf")],
                },
            },
            log_file=log_path,
        )

        assert log_path.is_file()
        raw_line = log_path.read_text().strip()

        def _reject_constant(val):
            raise ValueError(f"Non-standard JSON constant: {val}")

        parsed = json.loads(raw_line, parse_constant=_reject_constant)
        assert parsed["loss"] is None
        assert parsed["pos_inf"] is None
        assert parsed["neg_inf"] is None
        assert parsed["nested"]["t_nan"] is None
        assert parsed["nested"]["arr"] == [1.0, None]

        # Stdout line must also be valid RFC 8259 JSON
        stdout_line = capsys.readouterr().out.strip()
        assert json.loads(stdout_line, parse_constant=_reject_constant)["loss"] is None

    def test_sanity_checking_suppressed_on_validation_epoch_end(self, capsys):
        cb = JsonProgressCallback(emit_every_n_steps=1)
        pl_mod = _TinyValLossModule()

        cb.on_validation_epoch_end(_DummyTrainer(sanity_checking=True), pl_mod)
        assert capsys.readouterr().out == ""

        cb.on_validation_epoch_end(_DummyTrainer(sanity_checking=False), pl_mod)
        out = capsys.readouterr().out.strip()
        assert json.loads(out)["event"] == "validation_end"

    def test_nonzero_rank_suppresses_all_hooks(self, capsys):
        cb = JsonProgressCallback(emit_every_n_steps=1)
        trainer = _DummyTrainer(is_global_zero=False)
        pl_mod = _TinyValLossModule()

        cb.on_fit_start(trainer, pl_mod)
        cb.on_train_epoch_start(trainer, pl_mod)
        cb.on_train_batch_end(trainer, pl_mod, {"loss": torch.tensor(1.0)}, None, 0)
        cb.on_train_epoch_end(trainer, pl_mod)
        cb.on_validation_epoch_end(trainer, pl_mod)
        cb.on_fit_end(trainer, pl_mod)
        cb.on_test_start(trainer, pl_mod)
        cb.on_test_batch_end(
            trainer,
            pl_mod,
            {"preds": torch.tensor([0]), "targets": torch.tensor([0])},
            None,
            0,
            dataloader_idx=0,
        )
        cb.on_test_epoch_end(trainer, pl_mod)
        cb.on_exception(trainer, pl_mod, RuntimeError("boom"))

        assert capsys.readouterr().out == ""

    def test_on_exception_skips_during_tuning(self, capsys):
        cb = JsonProgressCallback()
        pl_mod = _TinyValLossModule()

        cb.on_exception(_DummyTrainer(is_tuning=True), pl_mod, RuntimeError("oom"))
        assert capsys.readouterr().out == ""

        cb.on_exception(_DummyTrainer(is_tuning=False), pl_mod, RuntimeError("fatal"))
        ev = json.loads(capsys.readouterr().out.strip())
        assert ev["event"] == "error"
        assert ev["message"] == "fatal"

    def test_build_confusion_data_edge_cases(self):
        trainer = _DummyTrainer()

        # Empty tensors -> None
        assert (
            _build_confusion_data(
                [torch.tensor([], dtype=torch.long)],
                [torch.tensor([], dtype=torch.long)],
                trainer,
            )
            is None
        )

        # Negative targets filtered out
        cm = _build_confusion_data(
            [torch.tensor([0, 1, 0])],
            [torch.tensor([-100, 1, -1])],
            trainer,
        )
        assert cm is not None
        assert cm["confusion_matrix"]["matrix"] == [[0, 0], [0, 1]]

        # All negative targets -> None
        assert (
            _build_confusion_data(
                [torch.tensor([0, 1])],
                [torch.tensor([-1, -100])],
                trainer,
            )
            is None
        )

        # Unseen trailing classes preserved from dm.class_names
        dm = types.SimpleNamespace(class_names=["cat", "dog", "bird", "fish"])
        trainer_dm = _DummyTrainer(datamodule=dm)
        cm_dm = _build_confusion_data(
            [torch.tensor([0, 1])],
            [torch.tensor([0, 1])],
            trainer_dm,
        )
        assert cm_dm is not None
        assert len(cm_dm["confusion_matrix"]["matrix"]) == 4
        assert cm_dm["confusion_matrix"]["labels"] == ["cat", "dog", "bird", "fish"]

        # Unseen trailing classes preserved from lightning_module.num_classes
        mod = types.SimpleNamespace(num_classes=5)
        trainer_mod = _DummyTrainer(lightning_module=mod)
        cm_mod = _build_confusion_data(
            [torch.tensor([0, 1])],
            [torch.tensor([0, 1])],
            trainer_mod,
        )
        assert cm_mod is not None
        assert len(cm_mod["confusion_matrix"]["matrix"]) == 5

    def test_on_test_batch_end_uses_dataloader_idx(self, capsys):
        cb = JsonProgressCallback(emit_every_n_steps=1)
        trainer = _DummyTrainer(num_test_batches=[3, 7])
        pl_mod = _TinyValLossModule()

        cb.on_test_batch_end(trainer, pl_mod, {}, None, 0, dataloader_idx=1)
        ev = json.loads(capsys.readouterr().out.strip())
        assert ev["total_batches"] == 7

        # Out-of-bounds dataloader_idx does not raise IndexError
        cb.on_test_batch_end(trainer, pl_mod, {}, None, 0, dataloader_idx=5)
        ev2 = json.loads(capsys.readouterr().out.strip())
        assert ev2["total_batches"] == 0

    def test_evaluate_on_loader_restores_train_mode_on_exception(self):
        model = _TinyValLossModule()
        model.train()
        assert model.training is True

        def _failing_loader():
            yield (torch.randn(2, 4), torch.tensor([0, 1]))
            raise RuntimeError("loader failure")

        with pytest.raises(RuntimeError, match="loader failure"):
            _evaluate_on_loader(model, _failing_loader())

        assert model.training is True


# ===========================================================================
# 7. cli/interpret_cli.py
# ===========================================================================


class _PureLinearModel(nn.Module):
    """Non-Conv2d model (like a pure MLP / ViT without Conv2d) returning logits."""

    def __init__(self, target_class: int = 2, num_classes: int = 4):
        super().__init__()
        self.proj = nn.Linear(3, num_classes)
        self._target_class = target_class

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], 4, device=x.device)
        out[:, self._target_class] = 10.0
        return out


class _DummySegModel(nn.Module):
    """Segmentation-like model returning [B, C, H, W] logits."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], 3, 8, 8, device=x.device)
        # Class 2 dominates non-background pixels
        out[:, 2, :, :] = 5.0
        out[:, 0, :2, :2] = 10.0
        return out


class _DummyDetectorModel(nn.Module):
    """Detector-like model with predict() returning detections."""

    def __init__(self, with_detections: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1)
        self._with_detections = with_detections

    def predict(self, x: torch.Tensor):
        if not self._with_detections:
            return [
                {
                    "boxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long),
                }
            ]
        return [
            {
                "boxes": torch.tensor([[1.0, 1.0, 10.0, 10.0], [2.0, 2.0, 20.0, 20.0]]),
                "scores": torch.tensor([0.4, 0.9]),
                "labels": torch.tensor([1, 3]),
            }
        ]


class TestInterpretCliRegressions:
    """Regressions for interpret_cli predicted class, non-classification tasks, and YAML."""

    def test_get_predicted_class_without_conv2d_or_hooks(self):
        img = Image.fromarray((np.random.rand(32, 32, 3) * 255).astype(np.uint8))
        model = _PureLinearModel(target_class=2)
        pred = interpret_cli._get_predicted_class(model, img)
        assert pred == 2
        # Verify no forward/backward hooks were leaked onto any module
        for mod in model.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._backward_hooks) == 0

    def test_get_predicted_class_segmentation_and_detection(self):
        img = Image.fromarray((np.random.rand(32, 32, 3) * 255).astype(np.uint8))

        seg_model = _DummySegModel()
        assert interpret_cli._get_predicted_class(seg_model, img) == 2

        det_model = _DummyDetectorModel(with_detections=True)
        assert (
            interpret_cli._get_predicted_class(
                det_model, img, task_class="ObjectDetector"
            )
            == 3
        )

        empty_det = _DummyDetectorModel(with_detections=False)
        assert (
            interpret_cli._get_predicted_class(
                empty_det, img, task_class="ObjectDetector"
            )
            is None
        )

    def test_run_method_supports_segmentation_and_detection(self, tmp_path):
        import autotimm as at

        img = Image.fromarray((np.random.rand(64, 64, 3) * 255).astype(np.uint8))

        seg = at.SemanticSegmentor(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            head_type="fcn",
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        seg.eval()
        out_path, err = interpret_cli._run_method(
            seg, img, "gradcam", str(tmp_path), task_class="SemanticSegmentor"
        )
        assert err is None
        assert out_path is not None and Path(out_path).is_file()

        # Unsupported method for segmentation returns a clean error message
        bad_path, bad_err = interpret_cli._run_method(
            seg, img, "attention_rollout", str(tmp_path), task_class="SemanticSegmentor"
        )
        assert bad_path is None
        assert bad_err is not None and "not supported" in bad_err

        det = at.ObjectDetector(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        det.eval()
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        det_path, det_err = interpret_cli._run_method(
            det, img, "gradcam", str(det_dir), task_class="ObjectDetector"
        )
        assert det_err is None
        assert det_path is not None and Path(det_path).is_file()

    def test_parse_hparams_yaml_supports_python_tuple(self, tmp_path):
        hp_file = tmp_path / "hparams.yaml"
        hp_file.write_text(
            "backbone: resnet18\n"
            "num_classes: 5\n"
            "out_indices: !!python/tuple [1, 2, 3, 4]\n"
        )
        parsed = interpret_cli._parse_hparams_yaml(str(hp_file))
        assert parsed["backbone"] == "resnet18"
        assert parsed["num_classes"] == 5
        assert parsed["out_indices"] == (1, 2, 3, 4)

    def test_load_model_unwraps_init_args_from_hparams_yaml(
        self, tmp_path, monkeypatch
    ):
        hp_file = tmp_path / "hparams.yaml"
        hp_file.write_text(
            "class_path: autotimm.ImageClassifier\n"
            "seed_everything: 123\n"
            "init_args:\n"
            "  backbone: resnet18\n"
            "  num_classes: 7\n"
        )
        captured: dict[str, Any] = {}

        class _FakeTask:
            @classmethod
            def load_from_checkpoint(cls, checkpoint, map_location="cpu", **kwargs):
                captured["checkpoint"] = checkpoint
                captured["kwargs"] = kwargs
                return nn.Linear(4, 7)

        monkeypatch.setattr(
            interpret_cli, "_resolve_task_class", lambda name: _FakeTask
        )

        model = interpret_cli._load_model(
            checkpoint="dummy.ckpt",
            task_class_name="ImageClassifier",
            hparams_yaml=str(hp_file),
        )
        assert isinstance(model, nn.Linear)
        assert captured["kwargs"]["backbone"] == "resnet18"
        assert captured["kwargs"]["num_classes"] == 7
        assert captured["kwargs"]["compile_model"] is False
