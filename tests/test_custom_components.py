"""Comprehensive tests for custom metrics, optimizers, and schedulers across all 5 tasks."""

from __future__ import annotations

import math
from typing import Any

import pytest
import pytorch_lightning as pl
import timm.optim
import timm.scheduler
import torch
import torchmetrics
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autotimm.core.backbone import BackboneConfig, FeatureBackboneConfig
from autotimm.core.metrics import MetricConfig
from autotimm.tasks.classification import ImageClassifier
from autotimm.tasks.instance_segmentation import InstanceSegmentor
from autotimm.tasks.object_detection import ObjectDetector
from autotimm.tasks.semantic_segmentation import SemanticSegmentor
from autotimm.tasks.yolox_detector import YOLOXDetector
from autotimm.training.trainer import AutoTrainer


# ---------------------------------------------------------------------------
# Custom metric, optimizer, and scheduler fixtures / helpers
# ---------------------------------------------------------------------------


class CustomCountingMetric(torchmetrics.Metric):
    """Custom torchmetrics.Metric compatible with classification & segmentation tensors."""

    full_state_update: bool = False

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.add_state("correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        self.correct += (preds == target).float().sum()
        self.total += float(target.numel())

    def compute(self) -> torch.Tensor:
        return (self.correct / self.total.clamp(min=1.0)) * self.scale


class CustomDetectionMetric(nn.Module):
    """Custom nn.Module metric for detection / instance segmentation list outputs."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.num_images = 0

    def update(
        self, preds: list[dict[str, Any]], targets: list[dict[str, Any]]
    ) -> None:
        self.num_images += len(preds)

    def compute(self) -> torch.Tensor:
        return torch.tensor(float(self.num_images) * self.scale)

    def reset(self) -> None:
        self.num_images = 0


class CustomSGDOptimizer(torch.optim.SGD):
    """Top-level custom Optimizer subclass with an extra tag parameter."""

    def __init__(
        self, params, lr: float = 1e-3, weight_decay: float = 0.0, tag: str = "custom"
    ):
        self.tag = tag
        super().__init__(params, lr=lr, weight_decay=weight_decay, momentum=0.9)


class CustomNoWDOptimizer(torch.optim.Optimizer):
    """Custom Optimizer subclass that intentionally does NOT accept weight_decay."""

    def __init__(self, params, lr: float = 1e-3):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-lr)
        return loss


class CustomDecayScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Top-level custom LRScheduler subclass multiplying LR by decay**epoch."""

    def __init__(
        self, optimizer: torch.optim.Optimizer, decay: float = 0.5, last_epoch: int = -1
    ):
        self.decay = decay
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        return [base_lr * (self.decay**self.last_epoch) for base_lr in self.base_lrs]


def _make_task(task_name: str, **overrides: Any):
    """Instantiate any of the 5 AutoTimm task classes offline (pretrained=False)."""
    common: dict[str, Any] = dict(
        num_classes=3,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    common.update(overrides)

    if task_name == "cls":
        return ImageClassifier(
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            **common,
        )
    if task_name == "seg":
        common.setdefault("head_type", "fcn")
        return SemanticSegmentor(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            **common,
        )
    if task_name == "det":
        return ObjectDetector(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            **common,
        )
    if task_name == "inst":
        return InstanceSegmentor(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            **common,
        )
    if task_name == "yolox":
        return YOLOXDetector(
            model_name="yolox-nano",
            **common,
        )
    raise ValueError(f"Unknown task_name: {task_name}")


ALL_TASKS = ("cls", "seg", "det", "inst", "yolox")


class _TinyClsDataModule(pl.LightningDataModule):
    def __init__(
        self,
        num_samples: int = 8,
        batch_size: int = 4,
        image_size: int = 32,
        num_classes: int = 3,
    ):
        super().__init__()
        torch.manual_seed(0)
        self.batch_size = batch_size
        x = torch.randn(num_samples, 3, image_size, image_size)
        y = torch.randint(0, num_classes, (num_samples,))
        self._train_ds = TensorDataset(x, y)
        self._val_ds = TensorDataset(x[:batch_size], y[:batch_size])

    def train_dataloader(self):
        return DataLoader(self._train_ds, batch_size=self.batch_size, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self._val_ds, batch_size=self.batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# 1. Custom metrics across all 5 tasks (all 4 forms + stage isolation)
# ---------------------------------------------------------------------------


class TestCustomMetricsAllTasks:
    @pytest.mark.parametrize("task_name", ["cls", "seg"])
    @pytest.mark.parametrize("form", ["dotted_path", "class", "factory", "instance"])
    def test_cls_and_seg_custom_metrics_four_forms_and_stage_isolation(
        self, task_name: str, form: str
    ):
        original_instance = CustomCountingMetric(scale=2.0)

        if form == "dotted_path":
            metric_class: Any = f"{__name__}.CustomCountingMetric"
            params: dict[str, Any] = {"scale": 2.0}
        elif form == "class":
            metric_class = CustomCountingMetric
            params = {"scale": 2.0}
        elif form == "factory":
            metric_class = lambda scale=1.0: CustomCountingMetric(scale=scale)  # noqa: E731
            params = {"scale": 2.0}
        else:
            metric_class = original_instance
            params = {}

        cfg = MetricConfig(
            name="custom_acc",
            backend="custom",
            metric_class=metric_class,
            params=params,
            stages=["train", "val", "test"],
        )
        model = _make_task(task_name, metrics=[cfg], scheduler=None)

        tr_m = model.train_metrics["custom_acc"]
        va_m = model.val_metrics["custom_acc"]
        te_m = model.test_metrics["custom_acc"]

        assert isinstance(tr_m, CustomCountingMetric)
        assert isinstance(va_m, CustomCountingMetric)
        assert isinstance(te_m, CustomCountingMetric)
        assert tr_m.scale == 2.0

        # Distinct instances per stage (and distinct from caller's original instance)
        assert tr_m is not va_m
        assert va_m is not te_m
        assert tr_m is not te_m
        if form == "instance":
            assert tr_m is not original_instance
            assert va_m is not original_instance
            assert te_m is not original_instance

        # Stage isolation: updating val must not affect train, test, or original
        va_m.update(torch.tensor([0, 1]), torch.tensor([0, 1]))
        assert va_m.compute().item() == pytest.approx(2.0)
        assert tr_m.total.item() == 0.0
        assert te_m.total.item() == 0.0
        assert original_instance.total.item() == 0.0

        # Verify actual step execution
        model.eval()
        if task_name == "cls":
            model.validation_step((torch.randn(2, 3, 32, 32), torch.tensor([0, 1])), 0)
        else:
            model.validation_step(
                {
                    "image": torch.randn(2, 3, 32, 32),
                    "mask": torch.randint(0, 3, (2, 32, 32)),
                },
                0,
            )

    @pytest.mark.parametrize("task_name", ["det", "inst", "yolox"])
    @pytest.mark.parametrize("form", ["dotted_path", "class", "factory", "instance"])
    def test_detection_and_instance_custom_metrics_four_forms_and_stage_isolation(
        self, task_name: str, form: str
    ):
        original_instance = CustomDetectionMetric(scale=3.0)

        if form == "dotted_path":
            metric_class: Any = f"{__name__}.CustomDetectionMetric"
            params: dict[str, Any] = {"scale": 3.0}
        elif form == "class":
            metric_class = CustomDetectionMetric
            params = {"scale": 3.0}
        elif form == "factory":
            metric_class = lambda scale=1.0: CustomDetectionMetric(scale=scale)  # noqa: E731
            params = {"scale": 3.0}
        else:
            metric_class = original_instance
            params = {}

        cfg = MetricConfig(
            name="custom_det",
            backend="custom",
            metric_class=metric_class,
            params=params,
            stages=["val", "test"],
        )
        model = _make_task(task_name, metrics=[cfg], scheduler=None)

        va_m = model.val_metrics["custom_det"]
        te_m = model.test_metrics["custom_det"]

        assert isinstance(va_m, CustomDetectionMetric)
        assert isinstance(te_m, CustomDetectionMetric)
        assert va_m.scale == 3.0

        # Stage isolation
        assert va_m is not te_m
        if form == "instance":
            assert va_m is not original_instance
            assert te_m is not original_instance

        va_m.update([{"boxes": torch.zeros(0, 4)}], [{"boxes": torch.zeros(0, 4)}])
        assert va_m.compute().item() == pytest.approx(3.0)
        assert te_m.num_images == 0
        assert original_instance.num_images == 0


# ---------------------------------------------------------------------------
# 2. Custom & dynamic optimizers across all 5 tasks
# ---------------------------------------------------------------------------


class TestCustomOptimizersAllTasks:
    @pytest.mark.parametrize("task_name", ALL_TASKS)
    def test_dict_class_factory_optimizers(self, task_name: str):
        # 1. Dict config
        m_dict = _make_task(
            task_name,
            optimizer={
                "class": f"{__name__}.CustomSGDOptimizer",
                "params": {"lr": 0.02, "tag": "from_dict"},
            },
            scheduler=None,
        )
        opt_dict = m_dict.configure_optimizers()["optimizer"]
        assert isinstance(opt_dict, CustomSGDOptimizer)
        assert opt_dict.tag == "from_dict"
        assert opt_dict.param_groups[0]["lr"] == pytest.approx(0.02)

        # 2. Direct Optimizer subclass
        m_cls = _make_task(
            task_name,
            lr=0.03,
            optimizer=CustomSGDOptimizer,
            optimizer_kwargs={"tag": "direct_cls"},
            scheduler=None,
        )
        opt_cls = m_cls.configure_optimizers()["optimizer"]
        assert isinstance(opt_cls, CustomSGDOptimizer)
        assert opt_cls.tag == "direct_cls"
        assert opt_cls.param_groups[0]["lr"] == pytest.approx(0.03)

        # 3. Factory callable (no extra kwargs & with optimizer_kwargs)
        m_fn = _make_task(
            task_name,
            optimizer=lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.8),
            scheduler=None,
        )
        opt_fn = m_fn.configure_optimizers()["optimizer"]
        assert isinstance(opt_fn, torch.optim.SGD)
        assert opt_fn.param_groups[0]["lr"] == pytest.approx(0.05)
        assert opt_fn.param_groups[0]["momentum"] == pytest.approx(0.8)

        m_fn_kw = _make_task(
            task_name,
            optimizer=lambda params, lr=1e-3: torch.optim.Adam(params, lr=lr),
            optimizer_kwargs={"lr": 0.007},
            scheduler=None,
        )
        opt_fn_kw = m_fn_kw.configure_optimizers()["optimizer"]
        assert isinstance(opt_fn_kw, torch.optim.Adam)
        assert opt_fn_kw.param_groups[0]["lr"] == pytest.approx(0.007)

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    @pytest.mark.parametrize(
        "opt_name,expected_cls",
        [
            ("radam", torch.optim.RAdam),
            ("nadam", torch.optim.NAdam),
            ("adagrad", torch.optim.Adagrad),
            ("adadelta", torch.optim.Adadelta),
            ("adamax", torch.optim.Adamax),
            ("asgd", torch.optim.ASGD),
            ("lion", timm.optim.Lion),
            ("adabelief", timm.optim.AdaBelief),
            ("adamp", timm.optim.AdamP),
            ("lamb", timm.optim.Lamb),
        ],
    )
    def test_dynamic_torch_and_timm_optimizers(
        self, task_name: str, opt_name: str, expected_cls: type
    ):
        model = _make_task(task_name, optimizer=opt_name, lr=2e-3, scheduler=None)
        opt = model.configure_optimizers()["optimizer"]
        assert isinstance(opt, expected_cls)
        assert opt.param_groups[0]["lr"] == pytest.approx(2e-3)

    @pytest.mark.parametrize(
        "opt_spec,expected_cls",
        [
            ("lbfgs", torch.optim.LBFGS),
            ("rprop", torch.optim.Rprop),
            ("sparseadam", torch.optim.SparseAdam),
            (CustomNoWDOptimizer, CustomNoWDOptimizer),
        ],
    )
    def test_optimizers_without_weight_decay_arg(
        self, opt_spec: Any, expected_cls: type
    ):
        model = _make_task(
            "cls",
            optimizer=opt_spec,
            lr=1e-2,
            weight_decay=1e-4,
            scheduler=None,
        )
        opt = model.configure_optimizers()["optimizer"]
        assert isinstance(opt, expected_cls)

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    def test_sgd_default_momentum_and_yolox_nesterov(self, task_name: str):
        model = _make_task(task_name, optimizer="sgd", lr=0.01, scheduler=None)
        opt = model.configure_optimizers()["optimizer"]
        assert isinstance(opt, torch.optim.SGD)
        assert opt.param_groups[0]["momentum"] == pytest.approx(0.9)
        if task_name == "yolox":
            assert opt.param_groups[0]["nesterov"] is True
        else:
            assert opt.param_groups[0]["nesterov"] is False

        # Explicit momentum=0.0 must not crash on YOLOX with nesterov=True
        m_zero = _make_task(
            task_name,
            optimizer="sgd",
            optimizer_kwargs={"momentum": 0.0},
            scheduler=None,
        )
        opt_zero = m_zero.configure_optimizers()["optimizer"]
        assert opt_zero.param_groups[0]["momentum"] == 0.0
        assert opt_zero.param_groups[0]["nesterov"] is False

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    @pytest.mark.parametrize(
        "opt_spec",
        [
            "radam",
            "lion",
            CustomSGDOptimizer,
            {"class": f"{__name__}.CustomSGDOptimizer", "params": {"tag": "ft"}},
            lambda params: torch.optim.AdamW(params, lr=1e-3),
        ],
        ids=["radam", "lion", "direct-cls", "dict-cls", "factory"],
    )
    def test_custom_optimizers_with_backbone_lr_mult_and_layer_decay(
        self, task_name: str, opt_spec: Any
    ):
        # backbone_lr_mult
        m_mult = _make_task(
            task_name,
            lr=1e-3,
            backbone_lr_mult=0.1,
            optimizer=opt_spec,
            scheduler=None,
        )
        opt_mult = m_mult.configure_optimizers()["optimizer"]
        assert len(opt_mult.param_groups) == 2
        lrs = sorted(g["lr"] for g in opt_mult.param_groups)
        assert math.isclose(lrs[0], 1e-4, rel_tol=1e-6)
        assert math.isclose(lrs[1], 1e-3, rel_tol=1e-6)

        # layer_decay
        m_ld = _make_task(
            task_name,
            lr=1e-3,
            layer_decay=0.75,
            optimizer=opt_spec,
            scheduler=None,
        )
        opt_ld = m_ld.configure_optimizers()["optimizer"]
        assert len(opt_ld.param_groups) > 2
        group_lrs = [g["lr"] for g in opt_ld.param_groups]
        assert min(group_lrs) < max(group_lrs)
        assert math.isclose(max(group_lrs), 1e-3, rel_tol=1e-6)

    def test_invalid_optimizer_errors(self):
        m_bad_str = _make_task("cls", optimizer="nonexistent_optim_xyz", scheduler=None)
        with pytest.raises(ValueError, match="Unknown optimizer"):
            m_bad_str.configure_optimizers()

        m_bad_factory = _make_task(
            "cls", optimizer=lambda params: "not_an_opt", scheduler=None
        )
        with pytest.raises(TypeError, match="torch.optim.Optimizer"):
            m_bad_factory.configure_optimizers()


# ---------------------------------------------------------------------------
# 3. Custom & dynamic schedulers across all 5 tasks
# ---------------------------------------------------------------------------


class TestCustomSchedulersAllTasks:
    @pytest.mark.parametrize("task_name", ALL_TASKS)
    def test_dict_class_factory_schedulers(self, task_name: str):
        # 1. Dict config
        m_dict = _make_task(
            task_name,
            optimizer="sgd",
            scheduler={
                "class": f"{__name__}.CustomDecayScheduler",
                "params": {"decay": 0.5},
            },
        )
        cfg_dict = m_dict.configure_optimizers()["lr_scheduler"]
        assert isinstance(cfg_dict["scheduler"], CustomDecayScheduler)
        assert cfg_dict["scheduler"].decay == 0.5
        assert cfg_dict["interval"] == "epoch"

        # 2. Direct scheduler class
        m_cls = _make_task(
            task_name,
            optimizer="sgd",
            scheduler=CustomDecayScheduler,
            scheduler_kwargs={"decay": 0.25, "interval": "step", "frequency": 2},
        )
        cfg_cls = m_cls.configure_optimizers()["lr_scheduler"]
        assert isinstance(cfg_cls["scheduler"], CustomDecayScheduler)
        assert cfg_cls["scheduler"].decay == 0.25
        assert cfg_cls["interval"] == "step"
        assert cfg_cls["frequency"] == 2

        # 3. Factory callable
        m_fn = _make_task(
            task_name,
            optimizer="sgd",
            scheduler=lambda opt: torch.optim.lr_scheduler.StepLR(
                opt, step_size=3, gamma=0.5
            ),
        )
        cfg_fn = m_fn.configure_optimizers()["lr_scheduler"]
        assert isinstance(cfg_fn["scheduler"], torch.optim.lr_scheduler.StepLR)
        assert cfg_fn["scheduler"].step_size == 3
        assert cfg_fn["interval"] == "epoch"

        # 4. Factory callable with scheduler_kwargs
        m_fn_kw = _make_task(
            task_name,
            optimizer="sgd",
            scheduler=lambda opt, step_size=1: torch.optim.lr_scheduler.StepLR(
                opt, step_size=step_size
            ),
            scheduler_kwargs={"step_size": 7},
        )
        cfg_fn_kw = m_fn_kw.configure_optimizers()["lr_scheduler"]
        assert cfg_fn_kw["scheduler"].step_size == 7

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    @pytest.mark.parametrize(
        "sched_name,sched_kwargs,expected_cls",
        [
            ("linear", {"total_iters": 10}, torch.optim.lr_scheduler.LinearLR),
            (
                "polynomial",
                {"total_iters": 10, "power": 2.0},
                torch.optim.lr_scheduler.PolynomialLR,
            ),
            (
                "cosineannealingwarmrestarts",
                {"T_0": 5},
                torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
            ),
            (
                "constantlr",
                {"factor": 0.5, "total_iters": 4},
                torch.optim.lr_scheduler.ConstantLR,
            ),
            (
                "lambdalr",
                {"lr_lambda": lambda epoch: 0.9**epoch},
                torch.optim.lr_scheduler.LambdaLR,
            ),
            (
                "polylrscheduler",
                {"t_initial": 10},
                timm.scheduler.PolyLRScheduler,
            ),
            (
                "tanhlrscheduler",
                {"t_initial": 10},
                timm.scheduler.TanhLRScheduler,
            ),
            (
                "steplrscheduler",
                {"decay_t": 5, "decay_rate": 0.5},
                timm.scheduler.StepLRScheduler,
            ),
        ],
    )
    def test_builtin_and_dynamic_torch_and_timm_schedulers(
        self,
        task_name: str,
        sched_name: str,
        sched_kwargs: dict[str, Any],
        expected_cls: type,
    ):
        model = _make_task(
            task_name,
            optimizer="adamw",
            scheduler=sched_name,
            scheduler_kwargs=sched_kwargs,
        )
        cfg = model.configure_optimizers()["lr_scheduler"]
        sched = cfg["scheduler"]
        assert isinstance(sched, expected_cls)

        # Verify lr_scheduler_step works for both torch and timm schedulers on all 5 tasks
        model.lr_scheduler_step(sched, None)

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    def test_plateau_monitor_populated_for_direct_class_and_timm_plateau(
        self, task_name: str
    ):
        m_torch = _make_task(
            task_name,
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
        )
        cfg_torch = m_torch.configure_optimizers()["lr_scheduler"]
        assert isinstance(
            cfg_torch["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau
        )
        assert "monitor" in cfg_torch

        m_timm = _make_task(
            task_name,
            scheduler="plateaulrscheduler",
        )
        cfg_timm = m_timm.configure_optimizers()["lr_scheduler"]
        assert isinstance(cfg_timm["scheduler"], timm.scheduler.PlateauLRScheduler)
        assert "monitor" in cfg_timm
        # Stepping timm PlateauLRScheduler with a metric via lr_scheduler_step must succeed
        m_timm.lr_scheduler_step(cfg_timm["scheduler"], 0.5)

    @pytest.mark.parametrize("task_name", ALL_TASKS)
    @pytest.mark.parametrize(
        "sched_spec,sched_kwargs,expect_sequential",
        [
            (CustomDecayScheduler, {"decay": 0.5}, True),
            (
                {"class": f"{__name__}.CustomDecayScheduler", "params": {"decay": 0.5}},
                {},
                True,
            ),
            (
                lambda opt: torch.optim.lr_scheduler.StepLR(opt, step_size=2),
                {},
                True,
            ),
            ("cosineannealingwarmrestarts", {"T_0": 5}, True),
            ("linear", {"total_iters": 10}, True),
            ("polynomial", {"total_iters": 10}, True),
            ("polylrscheduler", {"t_initial": 10}, False),
        ],
        ids=[
            "direct-cls",
            "dict-cls",
            "factory",
            "warm-restarts",
            "linear",
            "polynomial",
            "timm-poly",
        ],
    )
    def test_custom_and_dynamic_schedulers_with_warmup_epochs(
        self,
        task_name: str,
        sched_spec: Any,
        sched_kwargs: dict[str, Any],
        expect_sequential: bool,
    ):
        lr = 1e-3
        start_factor = 0.1
        model = _make_task(
            task_name,
            lr=lr,
            optimizer="adamw",
            scheduler=sched_spec,
            scheduler_kwargs=sched_kwargs,
            warmup_epochs=2,
            warmup_start_factor=start_factor,
        )
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]

        if expect_sequential:
            assert isinstance(sched, torch.optim.lr_scheduler.SequentialLR)
            assert math.isclose(
                opt.param_groups[0]["lr"], lr * start_factor, rel_tol=1e-6
            )
        else:
            # timm schedulers configure warmup natively via warmup_t / warmup_lr_init
            assert isinstance(sched, timm.scheduler.PolyLRScheduler)
            assert sched.warmup_t == 2
            assert math.isclose(
                opt.param_groups[0]["lr"], lr * start_factor, rel_tol=1e-6
            )

    def test_invalid_scheduler_raises(self):
        m = _make_task("cls", scheduler="nonexistent_scheduler_xyz")
        with pytest.raises(ValueError, match="Unknown scheduler"):
            m.configure_optimizers()


# ---------------------------------------------------------------------------
# 4. End-to-end AutoTrainer.fit() + checkpointing & hparams safety
# ---------------------------------------------------------------------------


class TestEndToEndFitAndCheckpointing:
    def test_fit_and_checkpoint_with_custom_metric_instance_and_lambda_opt_sched(
        self, tmp_path
    ):
        metric_inst = CustomCountingMetric(scale=1.0)
        dm = _TinyClsDataModule(
            num_samples=8, batch_size=4, image_size=32, num_classes=3
        )

        model = ImageClassifier(
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            metrics=[
                MetricConfig(
                    name="custom_acc",
                    backend="custom",
                    metric_class=metric_inst,
                    stages=["train", "val"],
                    prog_bar=True,
                )
            ],
            optimizer=lambda params: torch.optim.SGD(params, lr=0.02, momentum=0.9),
            scheduler=lambda opt: torch.optim.lr_scheduler.StepLR(
                opt, step_size=1, gamma=0.5
            ),
            warmup_epochs=1,
            warmup_start_factor=0.5,
            compile_model=False,
            seed=42,
            deterministic=False,
        )

        # Original passed metric instance must not be mutated
        assert model.train_metrics["custom_acc"] is not metric_inst
        assert model.val_metrics["custom_acc"] is not metric_inst

        trainer = AutoTrainer(
            max_epochs=2,
            accelerator="cpu",
            default_root_dir=str(tmp_path),
            checkpoint_monitor="val/loss",
            checkpoint_mode="min",
            enable_checkpointing=True,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)

        # Custom metric was logged on both train and val
        assert "val/custom_acc" in trainer.callback_metrics
        assert metric_inst.total.item() == 0.0

        # Checkpoint was saved cleanly despite lambda optimizer & scheduler
        ckpt_path = trainer.checkpoint_callback.best_model_path
        assert ckpt_path and ckpt_path.endswith(".ckpt")

        # Checkpoint loads cleanly without PicklingError
        loaded = ImageClassifier.load_from_checkpoint(
            ckpt_path,
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        assert loaded.hparams["num_classes"] == 3

    def test_fit_and_checkpoint_with_direct_classes_and_timm_scheduler(self, tmp_path):
        dm = _TinyClsDataModule(
            num_samples=8, batch_size=4, image_size=32, num_classes=3
        )

        model = ImageClassifier(
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            metrics=[
                MetricConfig(
                    name="custom_acc",
                    backend="custom",
                    metric_class=CustomCountingMetric,
                    params={"scale": 100.0},
                    stages=["val"],
                )
            ],
            optimizer=torch.optim.RAdam,
            lr=1e-3,
            scheduler=timm.scheduler.PolyLRScheduler,
            scheduler_kwargs={"t_initial": 2, "power": 0.9},
            compile_model=False,
            seed=42,
            deterministic=False,
        )

        # Top-level classes are serialized as importable dict specs in hparams
        assert isinstance(model.hparams["optimizer"], dict)
        assert "RAdam" in model.hparams["optimizer"]["class"]
        assert isinstance(model.hparams["scheduler"], dict)
        assert "PolyLRScheduler" in model.hparams["scheduler"]["class"]

        trainer = AutoTrainer(
            max_epochs=2,
            accelerator="cpu",
            default_root_dir=str(tmp_path),
            checkpoint_monitor="val/loss",
            checkpoint_mode="min",
            enable_checkpointing=True,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)

        assert "val/custom_acc" in trainer.callback_metrics
        ckpt_path = trainer.checkpoint_callback.best_model_path
        assert ckpt_path

        loaded = ImageClassifier.load_from_checkpoint(
            ckpt_path,
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        loaded_cfg = loaded.configure_optimizers()
        assert isinstance(loaded_cfg["optimizer"], torch.optim.RAdam)
        assert isinstance(
            loaded_cfg["lr_scheduler"]["scheduler"], timm.scheduler.PolyLRScheduler
        )

    def test_checkpoint_safe_with_lambda_inside_scheduler_kwargs(self, tmp_path):
        dm = _TinyClsDataModule(
            num_samples=8, batch_size=4, image_size=32, num_classes=3
        )

        model = ImageClassifier(
            backbone=BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            optimizer="adamw",
            scheduler="lambdalr",
            scheduler_kwargs={"lr_lambda": lambda epoch: 0.9**epoch},
            compile_model=False,
            seed=42,
            deterministic=False,
        )

        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            default_root_dir=str(tmp_path),
            checkpoint_monitor="val/loss",
            checkpoint_mode="min",
            enable_checkpointing=True,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)
        assert trainer.checkpoint_callback.best_model_path
