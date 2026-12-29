"""Comprehensive regression tests for all verified bugs in autotimm.tasks."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from autotimm.core.backbone import BackboneConfig, FeatureBackboneConfig
from autotimm.core.metrics import LoggingConfig, MetricConfig
from autotimm.data.transform_config import TransformConfig
from autotimm.losses.segmentation import CombinedSegmentationLoss
from autotimm.tasks._fcos_targets import decode_fcos_detections
from autotimm.tasks.classification import ImageClassifier
from autotimm.tasks.instance_segmentation import InstanceSegmentor
from autotimm.tasks.object_detection import ObjectDetector
from autotimm.tasks.semantic_segmentation import SemanticSegmentor
from autotimm.tasks.yolox_detector import YOLOXDetector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cls_backbone(name: str = "resnet18") -> BackboneConfig:
    return BackboneConfig(model_name=name, pretrained=False)


def _feat_backbone(
    name: str = "resnet18", out_indices: tuple[int, ...] | None = None
) -> FeatureBackboneConfig:
    if out_indices is None:
        return FeatureBackboneConfig(model_name=name, pretrained=False)
    return FeatureBackboneConfig(
        model_name=name, pretrained=False, out_indices=out_indices
    )


class DummyCustomDetectionMetric(nn.Module):
    """Minimal custom metric for testing backend='custom' in detection tasks."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.count = 0

    def update(self, preds, targets):
        self.count += len(preds)

    def compute(self):
        return torch.tensor(float(self.count) * self.scale)

    def reset(self):
        self.count = 0


class _OrigModWrapper(nn.Module):
    """Simulates torch.compile's OptimizedModule._orig_mod nesting."""

    def __init__(self, mod: nn.Module):
        super().__init__()
        self._orig_mod = mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


# ---------------------------------------------------------------------------
# Bug 1: YOLOXDetector._compute_targets_per_level CPU/GPU device mismatch
# ---------------------------------------------------------------------------


def test_yolox_compute_targets_passes_device_to_arange():
    model = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    grid_y, grid_x = torch.meshgrid(
        torch.arange(4, dtype=torch.float32),
        torch.arange(4, dtype=torch.float32),
        indexing="ij",
    )
    points = torch.stack([(grid_x + 0.5) * 8, (grid_y + 0.5) * 8], dim=-1)
    boxes = torch.tensor([[4.0, 4.0, 28.0, 28.0]])
    labels = torch.tensor([1])

    orig_arange = torch.arange
    arange_devices = []

    def tracking_arange(*args, **kwargs):
        arange_devices.append(kwargs.get("device"))
        return orig_arange(*args, **kwargs)

    with patch("torch.arange", side_effect=tracking_arange):
        cls_t, reg_t, _ = model._compute_targets_per_level(
            points, boxes, labels, stride=8, level_idx=0, img_size=(32, 32)
        )

    assert len(arange_devices) >= 1
    assert all(d == points.device for d in arange_devices)
    assert (cls_t == 1).any()
    assert reg_t.shape == (4, 4, 4)


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
def test_yolox_compute_targets_on_mps():
    device = torch.device("mps")
    model = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        seed=None,
        deterministic=False,
        compile_model=False,
    ).to(device)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(4, device=device, dtype=torch.float32),
        torch.arange(4, device=device, dtype=torch.float32),
        indexing="ij",
    )
    points = torch.stack([(grid_x + 0.5) * 8, (grid_y + 0.5) * 8], dim=-1)
    boxes = torch.tensor([[4.0, 4.0, 28.0, 28.0]], device=device)
    labels = torch.tensor([1], device=device)

    cls_t, reg_t, _ = model._compute_targets_per_level(
        points, boxes, labels, stride=8, level_idx=0, img_size=(32, 32)
    )
    assert cls_t.device.type == "mps"
    assert reg_t.device.type == "mps"
    assert (cls_t == 1).any()


# ---------------------------------------------------------------------------
# Bug 2: 4-stage backbones & user-provided FeatureBackboneConfig.out_indices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_cls", [ObjectDetector, InstanceSegmentor])
def test_four_stage_convnext_backbone_works_out_of_the_box(task_cls):
    model = task_cls(
        backbone=_feat_backbone("convnext_tiny"),
        num_classes=4,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert model.backbone.feature_info.channels() == [192, 384, 768]
    assert model.backbone.feature_info.reduction() == [8, 16, 32]

    model.eval()
    with torch.no_grad():
        cls_out, reg_out, _ = model(torch.randn(1, 3, 128, 128))
    assert len(cls_out) == 5
    assert len(reg_out) == 5


def test_four_stage_swin_backbone_instantiates():
    model = ObjectDetector(
        backbone=_feat_backbone("swin_tiny_patch4_window7_224"),
        num_classes=4,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert model.backbone.feature_info.channels() == [192, 384, 768]


@pytest.mark.parametrize("task_cls", [ObjectDetector, InstanceSegmentor])
def test_explicit_feature_backbone_out_indices_honored(task_cls):
    # ResNet18 stages 1, 2, 3 have channels [64, 128, 256] (vs [128, 256, 512] for 2, 3, 4)
    model = task_cls(
        backbone=_feat_backbone("resnet18", out_indices=(1, 2, 3)),
        num_classes=3,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert model.backbone.feature_info.channels() == [64, 128, 256]


# ---------------------------------------------------------------------------
# Bug 3: SemanticSegmentor.predict() resolution & eval() mode restoration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_type", ["fcn", "deeplabv3plus"])
def test_semantic_segmentor_predict_upsamples_and_restores_mode(head_type):
    model = SemanticSegmentor(
        backbone=_feat_backbone("resnet18"),
        num_classes=5,
        head_type=head_type,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    model.train()
    images = torch.randn(2, 3, 128, 96)

    preds = model.predict(images)
    assert preds.shape == (2, 128, 96)
    assert model.training is True

    logits = model.predict(images, return_logits=True)
    assert logits.shape == (2, 5, 128, 96)
    assert model.training is True


def test_semantic_segmentor_predict_respects_frozen_backbone():
    model = SemanticSegmentor(
        backbone=_feat_backbone("resnet18"),
        num_classes=4,
        head_type="fcn",
        freeze_backbone=True,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    model.train()
    assert model.training is True
    assert model.backbone.training is False

    _ = model.predict(torch.randn(1, 3, 64, 64))
    assert model.training is True
    assert model.backbone.training is False


# ---------------------------------------------------------------------------
# Bug 4: PreprocessingMixin.preprocess() with bbox_params & use_timm_config=False
# ---------------------------------------------------------------------------


def test_preprocess_with_albumentations_bbox_params_on_detectors():
    img = Image.fromarray(np.zeros((100, 120, 3), dtype=np.uint8))
    cfg = TransformConfig(
        backend="albumentations", image_size=64, use_timm_config=False
    )

    det = ObjectDetector(
        backbone=_feat_backbone("resnet18"),
        num_classes=3,
        metrics=None,
        transform_config=cfg,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    tensor_det = det.preprocess(img)
    assert tensor_det.shape == (1, 3, 64, 64)

    yolox = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        metrics=None,
        transform_config=cfg,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    tensor_yolox = yolox.preprocess(img)
    assert tensor_yolox.shape == (1, 3, 64, 64)


def test_setup_transforms_honors_use_timm_config_false():
    # ViT has timm mean=(0.5, 0.5, 0.5); with use_timm_config=False,
    # get_data_config() must return ImageNet defaults + user overrides.
    model = ImageClassifier(
        backbone=_cls_backbone("vit_tiny_patch16_224"),
        num_classes=3,
        transform_config=TransformConfig(
            use_timm_config=False,
            image_size=128,
            mean=(0.1, 0.2, 0.3),
        ),
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    data_cfg = model.get_data_config()
    assert data_cfg["mean"] == (0.1, 0.2, 0.3)
    assert data_cfg["std"] == (0.229, 0.224, 0.225)
    assert data_cfg["input_size"] == (3, 128, 128)
    assert data_cfg["crop_pct"] == 0.875


# ---------------------------------------------------------------------------
# Bug 5: ImageClassifier probability/ranking metrics & multilabel integer targets
# ---------------------------------------------------------------------------


def test_image_classifier_multiclass_probability_metrics():
    metrics = [
        MetricConfig(
            name="auroc",
            backend="torchmetrics",
            metric_class="AUROC",
            params={"task": "multiclass", "num_classes": 4},
            stages=["train", "val", "test"],
        ),
        MetricConfig(
            name="ap",
            backend="torchmetrics",
            metric_class="AveragePrecision",
            params={"task": "multiclass", "num_classes": 4},
            stages=["train", "val", "test"],
        ),
        MetricConfig(
            name="ece",
            backend="torchmetrics",
            metric_class="CalibrationError",
            params={"task": "multiclass", "num_classes": 4},
            stages=["val"],
        ),
        MetricConfig(
            name="top2_acc",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass", "num_classes": 4, "top_k": 2},
            stages=["val"],
        ),
    ]
    model = ImageClassifier(
        backbone=_cls_backbone("resnet18"),
        num_classes=4,
        metrics=metrics,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    x = torch.randn(8, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])

    loss = model.training_step((x, y), 0)
    assert torch.isfinite(loss)
    model.eval()
    model.validation_step((x, y), 0)
    model.test_step((x, y), 0)

    assert torch.isfinite(model.val_metrics["auroc"].compute())
    assert torch.isfinite(model.val_metrics["ap"].compute())
    assert torch.isfinite(model.val_metrics["ece"].compute())
    assert torch.isfinite(model.val_metrics["top2_acc"].compute())
    assert torch.isfinite(model.test_metrics["auroc"].compute())


def test_image_classifier_multilabel_ranking_and_standard_metrics():
    metrics = [
        MetricConfig(
            name="auroc",
            backend="torchmetrics",
            metric_class="MultilabelAUROC",
            params={"num_labels": 3},
            stages=["train", "val", "test"],
        ),
        MetricConfig(
            name="ap",
            backend="torchmetrics",
            metric_class="MultilabelAveragePrecision",
            params={"num_labels": 3},
            stages=["val", "test"],
        ),
        MetricConfig(
            name="acc",
            backend="torchmetrics",
            metric_class="MultilabelAccuracy",
            params={"num_labels": 3},
            stages=["train", "val", "test"],
        ),
        MetricConfig(
            name="f1",
            backend="torchmetrics",
            metric_class="MultilabelF1Score",
            params={"num_labels": 3},
            stages=["val"],
        ),
    ]
    model = ImageClassifier(
        backbone=_cls_backbone("resnet18"),
        num_classes=3,
        multi_label=True,
        metrics=metrics,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    x = torch.randn(6, 3, 64, 64)
    # Float multi-hot targets (typical from DataLoader for BCEWithLogitsLoss)
    y = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
    )

    loss = model.training_step((x, y), 0)
    assert torch.isfinite(loss)
    model.eval()
    model.validation_step((x, y), 0)
    model.test_step((x, y), 0)

    assert torch.isfinite(model.val_metrics["auroc"].compute())
    assert torch.isfinite(model.val_metrics["ap"].compute())
    assert torch.isfinite(model.val_metrics["acc"].compute())
    assert torch.isfinite(model.val_metrics["f1"].compute())
    assert torch.isfinite(model.test_metrics["auroc"].compute())


# ---------------------------------------------------------------------------
# Bug 6: Epoch-based LR schedulers default to interval="epoch"
# ---------------------------------------------------------------------------


def _make_task_with_scheduler(task_name: str, scheduler: str, scheduler_kwargs=None):
    common = dict(
        num_classes=3,
        scheduler=scheduler,
        scheduler_kwargs=scheduler_kwargs,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    if task_name == "cls":
        return ImageClassifier(backbone=_cls_backbone(), **common)
    if task_name == "seg":
        return SemanticSegmentor(backbone=_feat_backbone(), metrics=None, **common)
    if task_name == "det":
        return ObjectDetector(backbone=_feat_backbone(), metrics=None, **common)
    if task_name == "inst":
        return InstanceSegmentor(backbone=_feat_backbone(), metrics=None, **common)
    raise ValueError(task_name)


@pytest.mark.parametrize("task_name", ["cls", "seg", "det", "inst"])
@pytest.mark.parametrize(
    "scheduler,expected_interval",
    [
        ("step", "epoch"),
        ("multistep", "epoch"),
        ("exponential", "epoch"),
        ("plateau", "epoch"),
        ("cosine", "step"),
        ("onecycle", "step"),
    ],
)
def test_scheduler_default_intervals(task_name, scheduler, expected_interval):
    extra = (
        {"T_max": 20}
        if scheduler == "cosine"
        else {"total_steps": 20}
        if scheduler == "onecycle"
        else None
    )
    model = _make_task_with_scheduler(task_name, scheduler, extra)
    cfg = model.configure_optimizers()
    assert cfg["lr_scheduler"]["interval"] == expected_interval


@pytest.mark.parametrize("task_name", ["cls", "seg", "det", "inst"])
def test_scheduler_explicit_interval_override(task_name):
    m_step = _make_task_with_scheduler(task_name, "step", {"interval": "step"})
    assert m_step.configure_optimizers()["lr_scheduler"]["interval"] == "step"

    m_cos = _make_task_with_scheduler(
        task_name, "cosine", {"T_max": 10, "interval": "epoch"}
    )
    assert m_cos.configure_optimizers()["lr_scheduler"]["interval"] == "epoch"


# ---------------------------------------------------------------------------
# Bug 7: Half-precision (float16 / bfloat16) dtype mismatches in NMS & roi_align
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decode_fcos_detections_half_precision(dtype):
    cls_outputs = [torch.full((1, 4, 4, 4), -5.0, dtype=dtype)]
    cls_outputs[0][0, 1, 1, 1] = 5.0
    cls_outputs[0][0, 1, 2, 2] = 4.0
    reg_outputs = [torch.full((1, 4, 4, 4), 6.0, dtype=dtype)]
    cent_outputs = [torch.full((1, 1, 4, 4), 5.0, dtype=dtype)]

    dets = decode_fcos_detections(
        cls_outputs,
        reg_outputs,
        cent_outputs,
        strides=(8,),
        num_classes=4,
        img_size=(32, 32),
        score_thresh=0.1,
        nms_thresh=0.5,
        max_detections_per_image=10,
    )
    assert len(dets) == 1
    assert dets[0]["boxes"].shape[0] >= 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_yolox_predict_half_precision_nms(dtype):
    model = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        score_thresh=0.1,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    cls_out = [torch.full((1, 3, 4, 4), 3.0, dtype=dtype)]
    reg_out = [torch.full((1, 4, 4, 4), 6.0, dtype=dtype)]

    with patch.object(model, "forward", return_value=(cls_out, reg_out)):
        dets = model.predict(torch.randn(1, 3, 32, 32))
    assert len(dets) == 1
    assert dets[0]["boxes"].shape[0] >= 1


def test_instance_segmentor_roi_align_bfloat16_loss_and_predict():
    import sys

    model = InstanceSegmentor(
        backbone=_feat_backbone("resnet18"),
        num_classes=3,
        score_thresh=0.0,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )

    # _compute_mask_loss with bfloat16 fpn_features and float32 target boxes
    fpn_features = [torch.randn(1, 256, 8, 8, dtype=torch.bfloat16)]
    target_boxes = [torch.tensor([[8.0, 8.0, 48.0, 48.0]], dtype=torch.float32)]
    target_labels = [torch.tensor([1], dtype=torch.long)]
    target_masks = [torch.ones(1, 64, 64, dtype=torch.float32)]

    if sys.platform == "win32" and not torch.cuda.is_available():
        # PyTorch 2.16 CPU bfloat16 Conv2d can raise 0xc000001d (SIGILL) on
        # virtualized Windows CPUs without AVX-512 BF16. Exercise the exact
        # bfloat16 roi_align + MaskLoss + predict path with pure-tensor stubs.
        class _BF16MaskHeadStub(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                assert x.dtype == torch.bfloat16
                return x.mean(dim=(1, 2, 3), keepdim=True).expand(
                    x.shape[0], model.num_classes, model.mask_size, model.mask_size
                )

        model.mask_head = _BF16MaskHeadStub()
        loss = model._compute_mask_loss(
            fpn_features, target_boxes, target_boxes, target_labels, target_masks
        )
        assert torch.isfinite(loss)

        bf16_fpn = [torch.randn(1, 256, 8, 8, dtype=torch.bfloat16)]
        cls_out = [torch.full((1, 3, 8, 8), 2.0, dtype=torch.bfloat16)]
        reg_out = [torch.full((1, 4, 8, 8), 8.0, dtype=torch.bfloat16)]
        ctr_out = [torch.full((1, 1, 8, 8), 2.0, dtype=torch.bfloat16)]
        with (
            patch.object(model.fpn, "forward", return_value=bf16_fpn),
            patch.object(
                model.detection_head,
                "forward",
                return_value=(cls_out, reg_out, ctr_out),
            ),
        ):
            preds = model.predict(torch.randn(1, 3, 64, 64))
        assert len(preds) == 1
        assert preds[0]["masks"].dtype == torch.bool
        return

    model.to(dtype=torch.bfloat16)

    loss = model._compute_mask_loss(
        fpn_features, target_boxes, target_boxes, target_labels, target_masks
    )
    assert torch.isfinite(loss)

    # predict with bfloat16 inputs
    preds = model.predict(torch.randn(1, 3, 64, 64, dtype=torch.bfloat16))
    assert len(preds) == 1
    assert preds[0]["masks"].dtype == torch.bool


# ---------------------------------------------------------------------------
# Bug 8: SemanticSegmentor.__init__ loss alias handling
# ---------------------------------------------------------------------------


def test_semantic_segmentor_loss_fn_aliases():
    class_weights = torch.tensor([1.0, 2.0, 3.0, 4.0])

    m_comb = SemanticSegmentor(
        backbone=_feat_backbone(),
        num_classes=4,
        loss_fn="combined",
        ce_weight=0.7,
        dice_weight=0.3,
        ignore_index=99,
        class_weights=class_weights,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert isinstance(m_comb.criterion, CombinedSegmentationLoss)
    assert m_comb.criterion.ce_weight == 0.7
    assert m_comb.criterion.dice_weight == 0.3

    m_ce = SemanticSegmentor(
        backbone=_feat_backbone(),
        num_classes=4,
        loss_fn="ce",
        ignore_index=99,
        class_weights=class_weights,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert isinstance(m_ce.criterion, nn.CrossEntropyLoss)
    assert m_ce.criterion.ignore_index == 99
    assert torch.equal(m_ce.criterion.weight, class_weights)

    m_bce = SemanticSegmentor(
        backbone=_feat_backbone(),
        num_classes=4,
        loss_fn="bce",
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert isinstance(m_bce.criterion, nn.BCEWithLogitsLoss)


# ---------------------------------------------------------------------------
# Bug 9: InstanceSegmentor non-scalar mAP logging, warning, spatial_scale, mask size
# ---------------------------------------------------------------------------


def test_instance_segmentor_skips_non_scalar_map_and_warns_on_error():
    model = InstanceSegmentor(
        backbone=_feat_backbone(),
        num_classes=3,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )

    class _FakeMAPMetric(nn.Module):
        def __init__(self):
            super().__init__()
            self.reset_called = False

        def compute(self):
            return {
                "map": torch.tensor(0.5),
                "classes": torch.tensor([0, 1, 2]),  # non-scalar!
            }

        def reset(self):
            self.reset_called = True

    class _BrokenMetric(nn.Module):
        def __init__(self):
            super().__init__()
            self.reset_called = False

        def compute(self):
            raise RuntimeError("boom")

        def reset(self):
            self.reset_called = True

    val_map = _FakeMAPMetric()
    val_broken = _BrokenMetric()
    test_map = _FakeMAPMetric()
    model.val_metrics = nn.ModuleDict({"mask_mAP": val_map, "broken": val_broken})
    model.test_metrics = nn.ModuleDict({"mask_mAP": test_map})

    logged = {}
    with (
        patch.object(
            model, "log", side_effect=lambda k, v, **kw: logged.__setitem__(k, v)
        ),
        patch("autotimm.tasks.instance_segmentation.logger.warning") as mock_warn,
    ):
        model.on_validation_epoch_end()
        model.on_test_epoch_end()

    assert "val/mask_mAP_map" in logged
    assert "val/mask_mAP_classes" not in logged
    assert "test/mask_mAP_map" in logged
    assert "test/mask_mAP_classes" not in logged
    assert val_map.reset_called and val_broken.reset_called and test_map.reset_called
    mock_warn.assert_called_once()


def test_instance_segmentor_spatial_scale_and_mask_size_safeguard():
    model = InstanceSegmentor(
        backbone=_feat_backbone(),
        num_classes=3,
        strides=(16, 32, 64, 128, 256),
        roi_pool_size=7,
        mask_size=28,  # MaskHead outputs 2 * 7 = 14 != 28
        score_thresh=0.0,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )

    from torchvision import ops as tv_ops

    seen_scales = []
    orig_roi_align = tv_ops.roi_align

    def spy_roi_align(*args, **kwargs):
        seen_scales.append(kwargs.get("spatial_scale"))
        return orig_roi_align(*args, **kwargs)

    fpn_features = [torch.randn(1, 256, 8, 8)]
    target_boxes = [torch.tensor([[16.0, 16.0, 80.0, 80.0]])]
    target_labels = [torch.tensor([1])]
    target_masks = [torch.ones(1, 128, 128)]

    with patch("torchvision.ops.roi_align", side_effect=spy_roi_align):
        loss = model._compute_mask_loss(
            fpn_features, target_boxes, target_boxes, target_labels, target_masks
        )
    assert torch.isfinite(loss)
    assert seen_scales[0] == pytest.approx(1.0 / 16)

    seen_scales.clear()
    with patch("torchvision.ops.roi_align", side_effect=spy_roi_align):
        _ = model.predict(torch.randn(1, 3, 128, 128))
    assert seen_scales and seen_scales[0] == pytest.approx(1.0 / 16)


# ---------------------------------------------------------------------------
# Bug 10: ObjectDetector.predict() & YOLOXDetector.predict() eval & inference_mode
# ---------------------------------------------------------------------------


def test_object_detector_and_yolox_predict_eval_and_inference_mode():
    det = ObjectDetector(
        backbone=_feat_backbone(),
        num_classes=3,
        score_thresh=0.0,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    det.train()
    seen_training = []
    orig_fwd = det.forward

    def spy_det_fwd(x):
        seen_training.append((det.training, torch.is_inference_mode_enabled()))
        return orig_fwd(x)

    with patch.object(det, "forward", side_effect=spy_det_fwd):
        out = det.predict(torch.randn(1, 3, 64, 64))
    assert seen_training == [(False, True)]
    assert det.training is True
    assert not out[0]["boxes"].requires_grad

    yolox = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        score_thresh=0.0,
        metrics=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    yolox.train()
    seen_training.clear()
    orig_y_fwd = yolox.forward

    def spy_yolox_fwd(x):
        seen_training.append((yolox.training, torch.is_inference_mode_enabled()))
        return orig_y_fwd(x)

    with patch.object(yolox, "forward", side_effect=spy_yolox_fwd):
        out_y = yolox.predict(torch.randn(1, 3, 64, 64))
    assert seen_training == [(False, True)]
    assert yolox.training is True
    assert not out_y[0]["boxes"].requires_grad


# ---------------------------------------------------------------------------
# Bug 11: ImageClassifier confusion matrix state leak & sanity check
# ---------------------------------------------------------------------------


def test_confusion_matrix_resets_without_logger_and_skips_sanity_check():
    model = ImageClassifier(
        backbone=_cls_backbone(),
        num_classes=3,
        logging_config=LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=False,
            log_confusion_matrix=True,
        ),
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 0])

    # 1. No logger attached: must still reset confusion matrix state
    model.eval()
    model.validation_step((x, y), 0)
    assert model._val_confusion.confmat.sum().item() == 4
    model.on_validation_epoch_end()
    assert model._val_confusion.confmat.sum().item() == 0

    # 2. Sanity checking with a logger: must NOT log figure, MUST reset state
    fake_logger = SimpleNamespace(experiment=MagicMock())
    fake_trainer = SimpleNamespace(
        sanity_checking=True, logger=fake_logger, current_epoch=0
    )
    model._trainer = fake_trainer
    with patch.object(model, "log"):
        model.validation_step((x, y), 0)
    assert model._val_confusion.confmat.sum().item() == 4
    model.on_validation_epoch_end()
    fake_logger.experiment.add_figure.assert_not_called()
    assert model._val_confusion.confmat.sum().item() == 0

    # 3. Normal validation with a logger: MUST log figure and reset state
    fake_trainer.sanity_checking = False
    with patch.object(model, "log"):
        model.validation_step((x, y), 0)
    model.on_validation_epoch_end()
    fake_logger.experiment.add_figure.assert_called_once()
    assert model._val_confusion.confmat.sum().item() == 0


# ---------------------------------------------------------------------------
# Bug 12: Cross-platform checkpoint loading for compile_model=True (_orig_mod.)
# ---------------------------------------------------------------------------


def _build_all_five_tasks():
    return [
        ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=3,
            head_type="fcn",
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        ObjectDetector(
            backbone=_feat_backbone(),
            num_classes=3,
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        InstanceSegmentor(
            backbone=_feat_backbone(),
            num_classes=3,
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        YOLOXDetector(
            model_name="yolox-nano",
            num_classes=3,
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
    ]


@pytest.mark.parametrize("idx", range(5))
def test_compiled_checkpoint_bidirectional_loading_all_tasks(idx):
    model = _build_all_five_tasks()[idx]
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}

    # 1. Compiled checkpoint -> uncompiled model
    compiled_sd = {}
    for k, v in orig_sd.items():
        head, sep, rest = k.partition(".")
        compiled_sd[f"{head}._orig_mod.{rest}" if sep else k] = v.clone()

    ckpt = {"state_dict": compiled_sd}
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    # 2. Uncompiled checkpoint -> compiled model (simulated _orig_mod wrapper)
    model.backbone = _OrigModWrapper(model.backbone)
    ckpt_uncompiled = {"state_dict": {k: v.clone() for k, v in orig_sd.items()}}
    model.on_load_checkpoint(ckpt_uncompiled)
    model.load_state_dict(ckpt_uncompiled["state_dict"], strict=True)

    # 3. on_save_checkpoint strips _orig_mod. keys
    save_ckpt = {"state_dict": dict(model.state_dict())}
    assert any("._orig_mod." in k for k in save_ckpt["state_dict"])
    model.on_save_checkpoint(save_ckpt)
    assert all("_orig_mod." not in k for k in save_ckpt["state_dict"])


def test_load_from_checkpoint_with_compiled_keys_on_disk(tmp_path):
    src = ImageClassifier(
        backbone=_cls_backbone(),
        num_classes=3,
        seed=7,
        deterministic=False,
        compile_model=False,
    )
    compiled_sd = {}
    for k, v in src.state_dict().items():
        head, sep, rest = k.partition(".")
        compiled_sd[f"{head}._orig_mod.{rest}" if sep else k] = v.clone()

    ckpt_path = tmp_path / "compiled.ckpt"
    torch.save(
        {
            "state_dict": compiled_sd,
            "hyper_parameters": dict(src.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        ckpt_path,
    )

    loaded = ImageClassifier.load_from_checkpoint(
        ckpt_path,
        backbone=_cls_backbone(),
        compile_model=False,
        seed=None,
        deterministic=False,
    )
    for k, v in src.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)


# ---------------------------------------------------------------------------
# Bug 13: Eager self.trainer evaluation & plateau ValueError masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", ["cls", "seg", "det", "inst"])
def test_scheduler_no_eager_trainer_eval(task_name):
    # Without a trainer attached, providing explicit T_max / total_steps must not raise
    m_cos = _make_task_with_scheduler(task_name, "cosine", {"T_max": 42})
    cfg_cos = m_cos.configure_optimizers()
    assert cfg_cos["lr_scheduler"]["scheduler"].T_max == 42

    m_oc = _make_task_with_scheduler(task_name, "onecycle", {"total_steps": 50})
    cfg_oc = m_oc.configure_optimizers()
    assert cfg_oc["lr_scheduler"]["scheduler"].total_steps == 50

    # Even without T_max and without trainer attached, safe fallback should work
    m_fallback = _make_task_with_scheduler(task_name, "cosine", None)
    assert m_fallback.configure_optimizers()["lr_scheduler"]["scheduler"].T_max > 0


def test_cosine_with_restarts_handles_negative_or_none_max_epochs():
    model = ImageClassifier(
        backbone=_cls_backbone(),
        num_classes=3,
        scheduler="cosine_with_restarts",
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    # No trainer attached
    cfg = model.configure_optimizers()
    assert cfg["lr_scheduler"]["interval"] == "epoch"

    # Trainer with max_epochs = -1 or None
    for bad_epochs in (-1, None):
        model._trainer = SimpleNamespace(max_epochs=bad_epochs)
        cfg2 = model.configure_optimizers()
        assert cfg2["lr_scheduler"]["scheduler"].t_initial > 0


def test_plateau_real_value_error_not_masked():
    model = ImageClassifier(
        backbone=_cls_backbone(),
        num_classes=3,
        scheduler="plateau",
        scheduler_kwargs={"factor": 2.0},  # invalid: ReduceLROnPlateau requires < 1.0
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    with pytest.raises(ValueError) as exc_info:
        model.configure_optimizers()
    assert "Unknown scheduler" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Bug 14: to_onnx() / to_torchscript() default example_input device
# ---------------------------------------------------------------------------


def test_to_onnx_and_to_torchscript_default_example_input_uses_model_device():
    captured_devices = []

    def fake_export_onnx(model, save_path, example_input, **kwargs):
        captured_devices.append(example_input.device)
        return str(save_path)

    def fake_export_ts(model, save_path, example_input, method="trace", **kwargs):
        captured_devices.append(example_input.device)
        return MagicMock()

    target_device = torch.device("meta")

    for model in _build_all_five_tasks():
        captured_devices.clear()
        with (
            patch.object(
                type(model),
                "device",
                new_callable=lambda: property(lambda self: target_device),
            ),
            patch("autotimm.export.export_to_onnx", side_effect=fake_export_onnx),
        ):
            model.to_onnx(save_path="/tmp/dummy.onnx")
        assert captured_devices == [target_device]

    cls_model = _build_all_five_tasks()[0]
    captured_devices.clear()
    with (
        patch.object(
            type(cls_model),
            "device",
            new_callable=lambda: property(lambda self: target_device),
        ),
        patch("autotimm.export.export_to_torchscript", side_effect=fake_export_ts),
    ):
        cls_model.to_torchscript(save_path="/tmp/dummy.pt")
    assert captured_devices == [target_device]


# ---------------------------------------------------------------------------
# Bug 15: ObjectDetector and InstanceSegmentor backend="custom" metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_cls", [ObjectDetector, InstanceSegmentor])
def test_detection_tasks_support_custom_metric_backend(task_cls):
    custom_cfg = MetricConfig(
        name="custom_det",
        backend="custom",
        metric_class=f"{__name__}.DummyCustomDetectionMetric",
        params={"scale": 2.5},
        stages=["val", "test"],
    )
    model = task_cls(
        backbone=_feat_backbone(),
        num_classes=3,
        metrics=[custom_cfg],
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    assert "custom_det" in model.val_metrics
    assert "custom_det" in model.test_metrics
    assert isinstance(model.val_metrics["custom_det"], DummyCustomDetectionMetric)
    assert model.val_metrics["custom_det"].scale == 2.5


# ---------------------------------------------------------------------------
# Bug 16: YOLOXDetector.configure_optimizers()
# ---------------------------------------------------------------------------


def test_yolox_configure_optimizers_fixes():
    # "adam" must create torch.optim.Adam (NOT AdamW) and forward extra kwargs
    m_adam = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        optimizer="adam",
        optimizer_kwargs={"eps": 1e-7, "amsgrad": True},
        scheduler=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    opt_adam = m_adam.configure_optimizers()["optimizer"]
    assert type(opt_adam) is torch.optim.Adam
    assert opt_adam.param_groups[0]["eps"] == 1e-7
    assert opt_adam.param_groups[0]["amsgrad"] is True

    # Unknown optimizer raises ValueError
    m_bad = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        optimizer="definitely_not_an_optimizer",
        scheduler=None,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    with pytest.raises(ValueError, match="Unknown optimizer"):
        m_bad.configure_optimizers()

    # Frozen params excluded
    for p in m_adam.backbone.parameters():
        p.requires_grad = False
    opt_filtered = m_adam.configure_optimizers()["optimizer"]
    opt_param_ids = {id(p) for g in opt_filtered.param_groups for p in g["params"]}
    backbone_ids = {id(p) for p in m_adam.backbone.parameters()}
    assert opt_param_ids.isdisjoint(backbone_ids)

    # Dict scheduler honors _scheduler_kwargs (interval, frequency, extra params)
    m_dict_sched = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        scheduler={
            "class": "torch.optim.lr_scheduler.StepLR",
            "params": {"step_size": 4},
        },
        scheduler_kwargs={"interval": "step", "frequency": 2, "gamma": 0.5},
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    cfg = m_dict_sched.configure_optimizers()
    assert cfg["lr_scheduler"]["interval"] == "step"
    assert cfg["lr_scheduler"]["frequency"] == 2
    assert cfg["lr_scheduler"]["scheduler"].gamma == 0.5
    assert cfg["lr_scheduler"]["scheduler"].step_size == 4


# ---------------------------------------------------------------------------
# Bug 17: InstanceSegmentor & YOLOXDetector log_gradient_norm / log_weight_norm
# ---------------------------------------------------------------------------


def test_instance_segmentor_and_yolox_log_grad_and_weight_norm():
    log_cfg = LoggingConfig(
        log_learning_rate=False,
        log_gradient_norm=True,
        log_weight_norm=True,
    )

    inst = InstanceSegmentor(
        backbone=_feat_backbone(),
        num_classes=3,
        metrics=None,
        logging_config=log_cfg,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    batch_inst = {
        "image": torch.randn(1, 3, 64, 64),
        "boxes": [torch.tensor([[8.0, 8.0, 40.0, 40.0]])],
        "labels": [torch.tensor([1])],
        "masks": [torch.ones(1, 64, 64)],
    }
    inst.training_step(batch_inst, 0).backward()
    logged_inst = {}
    with patch.object(
        inst, "log", side_effect=lambda k, v, **kw: logged_inst.__setitem__(k, v)
    ):
        inst.on_before_optimizer_step(None)
    assert logged_inst["train/grad_norm"].item() > 0
    assert logged_inst["train/weight_norm"].item() > 0

    yolox = YOLOXDetector(
        model_name="yolox-nano",
        num_classes=3,
        metrics=None,
        logging_config=log_cfg,
        seed=None,
        deterministic=False,
        compile_model=False,
    )
    batch_y = {
        "image": torch.randn(1, 3, 64, 64),
        "boxes": [torch.tensor([[8.0, 8.0, 40.0, 40.0]])],
        "labels": [torch.tensor([1])],
    }
    yolox.training_step(batch_y, 0).backward()
    logged_y = {}
    with patch.object(
        yolox, "log", side_effect=lambda k, v, **kw: logged_y.__setitem__(k, v)
    ):
        yolox.on_before_optimizer_step(None)
    assert logged_y["train/grad_norm"].item() > 0
    assert logged_y["train/weight_norm"].item() > 0


# ---------------------------------------------------------------------------
# Bug 18: configure_optimizers() reads self.hparams.lr (Tuner.lr_find() sync)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("idx", range(5))
def test_configure_optimizers_syncs_hparams_lr_and_private_lr(idx):
    model = _build_all_five_tasks()[idx]

    def _effective_base_lr(cfg: dict) -> float:
        if "lr_scheduler" in cfg and hasattr(
            cfg["lr_scheduler"]["scheduler"], "base_lrs"
        ):
            return cfg["lr_scheduler"]["scheduler"].base_lrs[0]
        return cfg["optimizer"].param_groups[0]["lr"]

    # Simulate Lightning Tuner.lr_find() updating model.hparams.lr
    model.hparams.lr = 0.042
    assert model._lr == pytest.approx(0.042)
    cfg = model.configure_optimizers()
    assert _effective_base_lr(cfg) == pytest.approx(0.042)

    # Simulate AutoTrainer updating model._lr
    model._lr = 0.017
    assert model.hparams.lr == pytest.approx(0.017)
    cfg2 = model.configure_optimizers()
    assert _effective_base_lr(cfg2) == pytest.approx(0.017)
