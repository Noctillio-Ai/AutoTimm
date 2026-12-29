"""Comprehensive tests for Tasks Ergonomics Quality-of-Life (QoL) improvements."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from autotimm.core.backbone import BackboneConfig, FeatureBackboneConfig
from autotimm.core.metrics import LoggingConfig, MetricManager
from autotimm.data.transform_config import TransformConfig
from autotimm.tasks._utils import (
    TaskUtilityMixin,
    _apply_torch_compile,
    default_metrics_for_task,
)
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


def _feat_backbone(name: str = "resnet18") -> FeatureBackboneConfig:
    return FeatureBackboneConfig(model_name=name, pretrained=False)


def _make_all_tasks(transform_config: TransformConfig | None = None) -> list[nn.Module]:
    return [
        ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=4,
            transform_config=transform_config,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            head_type="fcn",
            metrics=None,
            transform_config=transform_config,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        ObjectDetector(
            backbone=_feat_backbone(),
            num_classes=4,
            metrics=None,
            transform_config=transform_config,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        InstanceSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            metrics=None,
            transform_config=transform_config,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
        YOLOXDetector(
            model_name="yolox-nano",
            num_classes=4,
            metrics=None,
            transform_config=transform_config,
            seed=42,
            deterministic=False,
            compile_model=False,
        ),
    ]


def _make_rgb_pil(w: int = 64, h: int = 64, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1. metrics="default" across all 5 tasks
# ---------------------------------------------------------------------------


class TestDefaultMetrics:
    def test_default_metrics_for_task_factory(self):
        cls_mc = default_metrics_for_task("classification")
        assert [c.name for c in cls_mc] == ["accuracy", "f1"]
        assert cls_mc[0].metric_class == "Accuracy"
        assert cls_mc[0].params == {"task": "multiclass"}
        assert cls_mc[0].stages == ["train", "val", "test"]
        assert cls_mc[0].prog_bar is True
        assert cls_mc[1].metric_class == "F1Score"
        assert cls_mc[1].params == {"task": "multiclass", "average": "macro"}
        assert cls_mc[1].stages == ["train", "val", "test"]

        cls_ml = default_metrics_for_task("classification", multi_label=True)
        assert cls_ml[0].params == {"task": "multilabel"}
        assert cls_ml[1].params == {"task": "multilabel", "average": "macro"}

        seg = default_metrics_for_task("segmentation", ignore_index=255)
        assert len(seg) == 1
        assert seg[0].name == "iou"
        assert seg[0].metric_class == "JaccardIndex"
        assert seg[0].params == {"task": "multiclass", "ignore_index": 255}
        assert seg[0].stages == ["val", "test"]
        assert seg[0].prog_bar is True

        det = default_metrics_for_task("detection")
        assert len(det) == 1
        assert det[0].name == "mAP"
        assert det[0].metric_class == "MeanAveragePrecision"
        assert det[0].params == {"box_format": "xyxy", "iou_type": "bbox"}
        assert det[0].stages == ["val", "test"]
        assert det[0].prog_bar is True

        inst = default_metrics_for_task("instance_segmentation")
        assert len(inst) == 1
        assert inst[0].name == "mask_mAP"
        assert inst[0].metric_class == "MeanAveragePrecision"
        assert inst[0].params == {"box_format": "xyxy", "iou_type": "segm"}
        assert inst[0].stages == ["val", "test"]
        assert inst[0].prog_bar is True

        with pytest.raises(ValueError, match="Unknown task"):
            default_metrics_for_task("unknown_task")

    def test_classifier_metrics_default_multiclass(self):
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=4,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert set(model.train_metrics.keys()) == {"accuracy", "f1"}
        assert set(model.val_metrics.keys()) == {"accuracy", "f1"}
        assert set(model.test_metrics.keys()) == {"accuracy", "f1"}
        assert (
            model._metric_manager.get_metric_config("val", "accuracy").prog_bar is True
        )

        x = torch.randn(4, 3, 64, 64)
        y = torch.tensor([0, 1, 2, 3])
        with patch.object(model, "log"):
            loss = model.training_step((x, y), 0)
            model.validation_step((x, y), 0)
            model.test_step((x, y), 0)
        assert torch.isfinite(loss)
        assert torch.isfinite(model.val_metrics["accuracy"].compute())
        assert torch.isfinite(model.val_metrics["f1"].compute())

    def test_classifier_metrics_default_multilabel(self):
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            multi_label=True,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert set(model.train_metrics.keys()) == {"accuracy", "f1"}
        assert set(model.val_metrics.keys()) == {"accuracy", "f1"}

        x = torch.randn(4, 3, 64, 64)
        y = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        with patch.object(model, "log"):
            loss = model.training_step((x, y), 0)
            model.validation_step((x, y), 0)
            model.test_step((x, y), 0)
        assert torch.isfinite(loss)
        assert torch.isfinite(model.val_metrics["accuracy"].compute())
        assert torch.isfinite(model.val_metrics["f1"].compute())

    def test_semantic_segmentor_metrics_default(self):
        model = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            head_type="fcn",
            ignore_index=99,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert len(model.train_metrics) == 0
        assert set(model.val_metrics.keys()) == {"iou"}
        assert set(model.test_metrics.keys()) == {"iou"}
        assert model.val_metrics["iou"].ignore_index == 99

        batch = {
            "image": torch.randn(2, 3, 64, 64),
            "mask": torch.randint(0, 4, (2, 64, 64)),
        }
        batch["mask"][0, 0, 0] = 99
        with patch.object(model, "log"):
            model.validation_step(batch, 0)
            model.test_step(batch, 0)
        assert torch.isfinite(model.val_metrics["iou"].compute())

    def test_detection_and_instance_metrics_default(self):
        det = ObjectDetector(
            backbone=_feat_backbone(),
            num_classes=4,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert set(det.val_metrics.keys()) == {"mAP"}
        assert set(det.test_metrics.keys()) == {"mAP"}

        yolox = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=4,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert set(yolox.val_metrics.keys()) == {"mAP"}
        assert set(yolox.test_metrics.keys()) == {"mAP"}

        inst = InstanceSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            metrics="default",
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert set(inst.val_metrics.keys()) == {"mask_mAP"}
        assert set(inst.test_metrics.keys()) == {"mask_mAP"}

    def test_metrics_backwards_compat_and_invalid_string(self):
        # metrics=None stays empty for classifier & semantic segmentor
        clf = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            metrics=None,
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        assert clf._metric_manager is None
        assert len(clf.val_metrics) == 0

        seg = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=3,
            head_type="fcn",
            metrics=None,
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        assert seg._metric_manager is None
        assert len(seg.val_metrics) == 0

        # MetricManager instance still works
        mgr = MetricManager(default_metrics_for_task("classification"), num_classes=3)
        clf_mgr = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            metrics=mgr,
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        assert clf_mgr._metric_manager is mgr

        # Invalid string raises ValueError on all 5 tasks
        with pytest.raises(ValueError, match="Unknown metrics preset"):
            ImageClassifier(
                backbone=_cls_backbone(),
                num_classes=3,
                metrics="bogus",
                seed=None,
                deterministic=False,
                compile_model=False,
            )
        with pytest.raises(ValueError, match="Unknown metrics preset"):
            SemanticSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                head_type="fcn",
                metrics="bogus",
                seed=None,
                deterministic=False,
                compile_model=False,
            )
        with pytest.raises(ValueError, match="Unknown metrics preset"):
            ObjectDetector(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics="bogus",
                seed=None,
                deterministic=False,
                compile_model=False,
            )
        with pytest.raises(ValueError, match="Unknown metrics preset"):
            InstanceSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics="bogus",
                seed=None,
                deterministic=False,
                compile_model=False,
            )
        with pytest.raises(ValueError, match="Unknown metrics preset"):
            YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                metrics="bogus",
                seed=None,
                deterministic=False,
                compile_model=False,
            )


# ---------------------------------------------------------------------------
# 2. model.predict() accepting PIL, numpy, str/Path, lists + ImageClassifier.predict
# ---------------------------------------------------------------------------


class TestErgonomicPredict:
    def test_classifier_predict_tensor_logits_probs_and_mode(self):
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=5,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        model.train()

        # 4D tensor -> raw logits
        x4 = torch.randn(2, 3, 64, 64)
        logits = model.predict(x4)
        assert logits.shape == (2, 5)
        assert not logits.requires_grad
        assert model.training is True

        # 3D tensor -> automatically unsqueezed to batch 1
        x3 = torch.randn(3, 64, 64)
        logits_single = model.predict(x3)
        assert logits_single.shape == (1, 5)

        # return_probs=True -> softmax sums to 1
        probs = model.predict(x4, return_probs=True)
        assert probs.shape == (2, 5)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
        assert torch.allclose(probs, logits.softmax(dim=-1), atol=1e-5)

        # Multi-label return_probs=True -> sigmoid in (0, 1)
        ml_model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=5,
            multi_label=True,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        ml_logits = ml_model.predict(x4, return_probs=False)
        ml_probs = ml_model.predict(x4, return_probs=True)
        assert torch.allclose(ml_probs, ml_logits.sigmoid(), atol=1e-5)

    def test_classifier_predict_raw_inputs_without_and_with_transform_config(
        self, tmp_path
    ):
        pil_rgb = _make_rgb_pil(100, 80, seed=1)
        pil_gray = pil_rgb.convert("L")
        arr_uint8 = np.array(pil_rgb)
        arr_float = arr_uint8.astype(np.float32) / 255.0
        arr_batch = np.stack([arr_uint8, arr_uint8], axis=0)
        img_path = tmp_path / "sample.png"
        pil_rgb.save(img_path)

        # Without transform_config
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=4,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert model.has_transforms() is False
        assert model.predict(pil_rgb).shape == (1, 4)
        assert model.predict(pil_gray).shape == (1, 4)
        assert model.predict(arr_uint8).shape == (1, 4)
        assert model.predict(arr_float).shape == (1, 4)
        assert model.predict(arr_batch).shape == (2, 4)
        assert model.predict(str(img_path)).shape == (1, 4)
        assert model.predict(img_path).shape == (1, 4)
        assert model.predict([pil_rgb, str(img_path), arr_uint8]).shape == (3, 4)
        assert model.predict((img_path, pil_rgb)).shape == (2, 4)

        # With transform_config
        cfg = TransformConfig(use_timm_config=False, image_size=96)
        model_tf = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=4,
            transform_config=cfg,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert model_tf.has_transforms() is True
        assert model_tf.preprocess(str(img_path)).shape == (1, 3, 96, 96)
        assert model_tf.preprocess([img_path, pil_rgb]).shape == (2, 3, 96, 96)
        assert model_tf.predict(pil_rgb, return_probs=True).shape == (1, 4)
        assert model_tf.predict([img_path, arr_uint8]).shape == (2, 4)

    def test_semantic_segmentor_predict_raw_inputs(self, tmp_path):
        model = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            head_type="fcn",
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        # Divisible-by-32 native resolution is preserved when transform_config=None
        pil_div32 = _make_rgb_pil(w=96, h=64, seed=2)
        out_native = model.predict(pil_div32)
        assert out_native.shape == (1, 64, 96)

        # Non-divisible-by-32 falls back to 224x224
        pil_odd = _make_rgb_pil(w=75, h=85, seed=3)
        img_path = tmp_path / "odd.png"
        pil_odd.save(img_path)
        out_odd = model.predict(img_path, return_logits=True)
        assert out_odd.shape == (1, 4, 224, 224)

        # List of mixed inputs
        arr = np.array(pil_div32)
        out_batch = model.predict([pil_div32, arr])
        assert out_batch.shape == (2, 64, 96)

        # With TransformConfig
        model_tf = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=4,
            head_type="fcn",
            metrics=None,
            transform_config=TransformConfig(
                backend="albumentations", use_timm_config=False, image_size=64
            ),
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        assert model_tf.predict(img_path).shape == (1, 64, 64)

    @pytest.mark.parametrize("task_name", ["det", "inst", "yolox"])
    def test_detectors_and_instance_segmentor_predict_raw_inputs(
        self, task_name, tmp_path
    ):
        if task_name == "det":
            model = ObjectDetector(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics=None,
                seed=42,
                deterministic=False,
                compile_model=False,
            )
        elif task_name == "inst":
            model = InstanceSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics=None,
                seed=42,
                deterministic=False,
                compile_model=False,
            )
        else:
            model = YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                metrics=None,
                seed=42,
                deterministic=False,
                compile_model=False,
            )

        pil_img = _make_rgb_pil(w=64, h=64, seed=5)
        arr_img = np.array(pil_img)
        img_path = tmp_path / f"{task_name}.png"
        pil_img.save(img_path)

        res_pil = model.predict(pil_img)
        assert isinstance(res_pil, list) and len(res_pil) == 1
        assert {"boxes", "scores", "labels"}.issubset(res_pil[0].keys())
        if task_name == "inst":
            assert "masks" in res_pil[0]

        res_np = model.predict(arr_img)
        assert len(res_np) == 1

        res_path = model.predict(img_path)
        assert len(res_path) == 1

        res_list = model.predict([pil_img, str(img_path)])
        assert len(res_list) == 2

        # 3D tensor support
        res_3d = model.predict(torch.randn(3, 64, 64))
        assert len(res_3d) == 1

    def test_predict_validation_errors(self):
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            seed=None,
            deterministic=False,
            compile_model=False,
        )
        with pytest.raises(ValueError, match="empty"):
            model.predict([])
        with pytest.raises(TypeError, match="Unsupported"):
            model.predict(12345)


# ---------------------------------------------------------------------------
# 3. model.summary() across all 5 tasks
# ---------------------------------------------------------------------------


class TestModelSummary:
    @pytest.mark.parametrize("idx", range(5))
    def test_summary_all_five_tasks(self, idx):
        model = _make_all_tasks()[idx]
        model.train()

        info = model.summary(input_size=64, run_forward=True)
        expected_keys = {
            "task",
            "backbone",
            "num_classes",
            "total_params",
            "trainable_params",
            "frozen_params",
            "data_config",
            "input_shape",
            "output_shape",
            "formatted",
        }
        assert expected_keys.issubset(info.keys())
        assert info["task"] == type(model).__name__
        assert info["num_classes"] == 4
        assert info["total_params"] > 0
        assert info["total_params"] == info["trainable_params"] + info["frozen_params"]
        assert info["frozen_params"] == 0
        assert info["input_shape"] == (1, 3, 64, 64)
        assert info["output_shape"] is not None
        assert isinstance(info["formatted"], str)
        assert info["task"] in info["formatted"]
        assert model.training is True

    def test_summary_frozen_backbone_and_data_config_and_no_forward(self):
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=6,
            freeze_backbone=True,
            transform_config=TransformConfig(use_timm_config=False, image_size=96),
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        model.train()
        info = model.summary()
        assert info["frozen_params"] > 0
        assert info["trainable_params"] > 0
        assert info["total_params"] == info["trainable_params"] + info["frozen_params"]
        assert info["data_config"] is not None
        assert info["input_shape"] == (1, 3, 96, 96)
        assert info["output_shape"] == (1, 6)
        # Mode preserved (backbone stays eval while model stays train)
        assert model.training is True
        assert model.backbone.training is False

        # run_forward=False must not invoke forward()
        with patch.object(
            model, "forward", side_effect=AssertionError("should not run")
        ):
            info_no_fwd = model.summary(run_forward=False)
        assert info_no_fwd["input_shape"] is None
        assert info_no_fwd["output_shape"] is None
        assert info_no_fwd["total_params"] == info["total_params"]

    def test_summary_non_square_input_size(self):
        model = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=5,
            head_type="fcn",
            metrics=None,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        info = model.summary(input_size=(64, 96))
        assert info["input_shape"] == (1, 3, 64, 96)
        assert isinstance(info["output_shape"], tuple)
        assert info["output_shape"][:2] == (1, 5)


# ---------------------------------------------------------------------------
# 4. compile_model: bool | str ("auto", True, False) + _apply_torch_compile
# ---------------------------------------------------------------------------


class TestCompileModelErgonomics:
    def test_invalid_compile_model_raises_value_error(self):
        with pytest.raises(ValueError, match="compile_model"):
            ImageClassifier(
                backbone=_cls_backbone(),
                num_classes=3,
                compile_model="invalid",
                seed=None,
                deterministic=False,
            )
        with pytest.raises(ValueError, match="compile_model"):
            SemanticSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                head_type="fcn",
                compile_model="yes",
                seed=None,
                deterministic=False,
            )
        with pytest.raises(ValueError, match="compile_model"):
            ObjectDetector(
                backbone=_feat_backbone(),
                num_classes=3,
                compile_model=1,  # type: ignore[arg-type]
                seed=None,
                deterministic=False,
            )
        with pytest.raises(ValueError, match="compile_model"):
            InstanceSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                compile_model="inductor",
                seed=None,
                deterministic=False,
            )
        with pytest.raises(ValueError, match="compile_model"):
            YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                compile_model="fast",
                seed=None,
                deterministic=False,
            )

    def test_compile_kwargs_warning_only_when_compile_model_false(self):
        mod = nn.Linear(4, 4)

        # compile_model=False + compile_kwargs -> warns accurately
        with pytest.warns(
            UserWarning, match="compile_kwargs is ignored when compile_model=False"
        ):
            res = _apply_torch_compile(
                {"m": mod}, compile_model=False, compile_kwargs={"mode": "default"}
            )
        assert res["m"] is mod

        # On MPS with compile_model=True + compile_kwargs -> NO misleading False warning
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            res_mps = _apply_torch_compile(
                {"m": mod}, compile_model=True, compile_kwargs={"mode": "default"}
            )
        assert res_mps["m"] is mod
        assert len(caught) == 0

        # On Windows with compile_model="auto" + compile_kwargs -> silently skipped
        with (
            patch("autotimm.tasks._utils.sys.platform", "win32"),
            warnings.catch_warnings(record=True) as caught_win,
        ):
            warnings.simplefilter("always")
            res_win = _apply_torch_compile(
                {"m": mod}, compile_model="auto", compile_kwargs={"mode": "default"}
            )
        assert res_win["m"] is mod
        assert len(caught_win) == 0

    def test_compile_model_auto_and_true_on_supported_platform(self):
        mod_a = nn.Linear(4, 4)
        mod_b = nn.Linear(4, 2)
        compiled_calls: list[tuple[nn.Module, dict]] = []

        def fake_compile(m, **kwargs):
            compiled_calls.append((m, kwargs))
            return nn.Sequential(m)

        with (
            patch.object(torch.backends.mps, "is_available", return_value=False),
            patch("autotimm.tasks._utils.sys.platform", "linux"),
            patch("torch.compile", side_effect=fake_compile),
        ):
            res_auto = _apply_torch_compile(
                {"a": mod_a, "b": mod_b},
                compile_model="auto",
                compile_kwargs={"mode": "reduce-overhead"},
            )
        assert len(compiled_calls) == 2
        assert all(kw == {"mode": "reduce-overhead"} for _, kw in compiled_calls)
        assert res_auto["a"] is not mod_a

        # On compile error: "auto" stays silent, True warns
        with (
            patch.object(torch.backends.mps, "is_available", return_value=False),
            patch("autotimm.tasks._utils.sys.platform", "linux"),
            patch("torch.compile", side_effect=RuntimeError("no compiler")),
            warnings.catch_warnings(record=True) as caught_auto,
        ):
            warnings.simplefilter("always")
            fallback_auto = _apply_torch_compile({"a": mod_a}, compile_model="auto")
        assert fallback_auto["a"] is mod_a
        assert len(caught_auto) == 0

        with (
            patch.object(torch.backends.mps, "is_available", return_value=False),
            patch("autotimm.tasks._utils.sys.platform", "linux"),
            patch("torch.compile", side_effect=RuntimeError("no compiler")),
            pytest.warns(UserWarning, match="torch.compile failed"),
        ):
            fallback_true = _apply_torch_compile({"a": mod_a}, compile_model=True)
        assert fallback_true["a"] is mod_a

    def test_compile_model_auto_accepted_on_all_five_tasks(self):
        tasks = [
            ImageClassifier(
                backbone=_cls_backbone(),
                num_classes=3,
                compile_model="auto",
                seed=None,
                deterministic=False,
            ),
            SemanticSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                head_type="fcn",
                metrics=None,
                compile_model="auto",
                seed=None,
                deterministic=False,
            ),
            ObjectDetector(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics=None,
                compile_model="auto",
                seed=None,
                deterministic=False,
            ),
            InstanceSegmentor(
                backbone=_feat_backbone(),
                num_classes=3,
                metrics=None,
                compile_model="auto",
                seed=None,
                deterministic=False,
            ),
            YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                metrics=None,
                compile_model="auto",
                seed=None,
                deterministic=False,
            ),
        ]
        for model in tasks:
            assert model.hparams.compile_model == "auto"


# ---------------------------------------------------------------------------
# 5. Embedding class_names, image_size, data_config into hparams in on_fit_start
# ---------------------------------------------------------------------------


class TestMetadataCaptureAndCheckpointRoundTrip:
    @pytest.mark.parametrize("idx", range(5))
    def test_on_fit_start_captures_datamodule_and_data_config_all_tasks(self, idx):
        tf_cfg = TransformConfig(
            backend="albumentations" if idx >= 1 else "torchvision",
            use_timm_config=False,
            image_size=128,
            mean=(0.4, 0.45, 0.5),
            std=(0.2, 0.25, 0.3),
        )
        model = _make_all_tasks(transform_config=tf_cfg)[idx]
        fake_dm = SimpleNamespace(
            batch_size=16,
            class_names=["cat", "dog", "bird", "fish"],
            image_size=128,
        )
        model._trainer = SimpleNamespace(datamodule=fake_dm)
        model.on_fit_start()

        assert model.hparams["batch_size"] == 16
        assert model.hparams["class_names"] == ["cat", "dog", "bird", "fish"]
        assert model.hparams["image_size"] == 128
        assert model.hparams["data_config"]["mean"] == [0.4, 0.45, 0.5]
        assert model.hparams["data_config"]["std"] == [0.2, 0.25, 0.3]

    def test_on_fit_start_captures_label_names_and_checkpoint_roundtrip(self, tmp_path):
        tf_cfg = TransformConfig(
            use_timm_config=False,
            image_size=96,
            mean=(0.5, 0.5, 0.5),
            std=(0.25, 0.25, 0.25),
        )
        model = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            multi_label=True,
            transform_config=tf_cfg,
            seed=7,
            deterministic=False,
            compile_model=False,
        )
        fake_dm = SimpleNamespace(
            batch_size=8,
            label_names=["sunny", "cloudy", "rainy"],
            image_size=96,
        )
        model._trainer = SimpleNamespace(datamodule=fake_dm)
        model.on_fit_start()

        assert model.hparams["class_names"] == ["sunny", "cloudy", "rainy"]
        assert model.hparams["image_size"] == 96
        assert model.hparams["batch_size"] == 8

        # Save checkpoint and reload without transform_config: metadata restored!
        ckpt_path = tmp_path / "self_describing.ckpt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hyper_parameters": dict(model.hparams),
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
        assert loaded.hparams["class_names"] == ["sunny", "cloudy", "rainy"]
        assert loaded.hparams["image_size"] == 96
        assert loaded.hparams["batch_size"] == 8
        assert loaded.hparams["data_config"]["mean"] == [0.5, 0.5, 0.5]

        # Loaded model uses restored image_size for raw PIL predict()
        pil = _make_rgb_pil(w=150, h=120)
        prepared = loaded._prepare_predict_tensor(pil)
        assert prepared.shape == (1, 3, 96, 96)


# ---------------------------------------------------------------------------
# 6. Consolidated gradient & weight norm helpers inherited cleanly
# ---------------------------------------------------------------------------


class TestConsolidatedNormHelpers:
    def test_all_five_tasks_inherit_shared_norm_and_fit_helpers(self):
        for cls in (
            ImageClassifier,
            SemanticSegmentor,
            ObjectDetector,
            InstanceSegmentor,
            YOLOXDetector,
        ):
            assert issubclass(cls, TaskUtilityMixin)
            assert (
                cls.on_before_optimizer_step
                is TaskUtilityMixin.on_before_optimizer_step
            )
            assert cls._compute_gradient_norm is TaskUtilityMixin._compute_gradient_norm
            assert cls._compute_weight_norm is TaskUtilityMixin._compute_weight_norm
            assert cls.on_fit_start is TaskUtilityMixin.on_fit_start
            assert cls.summary is TaskUtilityMixin.summary

    def test_grad_and_weight_norm_logging_classifier_and_segmentor(self):
        log_cfg = LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=True,
            log_weight_norm=True,
        )
        clf = ImageClassifier(
            backbone=_cls_backbone(),
            num_classes=3,
            logging_config=log_cfg,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        loss = clf.training_step((torch.randn(2, 3, 64, 64), torch.tensor([0, 1])), 0)
        loss.backward()
        logged = {}
        with patch.object(
            clf, "log", side_effect=lambda k, v, **kw: logged.__setitem__(k, v)
        ):
            clf.on_before_optimizer_step(None)
        assert logged["train/grad_norm"].item() > 0
        assert logged["train/weight_norm"].item() > 0

        seg = SemanticSegmentor(
            backbone=_feat_backbone(),
            num_classes=3,
            head_type="fcn",
            metrics=None,
            logging_config=log_cfg,
            seed=42,
            deterministic=False,
            compile_model=False,
        )
        batch = {
            "image": torch.randn(2, 3, 64, 64),
            "mask": torch.randint(0, 3, (2, 64, 64)),
        }
        seg_loss = seg.training_step(batch, 0)
        seg_loss.backward()
        logged_seg = {}
        with patch.object(
            seg, "log", side_effect=lambda k, v, **kw: logged_seg.__setitem__(k, v)
        ):
            seg.on_before_optimizer_step(None)
        assert logged_seg["train/grad_norm"].item() > 0
        assert logged_seg["train/weight_norm"].item() > 0
