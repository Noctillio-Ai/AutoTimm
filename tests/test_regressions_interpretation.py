"""Comprehensive regression tests for all verified bugs in autotimm.interpretation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from autotimm.interpretation import (
    AttentionFlow,
    AttentionRollout,
    BatchProcessor,
    ExplanationCache,
    ExplanationMetrics,
    FeatureMonitorCallback,
    FeatureVisualizer,
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    InterpretationCallback,
    SmoothGrad,
    compare_methods,
    explain_detection,
    explain_segmentation,
)
from autotimm.interpretation.adapters.detection import _mask_heatmap_to_bbox
from autotimm.interpretation.visualization.heatmap import (
    apply_colormap,
    overlay_heatmap,
)


# ---------------------------------------------------------------------------
# Shared test helpers / toy models
# ---------------------------------------------------------------------------


class TinyClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, in_channels: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(in_channels, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TinySegmentationModel(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(x)))


class FailingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.conv(x)
        raise RuntimeError("Intentional forward failure")


# ---------------------------------------------------------------------------
# 1. base.py regressions
# ---------------------------------------------------------------------------


class TestBaseInterpreterRegressions:
    def test_gradcam_on_resnet18_inplace_bn2(self):
        """Tensor grad hook avoids register_full_backward_hook crash on in-place ops."""
        model = timm.create_model("resnet18", pretrained=False, num_classes=5)
        model.eval()
        img = Image.fromarray(
            np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        )

        for cls in (GradCAM, GradCAMPlusPlus):
            explainer = cls(model, target_layer="layer4.1.bn2", use_cuda=False)
            heatmap = explainer.explain(img, target_class=2)
            assert heatmap.ndim == 2
            assert np.isfinite(heatmap).all()
            assert heatmap.min() >= 0.0
            assert heatmap.max() <= 1.0 + 1e-6
            assert len(explainer._hooks) == 0

    def test_unwrap_compiled_modules_top_level_and_nested(self):
        """_unwrap_compiled_modules unwraps both top-level and nested _orig_mod wrappers."""

        class FakeOptimizedModule(nn.Module):
            def __init__(self, orig: nn.Module):
                super().__init__()
                self._orig_mod = orig

            def forward(self, x):
                return self._orig_mod(x)

        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.conv = FakeOptimizedModule(nn.Conv2d(3, 4, 3, padding=1))
                self.fc = nn.Linear(4, 3)

            def forward(self, x):
                x = F.relu(self.encoder.conv(x)).mean(dim=(2, 3))
                return self.fc(x)

        inner = NestedModel()
        wrapped_top = FakeOptimizedModule(inner)

        explainer = GradCAM(wrapped_top, use_cuda=False)
        assert explainer.model is inner
        assert isinstance(explainer.model.encoder.conv, nn.Conv2d)

        # Non-compiled model is not corrupted
        plain = TinyClassifier()
        plain_exp = GradCAM(plain, use_cuda=False)
        assert plain_exp.model is plain
        assert isinstance(plain_exp.model.conv2, nn.Conv2d)

    def test_preprocess_image_rgba_grayscale_float255_and_tensor_not_mutated(self):
        """RGBA/grayscale PIL, float32 [0,255] numpy, and tensor immutability."""
        model = TinyClassifier()
        explainer = GradCAM(model, use_cuda=False)

        rgba = Image.new("RGBA", (64, 64), color=(100, 150, 200, 128))
        gray = Image.new("L", (64, 64), color=128)
        float_255 = np.full((64, 64, 3), 180.0, dtype=np.float32)

        for img in (rgba, gray, float_255):
            tensor = explainer._preprocess_image(img)
            assert tensor.shape == (1, 3, 224, 224)
            assert np.isfinite(explainer.explain(img)).all()

        caller_tensor = torch.randn(1, 3, 32, 32, requires_grad=False)
        orig_values = caller_tensor.clone()
        _ = explainer.explain(caller_tensor, target_class=1)
        assert caller_tensor.requires_grad is False
        assert torch.equal(caller_tensor, orig_values)


# ---------------------------------------------------------------------------
# 2. gradcam.py regressions
# ---------------------------------------------------------------------------


class TestGradCAMRegressions:
    def test_gradcam_inside_no_grad_and_hook_cleanup_on_error(self):
        """Works inside torch.no_grad() and always removes hooks on error."""
        model = TinyClassifier()
        x = torch.randn(1, 3, 32, 32)

        for cls in (GradCAM, GradCAMPlusPlus):
            explainer = cls(model, use_cuda=False)
            with torch.no_grad():
                hm = explainer.explain(x, target_class=0)
            assert hm.ndim == 2
            assert len(explainer._hooks) == 0

            bad_exp = cls(FailingModel(), use_cuda=False)
            with pytest.raises(RuntimeError, match="Intentional"):
                bad_exp.explain(x, target_class=0)
            assert len(bad_exp._hooks) == 0

    def test_gradcam_4d_segmentation_output(self):
        """Handles 4D (1, C, H, W) outputs with target_class=None and explicit class."""
        model = TinySegmentationModel(num_classes=4)
        x = torch.randn(1, 3, 32, 32)

        for cls in (GradCAM, GradCAMPlusPlus):
            explainer = cls(model, target_layer="conv1", use_cuda=False)
            hm_auto = explainer.explain(x, target_class=None)
            hm_cls = explainer.explain(x, target_class=2)
            assert hm_auto.shape == (32, 32)
            assert hm_cls.shape == (32, 32)
            assert np.isfinite(hm_auto).all() and np.isfinite(hm_cls).all()

    def test_gradcam_1x1_and_1xw_remains_2d(self):
        """1x1 and 1xW spatial feature maps stay 2D instead of squeezing to 0D/1D."""

        class TinySpatialCNN(nn.Module):
            def __init__(self, out_size):
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d(out_size)
                self.conv = nn.Conv2d(3, 8, 1)
                self.fc = nn.Linear(8, 3)

            def forward(self, x):
                x = F.relu(self.conv(self.pool(x)))
                return self.fc(x.mean(dim=(2, 3)))

        x = torch.randn(1, 3, 16, 16)
        for out_size in ((1, 1), (1, 4)):
            model = TinySpatialCNN(out_size)
            for cls in (GradCAM, GradCAMPlusPlus):
                hm = cls(model, target_layer="conv", use_cuda=False).explain(
                    x, target_class=0
                )
                assert hm.ndim == 2
                assert hm.shape == out_size

    def test_gradcampp_pre_relu_negative_activations_stable(self):
        """Negative pre-ReLU activations cannot cancel 2*grad^2 and blow up alpha."""

        class NegActModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 3, padding=1)
                with torch.no_grad():
                    self.conv.weight.fill_(0.01)
                    self.conv.bias.fill_(-5.0)  # Guaranteed negative pre-ReLU acts
                self.fc = nn.Linear(4, 3)

            def forward(self, x):
                feat = self.conv(x)
                return self.fc(feat.mean(dim=(2, 3)))

        model = NegActModel()
        x = torch.randn(1, 3, 16, 16)
        hm = GradCAMPlusPlus(model, target_layer="conv", use_cuda=False).explain(
            x, target_class=1
        )
        assert hm.shape == (16, 16)
        assert np.isfinite(hm).all()
        assert hm.min() >= 0.0 and hm.max() <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 3. attention.py regressions
# ---------------------------------------------------------------------------


class TestAttentionRegressions:
    def test_attention_rollout_and_flow_on_timm_vit(self):
        """Captures attention from timm ViT (fused_attn=True) and restores flags."""
        vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=5)
        vit.eval()
        orig_fused = [blk.attn.fused_attn for blk in vit.blocks]

        img = Image.fromarray(
            np.random.randint(0, 256, (128, 160, 4), dtype=np.uint8), mode="RGBA"
        )

        rollout = AttentionRollout(vit, discard_ratio=0.9, use_cuda=False)
        attn_map = rollout.explain(img)
        assert attn_map.shape == (14, 14)
        assert np.isfinite(attn_map).all()
        assert attn_map.min() >= -1e-6
        assert attn_map.max() <= 1.0 + 1e-6
        assert len(rollout._hooks) == 0
        assert [blk.attn.fused_attn for blk in vit.blocks] == orig_fused

        flow = AttentionFlow(vit, use_cuda=False)
        flow_map = flow(img, from_patch=0, layer_idx=-1)
        assert flow_map.shape == (14, 14)
        assert np.isfinite(flow_map).all()
        assert len(flow._hooks) == 0
        assert [blk.attn.fused_attn for blk in vit.blocks] == orig_fused

    def test_attention_restores_fused_attn_on_error(self):
        """If ViT forward fails mid-way, hooks and fused_attn are still restored."""
        vit = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=5)
        orig_fused = [blk.attn.fused_attn for blk in vit.blocks]

        rollout = AttentionRollout(vit, use_cuda=False)
        with pytest.raises(Exception):
            rollout.explain(torch.randn(1, 3, 32, 32))  # wrong spatial size for ViT

        assert len(rollout._hooks) == 0
        assert [blk.attn.fused_attn for blk in vit.blocks] == orig_fused

    def test_attention_nn_multihead_attention_3d_and_4d_and_discard_1(self):
        """nn.MultiheadAttention works for both 3D and 4D weights & discard_ratio=1.0."""

        class SimpleMHA(nn.Module):
            def __init__(self, average_attn_weights: bool, num_prefix: int = 1):
                super().__init__()
                self.average_attn_weights = average_attn_weights
                self.num_prefix_tokens = num_prefix
                self.embed = nn.Conv2d(3, 16, kernel_size=4, stride=4)  # 16->4x4=16
                self.prefix = (
                    nn.Parameter(torch.randn(1, num_prefix, 16))
                    if num_prefix > 0
                    else None
                )
                self.mha = nn.MultiheadAttention(16, num_heads=4, batch_first=True)
                self.head = nn.Linear(16, 3)

            def forward(self, x):
                tokens = self.embed(x).flatten(2).transpose(1, 2)  # (B, 16, 16)
                if self.prefix is not None:
                    tokens = torch.cat(
                        [self.prefix.expand(x.size(0), -1, -1), tokens], dim=1
                    )
                out, _ = self.mha(
                    tokens,
                    tokens,
                    tokens,
                    need_weights=True,
                    average_attn_weights=self.average_attn_weights,
                )
                return self.head(out.mean(dim=1))

        x = torch.randn(1, 3, 16, 16)
        for avg_weights in (True, False):
            for num_prefix in (1, 5, 0):  # CLS, CLS+4 registers, no CLS
                model = SimpleMHA(avg_weights, num_prefix=num_prefix)
                rollout = AttentionRollout(model, discard_ratio=1.0, use_cuda=False)
                amap = rollout.explain(x)
                assert amap.shape == (4, 4)
                assert np.isfinite(amap).all()

                flow = AttentionFlow(model, use_cuda=False)
                fmap = flow(x, from_patch=0, layer_idx=-1)
                assert fmap.shape == (4, 4)
                assert np.isfinite(fmap).all()


# ---------------------------------------------------------------------------
# 4. integrated_gradients.py regressions
# ---------------------------------------------------------------------------


class TestIntegratedGradientsRegressions:
    def test_blur_baseline_preserves_normalized_floats_and_1ch(self):
        """Blur baseline operates directly on float32 tensors without uint8 corruption."""
        model = TinyClassifier()
        ig = IntegratedGradients(model, baseline="blur", steps=5, use_cuda=False)

        # Normalized 3-channel tensor with negative values
        norm_tensor = torch.linspace(-2.2, 2.5, 3 * 16 * 16).reshape(1, 3, 16, 16)
        baseline = ig._generate_baseline(norm_tensor)
        assert baseline.shape == norm_tensor.shape
        assert baseline.dtype == norm_tensor.dtype
        assert baseline.min().item() < 0.0  # Negative values preserved!
        assert baseline.max().item() > 1.0

        # 1-channel small tensor
        model_1ch = TinyClassifier(in_channels=1)
        ig_1ch = IntegratedGradients(
            model_1ch, baseline="blur", steps=5, use_cuda=False
        )
        t1 = torch.randn(1, 1, 8, 8)
        b1 = ig_1ch._generate_baseline(t1)
        assert b1.shape == (1, 1, 8, 8)
        attr = ig_1ch.explain(t1, target_class=0)
        assert attr.shape == (8, 8)

    def test_completeness_score_uses_passed_attribution(self):
        """get_completeness_score actually uses the passed attribution argument."""
        torch.manual_seed(0)
        model = TinyClassifier()
        ig = IntegratedGradients(model, baseline="black", steps=40, use_cuda=False)
        x = torch.randn(1, 3, 16, 16)

        attr_raw = ig.explain(x, target_class=0, normalize=False)
        err_real = ig.get_completeness_score(x, attr_raw, target_class=0)
        err_corrupted = ig.get_completeness_score(
            x, attr_raw + 10.0, target_class=0
        )

        assert err_real < 0.2
        assert err_corrupted > err_real + 100.0

    def test_smoothgrad_consistent_target_class_and_metrics_compat(self):
        """SmoothGrad resolves target_class once before noise loop and works with ExplanationMetrics."""
        model = TinyClassifier()
        base = GradCAM(model, use_cuda=False)
        seen_classes: list[int | None] = []
        orig_explain = base.explain

        def spy_explain(image, target_class=None, **kwargs):
            seen_classes.append(target_class)
            return orig_explain(image, target_class=target_class, **kwargs)

        base.explain = spy_explain
        sg = SmoothGrad(base, noise_level=0.5, num_samples=5)

        x = torch.randn(1, 3, 32, 32)
        hm = sg.explain(x, target_class=None)
        assert hm.shape == (32, 32)
        assert len(seen_classes) == 5
        assert all(c is not None and c == seen_classes[0] for c in seen_classes)

        # Compatibility with ExplanationMetrics.sensitivity_n()
        metrics = ExplanationMetrics(model, sg, use_cuda=False)
        sens = metrics.sensitivity_n(x, n_samples=2, noise_level=0.05)
        assert sens["sensitivity"] >= 0.0


# ---------------------------------------------------------------------------
# 5. adapters/detection.py regressions
# ---------------------------------------------------------------------------


class TestDetectionAdapterRegressions:
    def test_mask_heatmap_to_bbox_xyxy_and_zero_area(self):
        """_mask_heatmap_to_bbox uses (x1, y1, x2, y2) and guards sigma > 0."""
        heatmap = np.ones((40, 80), dtype=np.float32)
        # Box in top-right quadrant: x in [60, 76], y in [4, 16]
        masked = _mask_heatmap_to_bbox(heatmap, np.array([60, 4, 76, 16]), (40, 80))
        peak_y, peak_x = np.unravel_index(np.argmax(masked), masked.shape)
        assert 55 <= peak_x <= 79
        assert 0 <= peak_y <= 20

        # Zero-area degenerate box must not produce NaN / divide by zero
        masked_zero = _mask_heatmap_to_bbox(
            heatmap, np.array([10, 10, 10, 10]), (40, 80)
        )
        assert np.isfinite(masked_zero).all()

    def test_explain_detection_dict_batched_tensor_and_empty_bbox(self):
        """Dict (unbatched & batched), (N, 6)/(1, N, 6) tensor detectors, and empty bbox."""

        class DictDetector(nn.Module):
            def __init__(self, batched: bool = False):
                super().__init__()
                self.batched = batched
                self.conv = nn.Conv2d(3, 8, 3, padding=1)
                self.score_fc = nn.Linear(8, 2)

            def forward(self, x):
                feat = F.relu(self.conv(x)).mean(dim=(2, 3))
                scores = torch.sigmoid(self.score_fc(feat))[0] + 0.5  # > 0.5
                boxes = torch.tensor(
                    [[10.0, 10.0, 40.0, 40.0], [20.0, 20.0, 50.0, 50.0]],
                    device=x.device,
                )
                labels = torch.tensor([1, 2], device=x.device)
                if self.batched:
                    return {
                        "boxes": boxes.unsqueeze(0),
                        "scores": scores.unsqueeze(0),
                        "labels": labels.unsqueeze(0),
                    }
                return {"boxes": boxes, "scores": scores, "labels": labels}

        class Tensor6Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 8, 3, padding=1)
                self.fc = nn.Linear(8, 1)

            def forward(self, x):
                feat = F.relu(self.conv(x)).mean(dim=(2, 3))
                conf = torch.sigmoid(self.fc(feat))[0, 0] + 0.5
                box = torch.tensor([5.0, 5.0, 30.0, 30.0], device=x.device)
                cls = torch.tensor(1.0, device=x.device)
                det = torch.cat([box, conf.view(1), cls.view(1)]).unsqueeze(0)
                return det.unsqueeze(0)  # (1, 1, 6)

        float_255_img = np.full((64, 64, 3), 120.0, dtype=np.float32)
        norm_tensor = torch.randn(1, 3, 64, 64)

        for det_model in (DictDetector(False), DictDetector(True), Tensor6Detector()):
            res = explain_detection(
                det_model, float_255_img, detection_threshold=0.5
            )
            assert len(res["detections"]) >= 1
            assert len(res["heatmaps"]) == len(res["detections"])
            assert all(np.isfinite(h).all() for h in res["heatmaps"])

            res_t = explain_detection(
                det_model, norm_tensor, detection_threshold=0.5
            )
            assert len(res_t["detections"]) >= 1

        # High threshold + bbox -> empty detections should not crash
        res_empty = explain_detection(
            DictDetector(False),
            float_255_img,
            detection_threshold=2.0,
            bbox=(10, 10, 40, 40),
        )
        assert res_empty["detections"] == []
        assert res_empty["heatmaps"] == []

    def test_explain_detection_autotimm_predict_tuple_detector(self):
        """Supports AutoTimm-style detector with predict() and tuple(list[Tensor], ...) forward."""

        class AutoTimmLikeDetector(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
                self.cls_head = nn.Conv2d(8, 3, 1)
                self.reg_head = nn.Conv2d(8, 4, 1)

            def forward(self, x):
                f = self.backbone(x)
                return ([self.cls_head(f)], [self.reg_head(f)], None)

            def predict(self, x):
                return [
                    {
                        "boxes": torch.tensor([[4.0, 6.0, 28.0, 26.0]], device=x.device),
                        "scores": torch.tensor([0.9], device=x.device),
                        "labels": torch.tensor([2], device=x.device),
                    }
                ]

        model = AutoTimmLikeDetector()
        img = Image.new("RGB", (32, 32), color=(80, 120, 160))
        res = explain_detection(model, img, detection_threshold=0.5)
        assert len(res["detections"]) == 1
        assert res["detections"][0]["class_id"] == 2
        assert np.isfinite(res["heatmaps"][0]).all()

    def test_explain_detection_real_object_detector(self):
        """Real AutoTimm ObjectDetector works end-to-end with explain_detection."""
        from autotimm import FeatureBackboneConfig, ObjectDetector

        model = ObjectDetector(
            backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=4,
            compile_model=False,
            score_thresh=0.0,
            max_detections_per_image=2,
            seed=42,
        )
        x = torch.randn(1, 3, 64, 64)
        res = explain_detection(model, x, detection_threshold=0.0)
        assert len(res["detections"]) >= 1
        assert len(res["heatmaps"]) == len(res["detections"])
        assert all(np.isfinite(h).all() for h in res["heatmaps"])


# ---------------------------------------------------------------------------
# 6. adapters/segmentation.py regressions
# ---------------------------------------------------------------------------


class TestSegmentationAdapterRegressions:
    def test_explain_segmentation_rgba_grayscale_float255_tensor(self, tmp_path):
        """RGBA/grayscale PIL, float32 [0,255] numpy, and tensor inputs work with mask overlay."""
        model = TinySegmentationModel(num_classes=3)
        inputs = [
            Image.new("RGBA", (32, 32), color=(100, 120, 140, 200)),
            Image.new("L", (32, 32), color=128),
            np.full((32, 32, 3), 200.0, dtype=np.float32),
            torch.randn(1, 3, 32, 32),
        ]
        for idx, inp in enumerate(inputs):
            out_path = tmp_path / f"seg_{idx}.png"
            res = explain_segmentation(
                model,
                inp,
                target_layer="conv1",
                show_mask_overlay=True,
                show_uncertainty=True,
                uncertainty_method="margin",
                save_path=str(out_path),
            )
            assert out_path.exists()
            assert np.isfinite(res["heatmap"]).all()
            assert np.isfinite(res["uncertainty"]).all()

    def test_explain_segmentation_binary_1class_margin_and_entropy(self):
        """Binary 1-channel segmentation works with margin and entropy uncertainty."""
        model = TinySegmentationModel(num_classes=1)
        img = Image.new("RGB", (32, 32), color=(90, 110, 130))

        for umethod in ("margin", "entropy"):
            res = explain_segmentation(
                model,
                img,
                target_layer="conv1",
                show_uncertainty=True,
                uncertainty_method=umethod,
            )
            assert res["target_class"] == 0
            assert res["uncertainty"].ndim == 2
            assert np.isfinite(res["uncertainty"]).all()
            assert res["uncertainty"].min() >= 0.0
            assert res["uncertainty"].max() <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 7. callbacks.py regressions
# ---------------------------------------------------------------------------


class TestCallbacksRegressions:
    def test_interpretation_callback_preserves_training_mode_and_compile(self):
        """on_train_start does not call .eval(), .to(), or unwrap compiled submodules."""

        class FakeCompiled(nn.Module):
            def __init__(self, mod):
                super().__init__()
                self._orig_mod = mod

            def forward(self, x):
                return self._orig_mod(x)

        class ModelWithCompiled(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = FakeCompiled(nn.Conv2d(3, 8, 3, padding=1))
                self.fc = nn.Linear(8, 3)

            def forward(self, x):
                return self.fc(F.relu(self.backbone(x)).mean(dim=(2, 3)))

        model = ModelWithCompiled()
        model.train()
        orig_backbone = model.backbone

        cb = InterpretationCallback(
            sample_images=[torch.randn(3, 16, 16)], method="gradcam"
        )
        trainer = SimpleNamespace(current_epoch=0, global_step=0, loggers=[])
        cb.on_train_start(trainer, model)

        assert model.training is True
        assert model.backbone is orig_backbone
        assert cb.explainer is not None

        # Unknown method raises ValueError
        bad_cb = InterpretationCallback(
            sample_images=[torch.randn(3, 16, 16)], method="unknown_method"
        )
        with pytest.raises(ValueError, match="Unknown interpretation method"):
            bad_cb.on_train_start(trainer, model)

    def test_interpretation_callback_paths_labels_and_normalized_viz(self, tmp_path):
        """_prepare_images preprocesses paths and slices sample_labels; normalized tensor viz works."""
        paths = []
        for i in range(6):
            p = tmp_path / f"img_{i}.png"
            Image.new("RGB", (60 + i * 5, 80), color=(i * 40, 100, 150)).save(p)
            paths.append(str(p))

        cb = InterpretationCallback(
            sample_images=paths,
            sample_labels=[0, 1, 2, 3, 4, 5],
            num_samples=3,
        )
        assert len(cb.sample_images) == 3
        assert len(cb.sample_labels) == 3
        assert all(t.shape == (3, 224, 224) for t in cb.sample_images)

        # Normalized tensor with negative values should not wrap around uint8
        norm_img = torch.linspace(-2.0, 2.0, 3 * 16 * 16).reshape(3, 16, 16)
        hm = np.ones((16, 16), dtype=np.float32) * 0.5
        viz = cb._create_visualization(norm_img, hm, pred_class=0)
        assert viz.shape == (16, 16, 3)
        assert viz.dtype == np.uint8

    def test_interpretation_callback_loggers_no_shadowing_and_mlflow_cleanup(self):
        """Failed logger calls warn without AttributeError; MLflow cleans up temp files."""
        cb = InterpretationCallback(sample_images=[torch.randn(3, 16, 16)])
        viz = [np.zeros((16, 16, 3), dtype=np.uint8)]

        class BrokenTBLogger:
            @property
            def experiment(self):
                raise RuntimeError("tb down")

        # Previously shadowed `logger` param -> AttributeError: 'BrokenTBLogger' has no attribute 'warning'
        cb._log_to_tensorboard(BrokenTBLogger(), viz, step=1)
        cb._log_to_wandb(BrokenTBLogger(), viz, epoch=0, step=1)

        logged_paths: list[str] = []

        class MockMLflowExperiment:
            def log_artifact(self, run_id, local_path, artifact_path=None):
                assert Path(local_path).exists()
                logged_paths.append(local_path)

        mlflow_logger = SimpleNamespace(
            experiment=MockMLflowExperiment(), run_id="run-123"
        )
        cb._log_to_mlflow(mlflow_logger, viz, epoch=1, step=5)
        assert len(logged_paths) == 1
        # Temp file was cleaned up in finally
        assert not Path(logged_paths[0]).exists()

    def test_feature_monitor_callback_enforces_num_batches_and_cleanup(self):
        """FeatureMonitorCallback caps batches at num_batches and cleans up on exception/end."""
        model = TinyClassifier()
        cb = FeatureMonitorCallback(
            layer_names=["conv1", "conv2"], log_every_n_epochs=1, num_batches=2
        )
        trainer = SimpleNamespace(current_epoch=0, global_step=0, loggers=[])

        cb.on_train_epoch_start(trainer, model)
        assert len(cb.hooks) == 2

        for b in range(5):
            _ = model(torch.randn(2, 3, 16, 16))
            cb.on_train_batch_end(trainer, model, None, None, b)

        assert len(cb.activations["conv1"]) == 2
        assert len(cb.activations["conv2"]) == 2
        assert len(cb.hooks) == 0  # Detached early once num_batches reached

        cb.on_train_epoch_end(trainer, model)
        assert all(len(v) == 0 for v in cb.activations.values())

        # Hook cleanup on exception and on_train_end
        cb.on_train_epoch_start(trainer, model)
        assert len(cb.hooks) == 2
        cb.on_exception(trainer, model, RuntimeError("boom"))
        assert len(cb.hooks) == 0

        cb.on_train_epoch_start(trainer, model)
        assert len(cb.hooks) == 2
        cb.on_train_end(trainer, model)
        assert len(cb.hooks) == 0


# ---------------------------------------------------------------------------
# 8. interactive.py regressions
# ---------------------------------------------------------------------------


class TestInteractiveRegressions:
    def test_interactive_4d_tensor_float255_small_classes_and_single_explain(
        self, tmp_path
    ):
        """4D tensor, float32 [0,255], num_classes < 5, single explain(), modern Plotly CDN."""
        pytest.importorskip("plotly")
        from autotimm.interpretation import InteractiveVisualizer

        model = TinyClassifier(num_classes=2)
        explainer = GradCAM(model, use_cuda=False)
        viz = InteractiveVisualizer(model, use_cuda=False)

        # 4D tensor input
        x4d = torch.randn(1, 3, 32, 32)
        fig = viz.visualize_explanation(x4d, explainer)
        assert fig is not None

        # float32 [0, 255] numpy input
        img_f255 = np.full((32, 32, 3), 180.0, dtype=np.float32)
        fig_cmp = viz.compare_methods(img_f255, {"GC": explainer})
        assert fig_cmp is not None

        # create_report with num_classes=2 and spy to ensure explain() called only once
        call_count = 0
        orig_explain = explainer.explain

        def spy_explain(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_explain(*args, **kwargs)

        explainer.explain = spy_explain
        report_path = tmp_path / "report.html"
        viz.create_report(x4d, explainer, save_path=str(report_path))
        assert call_count == 1
        html = report_path.read_text()
        assert "plotly-latest.min.js" not in html
        assert "Top-2 Predictions" in html


# ---------------------------------------------------------------------------
# 9. metrics.py regressions
# ---------------------------------------------------------------------------


class TestMetricsRegressions:
    def test_deletion_insertion_small_image_blur_covers_all_pixels(self):
        """Small image (<= 25px) with blur baseline and steps > H*W covers all pixels."""
        model = TinyClassifier()
        explainer = GradCAM(model, use_cuda=False)
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)

        small_x = torch.randn(1, 3, 8, 8)  # 64 pixels, steps=100 > 64
        del_res = metrics.deletion(small_x, target_class=0, steps=100, baseline="blur")
        ins_res = metrics.insertion(small_x, target_class=0, steps=100, baseline="blur")

        # Final deletion step must match baseline score; final insertion matches original
        baseline_t = metrics._create_baseline(small_x, "blur")
        with torch.no_grad():
            base_score = torch.softmax(model(baseline_t), dim=1)[0, 0].item()
            orig_score = torch.softmax(model(small_x), dim=1)[0, 0].item()

        assert abs(del_res["scores"][-1] - base_score) < 1e-5
        assert abs(ins_res["scores"][-1] - orig_score) < 1e-5

    def test_sanity_checks_no_nan_frozen_params_and_non224_model(self):
        """Handles constant heatmaps without NaN, randomizes frozen params, infers non-224 classes."""

        class Fixed32Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 3, padding=1)
                self.fc = nn.Linear(4 * 32 * 32, 3)

            def forward(self, x):
                x = F.relu(self.conv(x))
                return self.fc(x.reshape(x.size(0), -1))

        model = Fixed32Model()
        # Freeze all parameters
        for p in model.parameters():
            p.requires_grad_(False)
        orig_fc = model.fc.weight.clone()

        class ConstantAfterRandExplainer:
            def __init__(self, m):
                self.model = m
                self.calls = 0

            def _preprocess_image(self, img):
                return img if img.ndim == 4 else img.unsqueeze(0)

            def explain(self, img, target_class=None):
                self.calls += 1
                if self.calls == 1:
                    return np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
                return np.zeros((4, 4), dtype=np.float32)

        x = torch.randn(1, 3, 32, 32)
        metrics = ExplanationMetrics(
            model, ConstantAfterRandExplainer(model), use_cuda=False
        )

        # Constant randomized heatmap -> correlation=0.0, passes=True (no NaN)
        res_param = metrics.model_parameter_randomization_test(x, target_class=0)
        assert not np.isnan(res_param["correlation"])
        assert res_param["correlation"] == 0.0
        assert res_param["passes"] is True
        # Original weights restored
        assert torch.equal(model.fc.weight, orig_fc)

        # data_randomization_test on non-224 model infers num_classes=3
        res_data = metrics.data_randomization_test(x, target_class=0)
        assert not np.isnan(res_data["correlation"])


# ---------------------------------------------------------------------------
# 10. optimization.py regressions
# ---------------------------------------------------------------------------


class TestOptimizationRegressions:
    def test_batch_processor_parallel_thread_safe(self):
        """Parallel batch processing matches sequential results with no hook races."""
        torch.manual_seed(123)
        model = TinyClassifier()
        explainer = GradCAM(model, use_cuda=False)
        processor = BatchProcessor(
            model, explainer, batch_size=4, use_cuda=False, show_progress=False
        )

        images = [torch.randn(1, 3, 16, 16) for _ in range(10)]
        targets = [i % 4 for i in range(10)]

        seq = processor.process_batch(images, target_classes=targets)
        par = processor.process_batch_parallel(
            images, target_classes=targets, num_workers=4
        )

        assert len(par) == len(seq) == 10
        assert len(explainer._hooks) == 0
        for h_seq, h_par in zip(seq, par):
            assert np.allclose(h_seq, h_par, atol=1e-5)

    def test_explanation_cache_overwrite_and_key_uniqueness(self, tmp_path):
        """Overwriting key updates total_size accurately; key hashes shape/dtype & detached tensors."""
        cache = ExplanationCache(cache_dir=str(tmp_path / "cache"), max_size_mb=10)
        t = torch.randn(1, 3, 8, 8, requires_grad=True)
        hm1 = np.ones((8, 8), dtype=np.float32)
        hm2 = np.zeros((8, 8), dtype=np.float32)

        cache.put(t, "gradcam", hm1, target_class=0)
        size_after_first = cache.metadata["total_size"]
        cache.put(t, "gradcam", hm2, target_class=0)
        assert cache.metadata["total_size"] == size_after_first
        assert np.allclose(cache.get(t, "gradcam", target_class=0), hm2)

        # Different shape / dtype with identical raw bytes must not collide
        a = np.zeros((2, 3), dtype=np.float32)
        b = np.zeros((3, 2), dtype=np.float32)
        c = np.zeros((2, 3), dtype=np.int32)
        k_a = cache._compute_key(a, "gradcam", 0)
        k_b = cache._compute_key(b, "gradcam", 0)
        k_c = cache._compute_key(c, "gradcam", 0)
        assert len({k_a, k_b, k_c}) == 3


# ---------------------------------------------------------------------------
# 11. feature_viz.py regressions
# ---------------------------------------------------------------------------


class TestFeatureVizRegressions:
    def test_receptive_field_full_coverage_hook_cleanup_and_1ch_1x1(self):
        """Receptive field covers edges & small images; C=1 and 1x1 don't crash or NaN."""
        model = TinyClassifier()
        viz = FeatureVisualizer(model, use_cuda=False)

        # Small image <= 16px and non-divisible size
        for size in (12, 25):
            x = torch.randn(1, 3, size, size)
            rf = viz.visualize_receptive_field(x, layer_name="conv1", channel=0)
            assert rf.shape == (size, size)
            assert np.isfinite(rf).all()

        # Hook removed even if forward raises
        fail_model = FailingModel()
        fail_viz = FeatureVisualizer(fail_model, use_cuda=False)
        with pytest.raises(RuntimeError, match="Intentional"):
            fail_viz.get_features(torch.randn(1, 3, 16, 16), layer_name="conv")
        assert len(fail_model.conv._forward_hooks) == 0

        # C=1 channel and 1x1 spatial feature map
        class OneChannelOneByOne(nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.conv = nn.Conv2d(3, 1, 1)

            def forward(self, x):
                return self.conv(self.pool(x))

        m1 = OneChannelOneByOne()
        v1 = FeatureVisualizer(m1, use_cuda=False)
        x1 = torch.randn(1, 3, 16, 16)
        top = v1.get_top_activating_features(x1, layer_name="conv", top_k=5)
        assert len(top) == 1
        stats = v1.get_feature_statistics(x1, layer_name="conv")
        assert np.isfinite(stats["std"])
        fig = v1.plot_feature_maps(
            x1, layer_name="conv", num_features=1, sort_by="variance"
        )
        plt.close(fig)


# ---------------------------------------------------------------------------
# 12. api.py & visualization/heatmap.py regressions
# ---------------------------------------------------------------------------


class TestAPIAndHeatmapRegressions:
    def test_compare_methods_no_figure_leak_when_save_path_none(self):
        """compare_methods does not leave open matplotlib figures when save_path is None."""
        plt.close("all")
        before = len(plt.get_fignums())

        model = TinyClassifier()
        img = Image.new("RGB", (32, 32), color=(100, 100, 100))
        res = compare_methods(
            model, img, methods=["gradcam", "gradcam++"], save_path=None
        )
        assert "gradcam" in res and "gradcam++" in res
        assert len(plt.get_fignums()) == before

    def test_heatmap_float16_and_int_inputs(self):
        """apply_colormap and overlay_heatmap handle float16 and integer heatmaps."""
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        for dtype in (np.float16, np.int32, np.uint8):
            hm = np.ones((8, 8), dtype=dtype)
            colored = apply_colormap(hm, colormap="viridis")
            assert colored.shape == (8, 8, 3) and colored.dtype == np.uint8

            overlay = overlay_heatmap(img, hm, alpha=0.4, resize_heatmap=True)
            assert overlay.shape == (32, 32, 3) and overlay.dtype == np.uint8
