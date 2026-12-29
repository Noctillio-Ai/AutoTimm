"""Tests for Interpretation Quality-of-Life (QoL) improvements.

Covers:
1. Context manager support (__enter__ / __exit__) across all interpreters:
   BaseInterpreter subclasses (GradCAM, GradCAMPlusPlus, IntegratedGradients,
   AttentionRollout, AttentionFlow), SmoothGrad, and FeatureVisualizer.
2. Shared image/tensor/numpy conversion helpers in `_image_utils.py`
   (to_rgb_pil, to_rgb_uint8_numpy, to_display_rgb_uint8) and their integration
   across detection, segmentation, feature_viz, interactive, metrics,
   optimization, and callbacks modules.
3. Auto-detection and loop cleanup behavior.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from autotimm.interpretation import (
    AttentionFlow,
    AttentionRollout,
    BatchProcessor,
    ExplanationMetrics,
    FeatureVisualizer,
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    InterpretationCallback,
    SmoothGrad,
    explain_detection,
    explain_segmentation,
)
from autotimm.interpretation._image_utils import (
    to_display_rgb_uint8,
    to_rgb_pil,
    to_rgb_uint8_numpy,
)


# ---------------------------------------------------------------------------
# Lightweight test models
# ---------------------------------------------------------------------------


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


class TinyViT(nn.Module):
    """Minimal ViT-like module with timm-style fused_attn + attn_drop."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.num_prefix_tokens = 1
        self.embed = nn.Conv2d(3, 16, kernel_size=4, stride=4)  # 16x16 -> 4x4
        self.cls_token = nn.Parameter(torch.randn(1, 1, 16))

        class _FakeTimmAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.fused_attn = True
                self.qkv = nn.Linear(16, 48)
                self.attn_drop = nn.Dropout(0.0)
                self.proj = nn.Linear(16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, n, c = x.shape
                qkv = self.qkv(x).reshape(b, n, 3, 2, c // 2).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                attn = (q @ k.transpose(-2, -1)) * ((c // 2) ** -0.5)
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                out = (attn @ v).transpose(1, 2).reshape(b, n, c)
                return self.proj(out)

        self.attn = _FakeTimmAttn()
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = self.attn(tokens)
        return self.head(tokens[:, 0])


class TinySegModel(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(x)))


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = F.relu(self.conv(x)).mean(dim=(2, 3))
        scores = torch.sigmoid(self.fc(feat))[0] + 0.5
        boxes = torch.tensor(
            [[4.0, 4.0, 24.0, 24.0], [8.0, 8.0, 28.0, 28.0]], device=x.device
        )
        labels = torch.tensor([0, 1], device=x.device)
        return {"boxes": boxes, "scores": scores, "labels": labels}


# ---------------------------------------------------------------------------
# 1. Context manager support across all interpreters
# ---------------------------------------------------------------------------


class TestInterpreterContextManagers:
    @pytest.mark.parametrize("cls", [GradCAM, GradCAMPlusPlus])
    def test_gradcam_context_manager_normal_and_exception(self, cls):
        model = TinyCNN()
        x = torch.randn(1, 3, 16, 16)

        with cls(model, use_cuda=False) as explainer:
            assert isinstance(explainer, cls)
            heatmap = explainer.explain(x, target_class=0)
            assert heatmap.shape == (16, 16)
            # Simulate active hooks at exit time
            explainer._register_hooks()
            assert len(explainer._hooks) == 1
        assert len(explainer._hooks) == 0

        # Exception must propagate (__exit__ returns False) and still clean up hooks
        with pytest.raises(RuntimeError, match="boom"):
            with cls(model, use_cuda=False) as explainer:
                explainer._register_hooks()
                assert len(explainer._hooks) == 1
                raise RuntimeError("boom")
        assert len(explainer._hooks) == 0

    def test_integrated_gradients_context_manager(self):
        model = TinyCNN()
        x = torch.randn(1, 3, 16, 16)

        with IntegratedGradients(model, steps=4, use_cuda=False) as ig:
            assert isinstance(ig, IntegratedGradients)
            attr = ig.explain(x, target_class=1)
            assert attr.shape == (16, 16)
            # Attach a hook directly to verify cleanup on exit
            ig._hooks.append(model.conv1.register_forward_hook(lambda m, i, o: None))
            assert len(ig._hooks) == 1
        assert len(ig._hooks) == 0

        with pytest.raises(ValueError, match="ig-error"):
            with IntegratedGradients(model, steps=4, use_cuda=False) as ig:
                ig._hooks.append(
                    model.conv1.register_forward_hook(lambda m, i, o: None)
                )
                raise ValueError("ig-error")
        assert len(ig._hooks) == 0

    @pytest.mark.parametrize("cls", [AttentionRollout, AttentionFlow])
    def test_attention_context_manager_cleans_hooks_and_fused_attn(self, cls):
        vit = TinyViT()
        x = torch.randn(1, 3, 16, 16)
        assert vit.attn.fused_attn is True

        with cls(vit, use_cuda=False) as interp:
            assert isinstance(interp, cls)
            amap = interp.explain(x)
            assert amap.shape == (4, 4)
            interp._register_attention_hooks()
            assert len(interp._hooks) > 0
            assert vit.attn.fused_attn is False
        assert len(interp._hooks) == 0
        assert vit.attn.fused_attn is True

        with pytest.raises(RuntimeError, match="attn-error"):
            with cls(vit, use_cuda=False) as interp:
                interp._register_attention_hooks()
                assert vit.attn.fused_attn is False
                raise RuntimeError("attn-error")
        assert len(interp._hooks) == 0
        assert vit.attn.fused_attn is True

    def test_smoothgrad_context_manager(self):
        model = TinyCNN()
        x = torch.randn(1, 3, 16, 16)
        base = GradCAM(model, use_cuda=False)

        with SmoothGrad(base, num_samples=2, noise_level=0.05) as sg:
            assert isinstance(sg, SmoothGrad)
            hm = sg.explain(x, target_class=0)
            assert hm.shape == (16, 16)
            base._register_hooks()
            assert len(base._hooks) == 1
        assert len(base._hooks) == 0

        with pytest.raises(RuntimeError, match="sg-error"):
            with SmoothGrad(base, num_samples=2) as sg:
                base._register_hooks()
                assert len(base._hooks) == 1
                raise RuntimeError("sg-error")
        assert len(base._hooks) == 0

        # Base explainer without _remove_hooks should exit cleanly without error
        class MinimalExplainer:
            def explain(self, image, target_class=None, **kwargs):
                return np.zeros((4, 4), dtype=np.float32)

        with SmoothGrad(MinimalExplainer()) as sg_min:
            assert sg_min is not None

    def test_feature_visualizer_context_manager(self):
        model = TinyCNN()
        x = torch.randn(1, 3, 16, 16)

        with FeatureVisualizer(model, use_cuda=False) as viz:
            assert isinstance(viz, FeatureVisualizer)
            feats = viz.get_features(x, "conv2")
            assert feats.shape == (1, 16, 16, 16)
            viz._hooks.append(model.conv1.register_forward_hook(lambda m, i, o: None))
            assert len(viz._hooks) == 1
        assert len(viz._hooks) == 0

        with pytest.raises(RuntimeError, match="fv-error"):
            with FeatureVisualizer(model, use_cuda=False) as viz:
                viz._hooks.append(
                    model.conv2.register_forward_hook(lambda m, i, o: None)
                )
                raise RuntimeError("fv-error")
        assert len(viz._hooks) == 0


# ---------------------------------------------------------------------------
# 2. Shared _image_utils helpers
# ---------------------------------------------------------------------------


class TestImageUtils:
    def test_to_rgb_uint8_numpy_variants(self, tmp_path):
        # Paths (str & Path), including RGBA and grayscale PNG
        rgba_path = tmp_path / "rgba.png"
        Image.new("RGBA", (12, 10), color=(10, 20, 30, 128)).save(rgba_path)
        gray_path = tmp_path / "gray.png"
        Image.new("L", (12, 10), color=77).save(gray_path)

        arr_str = to_rgb_uint8_numpy(str(rgba_path))
        arr_path = to_rgb_uint8_numpy(gray_path)
        assert arr_str.shape == (10, 12, 3) and arr_str.dtype == np.uint8
        assert arr_path.shape == (10, 12, 3) and arr_path.dtype == np.uint8
        assert np.all(arr_path == 77)

        # PIL RGB / RGBA / L
        for mode in ("RGB", "RGBA", "L"):
            pil = Image.new(mode, (8, 6))
            out = to_rgb_uint8_numpy(pil)
            assert out.shape == (6, 8, 3) and out.dtype == np.uint8

        # Numpy: float [0, 1], float [0, 255], int32, 2D gray, (H, W, 1), RGBA
        f01 = np.full((6, 8, 3), 0.5, dtype=np.float32)
        out_f01 = to_rgb_uint8_numpy(f01)
        assert out_f01.dtype == np.uint8 and np.all(out_f01 == 127)

        f255 = np.full((6, 8, 3), 200.0, dtype=np.float64)
        out_f255 = to_rgb_uint8_numpy(f255)
        assert out_f255.dtype == np.uint8 and np.all(out_f255 == 200)

        i32 = np.full((6, 8, 3), 300, dtype=np.int32)
        out_i32 = to_rgb_uint8_numpy(i32)
        assert out_i32.dtype == np.uint8 and np.all(out_i32 == 255)

        gray2d = np.full((6, 8), 90, dtype=np.uint8)
        assert to_rgb_uint8_numpy(gray2d).shape == (6, 8, 3)

        gray3d = np.full((6, 8, 1), 90, dtype=np.uint8)
        assert to_rgb_uint8_numpy(gray3d).shape == (6, 8, 3)

        rgba_np = np.full((6, 8, 4), 120, dtype=np.uint8)
        assert to_rgb_uint8_numpy(rgba_np).shape == (6, 8, 3)

        with pytest.raises(TypeError, match="Unsupported image type"):
            to_rgb_uint8_numpy(12345)  # type: ignore[arg-type]

    def test_to_rgb_pil_variants(self, tmp_path):
        img_path = tmp_path / "sample.png"
        Image.new("RGBA", (10, 8), color=(50, 100, 150, 200)).save(img_path)

        from_str = to_rgb_pil(str(img_path))
        assert isinstance(from_str, Image.Image) and from_str.mode == "RGB"
        assert from_str.size == (10, 8)

        from_pil = to_rgb_pil(Image.new("L", (10, 8), color=42))
        assert from_pil.mode == "RGB"

        from_np = to_rgb_pil(np.full((8, 10, 3), 0.5, dtype=np.float32))
        assert from_np.mode == "RGB" and from_np.size == (10, 8)

        from_tensor = to_rgb_pil(
            torch.linspace(-2.0, 2.0, 3 * 8 * 10).reshape(1, 3, 8, 10)
        )
        assert from_tensor.mode == "RGB" and from_tensor.size == (10, 8)

        with pytest.raises(TypeError, match="Unsupported image type"):
            to_rgb_pil(None)  # type: ignore[arg-type]

    def test_to_display_rgb_uint8_variants(self, tmp_path):
        # Path & PIL
        p = tmp_path / "disp.png"
        Image.new("L", (10, 8), color=64).save(p)
        assert to_display_rgb_uint8(p).shape == (8, 10, 3)
        assert to_display_rgb_uint8(Image.new("RGBA", (10, 8))).shape == (8, 10, 3)

        # Normalized 4D tensor with negative values (e.g. ImageNet normalized)
        norm_t = torch.linspace(-2.2, 2.5, 3 * 8 * 10).reshape(1, 3, 8, 10)
        disp_t = to_display_rgb_uint8(norm_t)
        assert disp_t.shape == (8, 10, 3)
        assert disp_t.dtype == np.uint8
        assert disp_t.min() == 0 and disp_t.max() == 255

        # 3D [0, 1] tensor
        t01 = torch.full((3, 8, 10), 0.5, dtype=torch.float32)
        disp_01 = to_display_rgb_uint8(t01)
        assert disp_01.shape == (8, 10, 3) and np.all(disp_01 == 127)

        # 1-channel and 4-channel tensors + bfloat16 tensor
        t1 = torch.randn(1, 1, 8, 10)
        assert to_display_rgb_uint8(t1).shape == (8, 10, 3)

        t4 = torch.rand(1, 4, 8, 10)
        assert to_display_rgb_uint8(t4).shape == (8, 10, 3)

        t_bf16 = torch.rand(3, 8, 10, dtype=torch.bfloat16)
        assert to_display_rgb_uint8(t_bf16).shape == (8, 10, 3)

        # Constant out-of-[0,1] normalized array (arr_max == arr_min in (1, 10])
        const_norm = np.full((8, 10, 3), 5.0, dtype=np.float32)
        disp_const = to_display_rgb_uint8(const_norm)
        assert disp_const.dtype == np.uint8 and np.all(disp_const == 0)

        # Float [0, 255] numpy array stays unscaled
        f255 = np.full((8, 10, 3), 180.0, dtype=np.float32)
        disp_255 = to_display_rgb_uint8(f255)
        assert np.all(disp_255 == 180)

        with pytest.raises(TypeError, match="Unsupported image type"):
            to_display_rgb_uint8({"not": "an image"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. End-to-end integration of refactored modules using _image_utils
# ---------------------------------------------------------------------------


class TestRefactoredModulesIntegration:
    def test_detection_and_segmentation_adapters_with_diverse_inputs(self, tmp_path):
        det_model = TinyDetector()
        seg_model = TinySegModel(num_classes=3)

        img_path = tmp_path / "input.png"
        Image.new("RGBA", (32, 32), color=(90, 120, 150, 255)).save(img_path)

        inputs = [
            str(img_path),
            Image.new("L", (32, 32), color=100),
            np.full((32, 32, 3), 0.5, dtype=np.float32),
            np.full((32, 32, 3), 180.0, dtype=np.float32),
            torch.randn(1, 3, 32, 32),
        ]

        for idx, inp in enumerate(inputs):
            det_res = explain_detection(
                det_model,
                inp,
                detection_threshold=0.5,
                save_path=str(tmp_path / f"det_{idx}.png"),
            )
            assert len(det_res["detections"]) >= 1
            assert (tmp_path / f"det_{idx}.png").exists()

            seg_res = explain_segmentation(
                seg_model,
                inp,
                target_layer="conv1",
                save_path=str(tmp_path / f"seg_{idx}.png"),
            )
            assert seg_res["heatmap"].ndim == 2
            assert (tmp_path / f"seg_{idx}.png").exists()

    def test_feature_viz_metrics_batch_processor_callbacks_with_shared_utils(
        self, tmp_path
    ):
        model = TinyCNN()
        rgba_pil = Image.new("RGBA", (16, 16), color=(60, 120, 180, 200))
        f255_np = np.full((16, 16, 3), 150.0, dtype=np.float32)
        norm_tensor = torch.linspace(-2.0, 2.0, 3 * 16 * 16).reshape(3, 16, 16)

        # FeatureVisualizer: _preprocess_image & visualize_receptive_field save_path
        with FeatureVisualizer(model, use_cuda=False) as viz:
            assert viz._preprocess_image(rgba_pil).shape == (1, 3, 16, 16)
            assert viz._preprocess_image(f255_np).shape == (1, 3, 16, 16)
            rf_path = tmp_path / "rf.png"
            rf = viz.visualize_receptive_field(
                norm_tensor, "conv2", channel=0, save_path=str(rf_path)
            )
            assert rf.shape == (16, 16)
            assert rf_path.exists()

        # ExplanationMetrics & BatchProcessor _preprocess_image
        with GradCAM(model, use_cuda=False) as cam:
            metrics = ExplanationMetrics(model, cam, use_cuda=False)
            assert metrics._preprocess_image(rgba_pil).shape == (1, 3, 16, 16)
            assert metrics._preprocess_image(f255_np).shape == (1, 3, 16, 16)

            bp = BatchProcessor(
                model, cam, batch_size=2, use_cuda=False, show_progress=False
            )
            assert bp._preprocess_image(rgba_pil).shape == (1, 3, 16, 16)
            assert bp._preprocess_image(f255_np).shape == (1, 3, 16, 16)

        # InterpretationCallback path loading & visualization
        p = tmp_path / "cb.png"
        rgba_pil.save(p)
        cb = InterpretationCallback(sample_images=[str(p)], num_samples=1)
        assert len(cb.sample_images) == 1
        assert cb.sample_images[0].shape == (3, 224, 224)

        overlay = cb._create_visualization(
            norm_tensor, np.full((16, 16), 0.5, dtype=np.float32), pred_class=0
        )
        assert overlay.shape == (16, 16, 3) and overlay.dtype == np.uint8

    def test_interactive_visualizer_with_shared_utils(self):
        pytest.importorskip("plotly")
        from autotimm.interpretation import InteractiveVisualizer

        model = TinyCNN()
        iv = InteractiveVisualizer(model, use_cuda=False)
        norm_t = torch.randn(1, 3, 16, 16)
        assert iv._image_to_display_numpy(norm_t).shape == (16, 16, 3)
        assert iv._preprocess_image(Image.new("RGBA", (16, 16))).shape == (1, 3, 16, 16)

    def test_auto_detect_target_layer_finds_last_conv2d(self):
        model = TinyCNN()
        with GradCAM(model, target_layer=None, use_cuda=False) as cam:
            assert cam.target_layer is model.conv2
