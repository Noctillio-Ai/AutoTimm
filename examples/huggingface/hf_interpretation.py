"""Example: Model Interpretation with HuggingFace Hub Models.

Demonstrates interpretation and explainability techniques for models loaded
from HuggingFace Hub:
- Context-managed ``GradCAM`` and ``GradCAMPlusPlus`` for CNNs (ResNet, ConvNeXt, EfficientNet)
- Working ``AttentionRollout`` and ``AttentionFlow`` for HF Hub Vision Transformers
- ``IntegratedGradients`` pixel-level attributions
- Quantitative evaluation via ``ExplanationMetrics`` (insertion, deletion, sensitivity-n)
- Interactive Plotly visualizations via ``InteractiveVisualizer``

Usage:
    python examples/huggingface/hf_interpretation.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from autotimm import ImageClassifier, list_hf_hub_backbones
from autotimm.interpretation import (
    AttentionFlow,
    AttentionRollout,
    ExplanationMetrics,
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    InteractiveVisualizer,
)
from autotimm.interpretation.visualization.heatmap import save_heatmap


def create_sample_image(size: int = 224) -> Image.Image:
    """Create a synthetic RGB gradient image for demonstration."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        img[i, :, 0] = int(255 * i / size)
        img[:, i, 1] = int(255 * (size - i) / size)
    img[:, :, 2] = 128
    return Image.fromarray(img)


def discover_interpretable_hf_models():
    """Discover HF Hub models suited for CNN GradCAM and ViT attention methods."""
    print("=" * 80)
    print("HuggingFace Hub Models for Interpretation")
    print("=" * 80)

    for family in ("resnet", "convnext", "vit", "deit"):
        models = list_hf_hub_backbones(model_name=family, limit=3)
        print(f"\n{family.upper()}:")
        for m in models:
            print(f"  - {m}")


def example_1_gradcam_with_hf_resnet(out_dir: Path):
    """Example 1: Context-managed GradCAM with an HF Hub ResNet."""
    print("\n" + "=" * 80)
    print("Example 1: GradCAM with HF Hub ResNet")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with GradCAM(model, target_layer="backbone.layer4", use_cuda=False) as cam:
        heatmap = cam(image, target_class=0)
        print(
            f"GradCAM ({cam.get_target_layer_name()}): "
            f"shape={heatmap.shape}, range=[{heatmap.min():.3f}, {heatmap.max():.3f}]"
        )

    out_path = out_dir / "hf_resnet_gradcam.png"
    save_heatmap(image, heatmap, save_path=str(out_path), show_original=True)
    print(f"Saved visualization to: {out_path}")


def example_2_compare_gradcam_variants(out_dir: Path):
    """Example 2: Compare GradCAM and GradCAM++ on HF Hub ConvNeXt."""
    print("\n" + "=" * 80)
    print("Example 2: GradCAM vs GradCAM++ on HF Hub ConvNeXt")
    print("=" * 80)

    # Shorthand "timm/..." is automatically normalized to "hf-hub:timm/..."
    model = ImageClassifier(
        backbone="timm/convnext_tiny.fb_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with (
        GradCAM(model, target_layer="backbone.stages.3", use_cuda=False) as cam,
        GradCAMPlusPlus(
            model, target_layer="backbone.stages.3", use_cuda=False
        ) as cam_pp,
    ):
        for name, explainer in (("gradcam", cam), ("gradcampp", cam_pp)):
            heatmap = explainer(image, target_class=0)
            out_path = out_dir / f"hf_convnext_{name}.png"
            save_heatmap(image, heatmap, save_path=str(out_path), show_original=True)
            print(
                f"  {name:<10s}: range=[{heatmap.min():.3f}, {heatmap.max():.3f}] -> {out_path}"
            )


def example_3_attention_visualization_vit(out_dir: Path):
    """Example 3: Working AttentionRollout and AttentionFlow on HF Hub ViT."""
    print("\n" + "=" * 80)
    print("Example 3: AttentionRollout & AttentionFlow with HF Hub ViT")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with AttentionRollout(
        model, head_fusion="mean", discard_ratio=0.9, use_cuda=False
    ) as rollout:
        rollout_map = rollout(image)
        rollout_path = out_dir / "hf_vit_attention_rollout.png"
        save_heatmap(
            image, rollout_map, save_path=str(rollout_path), show_original=True
        )
        print(f"AttentionRollout: shape={rollout_map.shape} -> {rollout_path}")

    with AttentionFlow(model, use_cuda=False) as flow:
        flow_map = flow(image, from_patch=50, layer_idx=-1)
        flow_path = out_dir / "hf_vit_attention_flow.png"
        save_heatmap(image, flow_map, save_path=str(flow_path), show_original=True)
        print(f"AttentionFlow:    shape={flow_map.shape} -> {flow_path}")


def example_4_quantitative_metrics():
    """Example 4: Quantitative explanation quality metrics on an HF Hub model."""
    print("\n" + "=" * 80)
    print("Example 4: Quantitative Explanation Metrics")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with GradCAM(model, target_layer="backbone.layer4", use_cuda=False) as cam:
        metrics = ExplanationMetrics(model, cam, use_cuda=False)
        insertion = metrics.insertion(image, target_class=0, steps=10)
        deletion = metrics.deletion(image, target_class=0, steps=10)
        sensitivity = metrics.sensitivity_n(image, target_class=0, n_samples=5)

    print(f"  Insertion AUC: {insertion['auc']:.4f} (higher is better)")
    print(f"  Deletion AUC:  {deletion['auc']:.4f} (lower is better)")
    print(f"  Sensitivity-n: {sensitivity['sensitivity']:.4f} (lower is more stable)")


def example_5_integrated_gradients(out_dir: Path):
    """Example 5: Integrated Gradients with an HF Hub model."""
    print("\n" + "=" * 80)
    print("Example 5: Integrated Gradients")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with IntegratedGradients(model, baseline="black", steps=30, use_cuda=False) as ig:
        heatmap = ig(image, target_class=0)
        out_path = out_dir / "hf_integrated_gradients.png"
        save_heatmap(image, heatmap, save_path=str(out_path), show_original=True)
        print(f"IntegratedGradients: shape={heatmap.shape} -> {out_path}")


def example_6_interactive_visualization(out_dir: Path):
    """Example 6: Interactive Plotly visualization (requires plotly)."""
    if InteractiveVisualizer is None:
        print(
            "\nSkipping interactive visualization (install plotly: pip install plotly)"
        )
        return

    print("\n" + "=" * 80)
    print("Example 6: Interactive Visualization")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    viz = InteractiveVisualizer(model, use_cuda=False)
    out_path = out_dir / "hf_interactive.html"
    with GradCAM(model, target_layer="backbone.layer4", use_cuda=False) as cam:
        viz.visualize_explanation(
            image,
            cam,
            target_class=0,
            save_path=str(out_path),
        )
    print(f"Saved interactive visualization to: {out_path}")


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    discover_interpretable_hf_models()
    example_1_gradcam_with_hf_resnet(out_dir)
    example_2_compare_gradcam_variants(out_dir)
    example_3_attention_visualization_vit(out_dir)
    example_4_quantitative_metrics()
    example_5_integrated_gradients(out_dir)
    example_6_interactive_visualization(out_dir)


if __name__ == "__main__":
    main()
