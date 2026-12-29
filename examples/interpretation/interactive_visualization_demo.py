"""Interactive Visualization Demo.

Demonstrates how to create interactive, explorable visualizations of model
interpretations using Plotly:
- Context-managed explainers (``with GradCAM(model) as explainer:``)
- Interactive heatmap overlays with custom colorscales and opacity
- Side-by-side method comparisons
- Comprehensive HTML report generation
- Production workflow with ``BatchProcessor`` and ``ExplanationCache``

Requirements:
    pip install plotly

Usage:
    python examples/interpretation/interactive_visualization_demo.py
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from autotimm import BackboneConfig, ImageClassifier
from autotimm.interpretation import (
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    InteractiveVisualizer,
)


def create_sample_image(size: int = 224) -> Image.Image:
    """Create a synthetic image with a centered circular feature."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        img[i, :, 0] = int(255 * i / size)
        img[:, i, 1] = int(255 * (1 - i / size))
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2)
    mask = dist < size * 0.22
    img[mask, 2] = (255 * (1 - dist[mask] / (size * 0.22))).astype(np.uint8)
    return Image.fromarray(img)


def _make_demo_model() -> ImageClassifier:
    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    return model


def example_1_basic_visualization():
    """Example 1: Basic interactive GradCAM heatmap overlay."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Interactive Visualization")
    print("=" * 60)

    model = _make_demo_model()
    viz = InteractiveVisualizer(model, use_cuda=False)
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        viz.visualize_explanation(
            image,
            explainer,
            title="GradCAM Interactive Explanation",
            colorscale="Viridis",
            opacity=0.6,
            save_path="interactive_gradcam.html",
        )

    print("Saved interactive visualization to: interactive_gradcam.html")


def example_2_compare_methods():
    """Example 2: Compare GradCAM, GradCAM++, and IntegratedGradients interactively."""
    print("\n" + "=" * 60)
    print("Example 2: Interactive Method Comparison")
    print("=" * 60)

    model = _make_demo_model()
    viz = InteractiveVisualizer(model, use_cuda=False)
    image = create_sample_image()

    with (
        GradCAM(model, use_cuda=False) as cam,
        GradCAMPlusPlus(model, use_cuda=False) as cam_pp,
        IntegratedGradients(model, baseline="black", steps=20, use_cuda=False) as ig,
    ):
        viz.compare_methods(
            image,
            {"GradCAM": cam, "GradCAM++": cam_pp, "IntegratedGradients": ig},
            title="Method Comparison",
            colorscale="Viridis",
            opacity=0.6,
            save_path="interactive_comparison.html",
            width=1400,
            height=500,
        )

    print("Saved comparison to: interactive_comparison.html")


def example_3_colorscales_and_opacity():
    """Example 3: Customize colorscales and overlay opacity."""
    print("\n" + "=" * 60)
    print("Example 3: Colorscales & Opacity")
    print("=" * 60)

    model = _make_demo_model()
    viz = InteractiveVisualizer(model, use_cuda=False)
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        for colorscale in ("Viridis", "Hot", "Plasma"):
            filename = f"{colorscale.lower()}_example.html"
            viz.visualize_explanation(
                image,
                explainer,
                title=f"GradCAM ({colorscale})",
                colorscale=colorscale,
                opacity=0.6,
                save_path=filename,
            )
            print(f"Saved {colorscale}: {filename}")


def example_4_html_report():
    """Example 4: Generate a standalone HTML interpretation report."""
    print("\n" + "=" * 60)
    print("Example 4: Comprehensive HTML Report")
    print("=" * 60)

    model = _make_demo_model()
    viz = InteractiveVisualizer(model, use_cuda=False)
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        report_path = viz.create_report(
            image,
            explainer,
            include_statistics=True,
            include_top_regions=True,
            save_path="comprehensive_report.html",
            title="Model Interpretation Report",
        )

    print(f"Saved comprehensive HTML report to: {report_path}")


def example_5_production_workflow():
    """Example 5: Production pattern combining ExplanationCache, BatchProcessor, and Plotly."""
    print("\n" + "=" * 60)
    print("Example 5: Production Workflow (Caching + Batching + HTML Reports)")
    print("=" * 60)

    print(
        """
from autotimm import ImageClassifier
from autotimm.interpretation import (
    BatchProcessor,
    ExplanationCache,
    GradCAM,
    InteractiveVisualizer,
)

model = ImageClassifier.load_from_checkpoint("best-model.ckpt")
cache = ExplanationCache(cache_dir="./explanation_cache", max_size_mb=500)
viz = InteractiveVisualizer(model)

with GradCAM(model) as explainer:
    # Fast batched heatmaps for offline evaluation
    processor = BatchProcessor(model, explainer, batch_size=16)
    heatmaps = processor.process_batch(validation_images)

    # Cached on-demand interactive HTML reports
    for idx, image in enumerate(validation_images[:5]):
        viz.create_report(
            image,
            explainer,
            save_path=f"reports/sample_{idx}.html",
        )
"""
    )


def main():
    """Run all interactive visualization examples."""
    print("\n" + "=" * 60)
    print("Interactive Visualization Demo")
    print("=" * 60)

    if InteractiveVisualizer is None:
        print("\nPlotly is required for interactive visualizations.")
        print("Install with: pip install plotly")
        return

    example_1_basic_visualization()
    example_2_compare_methods()
    example_3_colorscales_and_opacity()
    example_4_html_report()
    example_5_production_workflow()

    print("\n" + "=" * 60)
    print("All interactive visualization examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
