"""Comprehensive demonstration of model interpretation capabilities in AutoTimm.

This example demonstrates:
1. One-line explanations via ``quick_explain()`` and ``explain_prediction()``
2. Context-managed ``GradCAM``, ``GradCAMPlusPlus``, ``IntegratedGradients``, and ``SmoothGrad``
3. Working ``AttentionRollout`` and ``AttentionFlow`` on ``timm`` Vision Transformers
4. Native task adapters: ``explain_detection()`` on ``ObjectDetector`` / ``YOLOXDetector``
   and ``explain_segmentation()`` on ``SemanticSegmentor``
5. Feature visualization with ``with FeatureVisualizer(model) as viz:`` and training callbacks
6. High-throughput ``BatchProcessor`` and ``ExplanationCache`` utilities
7. Unified CLI usage: ``autotimm interpret``

Usage:
    python examples/interpretation/interpretation_demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from autotimm import (
    BackboneConfig,
    ImageClassifier,
    ObjectDetector,
    SemanticSegmentor,
)
from autotimm.interpretation import (
    AttentionFlow,
    AttentionRollout,
    BatchProcessor,
    ExplanationCache,
    FeatureMonitorCallback,
    FeatureVisualizer,
    GradCAM,
    IntegratedGradients,
    InterpretationCallback,
    SmoothGrad,
    compare_methods,
    explain_detection,
    explain_prediction,
    explain_segmentation,
    quick_explain,
)


def create_sample_image(size: int = 224) -> Image.Image:
    """Create a synthetic RGB gradient image for demonstration."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        img[i, :, 0] = int(255 * i / size)
        img[:, i, 1] = int(255 * i / size)
    img[:, :, 2] = 128
    return Image.fromarray(img)


def example_1_quick_and_high_level_api(out_dir: Path):
    """Example 1: High-level quick_explain(), explain_prediction(), compare_methods()."""
    print("\n" + "=" * 60)
    print("Example 1: High-Level Interpretation API")
    print("=" * 60)

    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    quick_path = out_dir / "quick_explanation.png"
    res = quick_explain(model, image, save_path=quick_path)
    print(
        f"quick_explain: predicted={res['predicted_class']}, layer={res['target_layer']}"
    )

    detailed_path = out_dir / "detailed_explanation.png"
    detailed = explain_prediction(
        model=model,
        image=image,
        method="gradcam++",
        target_class=7,
        colormap="viridis",
        alpha=0.5,
        save_path=detailed_path,
        show_original=True,
        dpi=150,
        return_heatmap=True,
    )
    print(f"explain_prediction (gradcam++): heatmap shape={detailed['heatmap'].shape}")

    cmp_path = out_dir / "method_comparison.png"
    results = compare_methods(
        model=model,
        image=image,
        methods=["gradcam", "gradcam++"],
        layout="horizontal",
        save_path=cmp_path,
    )
    print(f"compare_methods: compared {list(results.keys())}")


def example_2_context_managed_gradcam_ig_smoothgrad(out_dir: Path):
    """Example 2: Context managers for GradCAM, IntegratedGradients, and SmoothGrad."""
    print("\n" + "=" * 60)
    print("Example 2: Context Managers (GradCAM, IntegratedGradients, SmoothGrad)")
    print("=" * 60)

    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    # Context managers guarantee forward/backward hooks are always cleaned up.
    with GradCAM(model, target_layer="backbone.layer4", use_cuda=False) as cam:
        heatmap = cam(image, target_class=5)
        print(
            f"GradCAM ({cam.get_target_layer_name()}): "
            f"shape={heatmap.shape}, range=[{heatmap.min():.3f}, {heatmap.max():.3f}]"
        )

    with SmoothGrad(
        GradCAM(model, use_cuda=False), noise_level=0.15, num_samples=10
    ) as sg:
        smooth_heatmap = sg(image, target_class=5)
        print(
            f"SmoothGrad: shape={smooth_heatmap.shape}, std={smooth_heatmap.std():.3f}"
        )

    with IntegratedGradients(model, baseline="black", steps=20, use_cuda=False) as ig:
        ig_map = ig(image, target_class=5)
        ig.visualize_polarity(ig_map, image, save_path=str(out_dir / "ig_polarity.png"))
        print(
            f"IntegratedGradients: shape={ig_map.shape}, "
            f"range=[{ig_map.min():.3f}, {ig_map.max():.3f}]"
        )


def example_3_vit_attention_rollout_and_flow(out_dir: Path):
    """Example 3: Working AttentionRollout and AttentionFlow on timm ViTs."""
    print("\n" + "=" * 60)
    print("Example 3: AttentionRollout & AttentionFlow on timm ViT")
    print("=" * 60)

    # AttentionRollout and AttentionFlow automatically disable timm's fused_attn
    # during hook capture and restore it cleanly on exit.
    vit_model = ImageClassifier(
        backbone=BackboneConfig(model_name="vit_tiny_patch16_224", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    vit_model.eval()
    image = create_sample_image(size=224)

    with AttentionRollout(
        vit_model, head_fusion="mean", discard_ratio=0.9, use_cuda=False
    ) as rollout:
        rollout_map = rollout(image)
        rollout.visualize(
            rollout_map,
            image,
            save_path=str(out_dir / "vit_attention_rollout.png"),
        )
        print(
            f"AttentionRollout: shape={rollout_map.shape}, "
            f"range=[{rollout_map.min():.3f}, {rollout_map.max():.3f}]"
        )

    with AttentionFlow(vit_model, use_cuda=False) as flow:
        flow_map = flow(image, from_patch=50, layer_idx=-1)
        print(
            f"AttentionFlow:    shape={flow_map.shape}, "
            f"range=[{flow_map.min():.3f}, {flow_map.max():.3f}]"
        )


def example_4_detection_and_segmentation_adapters(out_dir: Path):
    """Example 4: Native explain_detection() and explain_segmentation()."""
    print("\n" + "=" * 60)
    print("Example 4: Detection & Segmentation Task Adapters")
    print("=" * 60)

    image = create_sample_image(size=256)

    # Native explain_detection() works on ObjectDetector (FCOS or YOLOX) and YOLOXDetector
    detector = ObjectDetector(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    detector.eval()
    det_results = explain_detection(
        detector,
        image,
        method="gradcam",
        detection_threshold=0.05,
        save_path=str(out_dir / "detection_explanation.png"),
    )
    print(
        f"explain_detection (ObjectDetector): "
        f"{len(det_results['detections'])} detections explained"
    )

    # Native explain_segmentation() on SemanticSegmentor
    segmentor = SemanticSegmentor(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=5,
        head_type="fcn",
        compile_model="auto",
    )
    segmentor.eval()
    seg_results = explain_segmentation(
        segmentor,
        image,
        target_class=0,
        method="gradcam",
        save_path=str(out_dir / "segmentation_explanation.png"),
    )
    print(
        f"explain_segmentation (SemanticSegmentor): "
        f"heatmap shape={seg_results['heatmap'].shape}"
    )


def example_5_feature_visualizer_and_callbacks(out_dir: Path):
    """Example 5: FeatureVisualizer context manager and training callbacks."""
    print("\n" + "=" * 60)
    print("Example 5: FeatureVisualizer & Training Callbacks")
    print("=" * 60)

    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    image = create_sample_image()

    with FeatureVisualizer(model, use_cuda=False) as viz:
        viz.plot_feature_maps(
            image,
            layer_name="backbone.layer3",
            num_features=16,
            sort_by="activation",
            save_path=str(out_dir / "feature_maps.png"),
        )
        stats = viz.get_feature_statistics(image, layer_name="backbone.layer4")
        print(
            f"Layer 4 stats: mean={stats['mean']:.3f}, "
            f"sparsity={stats['sparsity']:.2%}, "
            f"active={stats['active_channels']}/{stats['num_channels']}"
        )

        all_stats = viz.compare_layers(
            image,
            [
                "backbone.layer1",
                "backbone.layer2",
                "backbone.layer3",
                "backbone.layer4",
            ],
            save_path=str(out_dir / "layer_comparison.png"),
        )
        print(f"Compared {len(all_stats)} layers successfully.")

    # Callbacks for automatic logging during AutoTrainer.fit()
    sample_images = [create_sample_image() for _ in range(2)]
    interp_cb = InterpretationCallback(
        sample_images=sample_images,
        method="gradcam",
        log_every_n_epochs=5,
        num_samples=2,
    )
    feat_cb = FeatureMonitorCallback(
        layer_names=["backbone.layer3", "backbone.layer4"],
        log_every_n_epochs=1,
    )
    print(f"Configured callbacks: {type(interp_cb).__name__}, {type(feat_cb).__name__}")


def example_6_batch_processor_and_cache(out_dir: Path):
    """Example 6: High-throughput BatchProcessor and ExplanationCache."""
    print("\n" + "=" * 60)
    print("Example 6: BatchProcessor & ExplanationCache")
    print("=" * 60)

    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    images = [create_sample_image() for _ in range(4)]

    cache = ExplanationCache(cache_dir=str(out_dir / "cache"), max_size_mb=50)
    with GradCAM(model, use_cuda=False) as cam:
        # Cache miss -> compute and store
        heatmap = cache.get(images[0], method="gradcam", target_class=0)
        if heatmap is None:
            heatmap = cam(images[0], target_class=0)
            cache.put(images[0], method="gradcam", explanation=heatmap, target_class=0)

        # Cache hit
        cached = cache.get(images[0], method="gradcam", target_class=0)
        print(f"ExplanationCache hit: {cached is not None}, stats={cache.stats()}")

        # Batched explanation across multiple images
        processor = BatchProcessor(
            model, cam, batch_size=2, show_progress=False, use_cuda=False
        )
        heatmaps = processor.process_batch(images)
        print(f"BatchProcessor processed {len(heatmaps)} images")

    cache.clear()


def example_7_unified_cli():
    """Example 7: Running interpretation from the unified AutoTimm CLI."""
    print("\n" + "=" * 60)
    print("Example 7: Unified CLI (autotimm interpret)")
    print("=" * 60)

    print(
        """
# Run interpretation directly on any trained checkpoint (classification,
# object detection, YOLOX, or semantic segmentation):
autotimm interpret \\
    --checkpoint best-model.ckpt \\
    --image photo.jpg \\
    --methods gradcam gradcampp \\
    --output-dir outputs/interpret/

# For Vision Transformer checkpoints, include attention methods:
autotimm interpret \\
    --checkpoint vit-model.ckpt \\
    --image photo.jpg \\
    --methods attention_rollout attention_flow \\
    --output-dir outputs/vit_interpret/
"""
    )


def main():
    """Run all interpretation examples."""
    print("\n" + "=" * 60)
    print("AutoTimm Model Interpretation Demo")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        example_1_quick_and_high_level_api(out_dir)
        example_2_context_managed_gradcam_ig_smoothgrad(out_dir)
        example_3_vit_attention_rollout_and_flow(out_dir)
        example_4_detection_and_segmentation_adapters(out_dir)
        example_5_feature_visualizer_and_callbacks(out_dir)
        example_6_batch_processor_and_cache(out_dir)
        example_7_unified_cli()

    print("\n" + "=" * 60)
    print("All interpretation examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
