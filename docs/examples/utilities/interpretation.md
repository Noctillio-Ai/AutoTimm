---
description: Runnable AutoTimm examples for model interpretation with context-managed GradCAM, ViT AttentionRollout/Flow, task adapters, metrics, and Plotly visualizations.
---

# Model Interpretation Examples

Runnable examples demonstrating AutoTimm's interpretation toolkit across image classification, object detection, semantic segmentation, Vision Transformers, quantitative evaluation, and interactive Plotly dashboards.

## Core Interpretation Toolkit

**Script:** [`examples/interpretation/interpretation_demo.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/interpretation/interpretation_demo.py)

### High-Level Helpers & Context Managers

Always use context managers (`with GradCAM(model) as cam:`) so forward and backward hooks are guaranteed to be cleaned up:

```python
from PIL import Image

from autotimm import ImageClassifier
from autotimm.interpretation import (
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    SmoothGrad,
    compare_methods,
    explain_prediction,
    quick_explain,
)

model = ImageClassifier.load_from_checkpoint("best-model.ckpt")
model.eval()
image = Image.open("test_image.jpg")

# 1. One-line explanation
res = quick_explain(model, image, save_path="quick_explanation.png")
print(f"Predicted: {res['predicted_class']}, layer: {res['target_layer']}")

# 2. Detailed explanation & multi-method comparison
explain_prediction(model, image, method="gradcam++", save_path="detailed.png")
compare_methods(model, image, methods=["gradcam", "gradcam++"], save_path="compare.png")

# 3. Context-managed explainers (automatic hook cleanup)
with GradCAM(model, target_layer="backbone.layer4") as cam:
    heatmap = cam(image, target_class=5)

with SmoothGrad(GradCAM(model), noise_level=0.15, num_samples=10) as sg:
    smooth_heatmap = sg(image, target_class=5)

with IntegratedGradients(model, baseline="black", steps=20) as ig:
    ig_map = ig(image, target_class=5)
    ig.visualize_polarity(ig_map, image, save_path="ig_polarity.png")
```

### Vision Transformer Attention (`AttentionRollout` & `AttentionFlow`)

`AttentionRollout` and `AttentionFlow` automatically disable `timm`'s `fused_attn` during capture and restore it cleanly on context exit:

```python
from autotimm import ImageClassifier
from autotimm.interpretation import AttentionFlow, AttentionRollout

vit_model = ImageClassifier(backbone="vit_tiny_patch16_224", num_classes=10, compile_model="auto")
vit_model.eval()

with AttentionRollout(vit_model, head_fusion="mean", discard_ratio=0.9) as rollout:
    rollout_map = rollout(image)
    rollout.visualize(rollout_map, image, save_path="vit_rollout.png")

with AttentionFlow(vit_model) as flow:
    flow_map = flow(image, from_patch=50, layer_idx=-1)
```

### Detection & Segmentation Task Adapters

Explain `ObjectDetector`, `YOLOXDetector`, and `SemanticSegmentor` natively:

```python
from autotimm import ObjectDetector, SemanticSegmentor
from autotimm.interpretation import explain_detection, explain_segmentation

# Object detection (ObjectDetector or YOLOXDetector)
detector = ObjectDetector(backbone="resnet50", num_classes=80).eval()
det_res = explain_detection(
    detector,
    image,
    method="gradcam",
    detection_threshold=0.25,
    save_path="detection_explanation.png",
)

# Semantic segmentation
segmentor = SemanticSegmentor(backbone="resnet50", num_classes=19, head_type="deeplabv3plus").eval()
seg_res = explain_segmentation(
    segmentor,
    image,
    target_class=0,
    method="gradcam",
    save_path="segmentation_explanation.png",
)
```

### Feature Visualization, Callbacks, Batching & Caching

```python
from autotimm.interpretation import (
    BatchProcessor,
    ExplanationCache,
    FeatureMonitorCallback,
    FeatureVisualizer,
    GradCAM,
    InterpretationCallback,
)

# Inspect intermediate feature maps & layer activation statistics
with FeatureVisualizer(model) as viz:
    viz.plot_feature_maps(image, layer_name="backbone.layer3", num_features=16, save_path="features.png")
    stats = viz.get_feature_statistics(image, layer_name="backbone.layer4")
    viz.compare_layers(
        image,
        ["backbone.layer1", "backbone.layer2", "backbone.layer3", "backbone.layer4"],
        save_path="layer_comparison.png",
    )

# High-throughput batch processing + disk/memory explanation cache
cache = ExplanationCache(cache_dir="./explanation_cache", max_size_mb=200)
with GradCAM(model) as cam:
    heatmap = cache.get(image, method="gradcam", target_class=0)
    if heatmap is None:
        heatmap = cam(image, target_class=0)
        cache.put(image, method="gradcam", explanation=heatmap, target_class=0)

    processor = BatchProcessor(model, cam, batch_size=16)
    heatmaps = processor.process_batch([image, image])

# Training callbacks for AutoTrainer
interp_cb = InterpretationCallback(sample_images=[image], method="gradcam", log_every_n_epochs=5)
feat_cb = FeatureMonitorCallback(layer_names=["backbone.layer3", "backbone.layer4"], log_every_n_epochs=1)
```

---

## Interpretation Metrics

**Script:** [`examples/interpretation/interpretation_metrics_demo.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/interpretation/interpretation_metrics_demo.py)

Quantitatively evaluate faithfulness, stability, sanity checks, and localization with `ExplanationMetrics`:

```python
from autotimm.interpretation import ExplanationMetrics, GradCAM

with GradCAM(model) as explainer:
    metrics = ExplanationMetrics(model, explainer)

    # Faithfulness (lower deletion AUC and higher insertion AUC are better)
    deletion = metrics.deletion(image, steps=20)
    insertion = metrics.insertion(image, steps=20)

    # Stability under input noise (lower is more stable)
    sensitivity = metrics.sensitivity_n(image, n_samples=20, noise_level=0.15)

    # Sanity checks & localization
    param_check = metrics.model_parameter_randomization_test(image)
    pointing = metrics.pointing_game(image, bbox=[75, 75, 150, 150])

    # Or run the entire suite at once
    all_results = metrics.evaluate_all(image, bbox=[75, 75, 150, 150])
    print(f"Deletion AUC: {all_results['deletion']['auc']:.3f}")
    print(f"Insertion AUC: {all_results['insertion']['auc']:.3f}")
    print(f"Sensitivity-n: {all_results['sensitivity']['sensitivity']:.4f}")
```

---

## Interactive Visualization

**Script:** [`examples/interpretation/interactive_visualization_demo.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/interpretation/interactive_visualization_demo.py)

Create explorable Plotly HTML overlays, multi-method comparisons, and standalone HTML reports (requires `pip install plotly`):

```python
from autotimm.interpretation import (
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
    InteractiveVisualizer,
)

viz = InteractiveVisualizer(model)

with (
    GradCAM(model) as cam,
    GradCAMPlusPlus(model) as cam_pp,
    IntegratedGradients(model, baseline="black", steps=20) as ig,
):
    viz.visualize_explanation(
        image,
        cam,
        title="GradCAM Interactive Explanation",
        colorscale="Viridis",
        opacity=0.6,
        save_path="interactive_gradcam.html",
    )

    viz.compare_methods(
        image,
        {"GradCAM": cam, "GradCAM++": cam_pp, "IntegratedGradients": ig},
        save_path="interactive_comparison.html",
    )

    viz.create_report(
        image,
        cam,
        include_statistics=True,
        include_top_regions=True,
        save_path="comprehensive_report.html",
    )
```

---

## Unified CLI (`autotimm interpret`)

Run interpretation directly on any trained classification, detection, YOLOX, or segmentation checkpoint from the command line:

```bash
# CNN checkpoint with GradCAM and GradCAM++
autotimm interpret \
    --checkpoint best-model.ckpt \
    --image photo.jpg \
    --methods gradcam gradcampp \
    --output-dir outputs/interpret/

# Vision Transformer checkpoint with attention rollout and flow
autotimm interpret \
    --checkpoint vit-model.ckpt \
    --image photo.jpg \
    --methods attention_rollout attention_flow \
    --output-dir outputs/vit_interpret/
```

---

## Comprehensive Tutorial

The [`comprehensive_interpretation_tutorial.ipynb`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/interpretation/comprehensive_interpretation_tutorial.ipynb) Jupyter notebook walks through GradCAM, Integrated Gradients, ViT attention, quantitative metrics, and interactive visualizations end-to-end.

```bash
pip install jupyter notebook
jupyter notebook examples/interpretation/comprehensive_interpretation_tutorial.ipynb
```

---

## Running Examples

```bash
python examples/interpretation/interpretation_demo.py
python examples/interpretation/interpretation_metrics_demo.py
python examples/interpretation/interactive_visualization_demo.py
```

## See Also

- [Interpretation User Guide](../../user-guide/interpretation/index.md)
- [Interpretation Metrics Guide](../../user-guide/interpretation/metrics.md)
- [Interactive Visualizations Guide](../../user-guide/interpretation/interactive-visualizations.md)
