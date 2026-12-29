---
description: Runnable AutoTimm examples for explaining HuggingFace Hub vision model predictions with context-managed GradCAM, ViT AttentionRollout/Flow, and Integrated Gradients.
---

# Model Interpretation with HuggingFace Hub Models

**Script:** [`examples/huggingface/hf_interpretation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_interpretation.py)

Explain predictions from HuggingFace Hub CNNs and Vision Transformers using context-managed `GradCAM`, `GradCAMPlusPlus`, `AttentionRollout`, `AttentionFlow`, `IntegratedGradients`, `ExplanationMetrics`, and `InteractiveVisualizer`.

## Context-Managed GradCAM & GradCAM++

Always open explainers in a `with` block so forward and backward hooks are cleaned up automatically. Both `"hf-hub:timm/..."` and shorthand `"timm/..."` names work identically:

```python
from PIL import Image

from autotimm import ImageClassifier
from autotimm.interpretation import GradCAM, GradCAMPlusPlus
from autotimm.interpretation.visualization.heatmap import save_heatmap

image = Image.open("example.jpg")

# ResNet (target layer: backbone.layer4)
resnet = ImageClassifier(backbone="hf-hub:timm/resnet18.a1_in1k", num_classes=10, compile_model="auto").eval()
with GradCAM(resnet, target_layer="backbone.layer4") as cam:
    heatmap = cam(image, target_class=0)
save_heatmap(image, heatmap, save_path="hf_resnet_gradcam.png", show_original=True)

# ConvNeXt via shorthand "timm/..." (target layer: backbone.stages.3)
convnext = ImageClassifier(backbone="timm/convnext_tiny.fb_in1k", num_classes=10, compile_model="auto").eval()
with (
    GradCAM(convnext, target_layer="backbone.stages.3") as cam,
    GradCAMPlusPlus(convnext, target_layer="backbone.stages.3") as cam_pp,
):
    cam_map = cam(image, target_class=0)
    campp_map = cam_pp(image, target_class=0)
```

---

## Attention Visualization for HF Hub Vision Transformers

Use `AttentionRollout` and `AttentionFlow` context managers — they automatically disable `timm`'s `fused_attn` while capturing attention weights and restore it on exit:

```python
from autotimm import ImageClassifier
from autotimm.interpretation import AttentionFlow, AttentionRollout
from autotimm.interpretation.visualization.heatmap import save_heatmap

vit = ImageClassifier(
    backbone="hf-hub:timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    num_classes=10,
    compile_model="auto",
).eval()

with AttentionRollout(vit, head_fusion="mean", discard_ratio=0.9) as rollout:
    rollout_map = rollout(image)
    save_heatmap(image, rollout_map, save_path="hf_vit_rollout.png", show_original=True)

with AttentionFlow(vit) as flow:
    flow_map = flow(image, from_patch=50, layer_idx=-1)
    save_heatmap(image, flow_map, save_path="hf_vit_flow.png", show_original=True)
```

---

## Integrated Gradients, Quantitative Metrics & Interactive Plotly

```python
from autotimm.interpretation import (
    ExplanationMetrics,
    GradCAM,
    IntegratedGradients,
    InteractiveVisualizer,
)

# Pixel-level attribution with Integrated Gradients
with IntegratedGradients(resnet, baseline="black", steps=30) as ig:
    ig_map = ig(image, target_class=0)

# Quantitative faithfulness & stability evaluation
with GradCAM(resnet, target_layer="backbone.layer4") as cam:
    metrics = ExplanationMetrics(resnet, cam)
    insertion = metrics.insertion(image, target_class=0, steps=10)
    deletion = metrics.deletion(image, target_class=0, steps=10)
    sensitivity = metrics.sensitivity_n(image, target_class=0, n_samples=5)

    print(f"Insertion AUC: {insertion['auc']:.4f} (higher is better)")
    print(f"Deletion AUC:  {deletion['auc']:.4f} (lower is better)")
    print(f"Sensitivity-n: {sensitivity['sensitivity']:.4f} (lower is more stable)")

    # Interactive Plotly HTML overlay (requires pip install plotly)
    viz = InteractiveVisualizer(resnet)
    viz.visualize_explanation(image, cam, target_class=0, save_path="hf_interactive.html")
```

---

## Target Layers by Architecture

| Architecture | Recommended Method | Typical Target Layer |
|--------------|--------------------|----------------------|
| ResNet / ResNeXt | `GradCAM`, `GradCAMPlusPlus` | `backbone.layer4` |
| ConvNeXt | `GradCAM`, `GradCAMPlusPlus` | `backbone.stages.3` |
| EfficientNet | `GradCAM`, `GradCAMPlusPlus` | `backbone.conv_head` |
| ViT / DeiT | `AttentionRollout`, `AttentionFlow` | Automatic (all attention blocks) |
| Any architecture | `IntegratedGradients` | Input pixel space |

## Run the Example

```bash
python examples/huggingface/hf_interpretation.py
```

## Related Examples

- [Model Interpretation Toolkit](../utilities/interpretation.md)
- [HuggingFace Hub Models](huggingface-hub.md)
- [Transfer Learning](hf_transfer_learning.md)
