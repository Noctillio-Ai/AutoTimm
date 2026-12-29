---
description: Runnable AutoTimm examples for discovering timm, HuggingFace Hub, and YOLOX models along with optimizers, schedulers, and transform presets.
---

# Backbone & Component Discovery Examples

**Script:** [`examples/logging_inference/backbone_discovery.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/backbone_discovery.py)

Discover and inspect `timm` backbones, HuggingFace Hub models, built-in YOLOX detectors, optimizers, LR schedulers, and transform presets programmatically.

## Backbone Discovery

Query `timm` backbones, detect model sources via `get_model_source()`, search HuggingFace Hub via `list_hf_hub_backbones()`, and list native YOLOX variants via `list_yolox_models()`:

```python
import autotimm as at
from autotimm import (
    BackboneConfig,
    get_model_source,
    list_hf_hub_backbones,
    list_yolox_models,
)

# 1. Search timm backbones by glob pattern
print("Total timm backbones:", len(at.list_backbones()))
print("Pretrained ConvNeXt:", len(at.list_backbones("convnext*", pretrained_only=True)))
print("Pretrained Swin:    ", len(at.list_backbones("swin_*", pretrained_only=True)))

# 2. Identify model source (timm vs Hugging Face Hub, including shorthand 'timm/...')
for model_id in (
    "resnet50",
    "hf-hub:timm/resnet50.a1_in1k",
    "timm/convnext_tiny.fb_in22k",
):
    print(f"{model_id:<35} -> {get_model_source(model_id).value}")

# 3. Search Hugging Face Hub backbones with source tagging
for name, source in list_hf_hub_backbones(model_name="convnext", limit=5, with_source=True):
    print(f"  - {name} [{source.value}]")

# 4. List native YOLOX detection models
print("YOLOX models:", list_yolox_models())
```

---

## Backbone Comparison & Inspection

Inspect parameter counts, output feature dimensions, and `BackboneConfig` regularization options (pass `pretrained=False` for fast local inspection without downloading weights):

```python
import autotimm as at
from autotimm import BackboneConfig

models = [
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "mobilenetv3_small_100",
    "convnext_tiny",
    "vit_tiny_patch16_224",
]

print(f"{'Model':<30} {'Params (M)':>12} {'Features':>10}")
print("-" * 54)
for name in models:
    backbone = at.create_backbone(BackboneConfig(model_name=name, pretrained=False))
    params = at.count_parameters(backbone, trainable_only=False)
    print(f"{name:<30} {params / 1e6:>12.2f} {backbone.num_features:>10}")

# Configure stochastic depth / dropout with BackboneConfig
vit_backbone = at.create_backbone(
    BackboneConfig(
        model_name="vit_tiny_patch16_224",
        pretrained=True,
        drop_rate=0.1,
        drop_path_rate=0.1,
    )
)
```

---

## Optimizers, Schedulers & Transform Presets

Discover every supported PyTorch / `timm` optimizer, LR scheduler, and transform preset:

```python
from autotimm import (
    ImageClassifier,
    list_optimizers,
    list_schedulers,
    list_transform_presets,
)

optimizers = list_optimizers()
schedulers = list_schedulers()
print(f"Optimizers: {len(optimizers['torch'])} torch, {len(optimizers.get('timm', []))} timm")
print(f"Schedulers: {len(schedulers['torch'])} torch, {len(schedulers.get('timm', []))} timm")

# Inspect built-in transform presets
for backend in ("torchvision", "albumentations"):
    print(f"\nPresets ({backend}):")
    for name, desc in list_transform_presets(backend=backend, verbose=True):
        print(f"  {name:.<20} {desc}")

# Use discovered names directly in any task module
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics="default",
    optimizer="adamw",
    scheduler="cosine",
    compile_model="auto",
)
```

---

## Backbone Selection Guide

| Use Case | Recommended Backbones | Notes |
|----------|-----------------------|-------|
| Quick prototyping | `resnet18`, `resnet34` | Fast, small, reliable |
| Balanced performance | `resnet50`, `convnext_tiny`, `efficientnet_b3` | Strong accuracy/speed ratio |
| Maximum accuracy | `convnext_base`, `vit_large_patch16_224`, `swin_base_patch4_window7_224` | Higher memory, use mixed precision |
| Mobile / Edge | `mobilenetv3_small_100`, `efficientnet_b0` | Low latency and compact size |
| Detection / Segmentation | `resnet50`, `convnext_tiny`, `swin_tiny_patch4_window7_224` | 5-stage and 4-stage hierarchical features supported natively |

---

## Running Examples

```bash
python examples/logging_inference/backbone_discovery.py
python examples/computer_vision/explore_yolox_models.py
```
