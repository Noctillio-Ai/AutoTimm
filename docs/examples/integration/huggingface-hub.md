---
description: Runnable AutoTimm examples demonstrating Hugging Face Hub integration for image classification, detection, and segmentation.
---

# Hugging Face Hub Examples

AutoTimm loads `timm`-compatible pretrained models directly from Hugging Face Hub across every vision task. Both full `"hf-hub:timm/..."` IDs and shorthand `"timm/..."` names are normalized automatically.

## Quick Start

```python
import autotimm as at
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    get_model_source,
    list_hf_hub_backbones,
)

# Discover HF Hub models and inspect model sources
models = list_hf_hub_backbones(model_name="convnext", limit=5, with_source=True)
print(get_model_source("timm/resnet50.a1_in1k").value)  # "hf-hub"

# Both "hf-hub:timm/..." and shorthand "timm/..." work transparently
model = ImageClassifier(
    backbone="hf-hub:timm/resnet50.a1_in1k",
    num_classes=10,
    metrics="default",
    compile_model="auto",
)

data = ImageDataModule(data_dir="./data", dataset_name="CIFAR10", image_size=224, batch_size=32)
AutoTrainer(max_epochs=5, precision="16-mixed", logger=False, tuner_config=False).fit(
    model, datamodule=data
)
```

---

## Example Scripts

### 1. Introduction to HF Hub Models

**Script:** [`examples/huggingface/huggingface_hub_models.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/huggingface_hub_models.py)

Demonstrates `list_hf_hub_backbones(..., with_source=True)`, automatic normalization of `"hf-hub:timm/..."` and `"timm/..."`, `get_model_source()`, and training an `ImageClassifier` with `metrics="default"`, `compile_model="auto"`, and `logger=False`.

```bash
python examples/huggingface/huggingface_hub_models.py
```

### 2. Image Classification

**Script:** [`examples/huggingface/hf_hub_classification.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_hub_classification.py)

Discovers and compares ResNet, ViT, EfficientNet, ConvNeXt, and MobileNet backbones on HF Hub and trains classifiers with `metrics="default"` and `compile_model="auto"`.

```bash
python examples/huggingface/hf_hub_classification.py
```

### 3. Semantic Segmentation

**Script:** [`examples/huggingface/hf_hub_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_hub_segmentation.py)

Compares multi-scale feature extraction channels (`create_feature_backbone`, `get_feature_channels`) and trains `SemanticSegmentor` with DeepLabV3+ / FCN heads, `loss_fn="combined"`, `metrics="default"`, and `compile_model="auto"`:

```python
from autotimm import AutoTrainer, SegmentationDataModule, SemanticSegmentor

data = SegmentationDataModule(data_dir="./cityscapes", format="cityscapes", image_size=512, batch_size=4)
model = SemanticSegmentor(
    backbone="timm/convnext_tiny.fb_in22k",
    num_classes=19,
    head_type="deeplabv3plus",
    loss_fn="combined",
    metrics="default",
    compile_model="auto",
)
AutoTrainer(max_epochs=100, precision="16-mixed", logger=False, tuner_config=False).fit(
    model, datamodule=data
)
```

```bash
python examples/huggingface/hf_hub_segmentation.py
```

### 4. Object Detection

**Script:** [`examples/huggingface/hf_hub_object_detection.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_hub_object_detection.py)

Analyzes FPN multi-scale feature levels and compares `ObjectDetector` configurations across both `detection_arch="fcos"` and `detection_arch="yolox"` with HF Hub backbones, `metrics="default"`, and `compile_model="auto"`.

```bash
python examples/huggingface/hf_hub_object_detection.py
```

### 5. Instance Segmentation

**Script:** [`examples/huggingface/hf_hub_instance_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_hub_instance_segmentation.py)

Inspects FPN channels for ResNet, ResNeXt, and ConvNeXt backbones from HF Hub and configures `InstanceSegmentor` with `metrics="default"` and `compile_model="auto"`.

```bash
python examples/huggingface/hf_hub_instance_segmentation.py
```

---

## Naming Convention & Supported Prefixes

HF Hub `timm` models follow `hf-hub:timm/<arch>_<variant>.<recipe>_<dataset>`:

- `hf-hub:timm/resnet50.a1_in1k` (standard full prefix)
- `hf_hub:timm/resnet50.a1_in1k` (underscore variant)
- `timm/resnet50.a1_in1k` (shorthand — normalized automatically to `hf-hub:timm/...`)

## Task-Specific Recommendations

| Task | Balanced / Production | High Accuracy | Fast / Edge |
|------|-----------------------|---------------|-------------|
| **Classification** | `hf-hub:timm/resnet50.a1_in1k` | `hf-hub:timm/convnext_base.fb_in22k_ft_in1k` | `timm/mobilenetv3_small_100.lamb_in1k` |
| **Semantic Segmentation** | `hf-hub:timm/resnet50.a1_in1k` (DeepLabV3+) | `timm/convnext_tiny.fb_in22k` (DeepLabV3+) | `timm/mobilenetv3_large_100.ra_in1k` (FCN) |
| **Object Detection** | `hf-hub:timm/resnet50.a1_in1k` (FCOS/YOLOX) | `timm/convnext_tiny.fb_in22k` (FCOS/YOLOX) | `hf-hub:timm/efficientnet_b0.ra_in1k` |
| **Instance Segmentation** | `hf-hub:timm/resnet50.a1_in1k` | `timm/convnext_tiny.fb_in22k` | `hf-hub:timm/resnet18.a1_in1k` |

## Custom Backbone Regularization

```python
import autotimm as at
from autotimm import BackboneConfig

config = BackboneConfig(
    model_name="hf-hub:timm/resnet50.a1_in1k",
    pretrained=True,
    drop_rate=0.3,
    drop_path_rate=0.1,
)
backbone = at.create_backbone(config)
```

---

> [!NOTE]
> **Deprecated scripts:** `hf_hub_advanced.py` and `hf_hub_lightning_integration.py` have been moved to [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md). Their workflows are now covered cleanly by `huggingface_hub_models.py` and [`hf_transfer_learning.py`](hf_transfer_learning.md).

## Related Examples

- [Model Interpretation](hf_interpretation.md)
- [Transfer Learning](hf_transfer_learning.md)
- [Model Ensemble & Distillation](hf_ensemble.md)
- [Model Deployment & Export](hf_deployment.md)
- [Troubleshooting - HuggingFace](../../troubleshooting/integration/huggingface.md)
