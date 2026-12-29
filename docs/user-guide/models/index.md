---
description: 'Overview of AutoTimm computer vision models: ImageClassifier, ObjectDetector, YOLOXDetector, SemanticSegmentor, and InstanceSegmentor.'
---

# Models

AutoTimm provides specialized model architectures for different computer vision tasks. Choose the model that best fits your use case.

## Model Architecture Overview

### Classification

```mermaid
graph LR
    A[<b>ImageClassifier</b>] --> B[Backbone<br/>1000+ timm models]
    B --> C[Global Pooling]
    C --> D[Classification Head<br/>Linear + Dropout]
    D --> E[Softmax / Sigmoid]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#4CAF50,stroke:#388E3C
```

### Object Detection

```mermaid
graph LR
    A[<b>ObjectDetector</b>] --> B[Backbone<br/>1000+ timm models]
    B --> C[FPN]
    C --> D[Detection Head<br/>FCOS / YOLOX]
    D --> E1[Classification]
    D --> E2[Regression]
    D --> E3[Centerness]
    E1 --> F[NMS → Boxes + Classes]
    E2 --> F
    E3 --> F

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style F fill:#4CAF50,stroke:#388E3C
```

```mermaid
graph LR
    A[<b>YOLOXDetector</b>] --> B[CSPDarknet]
    B --> C[PAFPN]
    C --> D[Decoupled Head<br/>+ SimOTA]
    D --> E[NMS → Boxes + Classes]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#4CAF50,stroke:#388E3C
```

### Segmentation

```mermaid
graph LR
    A[<b>SemanticSegmentor</b>] --> B[Backbone<br/>1000+ timm models]
    B --> C[DeepLabV3+ / FCN<br/>ASPP + Decoder]
    C --> D[Upsample → Argmax]
    D --> E[Pixel Masks]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style E fill:#4CAF50,stroke:#388E3C
```

```mermaid
graph LR
    A[<b>InstanceSegmentor</b>] --> B[Backbone<br/>1000+ timm models]
    B --> C[FPN]
    C --> D[Detection Head]
    C --> E[Mask Head<br/>RoI Align + Conv]
    D --> F[Instance Masks + Boxes]
    E --> F

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#1976D2,stroke:#1565C0
    style F fill:#4CAF50,stroke:#388E3C
```

## Available Models

### [ImageClassifier](image-classifier.md)

Image classification with any timm backbone and flexible training options.

**Key Features:**

- 1000+ pretrained backbones from timm
- Transfer learning with backbone freezing
- Optimizers: AdamW, SGD, Adam, and more
- Schedulers: Cosine, Step, OneCycle
- Regularization: Label smoothing, Mixup, Dropout
- Two-phase fine-tuning for transformers

**Use Cases:**

- Image categorization (CIFAR-10, ImageNet, custom datasets)
- Transfer learning from pretrained models
- Fine-tuning vision transformers (ViT, Swin, DeiT)
- Multi-class classification tasks

[Learn more about ImageClassifier →](image-classifier.md)

### [ObjectDetector](object-detector.md)

FCOS-style and YOLOX-style anchor-free object detection with flexible backbones.

**Key Features:**

- Any timm backbone (CNNs and transformers)
- FCOS or YOLOX detection architectures (anchor-free)
- Feature Pyramid Network (FPN) for multi-scale detection
- Focal loss for hard example mining
- Configurable inference thresholds and NMS
- Support for transformer backbones (Swin, ViT)

**Use Cases:**

- Object detection on COCO or custom datasets
- Real-time detection applications
- Multi-scale object detection
- Experimentation with different backbones

[Learn more about ObjectDetector →](object-detector.md)

### [YOLOXDetector](yolox-detector.md)

Official YOLOX object detection with CSPDarknet backbone and optimized training settings.

**Key Features:**

- Official YOLOX architecture (CSPDarknet + YOLOXPAFPN)
- All YOLOX variants: nano, tiny, s, m, l, x
- Official training settings (SGD, warmup, cosine decay)
- Optimized for COCO dataset
- Production-ready performance
- Matches official YOLOX paper results

**Use Cases:**

- Reproducing official YOLOX results
- Production deployments
- High-performance object detection
- Edge device deployment (nano, tiny)

[Learn more about YOLOXDetector →](yolox-detector.md)

## Quick Comparison

| Feature | ImageClassifier | ObjectDetector | YOLOXDetector |
|---------|-----------------|----------------|---------------|
| Task | Image classification | Object detection | Object detection |
| Output | Class labels + confidence | Bounding boxes + classes | Bounding boxes + classes |
| Architecture | Backbone + Classifier head | Backbone + FPN + Detection head | CSPDarknet + PAFPN + YOLOX head |
| Backbones | 1000+ timm models | 1000+ timm models | CSPDarknet (official) |
| Loss | CrossEntropy | Focal + GIoU + Centerness/None | Focal + GIoU |
| Training speed | Fast | Moderate | Moderate |
| Inference speed | Very fast | Fast | Fast |
| Memory usage | Low | Moderate | Moderate |
| Use case | Classification | Flexible detection | Official YOLOX |

## Common Concepts

Both models share several key concepts:

### Backbone Selection

Both models support 1000+ backbones from timm:

```python
import autotimm as at  # recommended alias

# List all available backbones
at.list_backbones()

# Search for specific backbones
at.list_backbones("*resnet*")
at.list_backbones("*vit*")
```

Popular backbone families: ResNet, EfficientNet, ConvNeXt, ViT, Swin, DeiT.

### Transfer Learning

Both models support transfer learning with backbone freezing:

```python
model = ImageClassifier(
    backbone="resnet50",
    freeze_backbone=True,  # Only train classifier head
    lr=1e-2,
)
```

### Optimizer & Scheduler Configuration

Both models share the same optimizer and scheduler configuration:

```python
model = ImageClassifier(
    backbone="resnet50",
    optimizer="adamw",
    lr=1e-3,
    scheduler="cosine",
)
```

### Metrics Integration

All five task models support `metrics="default"` for sensible per-task defaults, or explicit `MetricConfig` lists:

```python
from autotimm import ImageClassifier, MetricConfig

# Sensible per-task defaults (Accuracy + macro F1 for classification)
model = ImageClassifier(backbone="resnet50", num_classes=10, metrics="default")

# Or explicit configuration
metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "multiclass"},
        stages=["train", "val", "test"],
    ),
]
```

### Model Inspection & Direct Inference

All task models inherit shared ergonomic helpers:

- **`model.summary(input_size=None, run_forward=True)`**: Returns parameter counts (total, trainable, frozen), data config, and dry-run input/output shapes.
- **`model.predict(images)`**: Accepts `torch.Tensor`, `PIL.Image`, `np.ndarray`, `str` / `Path`, or lists directly, running in temporary eval + inference mode without altering `model.training`.
- **Self-describing checkpoints**: At `on_fit_start`, `class_names`, `image_size`, and `data_config` are automatically captured into `hparams` and restored on checkpoint load.
- **Portable `torch.compile`**: `compile_model` accepts `True`, `False`, or `"auto"`, and `_orig_mod.` prefixes are automatically stripped on save and adapted on load across platforms.

## See Also

- [Image Classification Data](../data-loading/image-classification-data.md) - Data loading for classification
- [Object Detection Data](../data-loading/object-detection-data.md) - Data loading for detection
- [Classification Inference](../inference/classification-inference.md) - Making predictions with classifiers
- [Object Detection Inference](../inference/object-detection-inference.md) - Making predictions with detectors
- [Training Guide](../training/training.md) - Training models with AutoTrainer
- [Metrics](../evaluation/metrics.md) - Configuring metrics and logging
