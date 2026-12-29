---
description: 'API reference for AutoTimm ImageClassifier: configure timm backbones, losses, optimizers, and metrics for image classification.'
---

# ImageClassifier

End-to-end image classifier backed by a timm backbone.

## Overview

`ImageClassifier` is a PyTorch Lightning module that combines:

- A timm backbone (feature extractor)
- A classification head
- Configurable metrics
- Optimizer and scheduler setup

## API Reference

::: autotimm.ImageClassifier
    options:
      show_source: true
      members:
        - __init__
        - forward
        - predict
        - summary
        - training_step
        - validation_step
        - test_step
        - predict_step
        - configure_optimizers
        - preprocess
        - get_data_config
        - get_transform
        - to_torchscript
        - to_onnx

## Usage Examples

### Quick Start with `metrics="default"`, `summary()`, and `predict()`

```python
from autotimm import ImageClassifier, TransformConfig

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics="default",       # Accuracy + macro F1 across train/val/test
    compile_model="auto",    # Compile when supported; skip silently on MPS/Windows
    transform_config=TransformConfig(),
)

# Inspect parameter counts and verify output shapes with a dry run
info = model.summary()
print(info["formatted"])

# Run inference directly on file paths, PIL Images, numpy arrays, lists, or tensors
logits = model.predict("cat.jpg")
probs = model.predict(["cat.jpg", "dog.jpg"], return_probs=True)
```

### Basic Usage

```python
import autotimm as at  # recommended alias
from autotimm import ImageClassifier, MetricConfig

metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "multiclass"},
        stages=["train", "val", "test"],
        prog_bar=True,
    ),
]

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
)
```

### With BackboneConfig

```python
from autotimm import BackboneConfig, ImageClassifier

cfg = BackboneConfig(
    model_name="vit_base_patch16_224",
    pretrained=True,
    drop_path_rate=0.1,
)

model = ImageClassifier(
    backbone=cfg,
    num_classes=100,
    metrics=metrics,
)
```

### With Enhanced Logging

```python
from autotimm import LoggingConfig

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=True,
        log_confusion_matrix=True,
    ),
)
```

### With Custom Optimizer

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    optimizer="adamw",
    lr=1e-3,
    weight_decay=1e-4,
    optimizer_kwargs={"betas": (0.9, 0.999)},
)
```

### With Custom Scheduler

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    scheduler="onecycle",
    scheduler_kwargs={"max_lr": 1e-2},
)
```

### Frozen Backbone (Linear Probing)

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    freeze_backbone=True,
    lr=1e-2,
)
```

### With Regularization

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    label_smoothing=0.1,
    mixup_alpha=0.2,
    head_dropout=0.5,
)
```

### Multi-Label Classification

```python
from autotimm import ImageClassifier, MetricConfig

model = ImageClassifier(
    backbone="resnet50",
    num_classes=4,           # number of labels
    multi_label=True,        # BCEWithLogitsLoss + sigmoid
    threshold=0.5,           # prediction threshold
    metrics=[
        MetricConfig(
            name="accuracy",
            backend="torchmetrics",
            metric_class="MultilabelAccuracy",
            params={"num_labels": 4},
            stages=["train", "val"],
            prog_bar=True,
        ),
    ],
)
```

### With TransformConfig (Preprocessing)

Enable inference-time preprocessing with model-specific normalization:

```python
from autotimm import TransformConfig

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    transform_config=TransformConfig(),  # Use model's pretrained normalization
)

# Now you can preprocess raw images
from PIL import Image
image = Image.open("test.jpg")
tensor = model.preprocess(image)  # Returns (1, 3, 224, 224)
output = model(tensor)
```

### Preprocessing Multiple Images

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    transform_config=TransformConfig(image_size=384),
)

# Preprocess a batch of images
images = [Image.open(f"img{i}.jpg") for i in range(4)]
tensor = model.preprocess(images)  # Returns (4, 3, 384, 384)

# Forward pass
model.eval()
with torch.inference_mode():
    predictions = model(tensor).softmax(dim=1)
```

### Get Model's Data Config

```python
model = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=100,
    metrics=metrics,
    transform_config=TransformConfig(),
)

# Get normalization config
config = model.get_data_config()
print(f"Mean: {config['mean']}")      # (0.5, 0.5, 0.5) for ViT
print(f"Std: {config['std']}")        # (0.5, 0.5, 0.5) for ViT
print(f"Input size: {config['input_size']}")
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backbone` | `str \| BackboneConfig` | Required | Model name or config |
| `num_classes` | `int` | Required | Number of target classes (or labels) |
| `multi_label` | `bool` | `False` | Enable multi-label classification |
| `threshold` | `float` | `0.5` | Prediction threshold (multi-label only) |
| `metrics` | `MetricManager \| list[MetricConfig] \| str \| None` | `None` | Metrics configuration, or `"default"` for Accuracy + macro F1 across `train`/`val`/`test` (automatically adapts to `multi_label=True`) |
| `logging_config` | `LoggingConfig \| None` | `None` | Enhanced logging options |
| `transform_config` | `TransformConfig \| None` | `None` | Transform config for preprocessing |
| `lr` | `float` | `1e-3` | Learning rate |
| `weight_decay` | `float` | `1e-4` | Weight decay |
| `optimizer` | `str \| dict \| type \| Callable` | `"adamw"` | Optimizer name (any `torch.optim` / `timm.optim`), dotted dict, Python class, or factory callable |
| `optimizer_kwargs` | `dict \| None` | `None` | Extra optimizer kwargs |
| `scheduler` | `str \| dict \| type \| Callable \| None` | `"cosine"` | Scheduler name (shortcut or any `torch.optim.lr_scheduler` / `timm.scheduler`), dotted dict, Python class, factory callable, or `None` |
| `scheduler_kwargs` | `dict \| None` | `None` | Extra scheduler kwargs (supports `interval`, `frequency`, `monitor`) |
| `backbone_lr_mult` | `float` | `1.0` | Differential LR multiplier applied to backbone parameters (`> 0`) |
| `layer_decay` | `float \| None` | `None` | Layer-wise LR decay factor in `(0.0, 1.0]` (auto-disables weight decay on biases, 1D norms, and token/pos embeddings) |
| `warmup_epochs` | `int` | `0` | Number of linear LR warmup epochs (`0` disables warmup) |
| `warmup_start_factor` | `float` | `0.01` | Initial LR multiplier at the start of warmup in `(0.0, 1.0]` |
| `head_dropout` | `float` | `0.0` | Dropout before classifier |
| `label_smoothing` | `float` | `0.0` | Label smoothing (not for multi-label) |
| `freeze_backbone` | `bool` | `False` | Freeze backbone weights and pin `backbone.eval()` (toggle via `unfreeze_backbone()` / `set_backbone_frozen()`) |
| `mixup_alpha` | `float` | `0.0` | Mixup augmentation alpha |
| `loss_fn` | `str \| nn.Module \| None` | `None` | Loss function (string from registry, nn.Module, or None for default) |
| `compile_model` | `bool \| str` | `True` | Apply `torch.compile()` (`True`, `False`, or `"auto"` to silently skip on MPS/Windows or compile errors). Checkpoints strip `_orig_mod.` prefixes on save and adapt keys on load for cross-platform portability |
| `compile_kwargs` | `dict \| None` | `None` | Kwargs for `torch.compile()` (e.g., `mode`, `fullgraph`, `dynamic`) |
| `seed` | `int \| None` | `None` | Random seed for reproducibility (None to disable seeding) |
| `deterministic` | `bool` | `True` | Enable deterministic algorithms (may impact performance) |

## Supported Optimizers & Schedulers

Supports **all 15 PyTorch (`torch.optim`)** and **all 23 `timm.optim`** optimizers (`autotimm.list_optimizers()`), built-in scheduler shortcuts (`cosine`, `step`, `multistep`, `exponential`, `linear`, `polynomial`, `onecycle`, `plateau`, `cosine_with_restarts`), **all 21 dynamic PyTorch/timm scheduler classes** (`autotimm.list_schedulers()`), built-in warmup (`warmup_epochs`, `warmup_start_factor`), and custom optimizers/schedulers via dotted dict, direct Python class, or factory callable.

See [Metrics, Optimizers & LR Schedulers](../user-guide/training/optimizers-schedulers-metrics.md) for the complete reference and [Fine-Tuning & Training Vision Transformers](../user-guide/guides/transformer-training.md) for `backbone_lr_mult`, `layer_decay`, `warmup_epochs`, and `GradualUnfreezeCallback`.

## Model Architecture

```
ImageClassifier
├── backbone (timm model, headless)
│   └── num_features outputs
├── head (ClassificationHead)
│   ├── dropout (if head_dropout > 0)
│   └── Linear(num_features, num_classes)
└── criterion
    ├── CrossEntropyLoss  (multi_label=False, default)
    └── BCEWithLogitsLoss (multi_label=True)
```

## Logged Metrics

| Metric | Stage | Condition |
|--------|-------|-----------|
| `{stage}/loss` | train, val, test | Always |
| `{stage}/{metric_name}` | As configured | Per MetricConfig |
| `train/lr` | train | `log_learning_rate=True` |
| `train/grad_norm` | train | `log_gradient_norm=True` |
| `train/weight_norm` | train | `log_weight_norm=True` |
| `val/confusion_matrix` | val | `log_confusion_matrix=True` |
