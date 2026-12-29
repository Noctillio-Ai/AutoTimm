---
title: ImageClassifier
description: Train image classification models with 1000+ timm backbones including ResNet, EfficientNet, ViT, and Swin Transformer. Supports multi-class and multi-label classification.
---

# ImageClassifier

Image classification with any timm backbone and flexible training options.

## Basic Usage

```python
from autotimm import ImageClassifier, MetricConfig

# Quick start with sensible defaults (Accuracy + macro F1 on train/val/test)
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics="default",
)

# Or configure metrics explicitly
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

!!! tip "Self-Describing Checkpoints"
    When training begins (`on_fit_start`), `ImageClassifier` automatically embeds `class_names`, `image_size`, and `data_config` from the datamodule/transforms into `hparams`, and restores them on `load_from_checkpoint()`.

## Backbone Selection

AutoTimm supports 1000+ backbones from timm. Browse available models:

```python
import autotimm as at  # recommended alias

# List all backbones
all_models = at.list_backbones()
print(f"Total models: {len(all_models)}")

# Search by pattern
at.list_backbones("*resnet*")
at.list_backbones("*efficientnet*")
at.list_backbones("*vit*")

# Only pretrained models
at.list_backbones("*convnext*", pretrained_only=True)
```

Popular backbone families:

| Family | Examples | Use Case |
|--------|----------|----------|
| ResNet | `resnet18`, `resnet50`, `resnet101` | General purpose |
| EfficientNet | `efficientnet_b0` to `efficientnet_b7` | Efficiency |
| ConvNeXt | `convnext_tiny`, `convnext_base` | Modern CNN |
| ViT | `vit_base_patch16_224`, `vit_large_patch16_224` | Transformers |
| Swin | `swin_tiny_patch4_window7_224` | Hierarchical ViT |
| DeiT | `deit_base_patch16_224` | Data-efficient ViT |

## BackboneConfig

For advanced backbone configuration:

```python
from autotimm import BackboneConfig, ImageClassifier

cfg = BackboneConfig(
    model_name="vit_base_patch16_224",
    pretrained=True,           # Load pretrained weights
    drop_rate=0.1,             # Dropout rate
    drop_path_rate=0.1,        # Stochastic depth
)

model = ImageClassifier(
    backbone=cfg,
    num_classes=100,
    metrics=metrics,
)
```

### BackboneConfig Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `"resnet50"` | timm model name |
| `pretrained` | `True` | Load pretrained weights |
| `num_classes` | `0` | Set to 0 for feature extractor |
| `drop_rate` | `0.0` | Dropout rate |
| `drop_path_rate` | `0.0` | Stochastic depth rate |
| `extra_kwargs` | `{}` | Additional timm.create_model kwargs |

## Backbone Utilities

### Inspect Backbone

```python
import autotimm as at  # recommended alias

backbone = at.create_backbone("resnet50")
print(f"Output features: {backbone.num_features}")
print(f"Parameters: {at.count_parameters(backbone):,}")
```

### Model Summary

Inspect parameter counts (total, trainable, frozen), data configuration, and dry-run input/output shapes:

```python
info = model.summary(input_size=224, run_forward=True)
print(info["formatted"])
# Access structured fields: info["total_params"], info["trainable_params"], info["output_shape"]
```

Pass `run_forward=False` to skip the dry-run forward pass, or omit `input_size` to infer it automatically from `data_config` or `hparams["image_size"]`.

### Direct Inference with `predict()`

`model.predict()` accepts a `torch.Tensor`, `PIL.Image`, `np.ndarray`, file path (`str` / `Path`), or a list of images directly:

```python
# Returns raw logits [B, num_classes]
logits = model.predict("cat.jpg")

# Return probabilities (softmax for multi-class, sigmoid for multi-label)
probs = model.predict(["cat.jpg", "dog.jpg"], return_probs=True)
```

`predict()` runs inside temporary eval + inference mode and preserves the model's original training state.

### Count Parameters

```python
import autotimm as at  # recommended alias

model = ImageClassifier(backbone="resnet50", num_classes=10, metrics=metrics)

# Trainable parameters only
trainable = at.count_parameters(model)

# All parameters
total = at.count_parameters(model, trainable_only=False)

print(f"Trainable: {trainable:,}")
print(f"Total: {total:,}")
```

## Model Configuration

### Optimizer

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    lr=1e-3,
    weight_decay=1e-4,
    optimizer="adamw",  # "adamw", "adam", "sgd", "rmsprop"
)
```

Available optimizers include **all 15 PyTorch (`torch.optim`)** and **all 23 `timm.optim`** optimizers (discoverable via `autotimm.list_optimizers()`), plus custom optimizers passed as a dotted dict, direct Python class, or factory callable. See [Metrics, Optimizers & LR Schedulers](../training/optimizers-schedulers-metrics.md) for the complete list and examples.

Custom optimizer (dotted dict, class, or callable):

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    optimizer={
        "class": "torch.optim.AdamW",
        "params": {"betas": (0.9, 0.999)},
    },
    # Or pass a class directly: optimizer=MyOptimizer, optimizer_kwargs={...}
    # Or a factory callable:    optimizer=lambda params: MyOptimizer(params, lr=1e-3)
)
```

### Scheduler

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    scheduler="cosine",  # "cosine", "step", "onecycle", "none"
)
```

Available schedulers include built-in shortcuts (`cosine`, `step`, `multistep`, `exponential`, `linear`, `polynomial`, `onecycle`, `plateau`, `cosine_with_restarts`), **all dynamic PyTorch & timm scheduler classes** by lowercase name (`autotimm.list_schedulers()`), built-in linear warmup (`warmup_epochs`, `warmup_start_factor`), and custom schedulers (dotted dict, direct Python class, or factory callable). See [Metrics, Optimizers & LR Schedulers](../training/optimizers-schedulers-metrics.md).

Custom scheduler:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    scheduler={
        "class": "torch.optim.lr_scheduler.CosineAnnealingWarmRestarts",
        "params": {"T_0": 10, "T_mult": 2},
    },
    # Or pass a class directly: scheduler=MyScheduler, scheduler_kwargs={...}
    # Or a factory callable:    scheduler=lambda opt: MyScheduler(opt, ...)
)
```

### Label Smoothing

Regularization technique for better generalization:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    label_smoothing=0.1,
)
```

### Mixup Augmentation

Data augmentation that mixes samples:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    mixup_alpha=0.2,
)
```

### Head Dropout

Dropout before the classification layer:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    head_dropout=0.5,
)
```

## Freeze Backbone

For transfer learning / linear probing:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    freeze_backbone=True,  # Only train classification head
    lr=1e-2,               # Higher LR for head-only training
)
```

## Two-Phase & Progressive Fine-Tuning

```python
# Phase 1: Linear probe (frozen backbone; pins backbone.eval() too)
model = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=data.num_classes,
    metrics="default",
    freeze_backbone=True,
    lr=1e-2,
)
trainer = AutoTrainer(max_epochs=5)
trainer.fit(model, datamodule=data)

# Phase 2: Full fine-tune
model.unfreeze_backbone()
model._lr = 1e-4  # Lower LR for fine-tuning
trainer = AutoTrainer(max_epochs=20, gradient_clip_val=1.0)
trainer.fit(model, datamodule=data)
```

For single-run progressive unfreezing (`GradualUnfreezeCallback`), differential learning rates (`backbone_lr_mult`), layer-wise LR decay (`layer_decay`), linear warmup (`warmup_epochs`), and from-scratch Vision Transformer recipes, see [Fine-Tuning & Training Vision Transformers](../guides/transformer-training.md).

## Performance Optimization

### torch.compile (PyTorch 2.0+)

**Enabled by default** (`compile_model=True`) for automatic optimization. You can also pass `compile_model="auto"` to compile when supported and silently skip on unsupported platforms (such as MPS or Windows) or on compilation errors:

```python
# Default: torch.compile enabled (or use compile_model="auto")
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics="default",
    compile_model="auto",
)
```

Disable if needed:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    compile_model=False,
)
```

Custom compile options:

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    compile_kwargs={
        "mode": "reduce-overhead",  # "default", "reduce-overhead", "max-autotune"
        "fullgraph": True,           # Try to compile entire graph
        "dynamic": False,            # Dynamic shapes
    },
)
```

**Compile Modes:**

- `"default"` - Balanced performance (recommended)
- `"reduce-overhead"` - Lower latency, better for smaller batches or inference
- `"max-autotune"` - Maximum optimization with longer compile time

**What gets compiled:**

- Backbone network
- Classification head

**Portable Checkpoints:** `_orig_mod.` prefixes are automatically stripped when saving checkpoints and adapted on load, so checkpoints trained with `compile_model=True` load seamlessly on uncompiled models (and vice versa) across Linux, macOS, and Windows.

**Note:** First training/inference run will be slower due to compilation overhead. Subsequent runs benefit from optimization. Falls back gracefully on PyTorch < 2.0.

## Multi-Label Classification

For tasks where each image can belong to multiple classes simultaneously (e.g., content tagging, attribute recognition, medical imaging), enable multi-label mode:

```python
from autotimm import ImageClassifier, MetricConfig

model = ImageClassifier(
    backbone="resnet50",
    num_classes=4,          # number of labels
    multi_label=True,       # switches to BCEWithLogitsLoss + sigmoid
    threshold=0.5,          # prediction threshold for sigmoid outputs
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

**What changes with `multi_label=True`:**

| Aspect | Single-label (default) | Multi-label |
|--------|----------------------|-------------|
| Loss | `CrossEntropyLoss` | `BCEWithLogitsLoss` |
| Predictions | `argmax` (one class) | `sigmoid > threshold` (multiple) |
| `predict_step` output | `softmax` (sums to 1) | `sigmoid` (independent per label) |
| Targets | Integer class indices | Multi-hot float vectors |
| Confusion matrix | Supported | Skipped |
| Label smoothing | Supported | Not supported (raises `ValueError`) |

### Multi-Label Data

Use `MultiLabelImageDataModule` with CSV files:

```python
from autotimm import MultiLabelImageDataModule

# CSV format:
#   image_path,cat,dog,outdoor,indoor
#   img1.jpg,1,0,1,0
#   img2.jpg,0,1,0,1

data = MultiLabelImageDataModule(
    train_csv="train.csv",
    image_dir="./images",
    val_csv="val.csv",
    image_size=224,
    batch_size=32,
)
```

### Multi-Label Metrics

Use `torchmetrics.classification.Multilabel*` metrics:

```python
from autotimm import MetricConfig

metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="MultilabelAccuracy",
        params={"num_labels": 4},
        stages=["train", "val"],
        prog_bar=True,
    ),
    MetricConfig(
        name="f1",
        backend="torchmetrics",
        metric_class="MultilabelF1Score",
        params={"num_labels": 4, "average": "macro"},
        stages=["val"],
    ),
]
```

Common multilabel metrics: `MultilabelAccuracy`, `MultilabelF1Score`, `MultilabelPrecision`, `MultilabelRecall`, `MultilabelAUROC`, `MultilabelHammingDistance`.

---

## Full Parameter Reference

```python
ImageClassifier(
    backbone="resnet50",           # Model name or BackboneConfig
    num_classes=10,                # Number of classes (or labels for multi-label)
    multi_label=False,             # Enable multi-label classification
    threshold=0.5,                 # Prediction threshold (multi-label only)
    metrics="default",             # MetricManager, list of MetricConfig, "default", or None
    logging_config=None,           # LoggingConfig for enhanced logging
    transform_config=None,         # TransformConfig for built-in preprocessing
    lr=1e-3,                       # Learning rate
    weight_decay=1e-4,             # Weight decay
    optimizer="adamw",             # Optimizer name, dict, class, or callable
    optimizer_kwargs=None,         # Extra optimizer kwargs
    scheduler="cosine",            # Scheduler name, dict, class, callable, or None
    scheduler_kwargs=None,         # Extra scheduler kwargs
    backbone_lr_mult=1.0,          # Differential LR multiplier for backbone
    layer_decay=None,              # Layer-wise LR decay factor in (0.0, 1.0]
    warmup_epochs=0,               # Linear LR warmup epochs
    warmup_start_factor=0.01,      # Initial LR factor at warmup start
    head_dropout=0.0,              # Dropout before classifier
    label_smoothing=0.0,           # Label smoothing (not for multi-label)
    freeze_backbone=False,         # Freeze backbone weights
    mixup_alpha=0.0,               # Mixup augmentation alpha
    compile_model=True,            # True, False, or "auto" (PyTorch 2.0+)
    compile_kwargs=None,           # Custom torch.compile options
    loss_fn=None,                  # Custom loss function (string from registry, nn.Module, or None)
    seed=None,                     # Random seed for reproducibility (None to disable)
    deterministic=True,            # Enable deterministic algorithms
)
```

!!! tip "Import Alias"
    You can use `import autotimm as at` as a shorthand:
    ```python
    import autotimm as at
    model = at.ImageClassifier(backbone="resnet50", num_classes=10)
    ```

## See Also

- [Fine-Tuning & Training Vision Transformers](../guides/transformer-training.md) - Differential LRs, `layer_decay`, warmup, `GradualUnfreezeCallback`, and from-scratch ViTs
- [Metrics, Optimizers & LR Schedulers](../training/optimizers-schedulers-metrics.md) - All built-in and custom metrics, optimizers, and schedulers
- [Image Classification Data](../data-loading/image-classification-data.md) - Data loading for classification
- [Classification Inference](../inference/classification-inference.md) - Making predictions
- [Object Detector](object-detector.md) - Object detection models
- [Classification Examples](../../examples/tasks/classification.md) - Complete examples
- [Backbone Utilities](../../examples/utilities/backbone-utilities.md) - Backbone discovery and utilities
