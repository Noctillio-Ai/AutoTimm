---
description: API reference for AutoTimm SemanticSegmentor, InstanceSegmentor, and segmentation data modules with DeepLabV3+, FCN, and mask heads.
---

# Segmentation API Reference

Complete API documentation for semantic and instance segmentation tasks.

## Task Models

### SemanticSegmentor

End-to-end semantic segmentation model with timm backbones, supporting multiple head architectures (DeepLabV3+, FCN) and loss functions (CE, Dice, Focal, Combined).

::: autotimm.SemanticSegmentor
    options:
      show_root_heading: true
      show_source: false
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

### InstanceSegmentor

End-to-end instance segmentation model combining FCOS-style object detection with per-instance mask prediction. Integrates timm backbones with FPN and dual-head architecture for boxes and masks.

::: autotimm.InstanceSegmentor
    options:
      show_root_heading: true
      show_source: false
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

## Data Modules

### SegmentationDataModule

PyTorch Lightning DataModule for semantic segmentation. Supports multiple dataset formats including PNG masks, Cityscapes, COCO, and Pascal VOC. Provides flexible augmentation presets and custom transform support.

::: autotimm.SegmentationDataModule
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader

### InstanceSegmentationDataModule

PyTorch Lightning DataModule for instance segmentation using COCO format. Handles both detection boxes and instance masks with built-in augmentation support.

::: autotimm.InstanceSegmentationDataModule
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader

## Segmentation Heads

### DeepLabV3PlusHead

DeepLabV3+ segmentation head with Atrous Spatial Pyramid Pooling (ASPP) and decoder with skip connections. Provides multi-scale context aggregation for accurate semantic segmentation.

::: autotimm.heads.DeepLabV3PlusHead
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### FCNHead

Fully Convolutional Network (FCN) head for semantic segmentation. Simple upsampling-based architecture suitable for baseline models.

::: autotimm.heads.FCNHead
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### MaskHead

ROI-based mask prediction head for instance segmentation. Predicts per-instance binary masks from ROI-aligned features.

::: autotimm.heads.MaskHead
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### ASPP

Atrous Spatial Pyramid Pooling module for multi-scale feature extraction. Core component of DeepLabV3+ architecture.

::: autotimm.heads.ASPP
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

## Segmentation Losses

### DiceLoss

Dice loss for multi-class semantic segmentation. Optimizes directly for IoU-like metric. Formula: `1 - (2 * |X ∩ Y|) / (|X| + |Y|)`. Effective for handling class imbalance.

::: autotimm.losses.DiceLoss
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### CombinedSegmentationLoss

Combines Cross-Entropy and Dice losses with configurable weights. Leverages pixel-wise classification (CE) and region overlap optimization (Dice) for robust segmentation.

::: autotimm.losses.CombinedSegmentationLoss
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### FocalLossPixelwise

Focal loss for dense pixel-wise prediction. Down-weights easy examples to focus on hard pixels. Particularly effective for handling severe class imbalance in segmentation tasks.

::: autotimm.losses.FocalLossPixelwise
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### TverskyLoss

Generalized Dice loss with configurable false positive/negative trade-off via alpha and beta parameters. Useful for highly imbalanced segmentation tasks.

::: autotimm.losses.TverskyLoss
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

### MaskLoss

Binary cross-entropy loss for instance segmentation masks. Used in conjunction with detection losses for end-to-end instance segmentation training.

::: autotimm.losses.MaskLoss
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - forward

## Import Styles

AutoTimm supports multiple import styles for convenience:

### Direct Imports

```python
from autotimm import (
    SemanticSegmentor,
    InstanceSegmentor,
    SegmentationDataModule,
    DiceLoss,
    DeepLabV3PlusHead,
)
```

### Submodule Aliases

```python
# Use singular form aliases
from autotimm.task import SemanticSegmentor, InstanceSegmentor
from autotimm.loss import DiceLoss, CombinedSegmentationLoss
from autotimm.head import DeepLabV3PlusHead, MaskHead
from autotimm.metric import MetricConfig
```

### Original Imports

```python
# Original plural form still works
from autotimm.tasks import SemanticSegmentor
from autotimm.losses import DiceLoss
from autotimm.heads import DeepLabV3PlusHead
from autotimm.core.metrics import MetricConfig
```

### Package Alias

```python
import autotimm as at  # recommended alias

model = at.SemanticSegmentor(backbone="resnet50", num_classes=19)
loss = at.DiceLoss(num_classes=19)
```

### Namespace Access

```python
import autotimm as at  # recommended alias

# Access via submodule aliases
model = at.task.SemanticSegmentor(...)
loss = at.losses.DiceLoss(...)
head = at.heads.DeepLabV3PlusHead(...)
```

## Parameters Reference

### SemanticSegmentor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backbone` | str \| FeatureBackboneConfig | Required | Timm model name or config |
| `num_classes` | int | Required | Number of segmentation classes |
| `head_type` | str | "deeplabv3plus" | Head architecture ("deeplabv3plus" or "fcn") |
| `loss_fn` | `str \| nn.Module \| None` | `None` | Loss name/alias from registry (`"ce"`, `"dice"`, `"combined"`, `"focal_pixelwise"`, `"tversky"`) or custom `nn.Module` (recommended; takes precedence over legacy `loss_type`) |
| `dice_weight` | float | 1.0 | Weight for Dice loss in combined mode |
| `ce_weight` | float | 1.0 | Weight for CE loss in combined mode |
| `ignore_index` | int | 255 | Index to ignore in loss computation |
| `metrics` | `MetricManager \| list[MetricConfig] \| str \| None` | `None` | Metric configurations, or `"default"` for mIoU (`JaccardIndex` with `ignore_index`) on `val`/`test` |
| `lr` | float | 1e-4 | Learning rate |
| `weight_decay` | float | 1e-4 | Weight decay |
| `optimizer` | `str \| dict \| type \| Callable` | `"adamw"` | Optimizer name (any `torch.optim` / `timm.optim`), dotted dict, Python class, or factory callable |
| `optimizer_kwargs` | `dict \| None` | `None` | Extra optimizer kwargs |
| `scheduler` | `str \| dict \| type \| Callable \| None` | `"cosine"` | Scheduler name (shortcut or any `torch.optim.lr_scheduler` / `timm.scheduler`), dotted dict, Python class, factory callable, or `None` |
| `scheduler_kwargs` | `dict \| None` | `None` | Extra scheduler kwargs (supports `interval`, `frequency`, `monitor`) |
| `backbone_lr_mult` | `float` | `1.0` | Differential LR multiplier applied to backbone parameters (`> 0`) |
| `layer_decay` | `float \| None` | `None` | Layer-wise LR decay factor in `(0.0, 1.0]` |
| `warmup_epochs` | `int` | `0` | Number of linear LR warmup epochs (`0` disables warmup) |
| `warmup_start_factor` | `float` | `0.01` | Initial LR multiplier at the start of warmup in `(0.0, 1.0]` |
| `freeze_backbone` | `bool` | `False` | Freeze backbone parameters and pin `backbone.eval()` (toggle via `unfreeze_backbone()`) |
| `transform_config` | TransformConfig \| None | None | Transform config for preprocessing |
| `logging_config` | LoggingConfig \| None | None | Enhanced logging configuration |
| `loss_fn` | str \| nn.Module \| None | None | Custom loss function (string from registry, nn.Module, or None for default) |
| `class_weights` | torch.Tensor \| None | None | Class weights for loss computation |
| `compile_model` | `bool \| str` | `True` | Apply `torch.compile()` (`True`, `False`, or `"auto"` to silently skip on MPS/Windows or compile errors). Checkpoints strip `_orig_mod.` prefixes on save and adapt keys on load |
| `compile_kwargs` | dict \| None | None | Kwargs for `torch.compile()` |
| `seed` | int \| None | None | Random seed for reproducibility (None to disable) |
| `deterministic` | bool | True | Enable deterministic algorithms |

### InstanceSegmentor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backbone` | str \| FeatureBackboneConfig | Required | Timm model name or config |
| `num_classes` | int | Required | Number of object classes (excluding background) |
| `fpn_channels` | int | 256 | Number of FPN channels |
| `head_num_convs` | int | 4 | Number of conv layers in detection head |
| `mask_size` | int | 28 | ROI mask resolution |
| `roi_pool_size` | int | 14 | ROI pooling output size |
| `mask_loss_weight` | float | 1.0 | Weight for mask loss |
| `focal_alpha` | float | 0.25 | Alpha parameter for focal loss |
| `focal_gamma` | float | 2.0 | Gamma parameter for focal loss |
| `cls_loss_weight` | float | 1.0 | Weight for classification loss |
| `reg_loss_weight` | float | 1.0 | Weight for regression loss |
| `centerness_loss_weight` | float | 1.0 | Weight for centerness loss |
| `score_thresh` | float | 0.05 | Score threshold for detections |
| `nms_thresh` | float | 0.5 | IoU threshold for NMS |
| `max_detections_per_image` | int | 100 | Maximum detections per image |
| `mask_threshold` | float | 0.5 | Threshold for binarizing predicted masks |
| `metrics` | `MetricManager \| list[MetricConfig] \| str \| None` | `None` | Metric configurations, or `"default"` for mask mAP (`MeanAveragePrecision` with `iou_type="segm"`) on `val`/`test` |
| `logging_config` | LoggingConfig \| None | None | Enhanced logging configuration |
| `lr` | float | 1e-4 | Learning rate |
| `weight_decay` | float | 1e-4 | Weight decay |
| `optimizer` | `str \| dict \| type \| Callable` | `"adamw"` | Optimizer name (any `torch.optim` / `timm.optim`), dotted dict, Python class, or factory callable |
| `optimizer_kwargs` | `dict \| None` | `None` | Extra optimizer kwargs |
| `scheduler` | `str \| dict \| type \| Callable \| None` | `"cosine"` | Scheduler name (shortcut or any `torch.optim.lr_scheduler` / `timm.scheduler`), dotted dict, Python class, factory callable, or `None` |
| `scheduler_kwargs` | `dict \| None` | `None` | Extra scheduler kwargs (supports `interval`, `frequency`, `monitor`) |
| `backbone_lr_mult` | `float` | `1.0` | Differential LR multiplier applied to backbone parameters (`> 0`) |
| `layer_decay` | `float \| None` | `None` | Layer-wise LR decay factor in `(0.0, 1.0]` |
| `warmup_epochs` | `int` | `0` | Number of linear LR warmup epochs (`0` disables warmup) |
| `warmup_start_factor` | `float` | `0.01` | Initial LR multiplier at the start of warmup in `(0.0, 1.0]` |
| `freeze_backbone` | `bool` | `False` | Freeze backbone parameters and pin `backbone.eval()` (toggle via `unfreeze_backbone()`) |
| `transform_config` | TransformConfig \| None | None | Transform config for preprocessing |
| `cls_loss_fn` | str \| nn.Module \| None | None | Classification loss function |
| `reg_loss_fn` | str \| nn.Module \| None | None | Regression loss function |
| `mask_loss_fn` | str \| nn.Module \| None | None | Mask loss function |
| `compile_model` | `bool \| str` | `True` | Apply `torch.compile()` (`True`, `False`, or `"auto"` to silently skip on MPS/Windows or compile errors). Checkpoints strip `_orig_mod.` prefixes on save and adapt keys on load |
| `compile_kwargs` | dict \| None | None | Kwargs for `torch.compile()` |
| `seed` | int \| None | None | Random seed for reproducibility (None to disable) |
| `deterministic` | bool | True | Enable deterministic algorithms |

### SegmentationDataModule Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str \| Path` | Required | Root directory of dataset |
| `format` | `str` | `"png"` | Dataset format (`"png"`, `"coco"`, `"cityscapes"`, `"voc"`, `"csv"`) |
| `image_size` | `int \| tuple[int, int]` | `512` | Target image size: square `int` or `(height, width)` tuple |
| `batch_size` | `int` | `8` | Batch size |
| `num_workers` | `int` | `min(os.cpu_count() or 4, 4)` | Number of dataloader workers |
| `augmentation_preset` | `str` | `"default"` | Augmentation preset (`"default"`, `"strong"`, `"light"`) |
| `image_backend` | `str` | `"auto"` | RGB image decoding backend (`"auto"` -> `"opencv"`, `"pil"`, or `"opencv"`; inherits `transform_config.image_backend`). Masks always decode via PIL to preserve palette IDs (e.g. Pascal VOC) |
| `custom_train_transforms` | `Any` | `None` | Custom training transforms (overrides preset) |
| `custom_val_transforms` | `Any` | `None` | Custom validation transforms |
| `class_mapping` | `dict \| None` | `None` | Mapping from dataset class IDs to contiguous IDs |
| `ignore_index` | `int` | `255` | Index for ignored pixels (propagated to `PadIfNeeded`/`Affine` `fill_mask`) |
| `transform_config` | `TransformConfig \| None` | `None` | Unified transform configuration (auto-routes to Albumentations without eval center-cropping) |
| `backbone` | `str \| nn.Module \| None` | `None` | Backbone for model-specific normalization |
| `train_csv` | `str \| Path \| None` | `None` | Path to training CSV file (`format="csv"`) |
| `val_csv` | `str \| Path \| None` | `None` | Path to validation CSV file (`format="csv"`) |
| `test_csv` | `str \| Path \| None` | `None` | Path to test CSV file (`format="csv"`) |

### InstanceSegmentationDataModule Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str \| Path` | `"."` | Root directory of COCO dataset |
| `image_size` | `int \| tuple[int, int]` | `640` | Target image size: square `int` or `(height, width)` tuple |
| `batch_size` | `int` | `4` | Batch size |
| `num_workers` | `int` | `min(os.cpu_count() or 4, 4)` | Number of dataloader workers |
| `augmentation_preset` | `str` | `"default"` | Augmentation strength (`"default"`, `"strong"`, `"light"`) |
| `image_backend` | `str` | `"auto"` | RGB image decoding backend (`"auto"` -> `"opencv"`, `"pil"`, or `"opencv"`; inherits `transform_config.image_backend`) |
| `custom_train_transforms` | `Any` | `None` | Custom training transforms (overrides preset; masks stay synchronized with bboxes after cropping/filtering) |
| `custom_val_transforms` | `Any` | `None` | Custom validation transforms |
| `min_keypoints` | `int` | `0` | Minimum keypoints for valid instance |
| `min_area` | `float` | `0.0` | Minimum area for valid instance |
| `transform_config` | `TransformConfig \| None` | `None` | Unified transform configuration (auto-routes to Albumentations without eval center-cropping) |
| `backbone` | `str \| nn.Module \| None` | `None` | Backbone for model-specific normalization |
| `train_csv` | `str \| Path \| None` | `None` | Path to training CSV file (CSV mode) |
| `val_csv` | `str \| Path \| None` | `None` | Path to validation CSV file (inherits `class_to_idx` from `train_csv`) |
| `test_csv` | `str \| Path \| None` | `None` | Path to test CSV file (inherits `class_to_idx` from `train_csv`) |

## Examples

### Basic Semantic Segmentation

```python
from autotimm import SemanticSegmentor, SegmentationDataModule, MetricConfig

# Setup data
data = SegmentationDataModule(
    data_dir="./data",
    format="png",
    image_size=512,
    batch_size=8,
)

# Create model
model = SemanticSegmentor(
    backbone="resnet50",
    num_classes=21,
    head_type="deeplabv3plus",
    loss_fn="combined",
    ce_weight=1.0,
    dice_weight=1.0,
    metrics="default",  # mIoU (JaccardIndex) on val/test
)

# Inspect summary and predict directly on an image path / PIL Image / ndarray / tensor
print(model.summary(input_size=512)["formatted"])
mask = model.predict("scene.jpg")  # [1, H, W] class indices
```

### Instance Segmentation

```python
from autotimm import InstanceSegmentor, InstanceSegmentationDataModule, MetricConfig

# Setup data
data = InstanceSegmentationDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=4,
)

# Create model
model = InstanceSegmentor(
    backbone="resnet50",
    num_classes=80,
    mask_loss_weight=1.0,
    mask_size=28,
    roi_pool_size=14,
    metrics=[
        MetricConfig(
            name="mask_mAP",
            backend="torchmetrics",
            metric_class="MeanAveragePrecision",
            params={"box_format": "xyxy", "iou_type": "segm"},
            stages=["val"],
            prog_bar=True,
        )
    ],
)
```

### Using Import Aliases

```python
from autotimm.task import SemanticSegmentor, InstanceSegmentor
from autotimm.loss import DiceLoss, CombinedSegmentationLoss, MaskLoss
from autotimm.head import DeepLabV3PlusHead, MaskHead
from autotimm.metric import MetricConfig

# Create model using aliases
model = SemanticSegmentor(
    backbone="resnet50",
    num_classes=19,
    head_type="deeplabv3plus",
    loss_fn="combined",
)

# Directly instantiate losses if needed
dice_loss = DiceLoss(num_classes=19, ignore_index=255)
combined_loss = CombinedSegmentationLoss(
    num_classes=19,
    ce_weight=1.0,
    dice_weight=1.0,
)
mask_loss = MaskLoss()
```

### Custom Loss Configuration

```python
from autotimm import SemanticSegmentor
from autotimm.loss import TverskyLoss

# Pass a custom loss instance directly via loss_fn
model = SemanticSegmentor(
    backbone="resnet50",
    num_classes=19,
    loss_fn=TverskyLoss(
        num_classes=19,
        alpha=0.3,  # Lower alpha emphasizes recall
        beta=0.7,   # Higher beta penalizes false negatives more
        ignore_index=255,
    ),
)
```

### Advanced Configuration

```python
from autotimm import SemanticSegmentor, LoggingConfig

# Model with enhanced logging
model = SemanticSegmentor(
    backbone="resnet50",
    num_classes=19,
    head_type="deeplabv3plus",
    loss_fn="combined",
    ce_weight=1.0,
    dice_weight=1.0,
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=True,
        log_weight_norm=True,
    ),
    freeze_backbone=False,  # Set True to freeze backbone
)
```

### With TransformConfig (Preprocessing)

Enable inference-time preprocessing with model-specific normalization:

```python
from autotimm import SemanticSegmentor, TransformConfig

model = SemanticSegmentor(
    backbone="resnet50",
    num_classes=19,
    head_type="deeplabv3plus",
    metrics=[...],
    transform_config=TransformConfig(image_size=512),  # Enable preprocess()
)

# Preprocess raw images for inference
from PIL import Image
image = Image.open("test.jpg")
tensor = model.preprocess(image)  # Returns preprocessed tensor

# Run inference
model.eval()
with torch.inference_mode():
    predictions = model(tensor)
```

### Shared Config for DataModule and Model

```python
from autotimm import SemanticSegmentor, SegmentationDataModule, TransformConfig

# Shared config ensures same preprocessing
config = TransformConfig(preset="default", image_size=512)
backbone_name = "resnet50"

# DataModule uses model's normalization
data = SegmentationDataModule(
    data_dir="./cityscapes",
    format="cityscapes",
    transform_config=config,
    backbone=backbone_name,
)

# Model uses same config for inference preprocessing
model = SemanticSegmentor(
    backbone=backbone_name,
    num_classes=19,
    metrics=[...],
    transform_config=config,
)
```

### Instance Segmentation with Preprocessing

```python
from autotimm import InstanceSegmentor, TransformConfig

model = InstanceSegmentor(
    backbone="resnet50",
    num_classes=80,
    metrics=[...],
    transform_config=TransformConfig(image_size=640),
)

# Get model's normalization config
config = model.get_data_config()
print(f"Mean: {config['mean']}")
print(f"Std: {config['std']}")
```

## See Also

- [Metrics, Optimizers & LR Schedulers](../user-guide/training/optimizers-schedulers-metrics.md)
- [Fine-Tuning & Training Vision Transformers](../user-guide/guides/transformer-training.md)
- [Semantic Segmentation Examples](../examples/tasks/semantic-segmentation.md)
- [Instance Segmentation Examples](../examples/tasks/instance-segmentation.md)
- [Training Guide](../user-guide/training/training.md)
- [Metrics Guide](../user-guide/evaluation/metrics.md)
