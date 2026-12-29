---
description: 'API reference for AutoTimm DetectionDataModule: load COCO and CSV object detection datasets with bounding box augmentations.'
---

# DetectionDataModule

Lightning data module for object detection datasets in COCO format.

## Overview

`DetectionDataModule` is a PyTorch Lightning data module for object detection that supports:

- COCO format and CSV format datasets (with automatic `class_to_idx` propagation across `train_csv` / `val_csv` / `test_csv`)
- Albumentations bbox-aware transform pipelines (with automatic routing from `TransformConfig` without center-cropping eval images)
- Explicit `image_backend` selection (`"auto"` -> `"opencv"`, `"pil"`, or `"opencv"`)
- Square `int` and rectangular `(height, width)` `image_size`
- Consistent `setup(stage="fit")`, `setup(stage="validate")`, `setup(stage="test")`, and `setup(stage=None)`
- Efficient collation for variable-sized objects per image and multi-worker prefetching

## API Reference

::: autotimm.DetectionDataModule
    options:
      show_source: true
      members:
        - __init__
        - prepare_data
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader
        - summary

## Usage Examples

### Basic COCO Dataset

```python
from autotimm import DetectionDataModule

data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=16,
)
```

### With Augmentation Preset

```python
data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=16,
    augmentation_preset="strong",  # Enhanced augmentation
)
```

### With Explicit `image_backend` & Rectangular `image_size`

```python
# Decode RGB images with PIL and resize/pad to rectangular (height, width)
data = DetectionDataModule(
    data_dir="./coco",
    image_size=(480, 640),
    batch_size=16,
    image_backend="pil",
    augmentation_preset="strong",
)
```

### With Custom Transforms

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

custom_train = A.Compose(
    [
        A.LongestMaxSize(max_size=640),
        A.PadIfNeeded(min_height=640, min_width=640, border_mode=0, fill=(114, 114, 114)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
        A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ToTensorV2(),
    ],
    bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
)

data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=16,
    train_transforms=custom_train,
)
```

### Performance Optimization

```python
data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=16,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
)
```

### With TransformConfig (Model-Specific Normalization)

Use `TransformConfig` with a backbone to get model-specific normalization:

```python
from autotimm import DetectionDataModule, TransformConfig

# Create shared config
config = TransformConfig(
    preset="default",
    image_size=640,
    use_timm_config=True,  # Use model's pretrained mean/std
)

data = DetectionDataModule(
    data_dir="./coco",
    transform_config=config,
    backbone="resnet50",  # Required for model-specific normalization
)
```

### Shared Config Between Model and Data

```python
from autotimm import ObjectDetector, DetectionDataModule, TransformConfig, MetricConfig

# Shared config ensures same preprocessing
config = TransformConfig(preset="default", image_size=640)
backbone_name = "resnet50"

# DataModule uses model's normalization
data = DetectionDataModule(
    data_dir="./coco",
    transform_config=config,
    backbone=backbone_name,
)
data.setup("fit")

# Model uses same config for inference preprocessing
metrics = [MetricConfig(
    name="mAP",
    backend="torchmetrics",
    metric_class="MeanAveragePrecision",
    params={"box_format": "xyxy"},
    stages=["val"],
)]

model = ObjectDetector(
    backbone=backbone_name,
    num_classes=data.num_classes,
    metrics=metrics,
    transform_config=config,
)
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str \| Path` | `"./coco"` | Root directory |
| `train_csv` | `str \| Path \| None` | `None` | Path to training CSV file (CSV mode) |
| `val_csv` | `str \| Path \| None` | `None` | Path to validation CSV file (inherits `class_to_idx` from `train_csv`) |
| `test_csv` | `str \| Path \| None` | `None` | Path to test CSV file (inherits `class_to_idx` from `train_csv`) |
| `image_dir` | `str \| Path \| None` | `None` | Root directory for CSV image paths |
| `image_size` | `int \| tuple[int, int]` | `640` | Target image size: square `int` or `(height, width)` tuple |
| `batch_size` | `int` | `16` | Batch size |
| `num_workers` | `int` | `min(os.cpu_count() or 4, 4)` | Data loading workers |
| `train_transforms` | `Callable \| None` | `None` | Custom Albumentations train transforms (with `bbox_params`) |
| `eval_transforms` | `Callable \| None` | `None` | Custom Albumentations eval transforms (with `bbox_params`) |
| `augmentation_preset` | `str` | `"default"` | Preset name (`"default"` or `"strong"`) |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (uses `"opencv"`, or inherits `transform_config.image_backend`), `"pil"`, or `"opencv"` |
| `transform_config` | `TransformConfig \| None` | `None` | Unified transform configuration (automatically routes detection tasks to Albumentations without eval center-cropping) |
| `backbone` | `str \| nn.Module \| None` | `None` | Backbone for model-specific normalization |
| `pin_memory` | `bool` | `True` | Pin memory for GPU |
| `persistent_workers` | `bool` | `False` | Keep workers alive |
| `prefetch_factor` | `int \| None` | `None` | Prefetch batches |
| `min_bbox_area` | `float` | `0.0` | Minimum bounding box area to include in training |
| `class_ids` | `list[int] \| None` | `None` | Optional list of COCO category IDs to filter |

## Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `num_classes` | `int \| None` | Number of object classes (after setup) |
| `class_names` | `list[str] \| None` | Class names (after setup) |
| `train_dataset` | `Dataset \| None` | Training dataset (after setup) |
| `val_dataset` | `Dataset \| None` | Validation dataset (after setup) |
| `test_dataset` | `Dataset \| None` | Test dataset (after setup) |

## COCO Format

The data directory should follow this structure:

```
coco/
├── annotations/
│   ├── instances_train2017.json
│   ├── instances_val2017.json
│   └── instances_test2017.json  # Optional
├── train2017/
│   ├── 000000000001.jpg
│   ├── 000000000002.jpg
│   └── ...
├── val2017/
│   ├── 000000000001.jpg
│   └── ...
└── test2017/          # Optional
    └── ...
```

### Annotation Format

COCO annotations should have this structure:

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "000000000001.jpg",
      "height": 480,
      "width": 640
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "area": 12345,
      "iscrowd": 0
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "person",
      "supercategory": "person"
    }
  ]
}
```

## Augmentation Presets

Detection transforms use Albumentations with `BboxParams`:

| Preset | Description |
|--------|-------------|
| `default` | `LongestMaxSize`, `PadIfNeeded`, `HorizontalFlip`, `ColorJitter`, `Normalize`, `ToTensorV2` |
| `strong` | `RandomResizedCrop`, `LongestMaxSize`, `PadIfNeeded`, `HorizontalFlip`, `Affine`, blur, `ColorJitter`, `Normalize`, `ToTensorV2` |

## Data Output

Each batch contains:

```python
batch = {
    "image": Tensor,      # Shape: (B, 3, H, W)
    "boxes": List[Tensor],   # List of (N, 4) tensors in [x1, y1, x2, y2] format
    "labels": List[Tensor],  # List of (N,) tensors with class indices
}
```

## See Also

- [CSV Data Loading API](csv_data.md#csvdetectiondataset) - CSV dataset for object detection
- [ObjectDetector](detection.md) - Object detection model
- [TransformConfig](transforms.md) - Unified transform configuration
- [Object Detection Data Guide](../user-guide/data-loading/object-detection-data.md) - Complete data loading guide
- [Object Detection Example](../examples/tasks/object-detection.md) - End-to-end detection example
