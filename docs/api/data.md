---
description: 'API reference for AutoTimm ImageDataModule: load built-in, folder-based, or CSV image classification datasets with transforms.'
---

# ImageDataModule

Lightning data module for image classification datasets.

## Overview

`ImageDataModule` is a PyTorch Lightning data module that supports:

- Built-in torchvision datasets (`CIFAR10`, `CIFAR100`, `MNIST`, `FashionMNIST` — grayscale datasets automatically convert to 3-channel RGB for default torchvision and albumentations pipelines)
- Custom ImageFolder and CSV datasets (with automatic `class_to_idx` propagation across `train_csv` / `val_csv` / `test_csv`)
- Torchvision and albumentations transform backends
- Explicit `image_backend` selection (`"auto"`, `"pil"`, or `"opencv"`) independent of `transform_backend`
- Square `int` and rectangular `(height, width)` `image_size`
- Consistent `setup(stage="fit")`, `setup(stage="validate")`, `setup(stage="test")`, and `setup(stage=None)`
- Automatic validation splits and balanced sampling for imbalanced datasets

## API Reference

::: autotimm.ImageDataModule
    options:
      show_source: true
      members:
        - __init__
        - prepare_data
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader
## Usage Examples

### Built-in Dataset

```python
from autotimm import ImageDataModule

data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=64,
)
```

### Custom Folder Dataset

```python
data = ImageDataModule(
    data_dir="./my_dataset",
    image_size=384,
    batch_size=32,
)
data.setup("fit")
print(f"Classes: {data.num_classes}")
print(f"Class names: {data.class_names}")
```

### With Explicit `image_backend` & Rectangular `image_size`

```python
# Decode with OpenCV while using torchvision transforms + rectangular (H, W) size
data = ImageDataModule(
    data_dir="./my_dataset",
    image_size=(384, 512),
    transform_backend="torchvision",
    image_backend="opencv",
)

# Decode with PIL while using Albumentations transforms
data = ImageDataModule(
    data_dir="./my_dataset",
    transform_backend="albumentations",
    image_backend="pil",
    augmentation_preset="strong",
)
```

### With Albumentations

```python
data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    transform_backend="albumentations",
    augmentation_preset="strong",
)
```

### With Augmentation Preset

```python
data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    augmentation_preset="randaugment",
)
```

### With Custom Transforms

```python
from torchvision import transforms

custom_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandAugment(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

data = ImageDataModule(
    data_dir="./dataset",
    train_transforms=custom_train,
)
```

### With Balanced Sampling

```python
data = ImageDataModule(
    data_dir="./imbalanced_dataset",
    balanced_sampling=True,
)
```

### Performance Optimization

```python
data = ImageDataModule(
    data_dir="./dataset",
    batch_size=64,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
)
```

### With TransformConfig (Model-Specific Normalization)

Use `TransformConfig` with a backbone to get model-specific normalization:

```python
from autotimm import ImageDataModule, TransformConfig

# Create shared config
config = TransformConfig(
    preset="randaugment",
    image_size=384,
    use_timm_config=True,  # Use model's pretrained mean/std
)

data = ImageDataModule(
    data_dir="./dataset",
    transform_config=config,
    backbone="efficientnet_b4",  # Required for model-specific normalization
)
```

### Shared Config Between Model and Data

```python
from autotimm import ImageClassifier, ImageDataModule, TransformConfig, MetricConfig

# Shared config ensures same preprocessing
config = TransformConfig(preset="randaugment", image_size=384)
backbone_name = "efficientnet_b4"

# DataModule uses model's normalization
data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    transform_config=config,
    backbone=backbone_name,
)
data.setup("fit")

# Model uses same config for inference preprocessing
metrics = [MetricConfig(
    name="accuracy",
    backend="torchmetrics",
    metric_class="Accuracy",
    params={"task": "multiclass"},
    stages=["val"],
)]

model = ImageClassifier(
    backbone=backbone_name,
    num_classes=data.num_classes,
    metrics=metrics,
    transform_config=config,
)
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str \| Path` | `"./data"` | Root directory |
| `dataset_name` | `str \| None` | `None` | Built-in dataset name (`CIFAR10`, `CIFAR100`, `MNIST`, `FashionMNIST`) |
| `train_csv` | `str \| Path \| None` | `None` | Path to training CSV file (CSV mode) |
| `val_csv` | `str \| Path \| None` | `None` | Path to validation CSV file (inherits `class_to_idx` from `train_csv`) |
| `test_csv` | `str \| Path \| None` | `None` | Path to test CSV file (inherits `class_to_idx` from `train_csv`) |
| `image_dir` | `str \| Path \| None` | `None` | Root directory for CSV image paths (defaults to parent of `train_csv`) |
| `image_column` | `str \| None` | `None` | CSV column name for image paths |
| `label_column` | `str \| None` | `None` | CSV column name for class labels |
| `image_size` | `int \| tuple[int, int]` | `224` | Target image size: square `int` or `(height, width)` tuple |
| `batch_size` | `int` | `32` | Batch size |
| `num_workers` | `int` | `min(os.cpu_count() or 4, 4)` | Data loading workers |
| `val_split` | `float` | `0.1` | Validation split fraction |
| `train_transforms` | `Callable \| None` | `None` | Custom train transforms |
| `eval_transforms` | `Callable \| None` | `None` | Custom eval transforms |
| `augmentation_preset` | `str \| None` | `None` | Preset name |
| `transform_backend` | `str` | `"torchvision"` | `"torchvision"` or `"albumentations"` (synchronized with `transform_config.backend` when `transform_config` + `backbone` are provided) |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (`"pil"` for torchvision, `"opencv"` for albumentations; inherits `transform_config.image_backend` when `transform_config` is set), `"pil"`, or `"opencv"` |
| `transform_config` | `TransformConfig \| None` | `None` | Unified transform configuration |
| `backbone` | `str \| nn.Module \| None` | `None` | Backbone for model-specific normalization |
| `pin_memory` | `bool` | `True` | Pin memory for GPU |
| `persistent_workers` | `bool` | `False` | Keep workers alive |
| `prefetch_factor` | `int \| None` | `None` | Prefetch batches |
| `balanced_sampling` | `bool` | `False` | Weighted sampling |

## Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `num_classes` | `int \| None` | Number of classes (after setup) |
| `class_names` | `list[str] \| None` | Class names (after setup) |
| `train_dataset` | `Dataset \| None` | Training dataset (after setup) |
| `val_dataset` | `Dataset \| None` | Validation dataset (after setup) |
| `test_dataset` | `Dataset \| None` | Test dataset (after setup) |

## Built-in Datasets

| Name | Classes | Image Size |
|------|---------|------------|
| `CIFAR10` | 10 | 32x32 |
| `CIFAR100` | 100 | 32x32 |
| `MNIST` | 10 | 28x28 |
| `FashionMNIST` | 10 | 28x28 |

## Augmentation Presets

### Torchvision

| Preset | Description |
|--------|-------------|
| `default` | RandomResizedCrop, HorizontalFlip, ColorJitter |
| `autoaugment` | AutoAugment (ImageNet policy) |
| `randaugment` | RandAugment (2 ops, magnitude 9) |
| `trivialaugment` | TrivialAugmentWide |

### Albumentations

| Preset | Description |
|--------|-------------|
| `default` | RandomResizedCrop, HorizontalFlip, ColorJitter |
| `strong` | Affine, blur/noise, ColorJitter, CoarseDropout |

## Folder Structure

```
dataset/
├── train/
│   ├── class_a/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── class_b/
│       └── img3.jpg
├── val/           # Optional (uses val_split if missing)
│   ├── class_a/
│   │   └── img4.jpg
│   └── class_b/
│       └── img5.jpg
└── test/          # Optional
    ├── class_a/
    │   └── img6.jpg
    └── class_b/
        └── img7.jpg
```

## CSV Data Loading

For CSV-based data loading, `ImageDataModule` supports `train_csv`, `val_csv`, and `test_csv` parameters for single-label classification.

For multi-label classification from CSV files, see [MultiLabelImageDataModule](multilabel_data.md).

For direct CSV dataset usage (without DataModules), see the [CSV Data Loading API](csv_data.md) documentation.

### CSV Classification Example

```python
from autotimm import ImageDataModule

data = ImageDataModule(
    train_csv="train.csv",
    val_csv="val.csv",
    image_dir="./images",
    image_size=224,
    batch_size=32,
)
```

**CSV Format:**
```csv
image_path,label
img001.jpg,cat
img002.jpg,dog
```

See [CSV Data API](csv_data.md#csvimagedataset) for detailed CSV format specification.

## Image I/O & Size Helpers (`autotimm.data`)

`autotimm.data` also exports shared image loading and size validation helpers used across all datasets and DataModules:

| Symbol | Signature / Value | Description |
|--------|-------------------|-------------|
| `VALID_IMAGE_BACKENDS` | `("auto", "pil", "opencv")` | Supported `image_backend` values |
| `validate_image_backend` | `(image_backend: str) -> str` | Validate and normalize an `image_backend` string |
| `resolve_image_backend` | `(image_backend: str, transform_backend: str = "torchvision") -> str` | Resolve `"auto"` to `"pil"` or `"opencv"` |
| `load_image` | `(path: str \| Path, backend: str = "pil", as_numpy: bool = False)` | Decode an RGB image via PIL or OpenCV as a `PIL.Image` or `(H, W, 3)` `np.ndarray` |
| `normalize_image_size` | `(image_size: int \| tuple[int, int]) -> tuple[int, int]` | Validate and normalize an `int` or `(H, W)` tuple |

## See Also

- [CSV Data Loading API](csv_data.md) - Complete CSV dataset reference
- [MultiLabelImageDataModule](multilabel_data.md) - Multi-label classification from CSV
- [TransformConfig](transforms.md) - Unified transform configuration
- [CSV Data Loading Guide](../user-guide/data-loading/csv-data.md) - Complete guide with examples
- [Image Classification Data Guide](../user-guide/data-loading/image-classification-data.md) - Data loading overview

