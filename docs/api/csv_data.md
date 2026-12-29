---
description: API reference for AutoTimm CSV data loading classes supporting classification, multi-label, object detection, and segmentation datasets.
---

# CSV Data Loading API

Complete API reference for CSV-based data loading across all tasks.

## Overview

AutoTimm provides CSV dataset classes for loading data from CSV files with custom annotations. Each task has a dedicated CSV dataset class:

| Dataset | Task | Description |
|---------|------|-------------|
| [CSVImageDataset](#csvimagedataset) | Classification | Single-label classification from CSV |
| [MultiLabelImageDataset](#multilabelimagedataset) | Multi-Label | Multi-label classification from CSV |
| [CSVDetectionDataset](#csvdetectiondataset) | Detection | Object detection with bounding boxes |
| [CSVInstanceDataset](#csvinstancedataset) | Instance Seg | Instance segmentation with masks |

**Note**: For DataModules that wrap these datasets, see:
- [ImageDataModule](data.md) - supports `train_csv`, `val_csv`, `test_csv` for classification
- [MultiLabelImageDataModule](multilabel_data.md) - CSV-only data module for multi-label
- [DetectionDataModule](detection_data.md) - supports CSV via format parameter
- [InstanceSegmentationDataModule](segmentation.md#instancesegmentationdatamodule) - supports CSV format

---

## CSVImageDataset

Dataset for single-label classification from CSV files.

### API Reference

::: autotimm.CSVImageDataset
    options:
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__
        - num_classes
        - classes
        - class_to_idx

### CSV Format

```csv
image_path,label
img001.jpg,cat
img002.jpg,dog
img003.jpg,cat
```

- **Column 1** (default): relative image path
- **Column 2** (default): class label (string)

Custom column names can be specified via `image_column` and `label_column` parameters.

### Usage Examples

#### Basic Usage

```python
from autotimm.data import CSVImageDataset
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

dataset = CSVImageDataset(
    csv_path="train.csv",
    image_dir="./images",
    transform=transform,
)

print(f"Classes: {dataset.classes}")
print(f"Num classes: {dataset.num_classes}")
```

#### With Albumentations

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
from autotimm.data import CSVImageDataset

transform = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
])

dataset = CSVImageDataset(
    csv_path="train.csv",
    image_dir="./images",
    transform=transform,
    use_albumentations=True,  # Uses OpenCV when image_backend="auto"
    image_backend="pil",      # Or explicitly decode RGB images with PIL
)

# Share class_to_idx with validation/test splits for consistent label indices
val_dataset = CSVImageDataset(
    csv_path="val.csv",
    image_dir="./images",
    transform=eval_transform,
    class_to_idx=dataset.class_to_idx,
    image_backend="pil",
)
```

#### Custom Column Names

```python
# CSV with custom headers:
# filepath,category,metadata
# data/img1.jpg,cat,outdoor
# data/img2.jpg,dog,indoor

dataset = CSVImageDataset(
    csv_path="custom.csv",
    image_dir="./",
    image_column="filepath",
    label_column="category",
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `csv_path` | `str \| Path` | Required | Path to CSV file |
| `image_dir` | `str \| Path` | `"."` | Root directory for resolving image paths |
| `image_column` | `str \| None` | `None` | Name of image path column (first column if None) |
| `label_column` | `str \| None` | `None` | Name of label column (second column if None) |
| `transform` | `Callable \| None` | `None` | Image transforms |
| `use_albumentations` | `bool` | `False` | Pass RGB numpy arrays to an Albumentations transform |
| `class_to_idx` | `dict[str, int] \| None` | `None` | Optional fixed class-to-index mapping (ensures consistent label indices across train/val/test CSVs) |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (`"opencv"` if `use_albumentations=True`, else `"pil"`), `"pil"`, or `"opencv"` |

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `classes` | `list[str]` | Sorted list of unique class names |
| `class_to_idx` | `dict[str, int]` | Mapping from class name to index |
| `num_classes` | `int` | Number of classes |
| `samples` | `list[tuple[str, int]]` | List of (image_path, class_idx) tuples |

---

## MultiLabelImageDataset

Dataset for multi-label classification from CSV files with binary label columns.

### API Reference

::: autotimm.MultiLabelImageDataset
    options:
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__
        - num_labels
        - label_names

### CSV Format

```csv
image_path,cat,dog,outdoor,indoor
img1.jpg,1,0,1,0
img2.jpg,0,1,0,1
img3.jpg,1,1,1,0
```

- **Column 1** (default): relative image path
- **Remaining columns**: binary label indicators (0 or 1)

### Usage Examples

#### Basic Usage

```python
from autotimm.data import MultiLabelImageDataset
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

dataset = MultiLabelImageDataset(
    csv_path="train.csv",
    image_dir="./images",
    transform=transform,
)

print(f"Labels: {dataset.label_names}")
print(f"Num labels: {dataset.num_labels}")
```

#### With Explicit Label Columns

```python
dataset = MultiLabelImageDataset(
    csv_path="train.csv",
    image_dir="./images",
    label_columns=["cat", "dog", "bird"],  # Only use these labels
    image_column="filepath",
)
```

#### With Albumentations

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
])

dataset = MultiLabelImageDataset(
    csv_path="train.csv",
    image_dir="./images",
    transform=transform,
    use_albumentations=True,
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `csv_path` | `str \| Path` | Required | Path to CSV file |
| `image_dir` | `str \| Path` | `"."` | Root directory for resolving image paths |
| `label_columns` | `list[str] \| None` | `None` | List of label column names (auto-detected if None) |
| `image_column` | `str \| None` | `None` | Name of image path column (first column if None) |
| `transform` | `Callable \| None` | `None` | Image transforms |
| `use_albumentations` | `bool` | `False` | Pass RGB numpy arrays to an Albumentations transform |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (`"opencv"` if `use_albumentations=True`, else `"pil"`), `"pil"`, or `"opencv"` |

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `label_names` | `list[str]` | List of label column names |
| `num_labels` | `int` | Number of labels |
| `samples` | `list[tuple[str, list[int]]]` | List of (image_path, labels) tuples |

---

## CSVDetectionDataset

Dataset for object detection from CSV files with bounding box annotations.

### API Reference

::: autotimm.CSVDetectionDataset
    options:
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__
        - num_classes
        - classes
        - class_to_idx

### CSV Format

```csv
image_path,x_min,y_min,x_max,y_max,label
img1.jpg,10,20,100,150,car
img1.jpg,50,60,200,180,person
img2.jpg,30,40,120,200,car
```

- **image_path**: relative path to image (multiple rows per image allowed)
- **x_min, y_min, x_max, y_max**: bounding box coordinates in pixel `xyxy` format
- **label**: class name

### Usage Examples

#### Basic Usage

```python
from autotimm.data import CSVDetectionDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.Resize(640, 640),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]))

dataset = CSVDetectionDataset(
    csv_path="train_annotations.csv",
    image_dir="./images",
    transform=transform,
    image_backend="pil",  # "auto" (opencv), "pil", or "opencv"
)

# Share class_to_idx with validation/test splits
val_dataset = CSVDetectionDataset(
    csv_path="val_annotations.csv",
    image_dir="./images",
    transform=transform,
    class_to_idx=dataset.class_to_idx,
    image_backend="pil",
)

print(f"Classes: {dataset.class_names}")
print(f"Num images: {len(dataset)}")

# Sample output
sample = dataset[0]
print(f"Boxes: {sample['boxes'].shape}")  # [N, 4]
print(f"Labels: {sample['labels'].shape}")  # [N]
```

#### Custom Column Names

```python
# CSV with custom headers:
# filepath,xmin,ymin,xmax,ymax,category
# data/img1.jpg,10,20,100,150,car

dataset = CSVDetectionDataset(
    csv_path="annotations.csv",
    image_dir="./",
    image_column="filepath",
    bbox_columns=["xmin", "ymin", "xmax", "ymax"],
    label_column="category",
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `csv_path` | `str \| Path` | Required | Path to CSV file with annotations |
| `image_dir` | `str \| Path` | `"."` | Directory containing images |
| `image_column` | `str` | `"image_path"` | Name of image path column |
| `bbox_columns` | `list[str] \| None` | `["x_min", "y_min", "x_max", "y_max"]` | Names of bbox coordinate columns (`xyxy` pixel format) |
| `label_column` | `str` | `"label"` | Name of label column |
| `transform` | `Callable \| None` | `None` | Albumentations transform with `bbox_params` (auto-adapts to `coco`, `pascal_voc`, `yolo`, or `albumentations` format) |
| `min_bbox_area` | `float` | `0.0` | Minimum bounding box area to include |
| `class_to_idx` | `dict[str, int] \| None` | `None` | Optional fixed class-to-index mapping for split consistency |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (uses `"opencv"`), `"pil"`, or `"opencv"` |

### Return Format

Returns a dictionary with:

| Key | Type | Description |
|-----|------|-------------|
| `image` | `Tensor [C, H, W]` | Transformed image |
| `boxes` | `Tensor [N, 4]` | Bounding boxes in `(x1, y1, x2, y2)` format |
| `labels` | `Tensor [N]` | Class indices |
| `image_id` | `int` | Image index |
| `orig_size` | `Tensor [2]` | Original image size `(H, W)` |

---

## CSVInstanceDataset

Dataset for instance segmentation from CSV files with mask annotations.

### API Reference

::: autotimm.CSVInstanceDataset
    options:
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__
        - num_classes
        - classes
        - class_to_idx

### CSV Format

```csv
image_path,x_min,y_min,x_max,y_max,label,mask_path
img1.jpg,10,20,100,150,car,masks/img1_inst1.png
img1.jpg,50,60,200,180,person,masks/img1_inst2.png
img2.jpg,30,40,120,200,car,masks/img2_inst1.png
```

- **image_path**: relative path to image (resolved against `image_dir`)
- **x_min, y_min, x_max, y_max**: bounding box coordinates in pixel `xyxy` format
- **label**: class name
- **mask_path**: relative path to binary instance mask PNG (resolved against `image_dir`)

### Usage Examples

#### Basic Usage

```python
from autotimm.data import CSVInstanceDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.Resize(640, 640),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3))

dataset = CSVInstanceDataset(
    csv_path="train_annotations.csv",
    image_dir="./data",
    transform=transform,
    image_backend="pil",  # "auto" (opencv), "pil", or "opencv"
)

# Share class_to_idx with validation/test splits
val_dataset = CSVInstanceDataset(
    csv_path="val_annotations.csv",
    image_dir="./data",
    transform=transform,
    class_to_idx=dataset.class_to_idx,
    image_backend="pil",
)

print(f"Classes: {dataset.class_names}")
print(f"Num images: {len(dataset)}")

# Sample output (masks stay synchronized with surviving bboxes after cropping/filtering)
sample = dataset[0]
print(f"Boxes: {sample['boxes'].shape}")  # [N, 4]
print(f"Labels: {sample['labels'].shape}")  # [N]
print(f"Masks: {sample['masks'].shape}")  # [N, H, W]
```

#### Custom Column Names

```python
dataset = CSVInstanceDataset(
    csv_path="annotations.csv",
    image_dir="./data",
    image_column="filepath",
    mask_column="mask_filepath",
    bbox_columns=["xmin", "ymin", "xmax", "ymax"],
    label_column="category",
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `csv_path` | `str \| Path` | Required | Path to CSV file with annotations |
| `image_dir` | `str \| Path` | `"."` | Root directory containing images and masks |
| `image_column` | `str` | `"image_path"` | Name of image path column |
| `bbox_columns` | `list[str] \| None` | `["x_min", "y_min", "x_max", "y_max"]` | Names of bbox coordinate columns (`xyxy` pixel format) |
| `label_column` | `str` | `"label"` | Name of label column |
| `mask_column` | `str` | `"mask_path"` | Name of mask path column |
| `transform` | `Callable \| None` | `None` | Albumentations transform with `bbox_params` (`format="pascal_voc"`, `label_fields=["labels"]`) |
| `class_to_idx` | `dict[str, int] \| None` | `None` | Optional fixed class-to-index mapping for split consistency |
| `image_backend` | `str` | `"auto"` | Image decoding backend: `"auto"` (uses `"opencv"`), `"pil"`, or `"opencv"` |

### Return Format

Returns a dictionary with:

| Key | Type | Description |
|-----|------|-------------|
| `image` | `Tensor [C, H, W]` | Transformed image |
| `boxes` | `Tensor [N, 4]` | Bounding boxes in `(x1, y1, x2, y2)` format |
| `labels` | `Tensor [N]` | Class indices |
| `masks` | `Tensor [N, H, W]` | Binary instance masks |
| `image_id` | `int` | Image index |
| `orig_size` | `Tensor [2]` | Original image size `(H, W)` |

---

## Best Practices

### 1. Image Paths

Use relative paths in CSV files:

```csv
# Good :material-check:
images/train/img001.jpg,cat

# Bad :material-close: (absolute paths break portability)
/home/user/data/images/train/img001.jpg,cat
```

### 2. CSV Validation

Validate your CSV before training:

```python
from autotimm.data import CSVImageDataset

try:
    dataset = CSVImageDataset(csv_path="train.csv", image_dir="./data")
    print(f"Loaded {len(dataset)} samples")
    print(f"Classes: {dataset.classes}")
except Exception as e:
    print(f"CSV validation error: {e}")
```

### 3. Transform Consistency

Use the same transform backend (torchvision vs albumentations) for both dataset and data module:

```python
# Consistent albumentations usage
from autotimm import ImageDataModule, TransformConfig

config = TransformConfig(preset="strong", backend="albumentations")
data = ImageDataModule(
    train_csv="train.csv",
    image_dir="./data",
    transform_config=config,
)
```

### 4. Performance

For large CSV files:

- Use `persistent_workers=True` in DataModule
- Increase `num_workers` based on available CPU cores
- Use `pin_memory=True` when training on GPU

```python
data = ImageDataModule(
    train_csv="large_train.csv",
    image_dir="./data",
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
)
```

---

## See Also

- [CSV Data Loading Guide](../user-guide/data-loading/csv-data.md) - Complete guide with examples
- [CSV Data Loading Examples](../examples/utilities/csv-data-loading.md) - Usage examples
- [ImageDataModule](data.md) - Classification data module
- [DetectionDataModule](detection_data.md) - Detection data module
- [MultiLabelImageDataModule](multilabel_data.md) - Multi-label data module
