---
description: Runnable AutoTimm examples for loading classification, multi-label, detection, and segmentation datasets directly from CSV files.
---

# CSV Data Loading Examples

Runnable examples for loading classification, object detection, semantic segmentation, and instance segmentation datasets directly from CSV files with `image_backend`, rectangular `image_size=(height, width)`, `metrics="default"`, `compile_model="auto"`, and raw-image `model.predict()`.

## CSV Classification

**Script:** [`examples/data_training/csv_classification.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/csv_classification.py)

Train a classifier from CSV (`image_path,label`) with automatic class discovery and optional `balanced_sampling=True`:

```python
from autotimm import AutoTrainer, ImageClassifier, ImageDataModule

data = ImageDataModule(
    train_csv="train.csv",
    val_csv="val.csv",
    image_dir="./images",
    image_size=224,
    batch_size=32,
    image_backend="auto",  # Options: "auto", "pil", "opencv"
    balanced_sampling=True,
)
data.setup("fit")

model = ImageClassifier(
    backbone="resnet18",
    num_classes=data.num_classes,
    metrics="default",  # Accuracy + macro F1
    lr=1e-3,
    scheduler="cosine",
    compile_model="auto",
)
print(model.summary()["formatted"])

AutoTrainer(max_epochs=10, accelerator="auto").fit(model, datamodule=data)

# Direct raw-image inference from a file path
probs = model.predict("./images/sample.jpg", return_probs=True)
print("Predicted class:", data.class_names[int(probs.argmax(dim=-1).item())])
```

---

## CSV Object Detection

**Script:** [`examples/data_training/csv_detection.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/csv_detection.py)

Train an object detector from CSV (`image_path,x_min,y_min,x_max,y_max,label`, one row per box) with rectangular `image_size=(384, 512)` and OpenCV decoding:

```python
from autotimm import AutoTrainer, DetectionDataModule, ObjectDetector

data = DetectionDataModule(
    train_csv="train_annotations.csv",
    val_csv="val_annotations.csv",
    image_dir="./images",
    image_size=(384, 512),  # Accepts int or rectangular (height, width)
    batch_size=16,
    image_backend="opencv",  # Options: "auto", "pil", "opencv"
)
data.setup("fit")

model = ObjectDetector(
    backbone="resnet18",  # Also supports 4-stage backbones like "convnext_tiny"
    num_classes=data.num_classes,
    metrics="default",  # Automatically logs val/map, val/map_50, ...
    lr=1e-4,
    compile_model="auto",
)
print(model.summary(input_size=(384, 512))["formatted"])

AutoTrainer(max_epochs=12, gradient_clip_val=1.0).fit(model, datamodule=data)

detections = model.predict("./images/val_0000.jpg")
print(f"Detected {len(detections[0]['boxes'])} boxes")
```

---

## CSV Semantic Segmentation

**Script:** [`examples/data_training/csv_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/csv_segmentation.py)

Train a semantic segmentor from CSV (`image_path,mask_path`) with `loss_fn="combined"` and rectangular `image_size`:

```python
from autotimm import AutoTrainer, SegmentationDataModule, SemanticSegmentor

data = SegmentationDataModule(
    data_dir="./data",
    format="csv",
    train_csv="train_seg.csv",
    val_csv="val_seg.csv",
    image_size=(384, 512),  # Accepts int or rectangular (height, width)
    batch_size=8,
    image_backend="pil",  # Options: "auto", "pil", "opencv"
)

model = SemanticSegmentor(
    backbone="resnet18",
    num_classes=21,
    head_type="deeplabv3plus",
    loss_fn="combined",
    metrics="default",  # Logs val/iou, test/iou
    lr=1e-4,
    compile_model="auto",
)
print(model.summary(input_size=(384, 512))["formatted"])

AutoTrainer(
    max_epochs=50,
    checkpoint_monitor="val/iou",
    checkpoint_mode="max",
).fit(model, datamodule=data)

pred_mask = model.predict("./data/images/val_0000.jpg")
print("Predicted mask shape:", tuple(pred_mask.shape))
```

---

## CSV Instance Segmentation

**Script:** [`examples/data_training/csv_instance_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/csv_instance_segmentation.py)

Train an instance segmentor from CSV (`image_path,x_min,y_min,x_max,y_max,label,mask_path`) with per-instance binary PNG masks — **no `pycocotools` required**:

```python
from autotimm import (
    AutoTrainer,
    InstanceSegmentationDataModule,
    InstanceSegmentor,
)

data = InstanceSegmentationDataModule(
    train_csv="train_instances.csv",
    val_csv="val_instances.csv",
    image_dir="./data",
    image_size=(384, 512),  # Accepts int or rectangular (height, width)
    batch_size=4,
    image_backend="auto",  # Options: "auto", "pil", "opencv"
)

model = InstanceSegmentor(
    backbone="resnet18",  # Also supports 4-stage backbones like "convnext_tiny"
    num_classes=10,
    metrics="default",  # Logs val/mask_mAP_map
    lr=1e-4,
    compile_model="auto",
)
print(model.summary(input_size=(384, 512))["formatted"])

AutoTrainer(max_epochs=24).fit(model, datamodule=data)

preds = model.predict("./data/images/val_0000.jpg")
print(f"Predicted {len(preds[0]['boxes'])} instances")
```

---

## Running Examples

```bash
python examples/data_training/csv_classification.py
python examples/data_training/csv_detection.py
python examples/data_training/csv_segmentation.py
python examples/data_training/csv_instance_segmentation.py
```

**See Also:**

- [CSV Data Loading Guide](../../user-guide/data-loading/csv-data.md) - Full CSV data documentation
- [CLI CSV Classification Config](cli.md#csv-classification) - Train from CSV via YAML config
- [Data Handling Examples](data-handling.md) - Folder-based and augmentation examples
