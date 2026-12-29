---
description: Runnable AutoTimm examples for custom dataset pipelines and advanced data augmentation with HuggingFace Hub vision models.
---

# Custom Datasets & Advanced Augmentation

**Script:** [`examples/data_training/hf_custom_data.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/hf_custom_data.py)

Modern AutoTimm data pipelines paired with Hugging Face Hub backbones (`hf-hub:timm/...` or shorthand `timm/...`) covering custom folders, native CSV loading, `TransformConfig` presets, class-imbalanced sampling, multi-label classification, and dataset quality validation.

:material-book-open: **See also**: [Data Loading Guide](../../user-guide/data-loading/index.md) and [Transforms Guide](../../user-guide/data-loading/transforms.md).

## Custom Folder Dataset (`TransformConfig` + `image_backend`)

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    TransformConfig,
)

backbone = "hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k"

transform_config = TransformConfig(
    preset="strong",
    backend="albumentations",
    image_backend="auto",  # Options: "auto", "pil", "opencv"
    image_size=224,
    use_timm_config=True,
)

data = ImageDataModule(
    data_dir="/path/to/dataset",  # Expects train/<class>/ and val/<class>/
    batch_size=32,
    num_workers=4,
    transform_config=transform_config,
    backbone=backbone,
)
data.setup("fit")

model = ImageClassifier(
    backbone=backbone,
    num_classes=data.num_classes,
    metrics="default",  # Logs val/accuracy and val/f1 automatically
    transform_config=transform_config,
    compile_model="auto",
)
print(model.summary()["formatted"])

AutoTrainer(max_epochs=10, precision="bf16-mixed").fit(model, datamodule=data)

# Direct raw-image inference
probs = model.predict("/path/to/test.jpg", return_probs=True)
```

---

## Native CSV Loading

Load directly from CSV manifests (`image_path,label`) without writing a custom `Dataset` class:

```python
from autotimm import AutoTrainer, ImageClassifier, ImageDataModule

data = ImageDataModule(
    train_csv="train.csv",
    val_csv="val.csv",
    image_dir="./images",
    image_size=224,
    batch_size=32,
    num_workers=4,
    image_backend="auto",
)
data.setup("fit")

model = ImageClassifier(
    backbone="hf-hub:timm/resnet50.a1_in1k",
    num_classes=data.num_classes,
    metrics="default",
    compile_model="auto",
)
AutoTrainer(max_epochs=10).fit(model, datamodule=data)
```

---

## Built-In Augmentation Presets & MixUp

Configure torchvision (`"default"`, `"light"`, `"autoaugment"`, `"randaugment"`, `"trivialaugment"`) or Albumentations (`"default"`, `"light"`, `"strong"`) presets via `TransformConfig`, and enable MixUp + label smoothing directly on `ImageClassifier`:

```python
from autotimm import ImageClassifier, ImageDataModule, TransformConfig

# Torchvision RandAugment preset
tv_config = TransformConfig(
    backend="torchvision",
    preset="randaugment",
    randaugment_num_ops=2,
    randaugment_magnitude=9,
    image_size=224,
)

# Albumentations strong preset with OpenCV decoding
albu_config = TransformConfig(
    backend="albumentations",
    preset="strong",
    image_backend="opencv",
    image_size=224,
)

data = ImageDataModule(
    data_dir="/path/to/dataset",
    transform_config=albu_config,
    backbone="hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k",
)

model = ImageClassifier(
    backbone="hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k",
    num_classes=10,
    metrics="default",
    mixup_alpha=0.2,
    label_smoothing=0.1,
    compile_model="auto",
)
```

---

## Handling Imbalanced Datasets

Enable `balanced_sampling=True` (backed by `WeightedRandomSampler`) and monitor macro F1 + confusion matrices:

```python
from autotimm import AutoTrainer, ImageClassifier, ImageDataModule, LoggingConfig

data = ImageDataModule(
    data_dir="/path/to/imbalanced_dataset",
    image_size=224,
    batch_size=32,
    balanced_sampling=True,
)
data.setup("fit")
print(data.summary())

model = ImageClassifier(
    backbone="hf-hub:timm/resnet50.a1_in1k",
    num_classes=data.num_classes,
    metrics="default",
    logging_config=LoggingConfig(
        log_learning_rate=False,
        log_gradient_norm=False,
        log_confusion_matrix=True,
    ),
    compile_model="auto",
)

AutoTrainer(
    max_epochs=20,
    checkpoint_monitor="val/f1",
    checkpoint_mode="max",
).fit(model, datamodule=data)
```

---

## Native Multi-Label Classification

Use `MultiLabelImageDataModule` and `ImageClassifier(..., multi_label=True, metrics="default")`:

```python
from autotimm import AutoTrainer, ImageClassifier, MultiLabelImageDataModule

# CSV format: image_path,cat,dog,outdoor,indoor
data = MultiLabelImageDataModule(
    train_csv="train.csv",
    val_csv="val.csv",
    image_dir="./images",
    image_size=224,
    batch_size=32,
    image_backend="auto",
)
data.setup("fit")

model = ImageClassifier(
    backbone="hf-hub:timm/convnext_tiny.fb_in1k",
    num_classes=len(data.label_names),
    multi_label=True,  # BCEWithLogitsLoss + sigmoid predictions
    threshold=0.5,
    metrics="default",  # Auto-configures MultilabelAccuracy + MultilabelF1Score
    compile_model="auto",
)
AutoTrainer(max_epochs=10).fit(model, datamodule=data)
```

---

## Dataset Quality Validation

The script also provides `validate_dataset(data_dir)` to catch corrupted images, exact MD5 duplicates, unexpected image dimensions, and grayscale images mixed into an RGB dataset before training.

## Run the Example

```bash
python examples/data_training/hf_custom_data.py
```

## Related Examples

- [CSV Data Loading](csv-data-loading.md)
- [HuggingFace Hub Models](../integration/huggingface-hub.md)
- [Transfer Learning](../integration/hf_transfer_learning.md)
- [Hyperparameter Tuning](hf_hyperparameter_tuning.md)
