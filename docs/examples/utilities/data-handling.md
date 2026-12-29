---
description: Runnable AutoTimm examples for dataset loading, TransformConfig, image_backend selection, rectangular image sizes, and class-balanced sampling.
---

# Data Handling Examples

Runnable examples for class-balanced sampling, unified transform configuration (`TransformConfig`), image decoding backends (`image_backend`), and rectangular image sizing.

## Balanced Sampling

**Script:** [`examples/data_training/balanced_sampling.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/balanced_sampling.py)

Handle class-imbalanced datasets automatically with `balanced_sampling=True` (uses `WeightedRandomSampler`), macro F1 monitoring, and confusion matrix logging:

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
)

data = ImageDataModule(
    data_dir="/path/to/imbalanced/dataset",
    image_size=224,
    batch_size=32,
    num_workers=4,
    image_backend="auto",  # Options: "auto", "pil", "opencv"
    balanced_sampling=True,  # Oversamples minority classes automatically
    persistent_workers=True,
)
data.setup("fit")
print(data.summary())

model = ImageClassifier(
    backbone="efficientnet_b0",
    num_classes=data.num_classes,
    metrics="default",  # Logs Accuracy + macro F1 (val/f1)
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=False,
        log_confusion_matrix=True,
    ),
    lr=1e-3,
    scheduler="cosine",
    label_smoothing=0.1,
    compile_model="auto",
)

trainer = AutoTrainer(
    max_epochs=30,
    logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"})],
    checkpoint_monitor="val/f1",
    checkpoint_mode="max",
)
trainer.fit(model, datamodule=data)
```

---

## Unified Transforms (`TransformConfig`) & `image_backend`

Configure torchvision or Albumentations pipelines, image decoding backends (`"auto"`, `"pil"`, `"opencv"`), and square or rectangular `image_size=(height, width)` through `TransformConfig`:

```python
from autotimm import ImageDataModule, TransformConfig

# Albumentations with OpenCV decoding (fast numpy pipeline)
albu_config = TransformConfig(
    backend="albumentations",
    preset="strong",  # Options: "default", "light", "strong"
    image_backend="opencv",  # "auto" selects opencv for albumentations, pil for torchvision
    image_size=(256, 320),  # Accepts int (e.g. 224) or rectangular (height, width)
    use_timm_config=True,
)

data = ImageDataModule(
    data_dir="./dataset",
    batch_size=32,
    num_workers=4,
    transform_config=albu_config,
    backbone="efficientnet_b3",
)
```

| `image_backend` | Behavior | Best For |
|-----------------|----------|----------|
| `"auto"` (default) | Uses OpenCV with `backend="albumentations"`, PIL with `backend="torchvision"` | Most workflows |
| `"pil"` | Decodes images with Pillow (`PIL.Image`) | Torchvision pipelines, grayscale/EXIF handling |
| `"opencv"` | Decodes directly to RGB NumPy arrays via OpenCV | High-throughput Albumentations pipelines |

---

## Custom Albumentations Pipeline

Pass custom Albumentations pipelines when built-in presets are not enough:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
from autotimm import ImageDataModule

custom_train = A.Compose([
    A.RandomResizedCrop(size=(224, 224)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.8),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

custom_val = A.Compose([
    A.Resize(height=256, width=256),
    A.CenterCrop(height=224, width=224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

data = ImageDataModule(
    data_dir="./dataset",
    transform_backend="albumentations",
    image_backend="opencv",
    train_transforms=custom_train,
    eval_transforms=custom_val,
)
```

---

> [!NOTE]
> **Deprecated Albumentations scripts:** `albumentations_cifar10.py` and `albumentations_custom_folder.py` have been moved to [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md). Use `TransformConfig(backend="albumentations", image_backend=...)` directly as shown in [`getting_started/classify_cifar10.py`](../tasks/classification.md#cifar-10-classification), [`getting_started/classify_custom_folder.py`](../tasks/classification.md#custom-folder-dataset), and [`data_training/preset_manager.py`](training-utilities.md#transform-backend-recommendation).

## Running Examples

```bash
python examples/data_training/balanced_sampling.py
python examples/data_training/preset_manager.py
python examples/getting_started/classify_custom_folder.py
```

**See Also:**

- [CSV Data Loading Examples](csv-data-loading.md) - CSV classification, detection, semantic & instance segmentation
- [Transforms User Guide](../../user-guide/data-loading/transforms.md) - Full transform documentation
- [Data Loading Guide](../../user-guide/data-loading/index.md) - Complete data loading options
