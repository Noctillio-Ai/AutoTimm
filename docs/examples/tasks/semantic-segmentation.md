---
description: Runnable AutoTimm semantic segmentation examples using DeepLabV3+ and FCN with Dice, Tversky, and combined segmentation losses.
---

# Semantic Segmentation Examples

Runnable examples for training and running inference with `SemanticSegmentor` using DeepLabV3+ and FCN heads.

## Semantic Segmentation Architecture

```mermaid
graph TD
    A[Input Image] --> B[timm / HF Hub Backbone]
    B --> C{Head Type}
    C -->|DeepLabV3+| D1[ASPP + Low-Level Decoder]
    C -->|FCN| D2[FCN Conv + Upsample]
    D1 --> F[Per-Pixel Logits]
    D2 --> F
    F --> G["Loss (loss_fn='combined' | 'dice' | 'cross_entropy' | 'focal_pixelwise' | 'tversky')"]
    F --> K["Metrics (metrics='default' -> val/iou, test/iou)"]

    style A fill:#2196F3,stroke:#1976D2
    style B fill:#1976D2,stroke:#1565C0
    style F fill:#2196F3,stroke:#1976D2
    style G fill:#1976D2,stroke:#1565C0
```

## Basic Example

**Script:** [`examples/computer_vision/semantic_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/semantic_segmentation.py)

Train DeepLabV3+ with rectangular `image_size=(384, 512)`, `image_backend="auto"`, combined CE + Dice loss (`loss_fn="combined"`), one-line `metrics="default"` (multiclass `JaccardIndex` logged as `val/iou` / `test/iou`), `compile_model="auto"`, `model.summary()`, and raw-image `model.predict()`.

```python
from autotimm import (
    AutoTrainer,
    LoggerConfig,
    LoggingConfig,
    SegmentationDataModule,
    SemanticSegmentor,
)


def main():
    # format supports: "png", "cityscapes", "voc", "coco", "csv"
    data = SegmentationDataModule(
        data_dir="./data",
        format="png",
        image_size=(384, 512),  # Accepts int (e.g. 512) or rectangular (height, width)
        batch_size=8,
        num_workers=4,
        augmentation_preset="default",  # Options: "default", "strong", "light"
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        ignore_index=255,
    )

    model = SemanticSegmentor(
        backbone="resnet50",  # Or 4-stage backbones: "convnext_tiny", "swin_tiny_patch4_window7_224"
        num_classes=21,
        head_type="deeplabv3plus",  # Options: "deeplabv3plus", "fcn"
        loss_fn="combined",  # Aliases: "combined", "dice", "cross_entropy", "focal_pixelwise", "tversky"
        ce_weight=1.0,
        dice_weight=1.0,
        ignore_index=255,
        metrics="default",  # Logs val/iou, test/iou
        logging_config=LoggingConfig(log_learning_rate=True, log_gradient_norm=True),
        lr=1e-4,
        weight_decay=1e-4,
        optimizer="adamw",
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary(input_size=(384, 512))["formatted"])

    trainer = AutoTrainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs/semantic_seg"})],
        checkpoint_monitor="val/iou",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    results = trainer.test(model, datamodule=data)
    print(f"Test mIoU: {results[0]['test/iou']:.4f}")

    # Direct raw-image inference (automatically upsamples to input resolution)
    pred_mask = model.predict("path/to/image.jpg")  # shape [1, H, W]
    print("Predicted mask shape:", pred_mask.shape)


if __name__ == "__main__":
    main()
```

---

## Dataset Formats & Backbones

Swap `format` and `backbone` without changing the training loop:

```python
from autotimm import AutoTrainer, SegmentationDataModule, SemanticSegmentor

# Cityscapes (19 classes) with Swin Transformer + DeepLabV3+
data = SegmentationDataModule(
    data_dir="./cityscapes",
    format="cityscapes",  # Also: "voc", "png", "coco", "csv"
    image_size=(512, 1024),
    batch_size=4,
    num_workers=4,
    image_backend="auto",
)

model = SemanticSegmentor(
    backbone="swin_tiny_patch4_window7_224",
    num_classes=19,
    head_type="deeplabv3plus",
    loss_fn="combined",
    ignore_index=255,
    metrics="default",
    lr=1e-4,
    compile_model="auto",
)

AutoTrainer(max_epochs=200, precision="16-mixed", gradient_clip_val=1.0).fit(
    model, datamodule=data
)
```

---

## Custom Albumentations Transforms

Pass custom Albumentations pipelines when built-in presets (`"default"`, `"strong"`, `"light"`) are not enough:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
from autotimm import AutoTrainer, SegmentationDataModule, SemanticSegmentor

train_tf = A.Compose([
    A.RandomScale(scale_limit=0.5, p=1.0),
    A.RandomCrop(height=512, width=512, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

val_tf = A.Compose([
    A.Resize(512, 512),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

data = SegmentationDataModule(
    data_dir="./data",
    format="png",
    custom_train_transforms=train_tf,
    custom_val_transforms=val_tf,
    batch_size=8,
)

model = SemanticSegmentor(
    backbone="efficientnet_b3",
    num_classes=10,
    head_type="deeplabv3plus",
    loss_fn="combined",
    metrics="default",
    compile_model="auto",
)
AutoTrainer(max_epochs=100).fit(model, datamodule=data)
```

---

## Comparing Segmentation Losses

`SemanticSegmentor` integrates with `LossRegistry` — pass built-in names/aliases (`"cross_entropy"`, `"dice"`, `"focal_pixelwise"`, `"tversky"`, `"combined"`) or any custom `nn.Module` (see [`examples/utilities/custom_loss_functions.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/utilities/custom_loss_functions.py)):

```python
for loss_name in ("cross_entropy", "dice", "focal_pixelwise", "tversky", "combined"):
    model = SemanticSegmentor(
        backbone="resnet50",
        num_classes=10,
        head_type="deeplabv3plus",
        loss_fn=loss_name,
        metrics="default",
        compile_model="auto",
    )
    print(f"{loss_name:<18} -> {type(model.criterion).__name__}")
```

---

## Inference

**Script:** [`examples/logging_inference/segmentation_inference.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/segmentation_inference.py)

Run raw-image prediction directly with `model.predict()`:

```python
from autotimm import SemanticSegmentor

model = SemanticSegmentor.load_from_checkpoint("best-segmentor.ckpt")
mask = model.predict("street_scene.jpg")  # [1, H, W] class index map
```

For colorized overlays, batch statistics JSON export, class legends, and Cityscapes/VOC palettes, run [`segmentation_inference.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/segmentation_inference.py) or see the [Segmentation Inference Guide](../../user-guide/inference/semantic-segmentation-inference.md).

## Running Semantic Segmentation Examples

```bash
python examples/computer_vision/semantic_segmentation.py
python examples/data_training/csv_segmentation.py
python examples/logging_inference/segmentation_inference.py
```

## See Also

- [Semantic Segmentation Guide](../../user-guide/models/semantic-segmentation.md)
- [Data Loading Guide](../../user-guide/data-loading/segmentation-data.md)
- [API Reference](../../api/segmentation.md)
