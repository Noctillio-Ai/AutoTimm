---
description: Runnable AutoTimm instance segmentation examples using InstanceSegmentor with FCOS detection and per-instance mask prediction.
---

# Instance Segmentation Examples

Runnable examples for training and running inference with `InstanceSegmentor` (FCOS detection + RoIAlign per-instance mask head).

## Instance Segmentation Architecture

```mermaid
graph TD
    A[Input Image] --> B["Backbone (5-stage CNN or 4-stage Swin/ConvNeXt) + FPN"]
    B --> C[FCOS Detection Head]
    C --> E[Score Filter & NMS]
    B --> F[RoIAlign]
    E --> F
    F --> D[Mask Head]
    E --> K["Predictions (boxes, labels, scores, masks)"]
    D --> K
    K --> L["Metrics (val/mask_mAP_map, val/bbox_mAP_map)"]

    style A fill:#2196F3,stroke:#1976D2
    style B fill:#1976D2,stroke:#1565C0
    style F fill:#2196F3,stroke:#1976D2
    style K fill:#1976D2,stroke:#1565C0
```

## Basic Example: COCO

**Script:** [`examples/computer_vision/instance_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/instance_segmentation.py)

Train `InstanceSegmentor` on COCO with 5-stage (`resnet50`) or 4-stage (`convnext_tiny`, `swin_tiny_patch4_window7_224`) backbones, rectangular `image_size`, `image_backend`, dual mask + bbox mAP metrics, `compile_model="auto"`, `model.summary()`, and raw-image `model.predict()`.

> [!NOTE]
> `InstanceSegmentor` logs `MeanAveragePrecision` dictionary keys as `<stage>/<metric_name>_<key>`, so monitor `val/mask_mAP_map` (and evaluate `test/mask_mAP_map` / `test/bbox_mAP_map`). Pass `metrics="default"` if you only need `mask_mAP`.

```python
from autotimm import (
    AutoTrainer,
    InstanceSegmentationDataModule,
    InstanceSegmentor,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
)


def main(backbone: str = "resnet50"):
    # image_size accepts an int (640) or a rectangular (height, width) tuple like (384, 512)
    data = InstanceSegmentationDataModule(
        data_dir="./coco",
        image_size=640,
        batch_size=4,
        num_workers=4,
        augmentation_preset="default",
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )

    # Configure both mask mAP and bbox mAP (or pass metrics="default" for mask mAP)
    metric_configs = [
        MetricConfig(
            name="mask_mAP",
            backend="torchmetrics",
            metric_class="MeanAveragePrecision",
            params={"box_format": "xyxy", "iou_type": "segm"},
            stages=["val", "test"],
            prog_bar=True,
        ),
        MetricConfig(
            name="bbox_mAP",
            backend="torchmetrics",
            metric_class="MeanAveragePrecision",
            params={"box_format": "xyxy", "iou_type": "bbox"},
            stages=["val", "test"],
        ),
    ]

    model = InstanceSegmentor(
        backbone=backbone,  # Also supports "convnext_tiny", "swin_tiny_patch4_window7_224"
        num_classes=80,
        fpn_channels=256,
        mask_size=28,
        mask_loss_weight=1.0,
        score_thresh=0.05,
        nms_thresh=0.5,
        metrics=metric_configs,
        logging_config=LoggingConfig(log_learning_rate=True, log_gradient_norm=True),
        lr=1e-4,
        weight_decay=1e-4,
        optimizer="adamw",
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary(input_size=640)["formatted"])

    trainer = AutoTrainer(
        max_epochs=12,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        gradient_clip_val=1.0,
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs/instance_seg"})],
        checkpoint_monitor="val/mask_mAP_map",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    results = trainer.test(model, datamodule=data)
    print(f"Test mask mAP: {results[0]['test/mask_mAP_map']:.4f}")
    print(f"Test bbox mAP: {results[0]['test/bbox_mAP_map']:.4f}")


if __name__ == "__main__":
    main()
```

---

## 4-Stage Backbones & Mask Loss Weight

Use Swin Transformer or ConvNeXt backbones and tune `mask_loss_weight` with concise `metrics="default"`:

```python
from autotimm import AutoTrainer, InstanceSegmentationDataModule, InstanceSegmentor

data = InstanceSegmentationDataModule(
    data_dir="./coco",
    image_size=(384, 512),  # Rectangular input size
    batch_size=2,
    num_workers=4,
    image_backend="auto",
)

model = InstanceSegmentor(
    backbone="swin_tiny_patch4_window7_224",  # or "convnext_tiny"
    num_classes=80,
    fpn_channels=256,
    mask_loss_weight=1.5,  # Adjust relative weight of mask BCE/Dice loss
    metrics="default",  # Automatically logs val/mask_mAP_map
    lr=1e-4,
    compile_model="auto",
)

AutoTrainer(
    max_epochs=12,
    precision="16-mixed",
    gradient_clip_val=1.0,
    checkpoint_monitor="val/mask_mAP_map",
    checkpoint_mode="max",
).fit(model, datamodule=data)
```

---

## Custom Datasets (CSV or COCO)

For custom datasets without `pycocotools`, use CSV mode (see [CSV Instance Segmentation](../utilities/csv-data-loading.md#csv-instance-segmentation) and [`examples/data_training/csv_instance_segmentation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/csv_instance_segmentation.py)):

```python
from autotimm import AutoTrainer, InstanceSegmentationDataModule, InstanceSegmentor

# CSV columns: image_path,x_min,y_min,x_max,y_max,label,mask_path
data = InstanceSegmentationDataModule(
    train_csv="train_instances.csv",
    val_csv="val_instances.csv",
    image_dir="./data",
    image_size=(384, 512),
    batch_size=4,
    image_backend="auto",
)

model = InstanceSegmentor(
    backbone="resnet50",
    num_classes=10,
    metrics="default",
    compile_model="auto",
)
AutoTrainer(max_epochs=24).fit(model, datamodule=data)
```

---

## Inference & Visualization

`InstanceSegmentor.predict()` accepts file paths, PIL Images, numpy arrays, lists of images, or tensors directly (and checkpoints trained with `torch.compile` load portably without passing `compile_model=False`):

```python
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from autotimm import InstanceSegmentor

model = InstanceSegmentor.load_from_checkpoint("best_model.ckpt")

# Single or multi-image raw prediction
preds = model.predict(["test_1.jpg", "test_2.jpg"])
pred = preds[0]  # dict with 'boxes' [N, 4], 'labels' [N], 'scores' [N], 'masks' [N, H, W]

image = Image.open("test_1.jpg").convert("RGB")
fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(image)

keep = pred["scores"].cpu().numpy() > 0.5
for box, label, score, mask in zip(
    pred["boxes"].cpu().numpy()[keep],
    pred["labels"].cpu().numpy()[keep],
    pred["scores"].cpu().numpy()[keep],
    pred["masks"].cpu().numpy()[keep],
):
    x1, y1, x2, y2 = box
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="cyan", facecolor="none"))
    ax.text(x1, y1 - 4, f"Class {label}: {score:.2f}", color="white", bbox=dict(facecolor="black", alpha=0.6))
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask > 0.5] = (0.0, 0.8, 1.0, 0.35)
    ax.imshow(overlay)

plt.axis("off")
plt.tight_layout()
plt.savefig("instance_segmentation_result.png", dpi=150)
```

---

## Running Instance Segmentation Examples

```bash
python examples/computer_vision/instance_segmentation.py
python examples/computer_vision/instance_segmentation.py --backbone convnext_tiny
python examples/computer_vision/instance_segmentation.py --backbone swin_tiny_patch4_window7_224
python examples/data_training/csv_instance_segmentation.py
```

## See Also

- [Instance Segmentation Guide](../../user-guide/models/instance-segmentation.md)
- [CSV Instance Segmentation](../utilities/csv-data-loading.md#csv-instance-segmentation)
- [Data Loading Guide](../../user-guide/data-loading/segmentation-data.md)
- [API Reference](../../api/segmentation.md)
