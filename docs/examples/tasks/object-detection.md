---
description: Runnable AutoTimm object detection examples using FCOS, YOLOX, and 4-stage hierarchical backbones (ConvNeXt, Swin) on COCO datasets.
---

# Object Detection Examples

Runnable examples for anchor-free object detection with AutoTimm using `ObjectDetector` (FCOS & YOLOX heads with any timm backbone) and `YOLOXDetector` (official pretrained YOLOX models).

## Object Detection on COCO

**Script:** [`examples/computer_vision/object_detection_coco.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/object_detection_coco.py)

FCOS-style anchor-free detection supporting both **5-stage CNNs** (`resnet50`, `efficientnet_b0`) and **4-stage hierarchical backbones** (`convnext_tiny`, `swin_tiny_patch4_window7_224`), rectangular `image_size=(height, width)`, `metrics="default"`, `image_backend`, and raw-image `model.predict()`.

```mermaid
graph TD
    F1["Backbone (5-stage CNN or 4-stage Swin/ConvNeXt) + FPN"] --> F2[Classification Head]
    F1 --> F3[Regression Head]
    F1 --> F4[Centerness Head]
    F2 --> F5[Focal Loss]
    F3 --> F6[GIoU Loss]
    F4 --> F7[BCE Loss]
    F5 --> F8[Combined Detection Loss]
    F6 --> F8
    F7 --> F8

    style F1 fill:#2196F3,stroke:#1976D2
    style F8 fill:#1976D2,stroke:#1565C0
```

```python
from autotimm import (
    AutoTrainer,
    DetectionDataModule,
    LoggerConfig,
    LoggingConfig,
    ObjectDetector,
)


def main(backbone: str = "resnet50"):
    # image_size accepts an int (640) or a rectangular (height, width) tuple like (384, 512)
    data = DetectionDataModule(
        data_dir="./coco",
        image_size=640,
        batch_size=16,
        num_workers=4,
        augmentation_preset="default",
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )

    # Works with 5-stage (resnet50) and 4-stage backbones (convnext_tiny, swin_tiny_patch4_window7_224)
    model = ObjectDetector(
        backbone=backbone,
        num_classes=80,
        detection_arch="fcos",
        metrics="default",  # Automatically logs val/map, val/map_50, test/map, ...
        logging_config=LoggingConfig(log_learning_rate=True, log_gradient_norm=True),
        fpn_channels=256,
        head_num_convs=4,
        lr=1e-4,
        weight_decay=1e-4,
        scheduler="multistep",
        scheduler_kwargs={"milestones": [8, 11], "gamma": 0.1},
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=12,
        accelerator="auto",
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"})],
        checkpoint_monitor="val/map",
        checkpoint_mode="max",
        gradient_clip_val=1.0,
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)

    # Direct raw-image inference (accepts file path, PIL Image, ndarray, or tensor)
    detections = model.predict("path/to/image.jpg")
    print(detections[0]["boxes"], detections[0]["labels"], detections[0]["scores"])


if __name__ == "__main__":
    main()
```

---

## 4-Stage Backbones (Swin & ConvNeXt) & Rectangular Inputs

4-stage hierarchical backbones (`swin_tiny_patch4_window7_224`, `convnext_tiny`) work natively with `ObjectDetector` without custom wrappers — AutoTimm automatically selects pyramid stages 1–3 and wires them to the FPN. Rectangular `image_size=(384, 512)` is supported across data loading, `model.summary()`, and training:

```python
from autotimm import AutoTrainer, DetectionDataModule, ObjectDetector

data = DetectionDataModule(
    data_dir="./coco",
    image_size=(384, 512),  # Rectangular (height, width)
    batch_size=8,
    image_backend="auto",
)

# Phase 1: warm up detection head with frozen Swin / ConvNeXt backbone
model = ObjectDetector(
    backbone="swin_tiny_patch4_window7_224",  # or "convnext_tiny"
    num_classes=80,
    metrics="default",
    freeze_backbone=True,
    lr=1e-3,
    compile_model="auto",
)
print(model.summary(input_size=(384, 512))["formatted"])

AutoTrainer(max_epochs=5, gradient_clip_val=1.0).fit(model, datamodule=data)

# Phase 2: unfreeze and fine-tune end-to-end
model.unfreeze_backbone()
model._lr = 1e-4
AutoTrainer(max_epochs=12, gradient_clip_val=1.0).fit(model, datamodule=data)
```

Run directly from `object_detection_coco.py`:

```bash
python examples/computer_vision/object_detection_coco.py --backbone convnext_tiny
python examples/computer_vision/object_detection_coco.py --backbone swin_tiny_patch4_window7_224
python examples/computer_vision/object_detection_coco.py --mini --backbone convnext_tiny
```

---

## YOLOX with Any timm Backbone

**Script:** [`examples/computer_vision/object_detection_yolox.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/object_detection_yolox.py)

Pair a YOLOX decoupled detection head with any timm backbone (including 4-stage ConvNeXt or Swin) by setting `detection_arch="yolox"` on `ObjectDetector`:

```python
from autotimm import AutoTrainer, DetectionDataModule, ObjectDetector

data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,  # Or rectangular (384, 512)
    batch_size=16,
    num_workers=4,
    image_backend="auto",
)

model = ObjectDetector(
    backbone="resnet50",  # Or "convnext_tiny", "efficientnet_b0", ...
    num_classes=80,
    detection_arch="yolox",
    metrics="default",
    lr=1e-3,
    weight_decay=5e-4,
    optimizer="adamw",
    scheduler="cosine",
    head_num_convs=2,
    reg_loss_weight=5.0,
    compile_model="auto",
)

trainer = AutoTrainer(
    max_epochs=300,
    precision="16-mixed",
    checkpoint_monitor="val/map",
    checkpoint_mode="max",
    tuner_config=False,
)
trainer.fit(model, datamodule=data)
```

---

## Official YOLOX Detector

**Script:** [`examples/computer_vision/yolox_official.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/yolox_official.py)

Use `YOLOXDetector` for official CSPDarknet + YOLOXPAFPN architectures with official pretrained COCO weights (`pretrained=True` supported for `yolox-tiny`, `yolox-s`, `yolox-m`, `yolox-l`, `yolox-x`; `yolox-nano` trains from scratch).

```python
from autotimm import AutoTrainer, DetectionDataModule, YOLOXDetector

model = YOLOXDetector(
    model_name="yolox-s",  # yolox-nano, yolox-tiny, yolox-s, yolox-m, yolox-l, yolox-x
    num_classes=80,
    pretrained=True,
    metrics="default",
    lr=0.01,
    weight_decay=5e-4,
    optimizer="sgd",
    scheduler="yolox",
    total_epochs=300,
    warmup_epochs=5,
    no_aug_epochs=15,
    reg_loss_weight=5.0,
    compile_model="auto",
)
print(model.summary(input_size=640)["formatted"])

datamodule = DetectionDataModule(
    data_dir="./data/coco",
    image_size=640,
    batch_size=16,
    num_workers=4,
    image_backend="auto",
)

trainer = AutoTrainer(
    max_epochs=300,
    precision="16-mixed",
    checkpoint_monitor="val/map",
    checkpoint_mode="max",
)
trainer.fit(model, datamodule=datamodule)
trainer.test(model, datamodule=datamodule)
```

| Model | Params | FLOPs | COCO mAP | Pretrained |
|-------|--------|-------|----------|------------|
| `yolox-nano` | 0.91M | 1.08G | 25.8% | Scratch |
| `yolox-tiny` | 5.06M | 6.45G | 32.8% | Yes |
| `yolox-s` | 9.0M | 26.8G | 40.5% | Yes |
| `yolox-m` | 25.3M | 73.8G | 46.9% | Yes |
| `yolox-l` | 54.2M | 155.6G | 49.7% | Yes |
| `yolox-x` | 99.1M | 281.9G | 51.5% | Yes |

---

## Explore YOLOX Models

**Script:** [`examples/computer_vision/explore_yolox_models.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/computer_vision/explore_yolox_models.py)

Inspect all built-in YOLOX variants, backbones, necks, and heads programmatically:

```python
from autotimm import (
    get_yolox_model_info,
    list_yolox_backbones,
    list_yolox_heads,
    list_yolox_models,
    list_yolox_necks,
)

for name in list_yolox_models():
    info = get_yolox_model_info(name)
    print(f"{name:<12} params={info['params']:<8} flops={info['flops']:<8} mAP={info['mAP']}")

print("Backbones:", list_yolox_backbones())
print("Necks:    ", list_yolox_necks())
print("Heads:    ", list_yolox_heads())
```

---

## Detection Inference

**Script:** [`examples/logging_inference/detection_inference.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/detection_inference.py)

Run raw-image inference directly on any trained detector via `model.predict()`:

```python
from autotimm import ObjectDetector

model = ObjectDetector.load_from_checkpoint("best-detector.ckpt")
detections = model.predict("image.jpg")  # Accepts path, PIL Image, ndarray, or tensor
for box, label, score in zip(
    detections[0]["boxes"], detections[0]["labels"], detections[0]["scores"]
):
    print(f"Class {int(label)}: {float(score):.2%} at {box.tolist()}")
```

For full batch processing, visualization, and JSON/CSV export, see [`detection_inference.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/detection_inference.py) and the [Detection Inference Guide](../../user-guide/inference/object-detection-inference.md).

---

> [!NOTE]
> **Deprecated detection scripts:** The legacy `object_detection_rtdetr.py` (external non-Lightning HuggingFace wrapper) and `object_detection_transformers.py` scripts have been moved to [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md). Use `object_detection_coco.py` (with native 4-stage `swin_tiny_patch4_window7_224` / `convnext_tiny` backbones) or `yolox_official.py` instead.

## Running Object Detection Examples

```bash
python examples/computer_vision/object_detection_coco.py
python examples/computer_vision/object_detection_coco.py --backbone swin_tiny_patch4_window7_224
python examples/computer_vision/object_detection_yolox.py --backbone convnext_tiny
python examples/computer_vision/yolox_official.py --model-name yolox-s
python examples/computer_vision/explore_yolox_models.py
python examples/logging_inference/detection_inference.py
```

## See Also

- [ObjectDetector Guide](../../user-guide/models/object-detector.md)
- [Detection Inference](../../user-guide/inference/object-detection-inference.md)
- [Detection Data Loading](../../user-guide/data-loading/object-detection-data.md)
- [API Reference](../../api/detection.md)
