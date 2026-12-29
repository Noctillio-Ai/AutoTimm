"""Train an FCOS object detector on COCO with timm CNN or 4-stage transformer backbones.

This example demonstrates:
- FCOS anchor-free object detection with 5-stage (ResNet) or 4-stage backbones
  (``convnext_tiny``, ``swin_tiny_patch4_window7_224``) out of the box
- One-line default detection metrics via ``metrics="default"`` (COCO mAP)
- Rectangular ``image_size`` support (``int | tuple[int, int]``, e.g., ``(384, 512)``)
- Configurable ``image_backend`` (``"auto" | "pil" | "opencv"``)
- Portable compilation (``compile_model="auto"``), ``model.summary()``, and
  direct raw-image ``model.predict()``

Requirements:
- COCO dataset downloaded to ``./coco`` directory
- pycocotools: ``pip install autotimm[coco]``

Expected directory structure:
    ./coco/
      train2017/           # Training images
      val2017/             # Validation images
      annotations/
        instances_train2017.json
        instances_val2017.json

Usage:
    # Default ResNet-50 backbone
    python examples/computer_vision/object_detection_coco.py

    # 4-stage ConvNeXt or Swin Transformer backbone (auto-selects stages 1-3)
    python examples/computer_vision/object_detection_coco.py --backbone convnext_tiny
    python examples/computer_vision/object_detection_coco.py --backbone swin_tiny_patch4_window7_224

    # Quick mini subset test with rectangular input size
    python examples/computer_vision/object_detection_coco.py --mini
"""

import argparse

from autotimm import (
    AutoTrainer,
    DetectionDataModule,
    LoggerConfig,
    LoggingConfig,
    ObjectDetector,
)


def main(backbone: str = "resnet50"):
    # 1. Data - COCO format detection dataset
    # image_size accepts an int (square) or a (height, width) tuple such as (384, 512).
    data = DetectionDataModule(
        data_dir="./coco",
        image_size=640,  # Or rectangular, e.g. (384, 512)
        batch_size=16,
        num_workers=4,
        augmentation_preset="default",  # Options: "default", "strong"
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        min_bbox_area=0.0,
    )

    # 2. Create object detector
    # Both 5-stage (resnet50, efficientnet_b0) and 4-stage hierarchical backbones
    # (convnext_tiny, swin_tiny_patch4_window7_224) work out of the box.
    # For transformer backbones, consider freeze_backbone=True for initial epochs
    # followed by model.unfreeze_backbone().
    model = ObjectDetector(
        backbone=backbone,
        num_classes=80,  # COCO has 80 classes
        metrics="default",  # Automatically logs val/map, val/map_50, test/map, ...
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        fpn_channels=256,
        head_num_convs=4,
        focal_alpha=0.25,
        focal_gamma=2.0,
        cls_loss_weight=1.0,
        reg_loss_weight=1.0,
        centerness_loss_weight=1.0,
        score_thresh=0.05,
        nms_thresh=0.5,
        max_detections_per_image=100,
        lr=1e-4,
        weight_decay=1e-4,
        scheduler="multistep",
        scheduler_kwargs={"milestones": [8, 11], "gamma": 0.1},
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    # 3. Train (default checkpoint monitor for ObjectDetector is val/map max)
    trainer = AutoTrainer(
        max_epochs=12,
        accelerator="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"}),
        ],
        checkpoint_monitor="val/map",
        checkpoint_mode="max",
        gradient_clip_val=1.0,
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)

    # 4. Direct raw-image inference (accepts file path, PIL Image, ndarray, or tensor)
    # detections = model.predict("path/to/image.jpg")
    # print(detections[0]["boxes"], detections[0]["labels"], detections[0]["scores"])


def train_mini_coco(backbone: str = "convnext_tiny"):
    """Train on a small subset with a 4-stage backbone and rectangular image_size."""
    selected_classes = [1, 2, 3]  # person, bicycle, car

    data = DetectionDataModule(
        data_dir="./coco",
        image_size=(384, 512),  # Rectangular (height, width) input size
        batch_size=8,
        num_workers=2,
        image_backend="auto",
        class_ids=selected_classes,
    )

    model = ObjectDetector(
        backbone=backbone,  # Works with convnext_tiny, swin_tiny_patch4_window7_224, resnet18, ...
        num_classes=len(selected_classes),
        metrics="default",
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary(input_size=(384, 512))["formatted"])

    trainer = AutoTrainer(
        max_epochs=5,
        accelerator="auto",
        limit_train_batches=100,
        limit_val_batches=20,
    )

    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COCO Object Detection with AutoTimm")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        help="timm backbone (e.g., resnet50, convnext_tiny, swin_tiny_patch4_window7_224)",
    )
    parser.add_argument(
        "--mini",
        action="store_true",
        help="Run a quick mini subset training with rectangular image_size=(384, 512)",
    )
    args = parser.parse_args()

    if args.mini:
        train_mini_coco(backbone=args.backbone)
    else:
        main(backbone=args.backbone)
