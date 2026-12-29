"""Train an instance segmentation model on COCO with CNN or 4-stage backbones.

This example demonstrates:
- Instance segmentation combining FCOS detection with per-instance mask prediction
- Out-of-the-box support for both 5-stage (``resnet50``) and 4-stage backbones
  (``convnext_tiny``, ``swin_tiny_patch4_window7_224``)
- Rectangular ``image_size`` support (``int | tuple[int, int]``) and ``image_backend``
- Custom dual metrics (mask mAP + bbox mAP) via ``MetricConfig``
  (use ``metrics="default"`` for mask mAP in one line)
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
    python examples/computer_vision/instance_segmentation.py
    python examples/computer_vision/instance_segmentation.py --backbone convnext_tiny
    python examples/computer_vision/instance_segmentation.py --backbone swin_tiny_patch4_window7_224
"""

import argparse

from autotimm import (
    AutoTrainer,
    InstanceSegmentationDataModule,
    InstanceSegmentor,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
)


def main(backbone: str = "resnet50"):
    # 1. Data - COCO format instance segmentation dataset
    # image_size accepts either an int (square) or a (height, width) tuple like (384, 512).
    data = InstanceSegmentationDataModule(
        data_dir="./coco",
        image_size=640,  # Or rectangular, e.g. (384, 512)
        batch_size=4,  # Instance segmentation uses more memory
        num_workers=4,
        augmentation_preset="default",  # Options: "default", "strong", "light"
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        min_area=0.0,
    )

    # 2. Configure both mask mAP and bbox mAP explicitly
    # (Pass metrics="default" if you only need mask_mAP.)
    metric_configs = [
        MetricConfig(
            name="mask_mAP",
            backend="torchmetrics",
            metric_class="MeanAveragePrecision",
            params={
                "box_format": "xyxy",
                "iou_type": "segm",
            },
            stages=["val", "test"],
            prog_bar=True,
        ),
        MetricConfig(
            name="bbox_mAP",
            backend="torchmetrics",
            metric_class="MeanAveragePrecision",
            params={
                "box_format": "xyxy",
                "iou_type": "bbox",
            },
            stages=["val", "test"],
        ),
    ]

    # 3. Create instance segmentation model
    # Works with 5-stage (resnet50) and 4-stage backbones (convnext_tiny,
    # swin_tiny_patch4_window7_224).
    model = InstanceSegmentor(
        backbone=backbone,
        num_classes=80,  # COCO has 80 classes
        metrics=metric_configs,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        fpn_channels=256,
        head_num_convs=4,
        mask_size=28,
        roi_pool_size=14,
        focal_alpha=0.25,
        focal_gamma=2.0,
        cls_loss_weight=1.0,
        reg_loss_weight=1.0,
        centerness_loss_weight=1.0,
        mask_loss_weight=1.0,
        score_thresh=0.05,
        nms_thresh=0.5,
        max_detections_per_image=100,
        mask_threshold=0.5,
        lr=1e-4,
        weight_decay=1e-4,
        optimizer="adamw",
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary(input_size=640)["formatted"])

    # 4. Train
    # Note: InstanceSegmentor logs MeanAveragePrecision dict keys as
    # val/<metric_name>_<key> (e.g., val/mask_mAP_map, val/bbox_mAP_map).
    trainer = AutoTrainer(
        max_epochs=12,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        gradient_clip_val=1.0,
        logger=[
            LoggerConfig(
                backend="tensorboard", params={"save_dir": "logs/instance_seg"}
            ),
        ],
        checkpoint_monitor="val/mask_mAP_map",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)

    # 5. Evaluate
    results = trainer.test(model, datamodule=data)
    print(f"Test mask mAP: {results[0]['test/mask_mAP_map']:.4f}")
    print(f"Test bbox mAP: {results[0]['test/bbox_mAP_map']:.4f}")

    # 6. Direct raw-image inference
    # preds = model.predict("path/to/image.jpg")
    # print(preds[0]["boxes"], preds[0]["labels"], preds[0]["masks"].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instance Segmentation with AutoTimm")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        help="timm backbone (e.g., resnet50, convnext_tiny, swin_tiny_patch4_window7_224)",
    )
    args = parser.parse_args()
    main(backbone=args.backbone)
