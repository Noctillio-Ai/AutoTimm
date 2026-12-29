"""YOLOX-style object detection with any timm backbone.

This example demonstrates using a YOLOX decoupled detection head with any
timm backbone (5-stage CNNs like ``resnet50`` / ``efficientnet_b0`` or 4-stage
models like ``convnext_tiny`` / ``swin_tiny_patch4_window7_224``).

NOTE: This uses ``ObjectDetector(detection_arch="yolox")`` (timm backbone +
YOLOX head). For official YOLOX models with pretrained CSPDarknet + YOLOXPAFPN
weights, use ``YOLOXDetector`` — see ``examples/computer_vision/yolox_official.py``.

Usage:
    # With ResNet-50 backbone
    python examples/computer_vision/object_detection_yolox.py --backbone resnet50

    # With 4-stage ConvNeXt backbone
    python examples/computer_vision/object_detection_yolox.py --backbone convnext_tiny

    # Quick smoke test
    python examples/computer_vision/object_detection_yolox.py --fast-dev-run
"""

import argparse

from autotimm import AutoTrainer, DetectionDataModule, ObjectDetector


def main():
    parser = argparse.ArgumentParser(description="YOLOX Object Detection with timm")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./coco",
        help="Path to COCO dataset directory",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="Input image size (int or (H, W) tuple supported in code)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for training",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=300,
        help="Number of training epochs (YOLOX typically trains for 300 epochs)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        help="timm backbone (e.g., resnet50, efficientnet_b0, convnext_tiny)",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run a quick test with 1 batch",
    )
    args = parser.parse_args()

    # 1. Data (image_size also accepts rectangular tuples like (384, 512))
    data = DetectionDataModule(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=4,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )

    # 2. YOLOX-head detector with any timm backbone
    model = ObjectDetector(
        backbone=args.backbone,
        num_classes=80,  # COCO has 80 classes
        detection_arch="yolox",
        metrics="default",  # Logs val/map, val/map_50, test/map, ...
        lr=1e-3,
        weight_decay=5e-4,
        optimizer="adamw",
        scheduler="cosine",
        fpn_channels=256,
        head_num_convs=2,  # YOLOX uses 2 convs per branch
        focal_alpha=0.25,
        focal_gamma=2.0,
        cls_loss_weight=1.0,
        reg_loss_weight=5.0,  # Higher regression weight for YOLOX
        score_thresh=0.01,
        nms_thresh=0.65,
        max_detections_per_image=100,
        compile_model="auto",
    )

    print(model.summary(input_size=args.image_size)["formatted"])

    # 3. Train
    trainer = AutoTrainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        precision="16-mixed",
        checkpoint_monitor="val/map",
        checkpoint_mode="max",
        fast_dev_run=args.fast_dev_run,
        tuner_config=False,  # YOLOX uses its own tuned hyperparameters
    )

    trainer.fit(model, datamodule=data)
    if not args.fast_dev_run:
        trainer.test(model, datamodule=data)

    # 4. Direct raw-image inference
    # detections = model.predict("path/to/image.jpg")
    # print(detections[0]["boxes"], detections[0]["labels"], detections[0]["scores"])


if __name__ == "__main__":
    main()
