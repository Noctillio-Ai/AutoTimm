"""Official YOLOX Object Detection Training Example.

This example demonstrates training official YOLOX models with pretrained
CSPDarknet + YOLOXPAFPN weights and official YOLOX training settings:
- Official pretrained weights via ``pretrained=True`` (available for
  ``yolox-tiny``, ``yolox-s``, ``yolox-m``, ``yolox-l``, ``yolox-x``)
- One-line default COCO mAP metrics via ``metrics="default"``
- SGD optimizer with YOLOX warmup + cosine decay scheduler
- Portable compilation (``compile_model="auto"``), ``model.summary()``, and
  direct raw-image ``model.predict()``

YOLOX variants available:
- ``yolox-nano``: 0.9M params (416x416, train from scratch)
- ``yolox-tiny``: 5.1M params (416x416, pretrained supported)
- ``yolox-s``:    9.0M params (640x640, default, pretrained supported)
- ``yolox-m``:    25.3M params (640x640, pretrained supported)
- ``yolox-l``:    54.2M params (640x640, pretrained supported)
- ``yolox-x``:    99.1M params (640x640, pretrained supported)

Usage:
    python examples/computer_vision/yolox_official.py --model-name yolox-s
    python examples/computer_vision/yolox_official.py --model-name yolox-s --fast-dev-run
"""

import argparse

from autotimm import AutoTrainer, DetectionDataModule, YOLOXDetector


def main():
    parser = argparse.ArgumentParser(description="Train official YOLOX model")
    parser.add_argument(
        "--model-name",
        type=str,
        default="yolox-s",
        choices=[
            "yolox-nano",
            "yolox-tiny",
            "yolox-s",
            "yolox-m",
            "yolox-l",
            "yolox-x",
        ],
        help="YOLOX model variant",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train backbone/neck from scratch instead of loading official COCO weights",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/coco",
        help="Path to COCO dataset",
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
        help="Training batch size",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=300,
        help="Maximum training epochs",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=80,
        help="Number of object classes",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Base learning rate (YOLOX official: 0.01 for batch size 64)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,
        help="Weight decay (YOLOX official: 5e-4)",
    )
    parser.add_argument(
        "--reg-loss-weight",
        type=float,
        default=5.0,
        help="Regression loss weight (YOLOX official: 5.0)",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Warmup epochs (YOLOX official: 5)",
    )
    parser.add_argument(
        "--no-aug-epochs",
        type=int,
        default=15,
        help="No augmentation epochs at end (YOLOX official: 15)",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Quick sanity check (1 batch)",
    )
    args = parser.parse_args()

    # Official pretrained weights are available for all variants except yolox-nano.
    use_pretrained = (not args.no_pretrained) and (args.model_name != "yolox-nano")

    # 1. Create official YOLOX model
    model = YOLOXDetector(
        model_name=args.model_name,
        num_classes=args.num_classes,
        pretrained=use_pretrained,
        metrics="default",
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer="sgd",
        scheduler="yolox",
        total_epochs=args.max_epochs,
        warmup_epochs=args.warmup_epochs,
        no_aug_epochs=args.no_aug_epochs,
        reg_loss_weight=args.reg_loss_weight,
        compile_model="auto",
    )

    print(model.summary(input_size=args.image_size)["formatted"])

    # 2. Data module (image_size also supports rectangular tuples like (384, 512))
    datamodule = DetectionDataModule(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=4,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )

    # 3. Trainer (default checkpoint monitor for YOLOXDetector is val/map max)
    trainer = AutoTrainer(
        max_epochs=args.max_epochs,
        precision="16-mixed",
        checkpoint_monitor="val/map",
        checkpoint_mode="max",
        fast_dev_run=args.fast_dev_run,
    )

    trainer.fit(model, datamodule=datamodule)

    if not args.fast_dev_run:
        trainer.test(model, datamodule=datamodule)

    # 4. Direct raw-image inference (accepts file path, PIL Image, ndarray, or tensor)
    # detections = model.predict("path/to/image.jpg")
    # print(detections[0]["boxes"], detections[0]["labels"], detections[0]["scores"])


if __name__ == "__main__":
    main()
