"""Train a semantic segmentation model with DeepLabV3+ or FCN.

This example demonstrates:
- Semantic segmentation with timm backbones and DeepLabV3+ / FCN heads
- Rectangular ``image_size`` support (``int | tuple[int, int]``, e.g., ``(384, 512)``)
- Configurable ``image_backend`` (``"auto" | "pil" | "opencv"``)
- Combined CE + Dice loss via ``loss_fn="combined"``
- Concise default metrics via ``metrics="default"`` (multiclass ``JaccardIndex`` IoU)
- Portable compilation (``compile_model="auto"``), ``model.summary()``, and
  direct raw-image ``model.predict()``

Requirements:
- Dataset in a supported format (PNG, Cityscapes, VOC, COCO, or CSV)

Expected directory structure for PNG format:
    ./data/
      train/
        images/       # Training images
        masks/        # Training masks (single-channel PNG)
      val/
        images/       # Validation images
        masks/        # Validation masks

Usage:
    python examples/computer_vision/semantic_segmentation.py
"""

from autotimm import (
    AutoTrainer,
    LoggerConfig,
    LoggingConfig,
    SegmentationDataModule,
    SemanticSegmentor,
)


def main():
    # 1. Data - PNG format segmentation dataset
    # image_size accepts either an int (e.g., 512) or a rectangular (height, width) tuple.
    data = SegmentationDataModule(
        data_dir="./data",
        format="png",  # Supported: "png", "cityscapes", "voc", "coco", "csv"
        image_size=(384, 512),  # Supports int or (height, width) tuple
        batch_size=8,
        num_workers=4,
        augmentation_preset="default",  # Options: "default", "strong", "light"
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        ignore_index=255,
    )

    # 2. Model
    # loss_fn="combined" is a concise alias for combined CE + Dice loss
    # (other options: "cross_entropy", "dice", "focal_pixelwise", "tversky").
    # metrics="default" registers multiclass JaccardIndex (logged as val/iou, test/iou).
    # Pass a list[MetricConfig] if you also want extra metrics like pixel accuracy.
    model = SemanticSegmentor(
        backbone="resnet50",  # Any timm feature backbone works
        num_classes=21,
        head_type="deeplabv3plus",  # Options: "deeplabv3plus", "fcn"
        loss_fn="combined",
        ce_weight=1.0,
        dice_weight=1.0,
        ignore_index=255,
        metrics="default",
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=1e-4,
        weight_decay=1e-4,
        optimizer="adamw",
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary(input_size=(384, 512))["formatted"])

    # 3. Train
    trainer = AutoTrainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        logger=[
            LoggerConfig(
                backend="tensorboard", params={"save_dir": "logs/semantic_seg"}
            ),
        ],
        checkpoint_monitor="val/iou",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)

    # 4. Evaluate
    results = trainer.test(model, datamodule=data)
    print(f"Test mIoU: {results[0]['test/iou']:.4f}")

    # 5. Direct raw-image inference (upsamples automatically to input resolution)
    # pred_mask = model.predict("path/to/image.jpg")  # shape [1, H, W]
    # print("Predicted mask shape:", pred_mask.shape)


if __name__ == "__main__":
    main()
