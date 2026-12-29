"""[DEPRECATED] Train on a custom folder dataset using albumentations + OpenCV.

.. deprecated::
    This script is deprecated and superseded by
    ``examples/getting_started/classify_custom_folder.py``, which demonstrates
    ``TransformConfig`` with ``backend="albumentations"`` and ``image_backend``.
"""

import warnings

warnings.warn(
    "examples/deprecated/albumentations_custom_folder.py is deprecated; "
    "use examples/getting_started/classify_custom_folder.py with "
    "TransformConfig and image_backend instead.",
    DeprecationWarning,
    stacklevel=2,
)

import albumentations as A
from albumentations.pytorch import ToTensorV2

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
    MetricManager,
    TransformConfig,
    list_transform_presets,
)


def main():
    # Show available presets before defining custom transforms
    print("Available albumentations presets:")
    for name, desc in list_transform_presets(backend="albumentations", verbose=True):
        print(f"  {name}: {desc}")
    print()

    # Define a custom albumentations pipeline
    # (For simpler cases, use TransformConfig with preset="strong")
    custom_train = A.Compose(
        [
            A.RandomResizedCrop(size=(224, 224)),
            A.HorizontalFlip(p=0.5),
            A.Affine(rotate=(-20, 20), scale=(0.8, 1.2), p=0.5),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5)),
                    A.GaussNoise(std_range=(0.02, 0.05)),
                ],
                p=0.3,
            ),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.8),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    # Use TransformConfig with albumentations backend
    transform_config = TransformConfig(
        backend="albumentations",
        image_size=224,
    )

    data = ImageDataModule(
        data_dir="/path/to/your/dataset",
        batch_size=32,
        num_workers=4,
        transform_config=transform_config,
        train_transforms=custom_train,  # Override with custom pipeline
        backbone="convnext_tiny",  # For normalization config
    )

    data.setup("fit")
    print(data.summary())

    # Configure metrics
    metric_configs = [
        MetricConfig(
            name="accuracy",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass"},
            stages=["train", "val", "test"],
            prog_bar=True,
        ),
        MetricConfig(
            name="f1",
            backend="torchmetrics",
            metric_class="F1Score",
            params={"task": "multiclass", "average": "macro"},
            stages=["val", "test"],
        ),
    ]

    # Create MetricManager
    metric_manager = MetricManager(configs=metric_configs, num_classes=data.num_classes)

    print(f"\nConfigured {len(metric_manager)} metrics:")
    for config in metric_manager:
        print(f"  - {config.name}: stages={config.stages}")

    model = ImageClassifier(
        backbone="convnext_tiny",
        num_classes=data.num_classes,
        metrics=metric_manager,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=3e-4,
        scheduler="cosine",
        label_smoothing=0.1,
    )

    trainer = AutoTrainer(
        max_epochs=30,
        precision="bf16-mixed",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"}),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    main()
