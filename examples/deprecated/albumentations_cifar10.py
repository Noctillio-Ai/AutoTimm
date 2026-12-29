"""[DEPRECATED] Train on CIFAR-10 using albumentations transforms (OpenCV backend).

.. deprecated::
    This script is deprecated and superseded by ``TransformConfig(backend="albumentations", image_backend=...)``
    demonstrated in ``examples/getting_started/classify_cifar10.py`` and
    ``examples/data_training/preset_manager.py``.
"""

import warnings

warnings.warn(
    "examples/deprecated/albumentations_cifar10.py is deprecated; "
    "use TransformConfig(backend='albumentations', image_backend=...) in "
    "examples/getting_started/classify_cifar10.py or "
    "examples/data_training/preset_manager.py instead.",
    DeprecationWarning,
    stacklevel=2,
)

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
    # Discover available albumentations presets
    print("Available albumentations presets:")
    for name in list_transform_presets(backend="albumentations"):
        print(f"  - {name}")

    # Use TransformConfig for unified configuration.
    # Built-in datasets (CIFAR10, etc.) automatically convert PIL → numpy
    # so albumentations pipelines work seamlessly.
    transform_config = TransformConfig(
        preset="strong",
        backend="albumentations",
        image_size=224,
    )

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        batch_size=64,
        num_workers=4,
        transform_config=transform_config,
        backbone="resnet18",  # For normalization config
    )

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
    metric_manager = MetricManager(configs=metric_configs, num_classes=10)

    print(f"Configured {len(metric_manager)} metrics:")
    for config in metric_manager:
        print(f"  - {config.name}: stages={config.stages}")

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics=metric_manager,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=False,
        ),
        lr=1e-3,
        scheduler="cosine",
    )

    trainer = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"}),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
