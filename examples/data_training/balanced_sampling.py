"""Handle class-imbalanced datasets with weighted random sampling.

This example demonstrates:
- Using ``balanced_sampling=True`` for imbalanced datasets
- Explicit custom metrics for imbalanced data (macro/weighted F1, precision, recall)
  via ``MetricConfig`` and ``MetricManager`` (use ``metrics="default"`` for a quick start)
- Confusion matrix logging for per-class error analysis
- ``image_backend``, ``compile_model="auto"``, and ``model.summary()``

Usage:
    python examples/data_training/balanced_sampling.py
"""

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
    MetricManager,
)


def main():
    # balanced_sampling=True uses WeightedRandomSampler to oversample
    # minority classes so every class is seen roughly equally per epoch.
    data = ImageDataModule(
        data_dir="/path/to/imbalanced/dataset",
        image_size=224,
        batch_size=32,
        num_workers=4,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        balanced_sampling=True,
        persistent_workers=True,
    )

    data.setup("fit")
    print(data.summary())

    # Configure custom metrics suited for imbalanced datasets
    # (For standard Accuracy + macro F1, you can pass metrics="default".)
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
            name="f1_macro",
            backend="torchmetrics",
            metric_class="F1Score",
            params={"task": "multiclass", "average": "macro"},
            stages=["val", "test"],
        ),
        MetricConfig(
            name="f1_weighted",
            backend="torchmetrics",
            metric_class="F1Score",
            params={"task": "multiclass", "average": "weighted"},
            stages=["val", "test"],
        ),
        MetricConfig(
            name="precision",
            backend="torchmetrics",
            metric_class="Precision",
            params={"task": "multiclass", "average": "macro"},
            stages=["val"],
        ),
        MetricConfig(
            name="recall",
            backend="torchmetrics",
            metric_class="Recall",
            params={"task": "multiclass", "average": "macro"},
            stages=["val"],
        ),
    ]

    metric_manager = MetricManager(configs=metric_configs, num_classes=data.num_classes)
    print(f"\nConfigured {len(metric_manager)} metrics:")
    for config in metric_manager:
        print(f"  - {config.name}: stages={config.stages}")

    model = ImageClassifier(
        backbone="efficientnet_b0",
        num_classes=data.num_classes,
        metrics=metric_manager,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=False,
            log_confusion_matrix=True,  # Useful for imbalanced datasets
        ),
        lr=1e-3,
        scheduler="cosine",
        label_smoothing=0.1,
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=30,
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"}),
        ],
        checkpoint_monitor="val/f1_macro",  # Monitor macro F1 for imbalanced data
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    main()
