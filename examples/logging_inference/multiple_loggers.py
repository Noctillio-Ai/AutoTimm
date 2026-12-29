"""Demonstrate experiment tracking with multiple logging backends.

This example demonstrates:
- Combining multiple loggers simultaneously (TensorBoard, CSV, MLflow, Weights & Biases)
- Using ``LoggerManager`` and ``LoggerConfig`` for centralized logger setup
- Configuring ``metrics="default"`` or custom ``MetricConfig`` (including top-k accuracy)
- Enabling learning-rate and gradient-norm tracking via ``LoggingConfig``

Usage:
    python examples/logging_inference/multiple_loggers.py
"""

from __future__ import annotations

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggerManager,
    LoggingConfig,
    MetricConfig,
    MetricManager,
)


def build_logger_configs(
    enable_mlflow: bool = False,
    enable_wandb: bool = False,
) -> list[LoggerConfig]:
    """Build logger configurations for TensorBoard, CSV, MLflow, and W&B."""
    configs = [
        LoggerConfig(
            backend="tensorboard",
            params={"save_dir": "logs/tensorboard", "name": "cifar10_run"},
        ),
        LoggerConfig(
            backend="csv",
            params={"save_dir": "logs/csv", "name": "cifar10_run"},
        ),
    ]

    if enable_mlflow:
        # Requires: pip install mlflow
        # View UI:  mlflow ui --port 5000
        configs.append(
            LoggerConfig(
                backend="mlflow",
                params={
                    "experiment_name": "cifar10-resnet18",
                    "tracking_uri": "file:./mlruns",
                },
            )
        )

    if enable_wandb:
        # Requires: pip install wandb && wandb login
        configs.append(
            LoggerConfig(
                backend="wandb",
                params={
                    "project": "autotimm-cifar10",
                    "name": "resnet18-run",
                },
            )
        )

    return configs


def main():
    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=64,
        num_workers=4,
    )

    # Tip: pass metrics="default" for standard Accuracy + macro F1Score, or
    # define custom MetricConfig entries (e.g., adding top-5 accuracy):
    metric_manager = MetricManager(
        configs=[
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
            MetricConfig(
                name="top5_accuracy",
                backend="torchmetrics",
                metric_class="Accuracy",
                params={"task": "multiclass", "top_k": 5},
                stages=["val", "test"],
            ),
        ],
        num_classes=10,
    )

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics=metric_manager,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",
    )

    # Flip enable_mlflow=True or enable_wandb=True when those backends are installed.
    logger_manager = LoggerManager(
        configs=build_logger_configs(enable_mlflow=False, enable_wandb=False)
    )

    trainer = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=logger_manager,
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
        tuner_config=False,
    )

    print("Training with multiple loggers:")
    print("  - TensorBoard: tensorboard --logdir logs/tensorboard")
    print("  - CSV:         logs/csv/cifar10_run/metrics.csv")
    print("  - MLflow:      enable_mlflow=True -> mlflow ui --port 5000")
    print("  - W&B:         enable_wandb=True  -> https://wandb.ai")

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
