"""Train on a custom ImageFolder dataset with TransformConfig and W&B logging.

This example demonstrates:
- Training on custom folder-based datasets (ImageFolder format)
- Configuring Albumentations + ``image_backend`` via ``TransformConfig``
- Explicit custom metric configuration with ``MetricConfig`` and ``MetricManager``
  (use ``metrics="default"`` for a concise one-line setup)
- Model inspection with ``model.summary()`` and direct raw-image ``model.predict()``
- Weights & Biases (W&B) experiment tracking and ``compile_model="auto"``

Usage:
    python examples/getting_started/classify_custom_folder.py

Expected directory structure:
    /path/to/your/dataset/
      train/
        class1/
          img1.jpg
          img2.jpg
          ...
        class2/
          ...
      val/
        class1/
          ...
        class2/
          ...
"""

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
    MetricManager,
    TransformConfig,
)


def main():
    # 1. Data -- expects data_dir/train/<class>/*.jpg and data_dir/val/<class>/*.jpg
    # TransformConfig unifies backend ("torchvision" | "albumentations"),
    # image decoding backend ("auto" | "pil" | "opencv"), and timm normalization.
    transform_config = TransformConfig(
        preset="strong",  # Albumentations presets: "default", "strong", "light"
        backend="albumentations",
        image_backend="opencv",  # Options: "auto", "pil", "opencv"
        image_size=384,
    )

    data = ImageDataModule(
        data_dir="/path/to/your/dataset",
        batch_size=16,
        num_workers=4,
        transform_config=transform_config,
        backbone="efficientnet_b3",
    )

    # 2. Set up data to discover num_classes and inspect the dataset
    data.setup("fit")
    print(data.summary())

    # 3. Configure custom metrics explicitly
    # (For standard Accuracy + macro F1, you can simply pass metrics="default".)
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
    print(f"Number of classes: {metric_manager.num_classes}")
    print(f"Configured metrics: {[c.name for c in metric_manager]}")

    # 4. Model
    model = ImageClassifier(
        backbone="efficientnet_b3",
        num_classes=data.num_classes,
        metrics=metric_manager,
        transform_config=transform_config,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=3e-4,
        scheduler="cosine",
        label_smoothing=0.1,
        mixup_alpha=0.2,
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    # 5. Train with W&B logging and mixed precision
    trainer = AutoTrainer(
        max_epochs=20,
        precision="bf16-mixed",
        logger=[
            LoggerConfig(backend="wandb", params={"project": "my-project"}),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)

    # 6. Direct raw-image inference (accepts file path, PIL Image, ndarray, or tensor)
    # probs = model.predict("/path/to/test_image.jpg", return_probs=True)
    # print("Predicted class index:", int(probs.argmax(dim=-1).item()))


if __name__ == "__main__":
    main()
