"""Train a ResNet-18 on CIFAR-10 with TensorBoard logging.

This example demonstrates:
- One-line default metrics via ``metrics="default"`` (Accuracy + macro F1)
- Portable ``torch.compile`` via ``compile_model="auto"``
- Optional Albumentations transforms via ``TransformConfig`` and ``image_backend``
- Model inspection with ``model.summary()``
- Direct raw-image inference with ``model.predict()``
- Optional automatic LR and batch size finding with ``TunerConfig``

Usage:
    python examples/getting_started/classify_cifar10.py
"""

from PIL import Image

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    TransformConfig,
    TunerConfig,
)


def main():
    # 1. Data
    # Switch backend="albumentations" and image_backend="auto" | "pil" | "opencv"
    # to use Albumentations augmentations with built-in or custom datasets.
    transform_config = TransformConfig(
        preset="default",  # Try preset="strong" with backend="albumentations"
        backend="torchvision",  # Options: "torchvision", "albumentations"
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        image_size=224,
    )

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        batch_size=64,  # Overridden if TunerConfig(auto_batch_size=True)
        num_workers=4,
        transform_config=transform_config,
        backbone="resnet18",
    )

    # 2. Model
    # metrics="default" automatically configures Accuracy (train/val/test)
    # and macro F1Score. Pass a list[MetricConfig] or MetricManager for custom metrics.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",
        transform_config=transform_config,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=1e-3,  # Initial LR (tuned automatically when auto_lr=True)
        scheduler="cosine",
        compile_model="auto",  # Compiles when supported; skips safely on MPS/Windows
    )

    # Inspect architecture, parameter counts, and input/output shapes
    print(model.summary()["formatted"])

    # 3. Train with automatic LR finding
    # Set tuner_config=False to use the manual lr=1e-3 directly.
    trainer = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"}),
        ],
        tuner_config=TunerConfig(
            auto_lr=True,  # Find optimal learning rate before training
            auto_batch_size=False,  # Set True to also tune batch size
            lr_find_kwargs={
                "min_lr": 1e-6,
                "max_lr": 1.0,
                "num_training": 100,
            },
        ),
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)

    # 4. Direct raw-image inference (accepts PIL Image, file path, ndarray, or tensor)
    sample_image = Image.new("RGB", (224, 224), color=(128, 128, 128))
    probs = model.predict(sample_image, return_probs=True)
    pred_class = int(probs.argmax(dim=-1).item())
    print(f"Predicted class: {pred_class} (confidence={probs[0, pred_class]:.3f})")


if __name__ == "__main__":
    main()
