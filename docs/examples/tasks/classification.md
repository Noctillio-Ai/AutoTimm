---
description: Runnable AutoTimm image classification examples covering CIFAR-10, custom folders, multi-label CSVs, and ViT fine-tuning.
---

# Classification Examples

Runnable examples for single-label and multi-label image classification with AutoTimm.

## Classification Workflow

```mermaid
graph TD
    A[Dataset] --> B[ImageDataModule / MultiLabelImageDataModule]
    B --> B1[TransformConfig & image_backend]
    C[timm / HF Hub Backbone] --> D[ImageClassifier]
    E["metrics='default' or MetricConfig"] --> D
    B1 --> G[AutoTrainer]
    D --> G
    H[LoggerConfig] --> G
    G --> I[Train & Validate]
    I --> K[Test Evaluation]
    K --> L["model.predict(image, return_probs=True)"]

    style B fill:#2196F3,stroke:#1976D2
    style D fill:#1976D2,stroke:#1565C0
    style G fill:#1976D2,stroke:#1565C0
    style I fill:#2196F3,stroke:#1976D2
    style L fill:#2196F3,stroke:#1976D2
```

## CIFAR-10 Classification

**Script:** [`examples/getting_started/classify_cifar10.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/getting_started/classify_cifar10.py)

Train ResNet-18 on CIFAR-10 using one-line `metrics="default"` (Accuracy + macro F1), `TransformConfig`, automatic LR tuning, `compile_model="auto"`, `model.summary()`, and raw-image `model.predict()`.

```python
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
    # Switch backend="albumentations" and image_backend="auto" | "pil" | "opencv" as needed
    transform_config = TransformConfig(
        preset="default",
        backend="torchvision",
        image_backend="auto",
        image_size=224,
    )

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        batch_size=64,
        num_workers=4,
        transform_config=transform_config,
        backbone="resnet18",
    )

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",  # Auto-configures Accuracy + macro F1Score
        transform_config=transform_config,
        logging_config=LoggingConfig(log_learning_rate=True, log_gradient_norm=True),
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",  # Compiles where supported; skips safely on MPS/Windows
    )

    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "lightning_logs"})],
        tuner_config=TunerConfig(auto_lr=True, auto_batch_size=False),
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)

    # Direct raw-image inference (accepts PIL Image, file path, ndarray, or tensor)
    probs = model.predict(Image.open("sample.jpg"), return_probs=True)
    pred_class = int(probs.argmax(dim=-1).item())
    print(f"Predicted class: {pred_class} (confidence={probs[0, pred_class]:.3f})")


if __name__ == "__main__":
    main()
```

---

## Custom Folder Dataset

**Script:** [`examples/getting_started/classify_custom_folder.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/getting_started/classify_custom_folder.py)

Train on an `ImageFolder`-structured dataset (`dataset/train/<class>/`, `dataset/val/<class>/`) with Albumentations + OpenCV decoding via `TransformConfig`, explicit custom `MetricConfig` / `MetricManager`, and Weights & Biases logging.

```python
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
    transform_config = TransformConfig(
        preset="strong",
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
    data.setup("fit")
    print(data.summary())

    # Pass metrics="default" for standard Accuracy + macro F1, or specify custom metrics:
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
        ],
        num_classes=data.num_classes,
    )

    model = ImageClassifier(
        backbone="efficientnet_b3",
        num_classes=data.num_classes,
        metrics=metric_manager,
        transform_config=transform_config,
        logging_config=LoggingConfig(log_learning_rate=True, log_gradient_norm=True),
        lr=3e-4,
        scheduler="cosine",
        label_smoothing=0.1,
        mixup_alpha=0.2,
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=20,
        precision="bf16-mixed",
        logger=[LoggerConfig(backend="wandb", params={"project": "my-project"})],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )
    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    main()
```

---

## ViT Fine-Tuning

**Script:** [`examples/getting_started/vit_finetuning.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/getting_started/vit_finetuning.py)

Two-phase Vision Transformer fine-tuning: linear probe with `freeze_backbone=True`, then full fine-tuning via `model.unfreeze_backbone()`.

```python
from autotimm import (
    AutoTrainer,
    BackboneConfig,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
)


def main():
    data = ImageDataModule(
        data_dir="/path/to/your/dataset",
        image_size=224,
        batch_size=32,
        num_workers=4,
        augmentation_preset="randaugment",
        image_backend="auto",
    )
    data.setup("fit")

    backbone_cfg = BackboneConfig(
        model_name="vit_base_patch16_224",
        pretrained=True,
        drop_path_rate=0.1,
    )

    # Phase 1: Linear probe (frozen backbone)
    model = ImageClassifier(
        backbone=backbone_cfg,
        num_classes=data.num_classes,
        metrics="default",
        freeze_backbone=True,
        lr=1e-2,
        scheduler="cosine",
        compile_model="auto",
    )

    AutoTrainer(
        max_epochs=5,
        precision="bf16-mixed",
        logger=[LoggerConfig(backend="wandb", params={"project": "vit-finetune", "name": "linear-probe"})],
        checkpoint_monitor="val/accuracy",
    ).fit(model, datamodule=data)

    # Phase 2: Full fine-tuning
    model.unfreeze_backbone()
    model._lr = 1e-4

    trainer = AutoTrainer(
        max_epochs=20,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        logger=[LoggerConfig(backend="wandb", params={"project": "vit-finetune", "name": "full-finetune"})],
        checkpoint_monitor="val/accuracy",
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
```

---

## Multi-Label Classification

**Script:** [`examples/data_training/multilabel_classification.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/multilabel_classification.py)

Multi-label classification where each image can belong to multiple classes simultaneously, using `MultiLabelImageDataModule` and `ImageClassifier(..., multi_label=True, metrics="default")`.

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    MultiLabelImageDataModule,
)


def main():
    # CSV format: image_path,cat,dog,outdoor,indoor
    data = MultiLabelImageDataModule(
        train_csv="train.csv",
        val_csv="val.csv",
        image_dir="./images",
        image_size=224,
        batch_size=32,
        image_backend="auto",
    )
    data.setup("fit")

    # multi_label=True switches to BCEWithLogitsLoss, sigmoid predictions,
    # and auto-configures MultilabelAccuracy + macro MultilabelF1Score via metrics="default".
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=len(data.label_names),
        multi_label=True,
        threshold=0.5,
        metrics="default",
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",
    )
    print(model.summary()["formatted"])

    trainer = AutoTrainer(max_epochs=10, accelerator="auto")
    trainer.fit(model, datamodule=data)

    # Raw-image inference returns per-label sigmoid probabilities
    probs = model.predict("images/sample.jpg", return_probs=True)[0]
    active = [
        f"{name} ({p:.2f})"
        for name, p in zip(data.label_names, probs.tolist())
        if p >= model._threshold
    ]
    print("Predicted labels:", active)


if __name__ == "__main__":
    main()
```

---

## Running Classification Examples

```bash
python examples/getting_started/classify_cifar10.py
python examples/getting_started/classify_custom_folder.py
python examples/getting_started/vit_finetuning.py
python examples/data_training/multilabel_classification.py
```

## See Also

- [Image Classifier Guide](../../user-guide/models/image-classifier.md)
- [Multi-Label Data Loading](../../user-guide/data-loading/image-classification-data.md#multi-label-classification-data)
- [Classification Inference](../../user-guide/inference/classification-inference.md)
- [API Reference](../../api/classifier.md)
