"""Demonstrate image classification inference (with and without metrics).

This example demonstrates:
- Inference-only model creation with ``metrics=None`` (no metric setup required)
- Quick training setup with ``metrics="default"``
- Inspecting model architecture and shapes with ``model.summary()``
- Direct raw-image inference via ``model.predict(image_or_path, return_probs=True)``
- Portable checkpoint loading via ``ImageClassifier.load_from_checkpoint()``
  (works even if the checkpoint was trained with ``torch.compile``)
- Batch prediction with ``trainer.predict()`` and CSV export

Usage:
    python examples/logging_inference/inference.py
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import torch
from PIL import Image

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    TransformConfig,
)

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def example_inference_without_metrics():
    """Run inference-only classification with metrics=None and raw images."""
    print("=" * 60)
    print("Part 1: Inference-Only Model (metrics=None)")
    print("=" * 60)

    # No metrics needed for inference-only deployment; TransformConfig enables
    # direct raw-image / file-path prediction using backbone-native normalization.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=len(CIFAR10_CLASSES),
        metrics=None,
        transform_config=TransformConfig(use_timm_config=True, image_size=224),
        compile_model="auto",
    )

    # Inspect model architecture, parameter counts, and I/O shapes
    print(model.summary()["formatted"])
    print(f"Metrics attached: {model._metric_manager is not None}")

    # Direct prediction on a PIL Image, file path, or list of images
    with tempfile.TemporaryDirectory() as tmpdir:
        sample_path = Path(tmpdir) / "sample.jpg"
        Image.new("RGB", (320, 240), color=(180, 90, 40)).save(sample_path)

        # Single image path -> probabilities [1, num_classes]
        probs = model.predict(sample_path, return_probs=True)
        conf, pred_idx = probs[0].max(dim=-1)
        print(
            f"\nSingle path prediction: {CIFAR10_CLASSES[pred_idx.item()]} "
            f"(confidence={conf.item():.4f})"
        )

        # List of PIL Images -> batched probabilities [B, num_classes]
        pil_batch = [
            Image.new("RGB", (224, 224), color="red"),
            Image.new("RGB", (224, 224), color="blue"),
        ]
        batch_probs = model.predict(pil_batch, return_probs=True)
        print(f"PIL batch predictions shape: {tuple(batch_probs.shape)}")
        print(f"Predicted indices:           {batch_probs.argmax(dim=-1).tolist()}")


def predict_single_image(
    model: ImageClassifier,
    image_or_path: str | Path | Image.Image,
    class_names: list[str],
) -> tuple[str, float, dict[str, float]]:
    """Predict class and probabilities for a single raw image or file path."""
    probs = model.predict(image_or_path, return_probs=True)[0].cpu()
    confidence, pred_idx = probs.max(dim=-1)
    predicted_class = class_names[pred_idx.item()]
    all_probs = {name: probs[i].item() for i, name in enumerate(class_names)}
    return predicted_class, confidence.item(), all_probs


def predict_batch(
    model: ImageClassifier,
    dataloader,
) -> tuple[list[int], list[float]]:
    """Run batch prediction over a dataloader."""
    all_preds: list[int] = []
    all_confs: list[float] = []

    for batch in dataloader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        probs = model.predict(images, return_probs=True)
        confidences, preds = probs.max(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_confs.extend(confidences.cpu().tolist())

    return all_preds, all_confs


def example_train_and_batch_inference():
    """Train briefly with metrics='default', then run batch inference & export."""
    print("\n" + "=" * 60)
    print("Part 2: Train with metrics='default' & Run Batch Inference")
    print("=" * 60)

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=64,
        num_workers=4,
    )

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=len(CIFAR10_CLASSES),
        metrics="default",  # Sensible defaults: Accuracy + macro F1Score
        transform_config=TransformConfig(use_timm_config=True, image_size=224),
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=2,
        accelerator="auto",
        logger=False,
        enable_checkpointing=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)

    # Portable checkpoint loading: no need to pass compile_model=False or
    # re-specify backbone/num_classes!
    # model = ImageClassifier.load_from_checkpoint("path/to/checkpoint.ckpt")

    # Option A: Batch inference via trainer.predict()
    data.setup("test")
    predictions = trainer.predict(model, datamodule=data)
    all_probs = torch.cat(predictions, dim=0)
    confidences, _ = all_probs.max(dim=-1)
    print(f"trainer.predict() shape: {tuple(all_probs.shape)}")
    print(f"Mean confidence:         {confidences.mean():.4f}")

    # Option B: Direct model.predict() over test dataloader
    preds, probs = predict_batch(model, data.test_dataloader())

    # Export predictions to CSV
    output_file = "predictions.csv"
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "predicted_class", "predicted_idx", "confidence"])
        for i, (pred_idx, conf) in enumerate(zip(preds, probs)):
            writer.writerow([i, CIFAR10_CLASSES[pred_idx], pred_idx, f"{conf:.4f}"])

    print(f"Predictions saved to: {output_file}")
    for i in range(min(5, len(preds))):
        print(f"  Sample {i}: {CIFAR10_CLASSES[preds[i]]} (confidence={probs[i]:.4f})")


def main():
    example_inference_without_metrics()

    # Uncomment to run full CIFAR-10 training + batch inference demo:
    # example_train_and_batch_inference()


if __name__ == "__main__":
    main()
