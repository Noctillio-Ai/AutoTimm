"""Demonstrate multi-label classification inference.

This example demonstrates:
- Training a multi-label classifier with ``metrics="default"`` and ``TransformConfig``
- Inspecting model architecture and shapes with ``model.summary()``
- Direct raw-image inference via ``model.predict(image_or_path, return_probs=True)``
  (automatically applies sigmoid in multi-label mode)
- Portable checkpoint loading via ``ImageClassifier.load_from_checkpoint()``
- Batch prediction and exporting multi-label predictions to CSV

Usage:
    python examples/logging_inference/multilabel_inference.py
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

import torch
from PIL import Image

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    MultiLabelImageDataModule,
    TransformConfig,
)


def predict_single_image(
    model: ImageClassifier,
    image_or_path: str | Path | Image.Image,
    label_names: list[str],
    threshold: float = 0.5,
) -> dict:
    """Predict multi-label probabilities and active labels for one image."""
    # In multi_label=True mode, return_probs=True applies sigmoid automatically
    probs = model.predict(image_or_path, return_probs=True)[0].cpu()
    binary = (probs > threshold).int()
    predicted = [name for name, b in zip(label_names, binary) if b]

    return {
        "probabilities": {n: p.item() for n, p in zip(label_names, probs)},
        "predicted_labels": predicted,
        "binary": binary.tolist(),
    }


def predict_batch(
    model: ImageClassifier,
    dataloader,
    threshold: float = 0.5,
) -> tuple[list[list[int]], list[list[float]]]:
    """Run batch prediction over a dataloader."""
    all_preds: list[list[int]] = []
    all_probs: list[list[float]] = []

    for batch in dataloader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        probs = model.predict(images, return_probs=True)
        preds = (probs > threshold).int()
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    return all_preds, all_probs


def create_demo_dataset(root: str, num_images: int = 80):
    """Create a tiny synthetic multi-label dataset for quick execution."""
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    label_names = ["cat", "dog", "outdoor", "indoor"]

    for split, n in [("train", num_images), ("val", num_images // 4)]:
        csv_path = os.path.join(root, f"{split}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path"] + label_names)
            for i in range(n):
                fname = f"{split}_{i:04d}.jpg"
                Image.new("RGB", (64, 64), color=(i * 17 % 256, 100, 150)).save(
                    os.path.join(img_dir, fname)
                )
                labels = [(i + j) % 2 for j in range(len(label_names))]
                writer.writerow([fname] + labels)

    return (
        os.path.join(root, "train.csv"),
        os.path.join(root, "val.csv"),
        img_dir,
        label_names,
    )


def main():
    print("=" * 60)
    print("Training a Multi-Label Classifier...")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        train_csv, val_csv, image_dir, label_names = create_demo_dataset(tmpdir)
        num_labels = len(label_names)

        data = MultiLabelImageDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            image_dir=image_dir,
            image_size=224,
            batch_size=16,
            num_workers=0,
        )

        # metrics="default" automatically configures MultilabelAccuracy + MultilabelF1Score
        model = ImageClassifier(
            backbone="resnet18",
            num_classes=num_labels,
            multi_label=True,
            threshold=0.5,
            metrics="default",
            transform_config=TransformConfig(use_timm_config=True, image_size=224),
            lr=1e-3,
            compile_model="auto",
        )
        print(model.summary()["formatted"])

        trainer = AutoTrainer(
            max_epochs=2,
            accelerator="auto",
            logger=False,
            enable_checkpointing=False,
            tuner_config=False,
        )
        trainer.fit(model, datamodule=data)

        # Portable checkpoint loading (no compile_model=False needed):
        # model = ImageClassifier.load_from_checkpoint("path/to/checkpoint.ckpt")

        print("\n" + "=" * 60)
        print("Running Multi-Label Inference...")
        print("=" * 60)

        # Option A: trainer.predict()
        data.setup("fit")
        predictions = trainer.predict(model, dataloaders=data.val_dataloader())
        all_probs = torch.cat(predictions, dim=0)
        avg_labels = (all_probs > 0.5).float().sum(dim=1).mean()
        print(f"trainer.predict() shape: {tuple(all_probs.shape)}")
        print(f"Avg labels per sample:   {avg_labels:.2f}")

        # Option B: Direct raw-image path prediction via model.predict()
        sample_image = os.path.join(image_dir, "val_0000.jpg")
        result = predict_single_image(model, sample_image, label_names, threshold=0.5)
        print(f"\nSingle image prediction ({sample_image}):")
        for name, prob in result["probabilities"].items():
            marker = "*" if name in result["predicted_labels"] else " "
            print(f"  [{marker}] {name}: {prob:.4f}")

        # Option C: Batch prediction & CSV export
        preds, probs = predict_batch(model, data.val_dataloader(), threshold=0.5)
        output_file = os.path.join(tmpdir, "multilabel_predictions.csv")
        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["index"] + label_names + [f"{n}_prob" for n in label_names]
            )
            for i, (pred, prob) in enumerate(zip(preds, probs)):
                writer.writerow([i] + pred + [f"{p:.4f}" for p in prob])
        print(f"\nPredictions exported to: {output_file}")


if __name__ == "__main__":
    main()
