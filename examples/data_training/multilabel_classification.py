"""Multi-label image classification with AutoTimm.

This example demonstrates:
- Using ``MultiLabelImageDataModule`` to load CSV-based multi-label data
- Training ``ImageClassifier`` with ``multi_label=True`` (BCEWithLogitsLoss + sigmoid)
- One-line multi-label metrics via ``metrics="default"`` (automatically uses
  multilabel Accuracy + macro F1Score)
- Configurable ``image_backend`` (``"auto" | "pil" | "opencv"``) and ``compile_model="auto"``
- Model inspection via ``model.summary()`` and direct raw-image ``model.predict()``

Usage:
    python examples/data_training/multilabel_classification.py
"""

from __future__ import annotations

import csv
import os
import tempfile

from PIL import Image

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    MultiLabelImageDataModule,
)


def create_demo_dataset(root: str, num_images: int = 100) -> tuple[str, str, str]:
    """Create a tiny synthetic multi-label dataset for demonstration.

    Returns (train_csv, val_csv, image_dir).
    """
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)

    label_names = ["cat", "dog", "outdoor", "indoor"]

    for split, n in [("train", num_images), ("val", num_images // 5)]:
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
    )


def main():
    # ------------------------------------------------------------------
    # 1. Prepare data (replace with your own CSV files and image dir)
    # ------------------------------------------------------------------
    # In practice your CSVs look like:
    #
    #   image_path,cat,dog,outdoor,indoor
    #   img_001.jpg,1,0,1,0
    #   img_002.jpg,0,1,0,1
    tmpdir = tempfile.mkdtemp()
    train_csv, val_csv, image_dir = create_demo_dataset(tmpdir)

    num_labels = 4  # cat, dog, outdoor, indoor

    data = MultiLabelImageDataModule(
        train_csv=train_csv,
        val_csv=val_csv,
        image_dir=image_dir,
        image_size=224,
        batch_size=16,
        num_workers=0,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )
    data.setup("fit")

    # ------------------------------------------------------------------
    # 2. Create model with multi_label=True and metrics="default"
    # ------------------------------------------------------------------
    # multi_label=True switches:
    #   - Loss:       CrossEntropyLoss -> BCEWithLogitsLoss
    #   - Metrics:    metrics="default" -> Multilabel Accuracy + macro F1
    #   - predict():  return_probs=True -> sigmoid probabilities
    # Pass explicit list[MetricConfig] if you need custom multi-label metrics.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=num_labels,
        multi_label=True,
        threshold=0.5,
        metrics="default",
        lr=1e-3,
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    # ------------------------------------------------------------------
    # 3. Train
    # ------------------------------------------------------------------
    trainer = AutoTrainer(
        max_epochs=3,
        accelerator="auto",
    )

    trainer.fit(model, datamodule=data)

    # ------------------------------------------------------------------
    # 4. Direct raw-image inference with per-label sigmoid probabilities
    # ------------------------------------------------------------------
    sample_image = os.path.join(image_dir, "val_0000.jpg")
    probs = model.predict(sample_image, return_probs=True)[0]
    active = [
        f"{name} ({prob:.2f})"
        for name, prob in zip(data.label_names, probs.tolist())
        if prob >= model._threshold
    ]
    print(f"\nPredicted labels (>= {model._threshold}): {active}")


if __name__ == "__main__":
    main()
