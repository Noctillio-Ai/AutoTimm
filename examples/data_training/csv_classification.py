"""Train an image classifier using CSV-based data loading.

This example demonstrates:
- Using ``ImageDataModule`` with ``train_csv`` / ``val_csv`` and ``image_backend``
- Auto-detection of class names from CSV label values
- Balanced sampling for imbalanced CSV datasets
- Concise default metrics via ``metrics="default"`` and ``compile_model="auto"``
- Model inspection via ``model.summary()`` and direct raw-image ``model.predict()``

Usage:
    python examples/data_training/csv_classification.py
"""

from __future__ import annotations

import csv
import os
import tempfile

from PIL import Image

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
)


def create_demo_dataset(root: str, num_images: int = 100) -> tuple[str, str, str]:
    """Create a tiny synthetic CSV dataset for demonstration.

    Returns (train_csv, val_csv, image_dir).
    """
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)

    classes = ["cat", "dog", "bird"]

    for split, n in [("train", num_images), ("val", num_images // 5)]:
        csv_path = os.path.join(root, f"{split}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "label"])
            for i in range(n):
                fname = f"{split}_{i:04d}.jpg"
                Image.new("RGB", (64, 64), color=(i * 17 % 256, 100, 150)).save(
                    os.path.join(img_dir, fname)
                )
                writer.writerow([fname, classes[i % len(classes)]])

    return (
        os.path.join(root, "train.csv"),
        os.path.join(root, "val.csv"),
        img_dir,
    )


def main():
    # ------------------------------------------------------------------
    # 1. Prepare data (replace with your own CSV files and image dir)
    # ------------------------------------------------------------------
    # In practice your CSV looks like:
    #
    #   image_path,label
    #   img_001.jpg,cat
    #   img_002.jpg,dog
    #   img_003.jpg,bird
    tmpdir = tempfile.mkdtemp()
    train_csv, val_csv, image_dir = create_demo_dataset(tmpdir)

    data = ImageDataModule(
        train_csv=train_csv,
        val_csv=val_csv,
        image_dir=image_dir,
        image_size=224,
        batch_size=16,
        num_workers=0,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        balanced_sampling=True,
    )
    data.setup("fit")

    print(f"Classes: {data.class_names}")
    print(f"Num classes: {data.num_classes}")
    print(f"Train samples: {len(data.train_dataset)}")
    print(f"Val samples: {len(data.val_dataset)}")

    # ------------------------------------------------------------------
    # 2. Create model with default metrics
    # ------------------------------------------------------------------
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=data.num_classes,
        metrics="default",  # Configures Accuracy + macro F1 automatically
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
    # 4. Direct raw-image inference from a file path
    # ------------------------------------------------------------------
    sample_image = os.path.join(image_dir, "val_0000.jpg")
    probs = model.predict(sample_image, return_probs=True)
    pred_idx = int(probs.argmax(dim=-1).item())
    print(
        f"\nSample prediction: {data.class_names[pred_idx]} "
        f"(confidence={probs[0, pred_idx]:.3f})"
    )


if __name__ == "__main__":
    main()
