"""Train an object detector using CSV-based data loading.

This example demonstrates:
- Using ``DetectionDataModule`` with ``train_csv`` / ``val_csv``
- Rectangular ``image_size=(384, 512)`` (``int | tuple[int, int]``) and ``image_backend``
- Auto-detection of class names from CSV
- One-line detection metrics via ``metrics="default"`` and ``compile_model="auto"``
- Model inspection via ``model.summary()`` and direct raw-image ``model.predict()``

Usage:
    python examples/data_training/csv_detection.py
"""

from __future__ import annotations

import csv
import os
import tempfile

from PIL import Image

from autotimm import (
    AutoTrainer,
    DetectionDataModule,
    ObjectDetector,
)


def create_demo_dataset(root: str, num_images: int = 50) -> tuple[str, str, str]:
    """Create a tiny synthetic detection CSV dataset.

    Returns (train_csv, val_csv, image_dir).
    """
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)

    classes = ["car", "person", "bicycle"]

    for split, n in [("train", num_images), ("val", num_images // 5)]:
        csv_path = os.path.join(root, f"{split}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "x_min", "y_min", "x_max", "y_max", "label"])
            for i in range(n):
                fname = f"{split}_{i:04d}.jpg"
                Image.new("RGB", (640, 480), color=(i * 17 % 256, 80, 120)).save(
                    os.path.join(img_dir, fname)
                )
                # Add 1-3 boxes per image
                for j in range(1 + i % 3):
                    x1 = 20 + j * 100
                    y1 = 30 + j * 80
                    x2 = x1 + 80
                    y2 = y1 + 100
                    label = classes[(i + j) % len(classes)]
                    writer.writerow([fname, x1, y1, x2, y2, label])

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
    #   image_path,x_min,y_min,x_max,y_max,label
    #   img_001.jpg,10,20,100,200,car
    #   img_001.jpg,50,60,150,250,person
    #   img_002.jpg,30,40,120,220,car
    tmpdir = tempfile.mkdtemp()
    train_csv, val_csv, image_dir = create_demo_dataset(tmpdir)

    data = DetectionDataModule(
        train_csv=train_csv,
        val_csv=val_csv,
        image_dir=image_dir,
        image_size=(384, 512),  # Supports int or rectangular (height, width) tuple
        batch_size=8,
        num_workers=0,
        image_backend="opencv",  # Options: "auto", "pil", "opencv"
    )
    data.setup("fit")

    print(f"Classes: {data.class_names}")
    print(f"Num classes: {data.num_classes}")
    print(f"Train images: {len(data.train_dataset)}")
    print(f"Val images: {len(data.val_dataset)}")

    # ------------------------------------------------------------------
    # 2. Create model (supports 5-stage and 4-stage timm backbones)
    # ------------------------------------------------------------------
    model = ObjectDetector(
        backbone="resnet18",  # Or 4-stage backbones like "convnext_tiny"
        num_classes=data.num_classes,
        metrics="default",  # Automatically logs val/map, val/map_50, ...
        lr=1e-4,
        compile_model="auto",
    )

    print(model.summary(input_size=(384, 512))["formatted"])

    # ------------------------------------------------------------------
    # 3. Train
    # ------------------------------------------------------------------
    trainer = AutoTrainer(
        max_epochs=3,
        accelerator="auto",
        gradient_clip_val=1.0,
    )

    trainer.fit(model, datamodule=data)

    # ------------------------------------------------------------------
    # 4. Direct raw-image inference from a file path
    # ------------------------------------------------------------------
    sample_image = os.path.join(image_dir, "val_0000.jpg")
    detections = model.predict(sample_image)
    print(f"\nDetected {len(detections[0]['boxes'])} boxes on {sample_image}")


if __name__ == "__main__":
    main()
