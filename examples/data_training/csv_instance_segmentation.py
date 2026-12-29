"""Train an instance segmentation model using CSV-based data loading.

This example demonstrates:
- Using ``InstanceSegmentationDataModule`` with ``train_csv`` / ``val_csv``
- CSV format with bounding boxes, labels, and per-instance binary mask PNGs
- No ``pycocotools`` required for CSV mode
- Rectangular ``image_size`` support, ``image_backend``, ``metrics="default"``,
  ``compile_model="auto"``, ``model.summary()``, and direct ``model.predict()``

Usage:
    python examples/data_training/csv_instance_segmentation.py
"""

from __future__ import annotations

import csv
import os
import tempfile

import numpy as np
from PIL import Image

from autotimm import (
    AutoTrainer,
    InstanceSegmentationDataModule,
    InstanceSegmentor,
)


def create_demo_dataset(root: str, num_images: int = 30) -> tuple[str, str, str]:
    """Create a tiny synthetic instance segmentation CSV dataset.

    Returns (train_csv, val_csv, data_dir).
    """
    img_dir = os.path.join(root, "images")
    mask_dir = os.path.join(root, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    classes = ["car", "person"]

    for split, n in [("train", num_images), ("val", num_images // 5)]:
        csv_path = os.path.join(root, f"{split}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "image_path",
                    "x_min",
                    "y_min",
                    "x_max",
                    "y_max",
                    "label",
                    "mask_path",
                ]
            )
            for i in range(n):
                img_name = f"{split}_{i:04d}.jpg"
                Image.new("RGB", (160, 128), color=(i * 17 % 256, 80, 120)).save(
                    os.path.join(img_dir, img_name)
                )

                # Add 1-2 instances per image
                for j in range(1 + i % 2):
                    label = classes[(i + j) % len(classes)]
                    mask_name = f"{split}_{i:04d}_{j}.png"

                    mask = np.zeros((128, 160), dtype=np.uint8)
                    x1 = 10 + j * 40
                    y1 = 15 + j * 30
                    x2 = x1 + 50
                    y2 = y1 + 60
                    mask[y1:y2, x1:x2] = 255
                    Image.fromarray(mask, mode="L").save(
                        os.path.join(mask_dir, mask_name)
                    )

                    writer.writerow(
                        [
                            f"images/{img_name}",
                            x1,
                            y1,
                            x2,
                            y2,
                            label,
                            f"masks/{mask_name}",
                        ]
                    )

    return (
        os.path.join(root, "train.csv"),
        os.path.join(root, "val.csv"),
        root,
    )


def main():
    # ------------------------------------------------------------------
    # 1. Prepare data (replace with your own CSV files)
    # ------------------------------------------------------------------
    # In practice your CSV looks like:
    #
    #   image_path,x_min,y_min,x_max,y_max,label,mask_path
    #   images/img001.jpg,10,20,100,200,car,masks/img001_0.png
    #   images/img001.jpg,50,60,150,250,person,masks/img001_1.png
    tmpdir = tempfile.mkdtemp()
    train_csv, val_csv, data_dir = create_demo_dataset(tmpdir)

    data = InstanceSegmentationDataModule(
        train_csv=train_csv,
        val_csv=val_csv,
        image_dir=data_dir,
        image_size=(128, 160),  # Supports int or rectangular (height, width) tuple
        batch_size=4,
        num_workers=0,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )
    data.setup("fit")

    print(f"Train images: {len(data.train_dataset)}")
    print(f"Val images: {len(data.val_dataset)}")

    # ------------------------------------------------------------------
    # 2. Create model with default mask mAP metric
    # ------------------------------------------------------------------
    model = InstanceSegmentor(
        backbone="resnet18",  # Also supports 4-stage backbones like "convnext_tiny"
        num_classes=2,
        metrics="default",  # Automatically logs val/mask_mAP_map
        lr=1e-4,
        compile_model="auto",
    )

    print(model.summary(input_size=(128, 160))["formatted"])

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
    sample_image = os.path.join(data_dir, "images", "val_0000.jpg")
    preds = model.predict(sample_image)
    print(f"\nPredicted {len(preds[0]['boxes'])} instances on {sample_image}")


if __name__ == "__main__":
    main()
