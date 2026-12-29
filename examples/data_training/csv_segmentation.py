"""Train a semantic segmentation model using CSV-based data loading.

This example demonstrates:
- Using ``SegmentationDataModule`` with ``format="csv"``, ``train_csv``, and ``image_backend``
- Rectangular ``image_size`` support (``int | tuple[int, int]``)
- DeepLabV3+ with ``loss_fn="combined"``, ``metrics="default"``, and ``compile_model="auto"``
- Model inspection via ``model.summary()`` and direct raw-image ``model.predict()``

Usage:
    python examples/data_training/csv_segmentation.py
"""

from __future__ import annotations

import csv
import os
import tempfile

import numpy as np
from PIL import Image

from autotimm import (
    AutoTrainer,
    SegmentationDataModule,
    SemanticSegmentor,
)


def create_demo_dataset(
    root: str, num_images: int = 30, num_classes: int = 5
) -> tuple[str, str, str]:
    """Create a tiny synthetic segmentation CSV dataset.

    Returns (train_csv, val_csv, data_dir).
    """
    img_dir = os.path.join(root, "images")
    mask_dir = os.path.join(root, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for split, n in [("train", num_images), ("val", num_images // 5)]:
        csv_path = os.path.join(root, f"{split}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "mask_path"])
            for i in range(n):
                img_name = f"{split}_{i:04d}.jpg"
                mask_name = f"{split}_{i:04d}.png"

                Image.new("RGB", (160, 128), color=(i * 17 % 256, 80, 120)).save(
                    os.path.join(img_dir, img_name)
                )

                mask = np.random.randint(0, num_classes, (128, 160), dtype=np.uint8)
                Image.fromarray(mask, mode="L").save(os.path.join(mask_dir, mask_name))

                writer.writerow([f"images/{img_name}", f"masks/{mask_name}"])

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
    #   image_path,mask_path
    #   images/img001.jpg,masks/mask001.png
    #   images/img002.jpg,masks/mask002.png
    tmpdir = tempfile.mkdtemp()
    num_classes = 5
    train_csv, val_csv, data_dir = create_demo_dataset(tmpdir, num_classes=num_classes)

    data = SegmentationDataModule(
        data_dir=data_dir,
        format="csv",
        train_csv=train_csv,
        val_csv=val_csv,
        image_size=(128, 160),  # Supports int or rectangular (height, width) tuple
        batch_size=4,
        num_workers=0,
        augmentation_preset="default",
        image_backend="pil",  # Options: "auto", "pil", "opencv"
    )

    # ------------------------------------------------------------------
    # 2. Create model with combined loss and default IoU metrics
    # ------------------------------------------------------------------
    model = SemanticSegmentor(
        backbone="resnet18",
        num_classes=num_classes,
        head_type="deeplabv3plus",
        loss_fn="combined",
        metrics="default",  # Registers multiclass JaccardIndex (val/iou, test/iou)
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
        checkpoint_monitor="val/iou",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)

    # ------------------------------------------------------------------
    # 4. Direct raw-image inference from a file path
    # ------------------------------------------------------------------
    sample_image = os.path.join(data_dir, "images", "val_0000.jpg")
    pred_mask = model.predict(sample_image)
    print(f"\nPredicted mask shape: {tuple(pred_mask.shape)}")


if __name__ == "__main__":
    main()
