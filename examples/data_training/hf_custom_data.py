"""Custom datasets, advanced augmentation, and data validation with HF Hub models.

This example is a self-contained guide demonstrating modern AutoTimm data
patterns paired with Hugging Face Hub timm backbones (``hf-hub:timm/...``):
- Custom folder datasets with ``TransformConfig`` and ``image_backend``
- Native CSV dataset loading (``ImageDataModule(train_csv=...)``)
- Built-in augmentation presets (RandAugment, TrivialAugment, AutoAugment,
  Albumentations ``"strong"``) and built-in MixUp (``mixup_alpha``)
- Imbalanced datasets via ``balanced_sampling=True``
- Native multi-label classification (``MultiLabelImageDataModule`` + ``multi_label=True``)
- Dataset quality validation helper (corrupted/grayscale/duplicate detection)

Usage:
    python examples/data_training/hf_custom_data.py
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image


def validate_dataset(data_dir: str | Path) -> dict:
    """Validate image files under ``data_dir`` for common quality issues."""
    root = Path(data_dir)
    image_paths = sorted(
        list(root.rglob("*.jpg"))
        + list(root.rglob("*.jpeg"))
        + list(root.rglob("*.png"))
    )

    sizes: list[tuple[int, int]] = []
    channels: list[int] = []
    corrupted: list[tuple[Path, str]] = []
    seen_hashes: set[str] = set()
    duplicates: list[Path] = []

    for img_path in image_paths:
        try:
            with Image.open(img_path) as img:
                img.load()
                sizes.append(img.size)
                channels.append(len(img.getbands()))
                digest = hashlib.md5(img.tobytes()).hexdigest()
                if digest in seen_hashes:
                    duplicates.append(img_path)
                seen_hashes.add(digest)
        except Exception as exc:
            corrupted.append((img_path, str(exc)))

    return {
        "total_images": len(image_paths),
        "corrupted": corrupted,
        "duplicates": duplicates,
        "size_counts": Counter(sizes),
        "channel_counts": Counter(channels),
    }


def example_1_custom_folder_dataset():
    """Example 1: Custom ImageFolder dataset with TransformConfig and HF Hub model."""
    print("=" * 80)
    print("Example 1: Custom Folder Dataset + TransformConfig + HF Hub Model")
    print("=" * 80)

    print(
        """
Expected directory structure:
    /path/to/dataset/
      train/
        class_1/*.jpg
        class_2/*.jpg
      val/
        class_1/*.jpg
        class_2/*.jpg

Code:
    from autotimm import (
        AutoTrainer,
        ImageClassifier,
        ImageDataModule,
        TransformConfig,
    )

    backbone = "hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k"

    transform_config = TransformConfig(
        preset="strong",
        backend="albumentations",
        image_backend="auto",  # Options: "auto", "pil", "opencv"
        image_size=224,
        use_timm_config=True,
    )

    data = ImageDataModule(
        data_dir="/path/to/dataset",
        batch_size=32,
        num_workers=4,
        transform_config=transform_config,
        backbone=backbone,
    )
    data.setup("fit")

    model = ImageClassifier(
        backbone=backbone,
        num_classes=data.num_classes,
        metrics="default",
        transform_config=transform_config,
        compile_model="auto",
    )
    print(model.summary()["formatted"])

    trainer = AutoTrainer(max_epochs=10, precision="bf16-mixed")
    trainer.fit(model, datamodule=data)

    # Direct raw-image inference
    probs = model.predict("/path/to/test.jpg", return_probs=True)
"""
    )


def example_2_csv_manifest_dataset():
    """Example 2: Native CSV loading with ImageDataModule."""
    print("=" * 80)
    print("Example 2: Native CSV Loading (no custom Dataset class required)")
    print("=" * 80)

    print(
        """
CSV format (train.csv / val.csv):
    image_path,label
    img_001.jpg,cat
    img_002.jpg,dog
    img_003.jpg,bird

Code:
    from autotimm import AutoTrainer, ImageClassifier, ImageDataModule

    data = ImageDataModule(
        train_csv="train.csv",
        val_csv="val.csv",
        image_dir="./images",
        image_size=224,
        batch_size=32,
        num_workers=4,
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )
    data.setup("fit")

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet50.a1_in1k",
        num_classes=data.num_classes,
        metrics="default",
        compile_model="auto",
    )
    AutoTrainer(max_epochs=10).fit(model, datamodule=data)

See examples/data_training/csv_classification.py for a runnable end-to-end script.
"""
    )


def example_3_advanced_augmentation():
    """Example 3: Built-in augmentation presets and MixUp."""
    print("=" * 80)
    print("Example 3: Built-in Augmentation Presets & MixUp")
    print("=" * 80)

    print(
        """
Torchvision presets:  "default", "light", "autoaugment", "randaugment", "trivialaugment"
Albumentations presets: "default", "light", "strong"

Code:
    from autotimm import ImageClassifier, ImageDataModule, TransformConfig

    # TrivialAugment / RandAugment with torchvision
    tv_config = TransformConfig(
        backend="torchvision",
        preset="randaugment",
        randaugment_num_ops=2,
        randaugment_magnitude=9,
        image_size=224,
    )

    # Strong geometric + photometric augmentation with Albumentations
    albu_config = TransformConfig(
        backend="albumentations",
        preset="strong",
        image_backend="opencv",
        image_size=224,
    )

    data = ImageDataModule(
        data_dir="/path/to/dataset",
        transform_config=albu_config,
        backbone="hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k",
    )

    # Enable MixUp and label smoothing directly on ImageClassifier
    model = ImageClassifier(
        backbone="hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k",
        num_classes=10,
        metrics="default",
        mixup_alpha=0.2,
        label_smoothing=0.1,
        compile_model="auto",
    )
"""
    )


def example_4_imbalanced_datasets():
    """Example 4: Handling imbalanced datasets with balanced_sampling."""
    print("=" * 80)
    print("Example 4: Imbalanced Datasets with balanced_sampling=True")
    print("=" * 80)

    print(
        """
Code:
    from autotimm import AutoTrainer, ImageClassifier, ImageDataModule, LoggingConfig

    data = ImageDataModule(
        data_dir="/path/to/imbalanced_dataset",
        image_size=224,
        batch_size=32,
        balanced_sampling=True,  # Uses WeightedRandomSampler automatically
    )
    data.setup("fit")
    print(data.summary())

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet50.a1_in1k",
        num_classes=data.num_classes,
        metrics="default",
        logging_config=LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=False,
            log_confusion_matrix=True,
        ),
        compile_model="auto",
    )
    AutoTrainer(
        max_epochs=20,
        checkpoint_monitor="val/f1",
        checkpoint_mode="max",
    ).fit(model, datamodule=data)

See examples/data_training/balanced_sampling.py for custom per-class metrics.
"""
    )


def example_5_multi_label_classification():
    """Example 5: Native multi-label classification."""
    print("=" * 80)
    print("Example 5: Native Multi-Label Classification")
    print("=" * 80)

    print(
        """
CSV format (train.csv):
    image_path,cat,dog,outdoor,indoor
    img_001.jpg,1,0,1,0
    img_002.jpg,0,1,0,1

Code:
    from autotimm import AutoTrainer, ImageClassifier, MultiLabelImageDataModule

    data = MultiLabelImageDataModule(
        train_csv="train.csv",
        val_csv="val.csv",
        image_dir="./images",
        image_size=224,
        batch_size=32,
        image_backend="auto",
    )
    data.setup("fit")

    model = ImageClassifier(
        backbone="hf-hub:timm/convnext_tiny.fb_in1k",
        num_classes=len(data.label_names),
        multi_label=True,       # Uses BCEWithLogitsLoss + sigmoid predictions
        threshold=0.5,
        metrics="default",      # Auto-configures MultilabelAccuracy + MultilabelF1Score
        compile_model="auto",
    )
    AutoTrainer(max_epochs=10).fit(model, datamodule=data)

See examples/data_training/multilabel_classification.py for a runnable script.
"""
    )


def example_6_data_validation():
    """Example 6: Programmatic dataset validation helper."""
    print("=" * 80)
    print("Example 6: Dataset Validation & Quality Checks")
    print("=" * 80)

    print(
        """
Call ``validate_dataset("/path/to/dataset")`` from this module before training
to check for:
  - Corrupted or unreadable images
  - Exact duplicate images (MD5 digest check)
  - Grayscale images mixed into an RGB dataset
  - Unexpected image dimensions
"""
    )


def main():
    """Print the modern custom data guide."""
    print("\n" + "=" * 80)
    print("Custom Datasets & Advanced Augmentation with HuggingFace Hub Models")
    print("=" * 80)

    example_1_custom_folder_dataset()
    example_2_csv_manifest_dataset()
    example_3_advanced_augmentation()
    example_4_imbalanced_datasets()
    example_5_multi_label_classification()
    example_6_data_validation()


if __name__ == "__main__":
    main()
