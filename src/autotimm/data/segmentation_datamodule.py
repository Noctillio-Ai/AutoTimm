"""Lightning DataModule for semantic segmentation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from torch import nn
from torch.utils.data import DataLoader

from autotimm.data._image_io import (
    resolve_image_backend,
    sync_datamodule_image_size,
    validate_image_backend,
)
from autotimm.data.segmentation_dataset import (
    SemanticSegmentationDataset,
    collate_segmentation,
)
from autotimm.data.segmentation_transforms import (
    SEGMENTATION_PRESETS,
    get_segmentation_preset,
    segmentation_eval_transforms,
)
from autotimm.data.transform_config import TransformConfig

VALID_SEGMENTATION_FORMATS: tuple[str, ...] = (
    "png",
    "coco",
    "cityscapes",
    "voc",
    "csv",
)


class SegmentationDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for semantic segmentation.

    Args:
        data_dir: Root directory of the dataset
        format: Dataset format ('png', 'coco', 'cityscapes', 'voc', 'csv')
        image_size: Target image size as int (square) or (height, width) tuple
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers. Defaults to ``os.cpu_count()``.
        augmentation_preset: Augmentation preset ('default', 'strong', 'light')
        image_backend: Image decoding backend ('auto', 'pil', 'opencv').
            When 'auto', uses 'opencv' for RGB images. If ``transform_config``
            is provided and ``image_backend == "auto"``, inherits
            ``transform_config.image_backend``.
        custom_train_transforms: Optional custom training transforms
        custom_val_transforms: Optional custom validation transforms
        class_mapping: Optional mapping from dataset class IDs to contiguous IDs
        ignore_index: Index to use for ignored pixels (default: 255)
        transform_config: Optional TransformConfig for unified transform configuration.
            When provided along with backbone, uses model-specific normalization.
        backbone: Optional backbone name or module for model-specific normalization.
        train_csv: Path to training CSV file (used when format='csv').
        val_csv: Path to validation CSV file (used when format='csv').
        test_csv: Path to test CSV file (used when format='csv').
    """

    def __init__(
        self,
        data_dir: str | Path,
        format: str = "png",
        image_size: int | tuple[int, int] = 512,
        batch_size: int = 8,
        num_workers: int = min(os.cpu_count() or 4, 4),
        augmentation_preset: str = "default",
        image_backend: str = "auto",
        custom_train_transforms: Any = None,
        custom_val_transforms: Any = None,
        class_mapping: dict[int, int] | None = None,
        ignore_index: int = 255,
        transform_config: TransformConfig | None = None,
        backbone: str | nn.Module | None = None,
        train_csv: str | Path | None = None,
        val_csv: str | Path | None = None,
        test_csv: str | Path | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.data_dir = Path(data_dir)
        if format not in VALID_SEGMENTATION_FORMATS:
            raise ValueError(
                f"Unsupported segmentation format '{format}'. "
                f"Choose from: {', '.join(VALID_SEGMENTATION_FORMATS)}."
            )
        self.format = format
        self.train_csv = Path(train_csv) if train_csv else None
        self.val_csv = Path(val_csv) if val_csv else None
        self.test_csv = Path(test_csv) if test_csv else None
        if (
            self.train_csv is not None
            or self.val_csv is not None
            or self.test_csv is not None
        ) and self.format != "csv":
            import warnings

            warnings.warn(
                f"train_csv/val_csv/test_csv were provided to SegmentationDataModule "
                f"with format='{self.format}'. CSV paths are ignored unless "
                f"format='csv'.",
                UserWarning,
                stacklevel=2,
            )
        self.image_size, transform_config = sync_datamodule_image_size(
            image_size, 512, transform_config, "SegmentationDataModule"
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        if augmentation_preset not in SEGMENTATION_PRESETS:
            raise ValueError(
                f"Unknown augmentation_preset '{augmentation_preset}'. "
                f"Choose from: {', '.join(SEGMENTATION_PRESETS)}."
            )
        self.augmentation_preset = augmentation_preset

        image_backend = validate_image_backend(image_backend)
        if transform_config is not None and image_backend == "auto":
            image_backend = transform_config.image_backend
        self.image_backend = image_backend
        self._resolved_image_backend = resolve_image_backend(
            self.image_backend, transform_backend="albumentations"
        )

        self.custom_train_transforms = custom_train_transforms
        self.custom_val_transforms = custom_val_transforms
        self.class_mapping = class_mapping
        self.ignore_index = ignore_index
        if (
            transform_config is not None
            and transform_config.ignore_index != self.ignore_index
        ):
            if self.ignore_index != 255 and transform_config.ignore_index == 255:
                transform_config = transform_config.with_overrides(
                    ignore_index=self.ignore_index
                )
            elif self.ignore_index == 255 and transform_config.ignore_index != 255:
                self.ignore_index = transform_config.ignore_index
            else:
                import warnings

                warnings.warn(
                    f"SegmentationDataModule ignore_index ({self.ignore_index}) differs "
                    f"from TransformConfig.ignore_index ({transform_config.ignore_index}). "
                    f"Using SegmentationDataModule.ignore_index={self.ignore_index} for both.",
                    UserWarning,
                    stacklevel=2,
                )
                transform_config = transform_config.with_overrides(
                    ignore_index=self.ignore_index
                )
        self.transform_config = transform_config
        self.backbone = backbone

        # Will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str | None = None):
        """Setup datasets for each stage.

        Args:
            stage: 'fit', 'validate', 'test', or 'predict'
        """
        # Get transforms - TransformConfig takes precedence
        if self.transform_config is not None and self.backbone is not None:
            from autotimm.data.timm_transforms import get_transforms_from_backbone

            train_transforms = get_transforms_from_backbone(
                backbone=self.backbone,
                transform_config=self.transform_config,
                is_train=True,
                task="segmentation",
            )
            val_transforms = get_transforms_from_backbone(
                backbone=self.backbone,
                transform_config=self.transform_config,
                is_train=False,
                task="segmentation",
            )
        elif self.custom_train_transforms is not None:
            train_transforms = self.custom_train_transforms
            if self.custom_val_transforms is not None:
                val_transforms = self.custom_val_transforms
            else:
                val_transforms = segmentation_eval_transforms(
                    image_size=self.image_size
                )
        else:
            train_transforms = get_segmentation_preset(
                preset=self.augmentation_preset,
                image_size=self.image_size,
                train=True,
                ignore_index=self.ignore_index,
            )
            if self.custom_val_transforms is not None:
                val_transforms = self.custom_val_transforms
            else:
                val_transforms = segmentation_eval_transforms(
                    image_size=self.image_size
                )

        # Setup datasets based on stage
        if stage == "fit" or stage is None:
            self.train_dataset = SemanticSegmentationDataset(
                data_dir=self.data_dir,
                split="train",
                format=self.format,
                image_size=self.image_size,
                transforms=train_transforms,
                class_mapping=self.class_mapping,
                ignore_index=self.ignore_index,
                csv_path=self.train_csv,
                image_backend=self._resolved_image_backend,
            )

            # Try to load validation set
            try:
                self.val_dataset = SemanticSegmentationDataset(
                    data_dir=self.data_dir,
                    split="val",
                    format=self.format,
                    image_size=self.image_size,
                    transforms=val_transforms,
                    class_mapping=self.class_mapping,
                    ignore_index=self.ignore_index,
                    csv_path=self.val_csv,
                    image_backend=self._resolved_image_backend,
                )
            except (FileNotFoundError, ValueError):
                # No validation set available
                self.val_dataset = None

        if stage == "validate":
            self.val_dataset = SemanticSegmentationDataset(
                data_dir=self.data_dir,
                split="val",
                format=self.format,
                image_size=self.image_size,
                transforms=val_transforms,
                class_mapping=self.class_mapping,
                ignore_index=self.ignore_index,
                csv_path=self.val_csv,
                image_backend=self._resolved_image_backend,
            )

        if stage == "test":
            self.test_dataset = SemanticSegmentationDataset(
                data_dir=self.data_dir,
                split="test",
                format=self.format,
                image_size=self.image_size,
                transforms=val_transforms,
                class_mapping=self.class_mapping,
                ignore_index=self.ignore_index,
                csv_path=self.test_csv,
                image_backend=self._resolved_image_backend,
            )
        elif stage is None:
            can_load_test = True
            if self.format == "csv" and self.test_csv is None:
                can_load_test = False
            elif self.format == "voc":
                split_file = (
                    self.data_dir / "ImageSets" / "Segmentation" / "test.txt"
                )
                can_load_test = split_file.exists()

            if can_load_test:
                try:
                    self.test_dataset = SemanticSegmentationDataset(
                        data_dir=self.data_dir,
                        split="test",
                        format=self.format,
                        image_size=self.image_size,
                        transforms=val_transforms,
                        class_mapping=self.class_mapping,
                        ignore_index=self.ignore_index,
                        csv_path=self.test_csv,
                        image_backend=self._resolved_image_backend,
                    )
                except (FileNotFoundError, ValueError):
                    self.test_dataset = None
            else:
                self.test_dataset = None

    def train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        if self.train_dataset is None:
            raise RuntimeError("Training dataset not initialized. Call setup() first.")

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_segmentation,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader | None:
        """Get validation dataloader."""
        if self.val_dataset is None:
            return None

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_segmentation,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        if self.test_dataset is None:
            raise RuntimeError("Test dataset not initialized. Call setup() first.")

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_segmentation,
            pin_memory=True,
        )
