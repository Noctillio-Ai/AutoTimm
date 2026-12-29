"""Comprehensive regression tests for bugs fixed in autotimm.data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

from autotimm.data.datamodule import (
    ImageDataModule,
    _RGBConvertWrapper,
)
from autotimm.data.dataset import CSVImageDataset
from autotimm.data.detection_datamodule import DetectionDataModule
from autotimm.data.detection_dataset import (
    COCODetectionDataset,
    CSVDetectionDataset,
)
from autotimm.data.instance_datamodule import InstanceSegmentationDataModule
from autotimm.data.instance_dataset import (
    COCOInstanceDataset,
    CSVInstanceDataset,
)
from autotimm.data.multilabel_datamodule import MultiLabelImageDataModule
from autotimm.data.preset_manager import recommend_backend
from autotimm.data.segmentation_datamodule import SegmentationDataModule
from autotimm.data.segmentation_dataset import SemanticSegmentationDataset
from autotimm.data.segmentation_transforms import (
    get_segmentation_preset,
    instance_segmentation_transforms,
    segmentation_train_transforms,
)
from autotimm.data.timm_transforms import (
    _create_albumentations_transforms,
    get_transforms_from_backbone,
)
from autotimm.data.transform_config import TransformConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_rgb(path: Path, size: tuple[int, int] = (64, 64), color=(100, 120, 140)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def _save_mask_l(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def _save_mask_palettized(path: Path, arr: np.ndarray):
    """Save a Pascal VOC-style mode='P' palettized PNG mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr.astype(np.uint8), mode="P")
    # Standard-like VOC palette: distinct RGB colors whose grayscale luminance != index
    palette = [0] * (256 * 3)
    # index 0 -> (0, 0, 0)
    # index 1 -> (128, 0, 0)  (luminance ~38, NOT 1)
    palette[1 * 3 : 1 * 3 + 3] = [128, 0, 0]
    # index 2 -> (0, 128, 0)  (luminance ~75, NOT 2)
    palette[2 * 3 : 2 * 3 + 3] = [0, 128, 0]
    # index 15 -> (192, 128, 128)
    palette[15 * 3 : 15 * 3 + 3] = [192, 128, 128]
    # index 255 -> (224, 224, 192) (luminance ~220, NOT 255)
    palette[255 * 3 : 255 * 3 + 3] = [224, 224, 192]
    img.putpalette(palette)
    img.save(path)


def _create_coco_instance_dir(
    root: Path,
    split: str = "train",
    annotations: list[dict] | None = None,
    img_size: tuple[int, int] = (64, 64),
):
    """Create a minimal COCO instance segmentation directory."""
    img_dir = root / split
    ann_dir = root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    _save_rgb(img_dir / "img0.jpg", size=img_size)

    if annotations is None:
        # Two disjoint instances: left [4, 4, 20, 20] (cat 10), right [40, 4, 58, 20] (cat 20)
        annotations = [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 10,
                "bbox": [4, 4, 16, 16],
                "area": 256.0,
                "iscrowd": 0,
                "segmentation": [[4, 4, 20, 4, 20, 20, 4, 20]],
                "num_keypoints": 2,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 20,
                "bbox": [40, 4, 18, 16],
                "area": 288.0,
                "iscrowd": 0,
                "segmentation": [[40, 4, 58, 4, 58, 20, 40, 20]],
                "num_keypoints": 5,
            },
        ]

    coco = {
        "images": [
            {
                "id": 1,
                "file_name": "img0.jpg",
                "width": img_size[0],
                "height": img_size[1],
            }
        ],
        "categories": [
            {"id": 10, "name": "cat"},
            {"id": 20, "name": "dog"},
        ],
        "annotations": annotations,
    }
    with open(ann_dir / f"instances_{split}.json", "w") as f:
        json.dump(coco, f)


def _create_coco_detection_dir(
    root: Path,
    annotations: list[dict],
    img_size: tuple[int, int] = (64, 64),
):
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    _save_rgb(img_dir / "img0.jpg", size=img_size)
    ann_path = root / "ann.json"
    coco = {
        "images": [
            {
                "id": 1,
                "file_name": "img0.jpg",
                "width": img_size[0],
                "height": img_size[1],
            }
        ],
        "categories": [
            {"id": 1, "name": "cat"},
            {"id": 2, "name": "dog"},
        ],
        "annotations": annotations,
    }
    with open(ann_path, "w") as f:
        json.dump(coco, f)
    return img_dir, ann_path


# ---------------------------------------------------------------------------
# Bug 1: Instance segmentation bbox & mask desync + empty bbox shape + validation
# ---------------------------------------------------------------------------


class TestInstanceSegmentationRegressions:
    def test_csv_instance_mask_sync_when_first_bbox_filtered(self, tmp_path):
        """Dropping instance 0 via crop must keep instance 1's label and mask."""
        _save_rgb(tmp_path / "img.jpg", size=(64, 64))
        m0 = np.zeros((64, 64), dtype=np.uint8)
        m0[4:20, 4:20] = 255
        m1 = np.zeros((64, 64), dtype=np.uint8)
        m1[4:20, 40:58] = 255
        _save_mask_l(tmp_path / "m0.png", m0)
        _save_mask_l(tmp_path / "m1.png", m1)

        csv_path = tmp_path / "inst.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["image_path", "x_min", "y_min", "x_max", "y_max", "label", "mask_path"]
            )
            writer.writerow(["img.jpg", 4, 4, 20, 20, "cat", "m0.png"])
            writer.writerow(["img.jpg", 40, 4, 58, 20, "dog", "m1.png"])

        # Crop right half: drops 'cat' (idx 0), keeps 'dog' (idx 1)
        crop_right = A.Compose(
            [
                A.Crop(x_min=32, y_min=0, x_max=64, y_max=64),
                A.Normalize(),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc", label_fields=["labels"], min_visibility=0.5
            ),
        )
        ds = CSVInstanceDataset(csv_path, image_dir=tmp_path, transform=crop_right)
        sample = ds[0]

        assert sample["boxes"].shape == (1, 4)
        assert sample["labels"].shape == (1,)
        assert sample["labels"][0].item() == ds.class_to_idx["dog"]
        assert sample["masks"].shape == (1, 64, 32)
        # Mask must be m1 cropped to right half (non-zero in [4:20, 8:26])
        assert sample["masks"][0].sum().item() == 16 * 18
        assert sample["masks"][0, 10, 12].item() == 1.0

    def test_csv_instance_empty_after_crop_has_0x4_boxes(self, tmp_path):
        """When all bboxes are filtered out, boxes must be (0, 4) and masks (0, H, W)."""
        _save_rgb(tmp_path / "img.jpg", size=(64, 64))
        m0 = np.zeros((64, 64), dtype=np.uint8)
        m0[4:20, 4:20] = 255
        _save_mask_l(tmp_path / "m0.png", m0)

        csv_path = tmp_path / "inst.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["image_path", "x_min", "y_min", "x_max", "y_max", "label", "mask_path"]
            )
            writer.writerow(["img.jpg", 4, 4, 20, 20, "cat", "m0.png"])

        crop_empty = A.Compose(
            [
                A.Crop(x_min=0, y_min=40, x_max=64, y_max=64),
                A.Normalize(),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc", label_fields=["labels"], min_visibility=0.5
            ),
        )
        ds = CSVInstanceDataset(csv_path, image_dir=tmp_path, transform=crop_empty)
        sample = ds[0]

        assert sample["boxes"].shape == (0, 4)
        assert sample["boxes"].dtype == torch.float32
        assert sample["labels"].shape == (0,)
        assert sample["labels"].dtype == torch.long
        assert sample["masks"].shape == (0, 24, 64)
        assert sample["masks"].dtype == torch.float32

    def test_csv_instance_clips_and_skips_degenerate_boxes(self, tmp_path):
        _save_rgb(tmp_path / "img.jpg", size=(64, 64))
        m = np.ones((64, 64), dtype=np.uint8) * 255
        _save_mask_l(tmp_path / "m.png", m)

        csv_path = tmp_path / "inst.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["image_path", "x_min", "y_min", "x_max", "y_max", "label", "mask_path"]
            )
            # Degenerate (x2 <= x1)
            writer.writerow(["img.jpg", 20, 10, 10, 30, "cat", "m.png"])
            # Completely outside image
            writer.writerow(["img.jpg", 100, 100, 120, 120, "cat", "m.png"])
            # Partially out of bounds -> should be clipped to [0, 0, 64, 64]
            writer.writerow(["img.jpg", -10, -5, 80, 70, "dog", "m.png"])

        ds = CSVInstanceDataset(csv_path, image_dir=tmp_path)
        sample = ds[0]
        assert sample["boxes"].shape == (1, 4)
        assert torch.allclose(sample["boxes"][0], torch.tensor([0.0, 0.0, 64.0, 64.0]))
        assert sample["masks"].shape == (1, 64, 64)

    def test_coco_instance_mask_sync_and_empty_shape(self, tmp_path):
        pytest.importorskip("pycocotools")
        _create_coco_instance_dir(tmp_path, split="train")

        crop_right = A.Compose(
            [
                A.Crop(x_min=32, y_min=0, x_max=64, y_max=64),
                A.Normalize(),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc", label_fields=["labels"], min_visibility=0.5
            ),
        )
        ds = COCOInstanceDataset(tmp_path, split="train", transforms=crop_right)
        sample = ds[0]
        assert sample["boxes"].shape == (1, 4)
        assert sample["labels"].shape == (1,)
        assert sample["labels"][0].item() == 1  # cat_id 20 -> label 1
        assert sample["masks"].shape == (1, 64, 32)
        assert sample["masks"][0].sum().item() > 0

        # Crop empty region -> (0, 4) boxes and (0, H, W) masks
        crop_empty = A.Compose(
            [
                A.Crop(x_min=0, y_min=40, x_max=64, y_max=64),
                A.Normalize(),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc", label_fields=["labels"], min_visibility=0.5
            ),
        )
        ds_empty = COCOInstanceDataset(tmp_path, split="train", transforms=crop_empty)
        sample_empty = ds_empty[0]
        assert sample_empty["boxes"].shape == (0, 4)
        assert sample_empty["labels"].shape == (0,)
        assert sample_empty["masks"].shape == (0, 24, 64)

    def test_coco_instance_empty_segmentation_missing_area_and_clipping(self, tmp_path):
        pytest.importorskip("pycocotools")
        anns = [
            # Empty segmentation list -> should be skipped without error
            {
                "id": 1,
                "image_id": 1,
                "category_id": 10,
                "bbox": [5, 5, 20, 20],
                "area": 400.0,
                "iscrowd": 0,
                "segmentation": [],
            },
            # Degenerate w=0 -> should be skipped
            {
                "id": 2,
                "image_id": 1,
                "category_id": 10,
                "bbox": [5, 5, 0, 20],
                "iscrowd": 0,
                "segmentation": [[5, 5, 10, 5, 10, 25, 5, 25]],
            },
            # Missing 'area' (fallback w*h = 20*20 = 400 >= min_area=100) + out-of-bounds box
            {
                "id": 3,
                "image_id": 1,
                "category_id": 20,
                "bbox": [-5, 10, 80, 20],
                "iscrowd": 0,
                "segmentation": [[0, 10, 64, 10, 64, 30, 0, 30]],
            },
        ]
        _create_coco_instance_dir(tmp_path, split="train", annotations=anns)
        ds = COCOInstanceDataset(tmp_path, split="train", min_area=100.0)
        sample = ds[0]

        assert sample["boxes"].shape == (1, 4)
        assert torch.allclose(sample["boxes"][0], torch.tensor([0.0, 10.0, 64.0, 30.0]))
        assert sample["labels"].tolist() == [1]


# ---------------------------------------------------------------------------
# Bug 2: Pascal VOC palettized masks + SemanticSegmentationDataset bugs
# ---------------------------------------------------------------------------


class TestSemanticSegmentationDatasetRegressions:
    def test_voc_palettized_mask_preserves_palette_indices(self, tmp_path):
        (tmp_path / "JPEGImages").mkdir()
        (tmp_path / "SegmentationClass").mkdir()
        _save_rgb(tmp_path / "JPEGImages" / "0001.jpg", size=(32, 32))

        mask_arr = np.zeros((32, 32), dtype=np.uint8)
        mask_arr[0:10, 0:10] = 1
        mask_arr[10:20, 10:20] = 2
        mask_arr[20:30, 20:30] = 15
        mask_arr[30:32, 30:32] = 255
        _save_mask_palettized(tmp_path / "SegmentationClass" / "0001.png", mask_arr)

        ds = SemanticSegmentationDataset(data_dir=tmp_path, split="train", format="voc")
        sample = ds[0]
        mask = sample["mask"]

        assert mask.dtype == torch.long
        assert set(mask.unique().tolist()) == {0, 1, 2, 15, 255}
        assert mask[5, 5].item() == 1
        assert mask[15, 15].item() == 2
        assert mask[25, 25].item() == 15
        assert mask[31, 31].item() == 255

    def test_missing_or_corrupt_image_and_mask_raise_cleanly(self, tmp_path):
        images_dir = tmp_path / "train" / "images"
        masks_dir = tmp_path / "train" / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)

        # Write corrupt image and valid mask
        (images_dir / "a.jpg").write_bytes(b"not an image")
        _save_mask_l(masks_dir / "a.png", np.zeros((16, 16), dtype=np.uint8))

        ds = SemanticSegmentationDataset(data_dir=tmp_path, split="train", format="png")
        with pytest.raises(RuntimeError, match="Failed to load image"):
            _ = ds[0]

        # Fix image, corrupt mask
        _save_rgb(images_dir / "a.jpg", size=(16, 16))
        (masks_dir / "a.png").write_bytes(b"not a mask")
        with pytest.raises(RuntimeError, match="Failed to load mask"):
            _ = ds[0]

    def test_negative_and_large_ignore_index_no_uint8_overflow(self, tmp_path):
        images_dir = tmp_path / "train" / "images"
        masks_dir = tmp_path / "train" / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        _save_rgb(images_dir / "a.jpg", size=(32, 32))
        mask_arr = np.full((32, 32), 7, dtype=np.uint8)
        mask_arr[0:16, 0:16] = 1
        _save_mask_l(masks_dir / "a.png", mask_arr)

        # Negative ignore_index=-100 with class_mapping & Albumentations transforms
        tfm = segmentation_train_transforms(image_size=32, ignore_index=-100)
        ds_neg = SemanticSegmentationDataset(
            data_dir=tmp_path,
            split="train",
            format="png",
            class_mapping={1: 0},
            ignore_index=-100,
            transforms=tfm,
        )
        sample_neg = ds_neg[0]
        assert -100 in sample_neg["mask"].unique().tolist()
        assert 156 not in sample_neg["mask"].unique().tolist()  # uint8(-100) == 156

        # Large ignore_index=300 without transforms (missing mask_path fallback)
        ds_large = SemanticSegmentationDataset(
            data_dir=tmp_path,
            split="train",
            format="png",
            class_mapping={1: 0},
            ignore_index=300,
            transforms=None,
        )
        sample_large = ds_large[0]
        assert 300 in sample_large["mask"].unique().tolist()
        assert 44 not in sample_large["mask"].unique().tolist()  # uint8(300) == 44

    def test_image_size_honored_when_transforms_is_none(self, tmp_path):
        images_dir = tmp_path / "train" / "images"
        masks_dir = tmp_path / "train" / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        _save_rgb(images_dir / "a.jpg", size=(64, 48))
        mask_arr = np.zeros((48, 64), dtype=np.uint8)
        mask_arr[:, 32:] = 3
        _save_mask_l(masks_dir / "a.png", mask_arr)

        ds = SemanticSegmentationDataset(
            data_dir=tmp_path,
            split="train",
            format="png",
            image_size=32,
            transforms=None,
        )
        sample = ds[0]
        assert sample["image"].shape == (3, 32, 32)
        assert sample["mask"].shape == (32, 32)
        assert sample["orig_size"].tolist() == [48, 64]
        # Nearest-neighbor resize preserves exact class labels {0, 3}
        assert set(sample["mask"].unique().tolist()) == {0, 3}

    def test_csv_format_validation_and_column_selection(self, tmp_path):
        # Fewer than 2 columns raises ValueError
        bad_csv = tmp_path / "bad.csv"
        with open(bad_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path"])
            writer.writerow(["img.jpg"])

        with pytest.raises(ValueError, match="at least 2 columns"):
            SemanticSegmentationDataset(
                data_dir=tmp_path, format="csv", csv_path=bad_csv
            )

        # Reversed columns where 'image_path' is column 1 and mask column is 'seg'
        _save_rgb(tmp_path / "img.jpg", size=(16, 16))
        _save_mask_l(tmp_path / "seg.png", np.ones((16, 16), dtype=np.uint8) * 2)
        rev_csv = tmp_path / "rev.csv"
        with open(rev_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seg", "image_path"])
            writer.writerow(["seg.png", "img.jpg"])

        ds = SemanticSegmentationDataset(
            data_dir=tmp_path, format="csv", csv_path=rev_csv
        )
        assert ds.samples[0]["image_path"].endswith("img.jpg")
        assert ds.samples[0]["mask_path"].endswith("seg.png")
        sample = ds[0]
        assert sample["mask"].unique().tolist() == [2]


# ---------------------------------------------------------------------------
# Bug 3: Segmentation transforms hardcoded fill_mask=255
# ---------------------------------------------------------------------------


class TestSegmentationTransformIgnoreIndex:
    def test_segmentation_train_transforms_uses_ignore_index(self):
        tfm = segmentation_train_transforms(image_size=64, ignore_index=99)
        pad_transforms = [t for t in tfm.transforms if isinstance(t, A.PadIfNeeded)]
        assert len(pad_transforms) == 1
        assert pad_transforms[0].fill_mask == 99

    def test_get_segmentation_preset_propagates_ignore_index(self):
        for preset in ("default", "strong"):
            tfm = get_segmentation_preset(
                preset=preset, image_size=64, train=True, ignore_index=77
            )
            pad_transforms = [t for t in tfm.transforms if isinstance(t, A.PadIfNeeded)]
            assert pad_transforms[0].fill_mask == 77

    def test_segmentation_datamodule_passes_ignore_index_to_transforms(self, tmp_path):
        images_dir = tmp_path / "train" / "images"
        masks_dir = tmp_path / "train" / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        # Small 16x16 image so PadIfNeeded(64, 64) definitely pads the mask
        _save_rgb(images_dir / "a.jpg", size=(16, 16))
        _save_mask_l(masks_dir / "a.png", np.ones((16, 16), dtype=np.uint8))

        dm = SegmentationDataModule(
            data_dir=tmp_path,
            format="png",
            image_size=64,
            batch_size=1,
            num_workers=0,
            ignore_index=42,
        )
        dm.setup("fit")

        pad_transforms = [
            t
            for t in dm.train_dataset.transforms.transforms
            if isinstance(t, A.PadIfNeeded)
        ]
        assert pad_transforms[0].fill_mask == 42

        sample = dm.train_dataset[0]
        assert 42 in sample["mask"].unique().tolist()
        assert 255 not in sample["mask"].unique().tolist()


# ---------------------------------------------------------------------------
# Bug 4: MNIST / FashionMNIST under default transform_backend="torchvision"
# ---------------------------------------------------------------------------


class TestGrayscaleBuiltinDatasetRegressions:
    def test_rgb_convert_wrapper_handles_grayscale_and_rgb(self):
        from autotimm.data.transforms import default_eval_transforms

        wrapper = _RGBConvertWrapper(default_eval_transforms(32))

        gray_img = Image.new("L", (28, 28), color=128)
        out_gray = wrapper(gray_img)
        assert out_gray.shape == (3, 32, 32)

        rgb_img = Image.new("RGB", (28, 28), color=(10, 20, 30))
        out_rgb = wrapper(rgb_img)
        assert out_rgb.shape == (3, 32, 32)

    def test_mnist_setup_builtin_torchvision_handles_grayscale_offline(self, tmp_path):
        """Simulate MNIST (mode='L' PIL images) under default torchvision backend."""

        class _FakeMNIST:
            classes = [str(i) for i in range(10)]

            def __init__(self, root, train=True, transform=None, download=False):
                self.transform = transform
                self.targets = torch.tensor([i % 10 for i in range(10)])

            def __len__(self):
                return 10

            def __getitem__(self, idx):
                img = Image.new("L", (28, 28), color=idx * 20)
                if self.transform is not None:
                    img = self.transform(img)
                return img, int(self.targets[idx])

        dm = ImageDataModule(
            data_dir=tmp_path,
            dataset_name="MNIST",
            image_size=32,
            batch_size=4,
            num_workers=0,
            val_split=0.2,
        )
        with patch.dict(ImageDataModule.BUILTIN_DATASETS, {"MNIST": _FakeMNIST}):
            dm.setup("fit")
            dm.setup("test")

        train_img, _ = dm.train_dataset[0]
        val_img, _ = dm.val_dataset[0]
        test_img, _ = dm.test_dataset[0]
        assert train_img.shape == (3, 32, 32)
        assert val_img.shape == (3, 32, 32)
        assert test_img.shape == (3, 32, 32)


# ---------------------------------------------------------------------------
# Bug 5: get_transforms_from_backbone & _create_albumentations_transforms
# ---------------------------------------------------------------------------


class TestTimmTransformsRegressions:
    @pytest.mark.parametrize(
        "task", ["detection", "segmentation", "instance_segmentation"]
    )
    def test_non_classification_torchvision_routes_to_albumentations(self, task):
        cfg = TransformConfig(backend="torchvision", image_size=64)
        with pytest.warns(
            UserWarning, match="Automatically routing to the 'albumentations'"
        ):
            tfm = get_transforms_from_backbone(
                "resnet18", cfg, is_train=False, task=task
            )
        assert isinstance(tfm, A.Compose)
        # Eval for non-classification must NOT center-crop
        assert not any(isinstance(t, A.CenterCrop) for t in tfm.transforms)
        resize_t = [t for t in tfm.transforms if isinstance(t, A.Resize)]
        assert len(resize_t) == 1
        assert resize_t[0].height == 64
        assert resize_t[0].width == 64

    def test_classification_albumentations_honors_crop_pct_and_interpolation(self):
        cfg = TransformConfig(
            backend="albumentations",
            image_size=64,
            crop_pct=0.5,
            interpolation="bilinear",
            use_timm_config=False,
        )
        tfm = get_transforms_from_backbone(
            "resnet18", cfg, is_train=False, task="classification"
        )
        resize_t = [t for t in tfm.transforms if isinstance(t, A.Resize)][0]
        crop_t = [t for t in tfm.transforms if isinstance(t, A.CenterCrop)][0]
        assert resize_t.height == 128  # 64 / 0.5
        assert resize_t.interpolation == cv2.INTER_LINEAR
        assert crop_t.height == 64

    def test_albumentations_strong_affine_uses_ignore_index(self):
        tfm = _create_albumentations_transforms(
            image_size=64,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            preset="strong",
            is_train=True,
            task="segmentation",
            ignore_index=123,
            interpolation="nearest",
        )
        affine_t = [t for t in tfm.transforms if isinstance(t, A.Affine)][0]
        assert affine_t.fill_mask == 123
        assert affine_t.interpolation == cv2.INTER_NEAREST

    @pytest.mark.parametrize(
        "bbox_format", ["coco", "pascal_voc", "yolo", "albumentations"]
    )
    def test_detection_datasets_adapt_to_bbox_format(self, tmp_path, bbox_format):
        # Create a 64x64 image with box [16, 16, 48, 48] (in 32x32 resized -> [8, 8, 24, 24])
        cfg = TransformConfig(
            backend="albumentations",
            image_size=32,
            bbox_format=bbox_format,
            use_timm_config=False,
        )
        eval_tfm = get_transforms_from_backbone(
            "resnet18", cfg, is_train=False, task="detection"
        )

        # Test COCODetectionDataset
        coco_dir = tmp_path / f"coco_{bbox_format}"
        img_dir, ann_path = _create_coco_detection_dir(
            coco_dir,
            annotations=[
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [16, 16, 32, 32],
                    "area": 1024.0,
                    "iscrowd": 0,
                }
            ],
            img_size=(64, 64),
        )
        coco_ds = COCODetectionDataset(img_dir, ann_path, transform=eval_tfm)
        coco_sample = coco_ds[0]
        assert coco_sample["image"].shape == (3, 32, 32)
        assert torch.allclose(
            coco_sample["boxes"],
            torch.tensor([[8.0, 8.0, 24.0, 24.0]]),
            atol=1e-3,
        )

        # Test CSVDetectionDataset
        csv_dir = tmp_path / f"csv_{bbox_format}"
        _save_rgb(csv_dir / "img0.jpg", size=(64, 64))
        csv_path = csv_dir / "det.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "x_min", "y_min", "x_max", "y_max", "label"])
            writer.writerow(["img0.jpg", 16, 16, 48, 48, "cat"])

        csv_ds = CSVDetectionDataset(csv_path, image_dir=csv_dir, transform=eval_tfm)
        csv_sample = csv_ds[0]
        assert csv_sample["image"].shape == (3, 32, 32)
        assert torch.allclose(
            csv_sample["boxes"],
            torch.tensor([[8.0, 8.0, 24.0, 24.0]]),
            atol=1e-3,
        )


# ---------------------------------------------------------------------------
# Bug 6: Synchronize self.transform_backend with transform_config.backend
# ---------------------------------------------------------------------------


class TestTransformBackendSync:
    def test_image_datamodule_syncs_transform_backend_folder_mode(self, tmp_path):
        for split in ("train", "val"):
            for cls in ("a", "b"):
                for i in range(2):
                    _save_rgb(tmp_path / split / cls / f"img_{i}.jpg", size=(32, 32))

        dm = ImageDataModule(
            data_dir=tmp_path,
            batch_size=2,
            num_workers=0,
            transform_config=TransformConfig(
                backend="albumentations", image_size=32, use_timm_config=False
            ),
            backbone="resnet18",
        )
        assert dm.transform_backend == "albumentations"
        dm.setup("fit")
        images, labels = next(iter(dm.train_dataloader()))
        assert images.shape == (2, 3, 32, 32)
        assert labels.shape == (2,)

    def test_multilabel_datamodule_syncs_transform_backend(self, tmp_path):
        _save_rgb(tmp_path / "img0.jpg", size=(32, 32))
        _save_rgb(tmp_path / "img1.jpg", size=(32, 32))
        csv_path = tmp_path / "ml.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "cat", "dog"])
            writer.writerow(["img0.jpg", 1, 0])
            writer.writerow(["img1.jpg", 0, 1])

        dm = MultiLabelImageDataModule(
            train_csv=csv_path,
            image_dir=tmp_path,
            batch_size=1,
            num_workers=0,
            val_split=0.5,
            transform_config=TransformConfig(
                backend="albumentations", image_size=32, use_timm_config=False
            ),
            backbone="resnet18",
        )
        assert dm.transform_backend == "albumentations"
        dm.setup("fit")
        images, labels = next(iter(dm.train_dataloader()))
        assert images.shape == (1, 3, 32, 32)
        assert labels.shape == (1, 2)


# ---------------------------------------------------------------------------
# Bug 7: Consistent class_to_idx across train/val/test CSVs
# ---------------------------------------------------------------------------


class TestConsistentClassMappingCSVs:
    def test_csv_classification_consistent_class_to_idx(self, tmp_path):
        for i in range(5):
            _save_rgb(tmp_path / f"img_{i}.jpg", size=(32, 32))

        train_csv = tmp_path / "train.csv"
        val_csv = tmp_path / "val.csv"
        test_csv = tmp_path / "test.csv"
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["img_0.jpg", "bird"])
            w.writerow(["img_1.jpg", "cat"])
            w.writerow(["img_2.jpg", "dog"])
        with open(val_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["img_3.jpg", "dog"])  # must stay index 2, NOT 0
        with open(test_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["img_4.jpg", "cat"])  # must stay index 1, NOT 0

        dm = ImageDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            test_csv=test_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm.setup("fit")
        dm.setup("test")

        assert dm.train_dataset.class_to_idx == {"bird": 0, "cat": 1, "dog": 2}
        assert dm.val_dataset.class_to_idx == {"bird": 0, "cat": 1, "dog": 2}
        assert dm.test_dataset.class_to_idx == {"bird": 0, "cat": 1, "dog": 2}
        _, val_target = dm.val_dataset[0]
        _, test_target = dm.test_dataset[0]
        assert val_target == 2
        assert test_target == 1

        # Unknown label raises ValueError
        bad_csv = tmp_path / "bad.csv"
        with open(bad_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["img_0.jpg", "elephant"])
        with pytest.raises(ValueError, match="not in class_to_idx"):
            CSVImageDataset(
                bad_csv, image_dir=tmp_path, class_to_idx={"bird": 0, "cat": 1}
            )

    def test_csv_detection_consistent_class_to_idx(self, tmp_path):
        for i in range(5):
            _save_rgb(tmp_path / f"img_{i}.jpg", size=(32, 32))

        train_csv = tmp_path / "train.csv"
        val_csv = tmp_path / "val.csv"
        test_csv = tmp_path / "test.csv"
        header = ["image_path", "x_min", "y_min", "x_max", "y_max", "label"]
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_0.jpg", 2, 2, 16, 16, "bird"])
            w.writerow(["img_1.jpg", 2, 2, 16, 16, "cat"])
            w.writerow(["img_2.jpg", 2, 2, 16, 16, "dog"])
        with open(val_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_3.jpg", 2, 2, 16, 16, "dog"])
        with open(test_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_4.jpg", 2, 2, 16, 16, "cat"])

        dm = DetectionDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            test_csv=test_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm.setup("fit")
        dm.setup("test")

        assert dm.val_dataset[0]["labels"].tolist() == [2]
        assert dm.test_dataset[0]["labels"].tolist() == [1]

    def test_csv_instance_consistent_class_to_idx(self, tmp_path):
        for i in range(5):
            _save_rgb(tmp_path / f"img_{i}.jpg", size=(32, 32))
        _save_mask_l(tmp_path / "m.png", np.ones((32, 32), dtype=np.uint8) * 255)

        train_csv = tmp_path / "train.csv"
        val_csv = tmp_path / "val.csv"
        test_csv = tmp_path / "test.csv"
        header = [
            "image_path",
            "x_min",
            "y_min",
            "x_max",
            "y_max",
            "label",
            "mask_path",
        ]
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_0.jpg", 2, 2, 20, 20, "bird", "m.png"])
            w.writerow(["img_1.jpg", 2, 2, 20, 20, "cat", "m.png"])
            w.writerow(["img_2.jpg", 2, 2, 20, 20, "dog", "m.png"])
        with open(val_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_3.jpg", 2, 2, 20, 20, "dog", "m.png"])
        with open(test_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(["img_4.jpg", 2, 2, 20, 20, "cat", "m.png"])

        dm = InstanceSegmentationDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            test_csv=test_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm.setup(None)
        assert dm.val_dataset[0]["labels"].tolist() == [2]
        assert dm.test_dataset[0]["labels"].tolist() == [1]

    def test_multilabel_propagates_label_order_and_populates_on_test(self, tmp_path):
        _save_rgb(tmp_path / "a.jpg", size=(32, 32))
        _save_rgb(tmp_path / "b.jpg", size=(32, 32))

        train_csv = tmp_path / "train.csv"
        val_csv = tmp_path / "val.csv"
        test_csv = tmp_path / "test.csv"
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "cat", "dog", "bird"])
            w.writerow(["a.jpg", 1, 0, 0])
        # Val and test have reversed column ordering!
        with open(val_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "bird", "dog", "cat"])
            w.writerow(["b.jpg", 0, 0, 1])  # cat=1 -> must become [1, 0, 0]
        with open(test_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "bird", "dog", "cat"])
            w.writerow(["b.jpg", 1, 0, 0])  # bird=1 -> must become [0, 0, 1]

        dm = MultiLabelImageDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            test_csv=test_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm.setup("fit")
        _, val_lbl = dm.val_dataset[0]
        assert val_lbl.tolist() == [1.0, 0.0, 0.0]

        # Standalone stage="test" on a fresh DataModule
        dm_test = MultiLabelImageDataModule(
            train_csv=train_csv,
            test_csv=test_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm_test.setup("test")
        assert dm_test.num_labels == 3
        assert dm_test.label_names == ["cat", "dog", "bird"]
        _, test_lbl = dm_test.test_dataset[0]
        assert test_lbl.tolist() == [0.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# Bug 8: setup(stage=...) handling & dataset_name validation
# ---------------------------------------------------------------------------


class TestSetupStageRegressions:
    def test_invalid_dataset_name_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown dataset_name"):
            ImageDataModule(data_dir=tmp_path, dataset_name="NotADataset")

    @pytest.mark.parametrize("backend", ["torchvision", "albumentations"])
    def test_image_datamodule_validate_stage_folder(self, tmp_path, backend):
        for split in ("train", "val"):
            for cls in ("a", "b"):
                _save_rgb(tmp_path / split / cls / "img.jpg", size=(32, 32))

        dm = ImageDataModule(
            data_dir=tmp_path,
            image_size=32,
            batch_size=2,
            num_workers=0,
            transform_backend=backend,
        )
        dm.setup("validate")
        assert dm.val_dataset is not None
        assert dm.num_classes == 2

    def test_image_datamodule_validate_stage_csv(self, tmp_path):
        _save_rgb(tmp_path / "a.jpg", size=(32, 32))
        train_csv = tmp_path / "train.csv"
        val_csv = tmp_path / "val.csv"
        with open(train_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["a.jpg", "bird"])
            w.writerow(["a.jpg", "dog"])
        with open(val_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["a.jpg", "dog"])

        dm = ImageDataModule(
            train_csv=train_csv,
            val_csv=val_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        dm.setup("validate")
        assert dm.val_dataset is not None
        _, target = dm.val_dataset[0]
        assert target == 1  # 'dog' mapped consistently from train_csv

    def test_multilabel_and_detection_validate_stage(self, tmp_path):
        _save_rgb(tmp_path / "a.jpg", size=(32, 32))
        ml_csv = tmp_path / "ml.csv"
        with open(ml_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "c1", "c2"])
            w.writerow(["a.jpg", 1, 0])
            w.writerow(["a.jpg", 0, 1])

        ml_dm = MultiLabelImageDataModule(
            train_csv=ml_csv,
            val_csv=ml_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        ml_dm.setup("validate")
        assert ml_dm.val_dataset is not None
        assert ml_dm.num_labels == 2

        det_csv = tmp_path / "det.csv"
        with open(det_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "x_min", "y_min", "x_max", "y_max", "label"])
            w.writerow(["a.jpg", 2, 2, 16, 16, "cat"])
        det_dm = DetectionDataModule(
            train_csv=det_csv,
            val_csv=det_csv,
            image_dir=tmp_path,
            image_size=32,
            batch_size=1,
            num_workers=0,
        )
        det_dm.setup("validate")
        assert det_dm.val_dataset is not None
        assert det_dm.num_classes == 1

    def test_segmentation_and_instance_setup_none_loads_test_dataset(self, tmp_path):
        # Segmentation PNG with train + test
        seg_dir = tmp_path / "seg"
        for split in ("train", "test"):
            _save_rgb(seg_dir / split / "images" / "a.jpg", size=(32, 32))
            _save_mask_l(
                seg_dir / split / "masks" / "a.png", np.zeros((32, 32), dtype=np.uint8)
            )

        seg_dm = SegmentationDataModule(
            data_dir=seg_dir, format="png", image_size=32, batch_size=1, num_workers=0
        )
        seg_dm.setup(None)
        assert seg_dm.train_dataset is not None
        assert seg_dm.test_dataset is not None
        assert len(seg_dm.test_dataset) == 1

        # Instance segmentation COCO with train + test
        pytest.importorskip("pycocotools")
        inst_dir = tmp_path / "inst"
        _create_coco_instance_dir(inst_dir, split="train")
        _create_coco_instance_dir(inst_dir, split="test")

        inst_dm = InstanceSegmentationDataModule(
            data_dir=inst_dir, image_size=32, batch_size=1, num_workers=0
        )
        inst_dm.setup(None)
        assert inst_dm.train_dataset is not None
        assert inst_dm.test_dataset is not None
        assert len(inst_dm.test_dataset) == 1


# ---------------------------------------------------------------------------
# Bug 9: Detection dataset transform=None & bbox validation
# ---------------------------------------------------------------------------


class TestDetectionDatasetRegressions:
    def test_coco_detection_transform_none_returns_chw_float_tensor_and_clips(
        self, tmp_path
    ):
        anns = [
            # Degenerate w=0 -> skipped
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [5, 5, 0, 10],
                "iscrowd": 0,
            },
            # Missing 'area' -> falls back to w*h = 20*20 = 400 >= min_bbox_area=100; clipped
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [-10, 5, 90, 20],
                "iscrowd": 0,
            },
        ]
        img_dir, ann_path = _create_coco_detection_dir(
            tmp_path, annotations=anns, img_size=(64, 48)
        )
        ds = COCODetectionDataset(
            img_dir, ann_path, transform=None, min_bbox_area=100.0
        )
        sample = ds[0]

        assert isinstance(sample["image"], torch.Tensor)
        assert sample["image"].shape == (3, 48, 64)
        assert sample["image"].dtype == torch.float32
        assert (
            0.0 <= sample["image"].min().item() <= sample["image"].max().item() <= 1.0
        )
        assert sample["boxes"].shape == (1, 4)
        assert torch.allclose(sample["boxes"][0], torch.tensor([0.0, 5.0, 64.0, 25.0]))

    def test_csv_detection_transform_none_and_validation(self, tmp_path):
        _save_rgb(tmp_path / "img.jpg", size=(64, 48))
        csv_path = tmp_path / "det.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "x_min", "y_min", "x_max", "y_max", "label"])
            # Degenerate (x2 <= x1)
            w.writerow(["img.jpg", 30, 10, 20, 30, "cat"])
            # Out of bounds -> clipped to [0, 0, 64, 48]
            w.writerow(["img.jpg", -5, -5, 100, 100, "dog"])

        ds = CSVDetectionDataset(csv_path, image_dir=tmp_path, transform=None)
        sample = ds[0]

        assert isinstance(sample["image"], torch.Tensor)
        assert sample["image"].shape == (3, 48, 64)
        assert sample["image"].dtype == torch.float32
        assert sample["boxes"].shape == (1, 4)
        assert torch.allclose(sample["boxes"][0], torch.tensor([0.0, 0.0, 64.0, 48.0]))


# ---------------------------------------------------------------------------
# Bug 10: InstanceSegmentationDataModule preset/eval filters + PresetManager
# ---------------------------------------------------------------------------


class TestInstancePresetsAndPresetManagerRegressions:
    def test_instance_segmentation_presets_and_invalid_raises(self):
        t_default = instance_segmentation_transforms(
            image_size=64, train=True, preset="default"
        )
        t_strong = instance_segmentation_transforms(
            image_size=64, train=True, preset="strong"
        )
        t_light = instance_segmentation_transforms(
            image_size=64, train=True, preset="light"
        )

        assert any(isinstance(t, A.Affine) for t in t_strong.transforms)
        assert not any(isinstance(t, A.Affine) for t in t_default.transforms)
        assert not any(isinstance(t, A.ColorJitter) for t in t_light.transforms)

        with pytest.raises(ValueError, match="Unknown instance segmentation preset"):
            instance_segmentation_transforms(image_size=64, train=True, preset="bogus")

        with pytest.raises(ValueError, match="Unknown augmentation_preset"):
            InstanceSegmentationDataModule(augmentation_preset="bogus")

    def test_instance_datamodule_coco_val_test_no_area_keypoint_filtering(
        self, tmp_path
    ):
        pytest.importorskip("pycocotools")
        _create_coco_instance_dir(tmp_path, split="train")
        _create_coco_instance_dir(tmp_path, split="val")
        _create_coco_instance_dir(tmp_path, split="test")

        dm = InstanceSegmentationDataModule(
            data_dir=tmp_path,
            image_size=64,
            batch_size=1,
            num_workers=0,
            augmentation_preset="strong",
            min_area=500.0,
            min_keypoints=3,
        )
        dm.setup(None)

        assert dm.train_dataset.min_area == 500.0
        assert dm.train_dataset.min_keypoints == 3
        assert dm.val_dataset.min_area == 0.0
        assert dm.val_dataset.min_keypoints == 0
        assert dm.test_dataset.min_area == 0.0
        assert dm.test_dataset.min_keypoints == 0
        assert any(
            isinstance(t, A.Affine) for t in dm.train_dataset.transforms.transforms
        )

    @pytest.mark.parametrize(
        "task", ["detection", "segmentation", "instance_segmentation"]
    )
    def test_preset_manager_upgrades_to_strong_for_non_classification(self, task):
        rec_adv = recommend_backend(task=task, needs_advanced_augmentation=True)
        assert rec_adv.backend == "albumentations"
        assert rec_adv.preset == "strong"

        rec_spatial = recommend_backend(task=task, needs_spatial_transforms=True)
        assert rec_spatial.backend == "albumentations"
        assert rec_spatial.preset == "strong"

        rec_default = recommend_backend(task=task)
        assert rec_default.backend == "albumentations"
        assert rec_default.preset == "default"
