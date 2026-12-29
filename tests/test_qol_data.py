"""Tests for Data & Image-Loading Quality-of-Life (QoL) improvements."""

from __future__ import annotations

import builtins
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import autotimm.data as data_pkg
from autotimm.data import (
    VALID_IMAGE_BACKENDS,
    CSVDetectionDataset,
    CSVImageDataset,
    CSVInstanceDataset,
    DetectionDataModule,
    ImageDataModule,
    ImageFolderCV2,
    MultiLabelImageDataModule,
    MultiLabelImageDataset,
    TransformConfig,
    albu_default_eval_transforms,
    albu_default_train_transforms,
    albu_strong_train_transforms,
    autoaugment_train_transforms,
    default_eval_transforms,
    default_train_transforms,
    detection_eval_transforms,
    detection_strong_train_transforms,
    detection_train_transforms,
    get_detection_transforms,
    get_transforms_from_backbone,
    load_image,
    normalize_image_size,
    randaugment_train_transforms,
    resolve_image_backend,
    trivialaugment_train_transforms,
    validate_image_backend,
)
from autotimm.data._image_io import load_image_opencv_pil
from autotimm.data.detection_dataset import COCODetectionDataset
from autotimm.data.instance_datamodule import InstanceSegmentationDataModule
from autotimm.data.instance_dataset import COCOInstanceDataset
from autotimm.data.segmentation_datamodule import SegmentationDataModule
from autotimm.data.segmentation_dataset import SemanticSegmentationDataset
from autotimm.data.segmentation_transforms import (
    get_segmentation_preset,
    instance_segmentation_transforms,
    segmentation_eval_transforms,
    segmentation_train_transforms,
)
from autotimm.data.transforms import (
    albu_light_train_transforms,
    light_train_transforms,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_rgb(
    path: Path,
    size: tuple[int, int] = (48, 36),
    color: tuple[int, int, int] = (200, 100, 40),
) -> Path:
    """Save an RGB image (PIL size=(width, height)) with distinct R/G/B channels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return path


def _save_mask_l(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)
    return path


def _save_mask_palettized(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr.astype(np.uint8), mode="P")
    palette = [0] * (256 * 3)
    palette[1 * 3 : 1 * 3 + 3] = [128, 0, 0]
    palette[2 * 3 : 2 * 3 + 3] = [0, 128, 0]
    palette[255 * 3 : 255 * 3 + 3] = [224, 224, 192]
    img.putpalette(palette)
    img.save(path)
    return path


def _create_imagefolder(root: Path, splits: tuple[str, ...] = ("train", "val")) -> Path:
    for split in splits:
        for cls_name, color in (("cat", (200, 50, 30)), ("dog", (30, 60, 210))):
            for idx in range(2):
                _save_rgb(
                    root / split / cls_name / f"{cls_name}_{idx}.png", color=color
                )
    return root


# ---------------------------------------------------------------------------
# 1. _image_io helpers & exports
# ---------------------------------------------------------------------------


class TestImageIOHelpers:
    def test_exports_from_data_package(self):
        assert VALID_IMAGE_BACKENDS == ("auto", "pil", "opencv")
        assert data_pkg.load_image is load_image
        assert data_pkg.normalize_image_size is normalize_image_size
        assert data_pkg.resolve_image_backend is resolve_image_backend
        assert data_pkg.validate_image_backend is validate_image_backend

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("auto", "auto"),
            ("AUTO", "auto"),
            ("pil", "pil"),
            ("PIL", "pil"),
            ("opencv", "opencv"),
            ("OpenCV", "opencv"),
        ],
    )
    def test_validate_image_backend_valid(self, raw, expected):
        assert validate_image_backend(raw) == expected

    @pytest.mark.parametrize("bad", ["cv2", "pillow", "", "invalid", 123, None])
    def test_validate_image_backend_invalid(self, bad):
        with pytest.raises(ValueError, match="Invalid image_backend"):
            validate_image_backend(bad)

    def test_resolve_image_backend(self):
        assert resolve_image_backend("auto", "torchvision") == "pil"
        assert resolve_image_backend("auto", "albumentations") == "opencv"
        assert resolve_image_backend("pil", "albumentations") == "pil"
        assert resolve_image_backend("opencv", "torchvision") == "opencv"
        assert resolve_image_backend("PIL", "albumentations") == "pil"
        assert resolve_image_backend("OpenCV", "torchvision") == "opencv"

    @pytest.mark.parametrize("backend", ["pil", "opencv"])
    def test_load_image_rgb_consistency(self, tmp_path, backend):
        # Use PNG (lossless) so exact RGB values match between PIL and OpenCV
        img_path = _save_rgb(tmp_path / "rgb.png", size=(32, 24), color=(220, 110, 30))

        pil_img = load_image(img_path, backend=backend, as_numpy=False)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "RGB"
        assert pil_img.size == (32, 24)
        assert pil_img.getpixel((5, 5)) == (220, 110, 30)

        arr = load_image(img_path, backend=backend, as_numpy=True)
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.uint8
        assert arr.shape == (24, 32, 3)
        assert tuple(arr[5, 5].tolist()) == (220, 110, 30)

    def test_load_image_opencv_pil_helper(self, tmp_path):
        img_path = _save_rgb(tmp_path / "rgb.png", size=(20, 16), color=(10, 180, 240))
        img = load_image_opencv_pil(img_path)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.getpixel((0, 0)) == (10, 180, 240)

    @pytest.mark.parametrize("backend", ["pil", "opencv"])
    def test_load_image_missing_and_corrupt_errors(self, tmp_path, backend):
        with pytest.raises(FileNotFoundError, match="Image file not found"):
            load_image(tmp_path / "does_not_exist.png", backend=backend)

        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"not valid image bytes")
        with pytest.raises(RuntimeError, match="Failed to load image"):
            load_image(corrupt, backend=backend)

    def test_load_image_invalid_backend(self, tmp_path):
        img_path = _save_rgb(tmp_path / "rgb.png")
        with pytest.raises(ValueError, match="Invalid image loader backend"):
            load_image(img_path, backend="auto")

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (224, (224, 224)),
            ((256, 384), (256, 384)),
            ([128, 256], (128, 256)),
        ],
    )
    def test_normalize_image_size_valid(self, raw, expected):
        assert normalize_image_size(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            0,
            -10,
            (64, 0),
            (-32, 64),
            (64,),
            (64, 64, 3),
            True,
            False,
            (True, 64),
            (64.0, 64),
            "224",
            None,
        ],
    )
    def test_normalize_image_size_invalid(self, bad):
        with pytest.raises(ValueError, match="image_size"):
            normalize_image_size(bad)


# ---------------------------------------------------------------------------
# 2. TransformConfig QoL
# ---------------------------------------------------------------------------


class TestTransformConfigQoL:
    def test_image_backend_default_and_normalization(self):
        cfg = TransformConfig()
        assert cfg.image_backend == "auto"

        cfg_pil = TransformConfig(image_backend="PIL")
        assert cfg_pil.image_backend == "pil"

        cfg_cv2 = TransformConfig(image_backend="OpenCV")
        assert cfg_cv2.image_backend == "opencv"

    def test_invalid_image_backend_raises(self):
        with pytest.raises(ValueError, match="Invalid image_backend"):
            TransformConfig(image_backend="pillow")

    def test_image_size_int_and_tuple(self):
        cfg_int = TransformConfig(image_size=224)
        assert cfg_int.image_size == 224
        assert isinstance(cfg_int.image_size, int)

        cfg_tuple = TransformConfig(image_size=(256, 384))
        assert cfg_tuple.image_size == (256, 384)
        assert isinstance(cfg_tuple.image_size, tuple)

        cfg_list = TransformConfig(image_size=[128, 192])  # type: ignore[arg-type]
        assert cfg_list.image_size == (128, 192)
        assert isinstance(cfg_list.image_size, tuple)

    @pytest.mark.parametrize("bad_size", [0, -1, (64, 0), (-1, 64), (64, 64, 3), True])
    def test_invalid_image_size_raises(self, bad_size):
        with pytest.raises(ValueError, match="image_size"):
            TransformConfig(image_size=bad_size)

    def test_with_overrides_and_to_dict(self):
        cfg = TransformConfig(image_size=(128, 192), image_backend="pil")
        cfg2 = cfg.with_overrides(image_backend="opencv", image_size=(256, 320))
        assert cfg2.image_backend == "opencv"
        assert cfg2.image_size == (256, 320)
        assert cfg.image_backend == "pil"
        assert cfg.image_size == (128, 192)

        d = cfg2.to_dict()
        assert d["image_backend"] == "opencv"
        assert d["image_size"] == (256, 320)


# ---------------------------------------------------------------------------
# 3. Rectangular image_size=(H, W) across all transforms
# ---------------------------------------------------------------------------


class TestRectangularImageSizeTransforms:
    def test_torchvision_presets_rectangular(self):
        img = Image.new("RGB", (120, 80), color=(100, 120, 140))
        for fn in (
            default_train_transforms,
            autoaugment_train_transforms,
            randaugment_train_transforms,
            trivialaugment_train_transforms,
            light_train_transforms,
            default_eval_transforms,
        ):
            tfm = fn(image_size=(64, 96))
            out = tfm(img)
            assert out.shape == (3, 64, 96), f"Failed for {fn.__name__}"

    def test_albumentations_classification_presets_rectangular(self):
        arr = np.full((80, 120, 3), 120, dtype=np.uint8)
        for fn in (
            albu_default_train_transforms,
            albu_strong_train_transforms,
            albu_light_train_transforms,
            albu_default_eval_transforms,
        ):
            tfm = fn(image_size=(64, 96))
            out = tfm(image=arr)["image"]
            assert out.shape == (3, 64, 96), f"Failed for {fn.__name__}"

    @pytest.mark.parametrize("backend", ["torchvision", "albumentations"])
    @pytest.mark.parametrize("is_train", [True, False])
    def test_timm_transforms_classification_rectangular(self, backend, is_train):
        cfg = TransformConfig(
            backend=backend,
            image_size=(64, 96),
            use_timm_config=False,
        )
        tfm = get_transforms_from_backbone(
            "resnet18", cfg, is_train=is_train, task="classification"
        )
        if backend == "torchvision":
            out = tfm(Image.new("RGB", (120, 80)))
        else:
            out = tfm(image=np.zeros((80, 120, 3), dtype=np.uint8))["image"]
        assert out.shape == (3, 64, 96)

    @pytest.mark.parametrize(
        "task", ["detection", "segmentation", "instance_segmentation"]
    )
    @pytest.mark.parametrize("is_train", [True, False])
    def test_timm_transforms_dense_tasks_rectangular(self, task, is_train):
        cfg = TransformConfig(
            backend="albumentations",
            image_size=(64, 96),
            use_timm_config=False,
        )
        tfm = get_transforms_from_backbone(
            "resnet18", cfg, is_train=is_train, task=task
        )
        arr = np.zeros((80, 120, 3), dtype=np.uint8)
        if task == "detection":
            out = tfm(image=arr, bboxes=[[10, 10, 30, 30]], labels=[0])["image"]
        elif task == "segmentation":
            res = tfm(image=arr, mask=np.zeros((80, 120), dtype=np.uint8))
            out = res["image"]
            assert res["mask"].shape == (64, 96)
        else:
            res = tfm(
                image=arr,
                masks=[np.zeros((80, 120), dtype=np.uint8)],
                bboxes=[[10, 10, 50, 50]],
                labels=[0],
            )
            out = res["image"]
        assert out.shape == (3, 64, 96)

    @pytest.mark.parametrize("input_shape", [(100, 100, 3), (200, 80, 3), (80, 200, 3)])
    def test_detection_transforms_rectangular_all_aspect_ratios(self, input_shape):
        arr = np.zeros(input_shape, dtype=np.uint8)
        for tfm in (
            detection_train_transforms(image_size=(64, 96)),
            detection_strong_train_transforms(image_size=(64, 96)),
            detection_eval_transforms(image_size=(64, 96)),
            get_detection_transforms("default", image_size=(64, 96), is_train=True),
            get_detection_transforms("strong", image_size=(64, 96), is_train=False),
        ):
            res = tfm(image=arr, bboxes=[[10, 10, 20, 20]], labels=[0])
            assert res["image"].shape == (3, 64, 96)

    def test_segmentation_and_instance_transforms_rectangular(self):
        arr = np.zeros((80, 120, 3), dtype=np.uint8)
        mask = np.zeros((80, 120), dtype=np.uint8)

        for tfm in (
            segmentation_train_transforms(image_size=(64, 96)),
            segmentation_eval_transforms(image_size=(64, 96)),
            get_segmentation_preset("default", image_size=(64, 96), train=True),
            get_segmentation_preset("strong", image_size=(64, 96), train=True),
            get_segmentation_preset("light", image_size=(64, 96), train=True),
            get_segmentation_preset("default", image_size=(64, 96), train=False),
        ):
            res = tfm(image=arr, mask=mask)
            assert res["image"].shape == (3, 64, 96)
            assert res["mask"].shape == (64, 96)

        for preset in ("default", "strong", "light"):
            tfm = instance_segmentation_transforms(
                image_size=(64, 96), train=True, preset=preset
            )
            res = tfm(image=arr, masks=[mask], bboxes=[[10, 10, 60, 60]], labels=[0])
            assert res["image"].shape == (3, 64, 96)

        eval_inst = instance_segmentation_transforms(image_size=(64, 96), train=False)
        res = eval_inst(image=arr, masks=[mask], bboxes=[[10, 10, 60, 60]], labels=[0])
        assert res["image"].shape == (3, 64, 96)


# ---------------------------------------------------------------------------
# 4. Explicit image_backend across all datasets & datamodules
# ---------------------------------------------------------------------------


class TestClassificationImageBackendAndSize:
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_imagefolder_cv2_backends(self, tmp_path, image_backend):
        root = _create_imagefolder(tmp_path, splits=("train",))
        ds = ImageFolderCV2(
            root / "train",
            transform=albu_default_eval_transforms((48, 64)),
            image_backend=image_backend,
        )
        expected = "opencv" if image_backend == "auto" else image_backend
        assert ds._resolved_image_backend == expected

        with patch("autotimm.data.dataset.load_image", wraps=load_image) as spy:
            img, target = ds[0]
            assert img.shape == (3, 48, 64)
            assert target in (0, 1)
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == expected
            assert spy.call_args.kwargs["as_numpy"] is True

    @pytest.mark.parametrize("use_albu", [False, True])
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_csv_image_dataset_all_backend_combinations(
        self, tmp_path, use_albu, image_backend
    ):
        _save_rgb(tmp_path / "img0.png", color=(210, 80, 40))
        csv_path = tmp_path / "data.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            w.writerow(["img0.png", "cat"])

        tfm = (
            albu_default_eval_transforms((48, 64))
            if use_albu
            else default_eval_transforms((48, 64))
        )
        ds = CSVImageDataset(
            csv_path=csv_path,
            image_dir=tmp_path,
            transform=tfm,
            use_albumentations=use_albu,
            image_backend=image_backend,
        )
        expected = (
            ("opencv" if use_albu else "pil")
            if image_backend == "auto"
            else image_backend
        )
        assert ds._resolved_image_backend == expected

        with patch("autotimm.data.dataset.load_image", wraps=load_image) as spy:
            img, target = ds[0]
            assert img.shape == (3, 48, 64)
            assert target == 0
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == expected
            assert spy.call_args.kwargs["as_numpy"] is use_albu

    def test_image_datamodule_folder_opencv_with_torchvision(self, tmp_path):
        root = _create_imagefolder(tmp_path)
        dm = ImageDataModule(
            data_dir=root,
            image_size=(48, 64),
            batch_size=2,
            num_workers=0,
            transform_backend="torchvision",
            image_backend="opencv",
        )
        assert dm._resolved_image_backend == "opencv"
        dm.setup("fit")
        assert dm.train_dataset.loader is load_image_opencv_pil
        assert dm.val_dataset.loader is load_image_opencv_pil

        images, labels = next(iter(dm.train_dataloader()))
        assert images.shape == (2, 3, 48, 64)
        assert labels.shape == (2,)

    def test_image_datamodule_folder_pil_with_albumentations(self, tmp_path):
        root = _create_imagefolder(tmp_path)
        dm = ImageDataModule(
            data_dir=root,
            image_size=(48, 64),
            batch_size=2,
            num_workers=0,
            transform_backend="albumentations",
            image_backend="pil",
        )
        assert dm._resolved_image_backend == "pil"
        dm.setup("fit")
        assert isinstance(dm.train_dataset, ImageFolderCV2)
        assert dm.train_dataset._resolved_image_backend == "pil"

        images, labels = next(iter(dm.val_dataloader()))
        assert images.shape == (2, 3, 48, 64)

    def test_image_datamodule_syncs_image_backend_from_transform_config(self, tmp_path):
        root = _create_imagefolder(tmp_path)
        cfg = TransformConfig(
            backend="albumentations",
            image_backend="pil",
            image_size=(48, 64),
            use_timm_config=False,
        )
        dm = ImageDataModule(
            data_dir=root,
            batch_size=2,
            num_workers=0,
            transform_config=cfg,
            backbone="resnet18",
        )
        assert dm.image_backend == "pil"
        assert dm.transform_backend == "albumentations"
        assert dm._resolved_image_backend == "pil"
        dm.setup("fit")
        images, _ = next(iter(dm.train_dataloader()))
        assert images.shape == (2, 3, 48, 64)

        # Explicit image_backend overrides transform_config.image_backend
        dm_override = ImageDataModule(
            data_dir=root,
            batch_size=2,
            num_workers=0,
            image_backend="opencv",
            transform_config=cfg,
            backbone="resnet18",
        )
        assert dm_override.image_backend == "opencv"
        assert dm_override._resolved_image_backend == "opencv"

    @pytest.mark.parametrize("use_albu", [False, True])
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_multilabel_dataset_and_datamodule(self, tmp_path, use_albu, image_backend):
        for i in range(4):
            _save_rgb(tmp_path / f"img_{i}.png")
        csv_path = tmp_path / "ml.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "a", "b"])
            for i in range(4):
                w.writerow([f"img_{i}.png", i % 2, (i + 1) % 2])

        ds = MultiLabelImageDataset(
            csv_path=csv_path,
            image_dir=tmp_path,
            use_albumentations=use_albu,
            image_backend=image_backend,
        )
        expected = (
            ("opencv" if use_albu else "pil")
            if image_backend == "auto"
            else image_backend
        )
        assert ds._resolved_image_backend == expected

        dm = MultiLabelImageDataModule(
            train_csv=csv_path,
            image_dir=tmp_path,
            image_size=(48, 64),
            batch_size=2,
            num_workers=0,
            val_split=0.5,
            transform_backend="albumentations" if use_albu else "torchvision",
            image_backend=image_backend,
        )
        assert dm._resolved_image_backend == expected
        dm.setup("fit")
        images, targets = next(iter(dm.train_dataloader()))
        assert images.shape == (2, 3, 48, 64)
        assert targets.shape == (2, 2)


class TestDetectionImageBackendAndSize:
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_coco_and_csv_detection_backends_and_rect_size(
        self, tmp_path, image_backend
    ):
        img_dir = tmp_path / "images"
        _save_rgb(img_dir / "img0.png", size=(64, 48), color=(180, 90, 20))
        ann_path = tmp_path / "ann.json"
        coco = {
            "images": [{"id": 1, "file_name": "img0.png", "width": 64, "height": 48}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [8, 6, 32, 24],
                    "area": 768.0,
                    "iscrowd": 0,
                }
            ],
        }
        ann_path.write_text(json.dumps(coco))

        expected = "opencv" if image_backend == "auto" else image_backend
        coco_ds = COCODetectionDataset(
            images_dir=img_dir,
            annotations_file=ann_path,
            transform=detection_eval_transforms((48, 64)),
            image_backend=image_backend,
        )
        assert coco_ds._resolved_image_backend == expected
        with patch(
            "autotimm.data.detection_dataset.load_image", wraps=load_image
        ) as spy:
            sample = coco_ds[0]
            assert sample["image"].shape == (3, 48, 64)
            assert sample["boxes"].shape == (1, 4)
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == expected

        csv_path = tmp_path / "det.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "x_min", "y_min", "x_max", "y_max", "label"])
            w.writerow(["img0.png", 8, 6, 40, 30, "cat"])

        dm = DetectionDataModule(
            train_csv=csv_path,
            val_csv=csv_path,
            image_dir=img_dir,
            image_size=(48, 64),
            batch_size=1,
            num_workers=0,
            image_backend=image_backend,
        )
        assert dm._resolved_image_backend == expected
        dm.setup("fit")
        assert dm.train_dataset._resolved_image_backend == expected
        batch = next(iter(dm.train_dataloader()))
        assert batch["image"].shape == (1, 3, 48, 64)


class TestSegmentationImageBackendAndSize:
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_voc_palettized_mask_preserved_with_pil_and_opencv(
        self, tmp_path, image_backend
    ):
        _save_rgb(tmp_path / "JPEGImages" / "0001.jpg", size=(64, 48))
        mask_arr = np.zeros((48, 64), dtype=np.uint8)
        mask_arr[0:20, 0:20] = 1
        mask_arr[20:40, 20:40] = 2
        mask_arr[40:48, 40:64] = 255
        _save_mask_palettized(tmp_path / "SegmentationClass" / "0001.png", mask_arr)

        expected = "opencv" if image_backend == "auto" else image_backend
        ds = SemanticSegmentationDataset(
            data_dir=tmp_path,
            split="train",
            format="voc",
            image_size=(32, 48),
            transforms=None,
            image_backend=image_backend,
        )
        assert ds._resolved_image_backend == expected
        with patch(
            "autotimm.data.segmentation_dataset.load_image", wraps=load_image
        ) as spy:
            sample = ds[0]
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == expected
        assert sample["image"].shape == (3, 32, 48)
        assert sample["mask"].shape == (32, 48)
        assert set(sample["mask"].unique().tolist()) == {0, 1, 2, 255}

    def test_segmentation_datamodule_pil_and_rect_size(self, tmp_path):
        for i in range(2):
            _save_rgb(tmp_path / "train" / "images" / f"img_{i}.png", size=(64, 48))
            _save_mask_l(
                tmp_path / "train" / "masks" / f"img_{i}.png",
                np.ones((48, 64), dtype=np.uint8),
            )

        dm = SegmentationDataModule(
            data_dir=tmp_path,
            format="png",
            image_size=(48, 64),
            batch_size=2,
            num_workers=0,
            image_backend="pil",
        )
        assert dm._resolved_image_backend == "pil"
        dm.setup("fit")
        assert dm.train_dataset._resolved_image_backend == "pil"
        batch = next(iter(dm.train_dataloader()))
        assert batch["image"].shape == (2, 3, 48, 64)
        assert batch["mask"].shape == (2, 48, 64)


class TestInstanceSegmentationImageBackendAndSize:
    @pytest.mark.parametrize("image_backend", ["auto", "pil", "opencv"])
    def test_csv_instance_dataset_and_datamodule(self, tmp_path, image_backend):
        for i in range(2):
            _save_rgb(tmp_path / f"img_{i}.png", size=(64, 48))
            m = np.zeros((48, 64), dtype=np.uint8)
            m[8:36, 10:46] = 255
            _save_mask_l(tmp_path / f"mask_{i}.png", m)

        csv_path = tmp_path / "inst.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["image_path", "x_min", "y_min", "x_max", "y_max", "label", "mask_path"]
            )
            for i in range(2):
                w.writerow([f"img_{i}.png", 10, 8, 46, 36, "cat", f"mask_{i}.png"])

        expected = "opencv" if image_backend == "auto" else image_backend
        ds = CSVInstanceDataset(
            csv_path=csv_path,
            image_dir=tmp_path,
            image_backend=image_backend,
        )
        assert ds._resolved_image_backend == expected
        with patch(
            "autotimm.data.instance_dataset.load_image", wraps=load_image
        ) as spy:
            sample = ds[0]
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == expected
        assert sample["image"].shape == (3, 48, 64)

        dm = InstanceSegmentationDataModule(
            train_csv=csv_path,
            image_dir=tmp_path,
            image_size=(48, 64),
            batch_size=2,
            num_workers=0,
            image_backend=image_backend,
        )
        assert dm._resolved_image_backend == expected
        dm.setup("fit")
        assert dm.train_dataset._resolved_image_backend == expected
        batch = next(iter(dm.train_dataloader()))
        assert batch["image"].shape == (2, 3, 48, 64)

    def test_coco_instance_dataset_pil_backend(self, tmp_path):
        pytest.importorskip("pycocotools")
        img_dir = tmp_path / "train"
        ann_dir = tmp_path / "annotations"
        ann_dir.mkdir(parents=True)
        _save_rgb(img_dir / "img0.png", size=(64, 48))
        coco = {
            "images": [{"id": 1, "file_name": "img0.png", "width": 64, "height": 48}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10, 8, 30, 24],
                    "area": 720.0,
                    "iscrowd": 0,
                    "segmentation": [[10, 8, 40, 8, 40, 32, 10, 32]],
                }
            ],
        }
        (ann_dir / "instances_train.json").write_text(json.dumps(coco))

        ds = COCOInstanceDataset(
            data_dir=tmp_path,
            split="train",
            image_backend="pil",
        )
        assert ds._resolved_image_backend == "pil"
        with patch(
            "autotimm.data.instance_dataset.load_image", wraps=load_image
        ) as spy:
            sample = ds[0]
            spy.assert_called_once()
            assert spy.call_args.kwargs["backend"] == "pil"
        assert sample["image"].shape == (3, 48, 64)


# ---------------------------------------------------------------------------
# 5. Upfront validation & actionable error messages
# ---------------------------------------------------------------------------


class TestUpfrontValidation:
    @pytest.mark.parametrize("bad_size", [0, -16, (64, 0), (-1, 32)])
    def test_all_datamodules_reject_invalid_image_size(self, tmp_path, bad_size):
        with pytest.raises(ValueError, match="image_size"):
            ImageDataModule(data_dir=tmp_path, image_size=bad_size)
        with pytest.raises(ValueError, match="image_size"):
            MultiLabelImageDataModule(
                train_csv=tmp_path / "ml.csv", image_size=bad_size
            )
        with pytest.raises(ValueError, match="image_size"):
            DetectionDataModule(data_dir=tmp_path, image_size=bad_size)
        with pytest.raises(ValueError, match="image_size"):
            SegmentationDataModule(data_dir=tmp_path, image_size=bad_size)
        with pytest.raises(ValueError, match="image_size"):
            InstanceSegmentationDataModule(data_dir=tmp_path, image_size=bad_size)

    def test_all_datamodules_reject_invalid_image_backend(self, tmp_path):
        with pytest.raises(ValueError, match="Invalid image_backend"):
            ImageDataModule(data_dir=tmp_path, image_backend="bogus")
        with pytest.raises(ValueError, match="Invalid image_backend"):
            MultiLabelImageDataModule(
                train_csv=tmp_path / "ml.csv", image_backend="bogus"
            )
        with pytest.raises(ValueError, match="Invalid image_backend"):
            DetectionDataModule(data_dir=tmp_path, image_backend="bogus")
        with pytest.raises(ValueError, match="Invalid image_backend"):
            SegmentationDataModule(data_dir=tmp_path, image_backend="bogus")
        with pytest.raises(ValueError, match="Invalid image_backend"):
            InstanceSegmentationDataModule(data_dir=tmp_path, image_backend="bogus")

    def test_segmentation_upfront_preset_and_format_validation(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown augmentation_preset"):
            SegmentationDataModule(data_dir=tmp_path, augmentation_preset="bogus")
        with pytest.raises(ValueError, match="Unsupported segmentation format"):
            SegmentationDataModule(data_dir=tmp_path, format="bogus")
        with pytest.raises(ValueError, match="Unknown segmentation preset"):
            get_segmentation_preset(preset="bogus", image_size=64, train=True)

    def test_missing_files_and_dirs_raise_clear_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Image directory not found"):
            ImageFolderCV2(tmp_path / "missing_dir")

        dm = ImageDataModule(data_dir=tmp_path / "missing_root", num_workers=0)
        with pytest.raises(FileNotFoundError, match="Training directory not found"):
            dm.setup("fit")

        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            CSVImageDataset(tmp_path / "missing.csv")
        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            MultiLabelImageDataset(tmp_path / "missing.csv")
        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            CSVDetectionDataset(tmp_path / "missing.csv")
        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            CSVInstanceDataset(tmp_path / "missing.csv")
        with pytest.raises(FileNotFoundError, match="Images directory not found"):
            COCODetectionDataset(
                images_dir=tmp_path / "missing_imgs",
                annotations_file=tmp_path / "missing_ann.json",
            )


# ---------------------------------------------------------------------------
# 6. Optional dependency error messages
# ---------------------------------------------------------------------------


class TestOptionalDependencyErrorMessages:
    def test_no_nonexistent_extras_in_data_package(self):
        data_dir = Path(__file__).resolve().parents[1] / "src" / "autotimm" / "data"
        for py_file in sorted(data_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            assert "autotimm[albumentations]" not in text, f"Found in {py_file.name}"
            assert "autotimm[segmentation]" not in text, f"Found in {py_file.name}"

    def test_albumentations_import_error_message(self):
        from autotimm.data.detection_transforms import (
            _require_albumentations as det_req,
        )
        from autotimm.data.segmentation_transforms import (
            _require_albumentations as seg_req,
        )
        from autotimm.data.timm_transforms import _create_albumentations_transforms
        from autotimm.data.transforms import _require_albumentations as cls_req

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "albumentations" or name.startswith("albumentations."):
                raise ImportError("No module named 'albumentations'")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=fake_import):
            for fn in (cls_req, det_req, seg_req):
                with pytest.raises(ImportError, match="pip install albumentations"):
                    fn()
            with pytest.raises(ImportError, match="pip install albumentations"):
                _create_albumentations_transforms(
                    image_size=64,
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                    preset="default",
                    is_train=False,
                )


# ---------------------------------------------------------------------------
# 7. Cross-compatibility between backend (transform_backend) & image_backend
# ---------------------------------------------------------------------------


class TestBackendAndImageBackendCompatibility:
    def test_transform_config_without_backbone_syncs_transform_backend(self, tmp_path):
        """TransformConfig(backend='albumentations') without backbone must sync transform_backend."""
        import torch

        for cls in ("a", "b"):
            d = tmp_path / "train" / cls
            d.mkdir(parents=True)
            Image.new("RGB", (32, 32), color=(100, 150, 200)).save(d / "img.png")

        cfg = TransformConfig(backend="albumentations", image_backend="auto")
        dm = ImageDataModule(
            data_dir=tmp_path,
            transform_config=cfg,
            image_size=32,
            batch_size=2,
            num_workers=0,
        )
        assert dm.transform_backend == "albumentations"
        assert dm._resolved_image_backend == "opencv"
        dm.setup("fit")
        img, _ = dm.train_dataset[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 32, 32)

    def test_custom_albumentations_or_torchvision_transforms_auto_align_backend(
        self, tmp_path
    ):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        from torchvision import transforms as T

        for cls in ("a", "b"):
            d = tmp_path / "train" / cls
            d.mkdir(parents=True)
            Image.new("RGB", (32, 32), color=(100, 150, 200)).save(d / "img.png")

        # Albumentations Compose passed without setting transform_backend="albumentations"
        albu = A.Compose([A.Resize(32, 32), A.Normalize(), ToTensorV2()])
        dm_albu = ImageDataModule(
            data_dir=tmp_path,
            train_transforms=albu,
            image_size=32,
            batch_size=2,
            num_workers=0,
        )
        assert dm_albu.transform_backend == "albumentations"
        dm_albu.setup("fit")
        img_a, _ = dm_albu.train_dataset[0]
        assert img_a.shape == (3, 32, 32)

        # Torchvision Compose passed while transform_backend="albumentations"
        tv = T.Compose([T.Resize((32, 32)), T.ToTensor()])
        dm_tv = ImageDataModule(
            data_dir=tmp_path,
            transform_backend="albumentations",
            train_transforms=tv,
            image_size=32,
            batch_size=2,
            num_workers=0,
        )
        assert dm_tv.transform_backend == "torchvision"
        dm_tv.setup("fit")
        img_t, _ = dm_tv.train_dataset[0]
        assert img_t.shape == (3, 32, 32)

    def test_incompatible_preset_for_backend_emits_warning(self):
        from autotimm.data.timm_transforms import get_transforms_from_backbone

        with pytest.warns(UserWarning, match="not supported for backend='torchvision'"):
            get_transforms_from_backbone(
                "resnet18",
                TransformConfig(backend="torchvision", preset="strong", image_size=64),
                is_train=True,
            )

        with pytest.warns(
            UserWarning, match="not supported for backend='albumentations'"
        ):
            get_transforms_from_backbone(
                "resnet18",
                TransformConfig(
                    backend="albumentations", preset="randaugment", image_size=64
                ),
                is_train=True,
            )

    def test_pil_exif_orientation_matches_opencv(self, tmp_path):
        """PIL backend applies EXIF orientation transposition to match OpenCV."""
        img = Image.new("RGB", (40, 20), color=(255, 0, 0))
        exif = img.getexif()
        exif[0x0112] = 6  # Rotate 90 degrees CW -> becomes 20x40 (H=40, W=20)
        jpg_path = tmp_path / "rotated.jpg"
        img.save(jpg_path, exif=exif)

        pil_arr = load_image(jpg_path, backend="pil", as_numpy=True)
        cv2_arr = load_image(jpg_path, backend="opencv", as_numpy=True)
        assert pil_arr.shape == (40, 20, 3)
        assert cv2_arr.shape == (40, 20, 3)

    def test_preprocess_file_path_honors_transform_config_image_backend(self, tmp_path):
        """PreprocessingMixin.preprocess(path) must use transform_config.image_backend."""
        import autotimm as at

        img_path = tmp_path / "sample.png"
        Image.new("RGB", (48, 48), color=(100, 150, 200)).save(img_path)

        model = at.ImageClassifier(
            backbone=at.BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=3,
            compile_model=False,
            seed=None,
            deterministic=False,
            transform_config=TransformConfig(
                backend="torchvision", image_backend="opencv", image_size=32
            ),
        )
        calls: list[tuple[str, bool]] = []
        orig_load = load_image

        def spy_load(path, backend="pil", as_numpy=False):
            calls.append((backend, as_numpy))
            return orig_load(path, backend=backend, as_numpy=as_numpy)

        with patch("autotimm.data._image_io.load_image", side_effect=spy_load):
            tensor = model.preprocess(img_path)

        assert tensor.shape == (1, 3, 32, 32)
        assert calls == [("opencv", False)]
