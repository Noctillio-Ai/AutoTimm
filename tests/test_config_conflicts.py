"""Tests for conflicting parameter/configuration combinations across AutoTimm."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from autotimm.callbacks.gradual_unfreeze import GradualUnfreezeCallback
from autotimm.core.backbone import BackboneConfig, FeatureBackboneConfig
from autotimm.core.metrics import LoggingConfig, MetricConfig
from autotimm.data.datamodule import ImageDataModule
from autotimm.data.detection_datamodule import DetectionDataModule
from autotimm.data.instance_datamodule import InstanceSegmentationDataModule
from autotimm.data.multilabel_datamodule import MultiLabelImageDataModule
from autotimm.data.segmentation_datamodule import SegmentationDataModule
from autotimm.data.segmentation_transforms import get_segmentation_preset
from autotimm.data.transform_config import TransformConfig
from autotimm.tasks.classification import ImageClassifier
from autotimm.tasks.instance_segmentation import InstanceSegmentor
from autotimm.tasks.object_detection import ObjectDetector
from autotimm.tasks.semantic_segmentation import SemanticSegmentor
from autotimm.tasks.yolox_detector import YOLOXDetector
from autotimm.training.trainer import AutoTrainer, TunerConfig, validate_compatibility


def _cls_bb(name: str = "resnet18") -> BackboneConfig:
    return BackboneConfig(model_name=name, pretrained=False)


def _feat_bb(name: str = "resnet18") -> FeatureBackboneConfig:
    return FeatureBackboneConfig(model_name=name, pretrained=False)


# ---------------------------------------------------------------------------
# 1. DataModule.image_size synced from TransformConfig.image_size
# ---------------------------------------------------------------------------


class TestDataModuleImageSizeSync:
    def test_image_datamodule_syncs_image_size_from_transform_config(self, tmp_path):
        cfg = TransformConfig(image_size=384)
        dm = ImageDataModule(
            data_dir=tmp_path,
            image_size=224,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == 384

    def test_multilabel_datamodule_syncs_image_size_from_transform_config(
        self, tmp_path
    ):
        cfg = TransformConfig(image_size=(256, 320))
        dm = MultiLabelImageDataModule(
            train_csv=tmp_path / "train.csv",
            image_dir=tmp_path,
            image_size=224,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == (256, 320)

    def test_detection_datamodule_syncs_image_size_from_transform_config(
        self, tmp_path
    ):
        cfg = TransformConfig(
            preset="default", backend="albumentations", image_size=384
        )
        dm = DetectionDataModule(
            data_dir=tmp_path,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == 384

    def test_segmentation_datamodule_syncs_image_size_from_transform_config(
        self, tmp_path
    ):
        cfg = TransformConfig(
            preset="default", backend="albumentations", image_size=384
        )
        dm = SegmentationDataModule(
            data_dir=tmp_path,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == 384

    def test_instance_datamodule_syncs_image_size_from_transform_config(self, tmp_path):
        cfg = TransformConfig(
            preset="default", backend="albumentations", image_size=384
        )
        dm = InstanceSegmentationDataModule(
            data_dir=tmp_path,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == 384

    def test_explicit_dm_image_size_preserved_when_transform_config_default(
        self, tmp_path
    ):
        cfg = TransformConfig(backend="albumentations")  # default image_size=224
        dm = ImageDataModule(
            data_dir=tmp_path,
            image_size=64,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.image_size == 64
        assert dm.transform_config is not None
        assert dm.transform_config.image_size == 64

    def test_explicit_both_differing_image_sizes_warns_and_uses_transform_config(
        self, tmp_path
    ):
        cfg = TransformConfig(backend="albumentations", image_size=384)
        with pytest.warns(UserWarning, match="TransformConfig takes precedence"):
            dm = ImageDataModule(
                data_dir=tmp_path,
                image_size=128,
                transform_config=cfg,
                num_workers=0,
            )
        assert dm.image_size == 384

    def test_image_datamodule_dataset_name_and_train_csv_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Cannot specify both dataset_name"):
            ImageDataModule(
                data_dir=tmp_path,
                dataset_name="CIFAR10",
                train_csv=tmp_path / "train.csv",
                num_workers=0,
            )

    def test_segmentation_datamodule_csv_with_non_csv_format_warns(self, tmp_path):
        with pytest.warns(UserWarning, match="format='csv'"):
            SegmentationDataModule(
                data_dir=tmp_path,
                format="png",
                train_csv=tmp_path / "train.csv",
                num_workers=0,
            )

    def test_instance_datamodule_min_area_sync_and_mismatch_warn(self, tmp_path):
        dm1 = InstanceSegmentationDataModule(
            data_dir=tmp_path,
            min_area=12.0,
            transform_config=TransformConfig(backend="albumentations"),
            num_workers=0,
        )
        assert dm1.min_area == 12.0
        assert dm1.transform_config is not None
        assert dm1.transform_config.min_bbox_area == 12.0

        with pytest.warns(UserWarning, match="min_area"):
            dm2 = InstanceSegmentationDataModule(
                data_dir=tmp_path,
                min_area=20.0,
                transform_config=TransformConfig(
                    backend="albumentations", min_bbox_area=5.0
                ),
                num_workers=0,
            )
        assert dm2.min_area == 20.0
        assert dm2.transform_config is not None
        assert dm2.transform_config.min_bbox_area == 20.0

    def test_segmentation_strong_preset_preserves_rectangular_shape(self):
        import numpy as np

        arr = np.zeros((80, 120, 3), dtype=np.uint8)
        mask = np.zeros((80, 120), dtype=np.uint8)
        tfm = get_segmentation_preset("strong", image_size=(64, 96), train=True)
        for _ in range(20):
            res = tfm(image=arr, mask=mask)
            assert res["image"].shape == (3, 64, 96)
            assert res["mask"].shape == (64, 96)


# ---------------------------------------------------------------------------
# 2. SegmentationDataModule.ignore_index & DetectionDataModule.min_bbox_area
# ---------------------------------------------------------------------------


class TestDataModuleFieldSync:
    def test_segmentation_ignore_index_propagates_dm_to_config(self, tmp_path):
        cfg = TransformConfig(backend="albumentations", ignore_index=255)
        dm = SegmentationDataModule(
            data_dir=tmp_path,
            ignore_index=-100,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.ignore_index == -100
        assert dm.transform_config is not None
        assert dm.transform_config.ignore_index == -100

    def test_segmentation_ignore_index_propagates_config_to_dm(self, tmp_path):
        cfg = TransformConfig(backend="albumentations", ignore_index=0)
        dm = SegmentationDataModule(
            data_dir=tmp_path,
            ignore_index=255,
            transform_config=cfg,
            num_workers=0,
        )
        assert dm.ignore_index == 0
        assert dm.transform_config is not None
        assert dm.transform_config.ignore_index == 0

    def test_segmentation_ignore_index_explicit_mismatch_warns(self, tmp_path):
        cfg = TransformConfig(backend="albumentations", ignore_index=0)
        with pytest.warns(UserWarning, match="ignore_index"):
            dm = SegmentationDataModule(
                data_dir=tmp_path,
                ignore_index=99,
                transform_config=cfg,
                num_workers=0,
            )
        assert dm.ignore_index == 99
        assert dm.transform_config is not None
        assert dm.transform_config.ignore_index == 99

    def test_detection_min_bbox_area_propagates_both_ways(self, tmp_path):
        cfg_default = TransformConfig(backend="albumentations", min_bbox_area=0.0)
        dm1 = DetectionDataModule(
            data_dir=tmp_path,
            min_bbox_area=16.0,
            transform_config=cfg_default,
            num_workers=0,
        )
        assert dm1.min_bbox_area == 16.0
        assert dm1.transform_config is not None
        assert dm1.transform_config.min_bbox_area == 16.0

        cfg_custom = TransformConfig(backend="albumentations", min_bbox_area=25.0)
        dm2 = DetectionDataModule(
            data_dir=tmp_path,
            min_bbox_area=0.0,
            transform_config=cfg_custom,
            num_workers=0,
        )
        assert dm2.min_bbox_area == 25.0
        assert dm2.transform_config is not None
        assert dm2.transform_config.min_bbox_area == 25.0

    def test_detection_min_bbox_area_explicit_mismatch_warns(self, tmp_path):
        cfg = TransformConfig(backend="albumentations", min_bbox_area=10.0)
        with pytest.warns(UserWarning, match="min_bbox_area"):
            dm = DetectionDataModule(
                data_dir=tmp_path,
                min_bbox_area=50.0,
                transform_config=cfg,
                num_workers=0,
            )
        assert dm.min_bbox_area == 50.0
        assert dm.transform_config is not None
        assert dm.transform_config.min_bbox_area == 50.0


# ---------------------------------------------------------------------------
# 3. Plateau scheduler defaults & warmup_epochs conflict warnings
# ---------------------------------------------------------------------------


class TestSchedulerConflicts:
    def test_plateau_default_monitor_and_mode_per_task(self):
        cls_model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            scheduler="plateau",
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cls_cfg = cls_model.configure_optimizers()["lr_scheduler"]
        assert cls_cfg["monitor"] == "val/loss"
        assert cls_cfg["scheduler"].mode == "min"

        det_model = ObjectDetector(
            backbone=_feat_bb(),
            num_classes=4,
            scheduler="plateau",
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        det_cfg = det_model.configure_optimizers()["lr_scheduler"]
        assert det_cfg["monitor"] == "val/map"
        assert det_cfg["scheduler"].mode == "max"

        inst_model = InstanceSegmentor(
            backbone=_feat_bb(),
            num_classes=4,
            scheduler="plateau",
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        inst_cfg = inst_model.configure_optimizers()["lr_scheduler"]
        assert inst_cfg["monitor"] == "val/mask_mAP_map"
        assert inst_cfg["scheduler"].mode == "max"

        yolox_model = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=4,
            scheduler="plateau",
            warmup_epochs=0,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        yolox_cfg = yolox_model.configure_optimizers()["lr_scheduler"]
        assert yolox_cfg["monitor"] == "val/map"
        assert yolox_cfg["scheduler"].mode == "max"

    def test_plateau_warns_when_detection_has_no_val_metrics(self):
        det_model = ObjectDetector(
            backbone=_feat_bb(),
            num_classes=4,
            metrics=[],
            scheduler="plateau",
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        with pytest.warns(UserWarning, match="no validation metrics configured"):
            det_model.configure_optimizers()

    @pytest.mark.parametrize(
        "scheduler_spec,expected_match",
        [
            ("plateau", "ReduceLROnPlateau"),
            ("onecycle", "OneCycleLR"),
            (torch.optim.lr_scheduler.ReduceLROnPlateau, "ReduceLROnPlateau"),
            (torch.optim.lr_scheduler.OneCycleLR, "OneCycleLR"),
        ],
    )
    def test_warmup_epochs_warns_on_plateau_and_onecycle(
        self, scheduler_spec, expected_match
    ):
        model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            scheduler=scheduler_spec,
            warmup_epochs=3,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        with pytest.warns(UserWarning, match=expected_match):
            cfg = model.configure_optimizers()["lr_scheduler"]
        assert not isinstance(cfg["scheduler"], torch.optim.lr_scheduler.SequentialLR)


# ---------------------------------------------------------------------------
# 4. Task-level parameter conflicts
# ---------------------------------------------------------------------------


class TestTaskParameterConflicts:
    @pytest.mark.parametrize(
        "loss_fn",
        ["bce", "bce_with_logits", nn.BCEWithLogitsLoss()],
    )
    def test_classifier_single_label_with_bce_raises(self, loss_fn):
        with pytest.raises(ValueError, match="multi_label=True"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=False,
                loss_fn=loss_fn,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    @pytest.mark.parametrize("loss_fn", ["ce", "cross_entropy", nn.CrossEntropyLoss()])
    def test_classifier_multi_label_with_ce_warns(self, loss_fn):
        with pytest.warns(UserWarning, match="CrossEntropyLoss"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=True,
                loss_fn=loss_fn,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    def test_classifier_label_smoothing_with_non_ce_loss_warns(self):
        with pytest.raises(ValueError, match="label_smoothing"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=True,
                label_smoothing=0.1,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

        with pytest.warns(UserWarning, match="label_smoothing"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=False,
                loss_fn="nll",
                label_smoothing=0.1,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    def test_classifier_multi_label_with_confusion_matrix_warns(self):
        with pytest.warns(UserWarning, match="log_confusion_matrix"):
            model = ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=True,
                logging_config=LoggingConfig(
                    log_learning_rate=False,
                    log_gradient_norm=False,
                    log_confusion_matrix=True,
                ),
                compile_model=False,
                seed=None,
                deterministic=False,
            )
        assert not hasattr(model, "_val_confusion")

    def test_classifier_rejects_features_only_backbone(self):
        with pytest.raises(ValueError, match="features_only"):
            ImageClassifier(
                backbone=BackboneConfig(
                    model_name="resnet18",
                    pretrained=False,
                    extra_kwargs={"features_only": True},
                ),
                num_classes=4,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    def test_classifier_rejects_conflicting_metric_task(self):
        with pytest.raises(ValueError, match="multilabel"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=True,
                metrics=[
                    MetricConfig(
                        name="acc",
                        backend="torchmetrics",
                        metric_class="Accuracy",
                        params={"task": "multiclass"},
                        stages=["val"],
                    )
                ],
                compile_model=False,
                seed=None,
                deterministic=False,
            )

        with pytest.raises(ValueError, match="multiclass"):
            ImageClassifier(
                backbone=_cls_bb(),
                num_classes=4,
                multi_label=False,
                metrics=[
                    MetricConfig(
                        name="acc",
                        backend="torchmetrics",
                        metric_class="Accuracy",
                        params={"task": "multilabel"},
                        stages=["val"],
                    )
                ],
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    def test_gradual_unfreeze_callback_conflicting_options_warn(self):
        with pytest.warns(UserWarning, match="unfreeze_all=True"):
            GradualUnfreezeCallback(unfreeze_all=True, blocks_per_step=4)

        with pytest.warns(UserWarning, match="backbone_lr takes precedence"):
            GradualUnfreezeCallback(backbone_lr=1e-4, backbone_lr_mult=0.5)

        model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            layer_decay=0.75,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cb = GradualUnfreezeCallback(unfreeze_epoch=2)
        with pytest.warns(UserWarning, match="layer_decay"):
            cb._initialize_for_module(model)

    def test_object_detector_yolox_centerness_and_regress_ranges_warn(self):
        with pytest.warns(UserWarning, match="centerness_loss_weight"):
            ObjectDetector(
                backbone=_feat_bb(),
                num_classes=4,
                detection_arch="yolox",
                centerness_loss_weight=2.0,
                compile_model=False,
                seed=None,
                deterministic=False,
            )

        with pytest.warns(UserWarning, match="regress_ranges"):
            ObjectDetector(
                backbone=_feat_bb(),
                num_classes=4,
                detection_arch="yolox",
                regress_ranges=(
                    (-1, 64),
                    (64, 128),
                    (128, 256),
                    (256, 512),
                    (512, 1e9),
                ),
                compile_model=False,
                seed=None,
                deterministic=False,
            )

    def test_semantic_segmentor_loss_fn_and_loss_type_warns(self):
        with pytest.warns(UserWarning, match="loss_fn takes precedence"):
            model = SemanticSegmentor(
                backbone=_feat_bb(),
                num_classes=4,
                loss_fn="dice",
                loss_type="focal",
                compile_model=False,
                seed=None,
                deterministic=False,
            )
        assert type(model.criterion).__name__ == "DiceLoss"


# ---------------------------------------------------------------------------
# 5. Model <-> DataModule compatibility & AutoTrainer conflicts
# ---------------------------------------------------------------------------


class TestTrainerAndCompatibilityConflicts:
    def test_validate_compatibility_rejects_multilabel_mismatch(self, tmp_path):
        single_model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            multi_label=False,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        multi_model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            multi_label=True,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        single_dm = ImageDataModule(data_dir=tmp_path, num_workers=0)
        multi_dm = MultiLabelImageDataModule(
            train_csv=tmp_path / "train.csv",
            image_dir=tmp_path,
            num_workers=0,
        )

        with pytest.raises(ValueError, match="multi_label=True"):
            validate_compatibility(single_model, multi_dm)

        with pytest.raises(ValueError, match="multi_label=False"):
            validate_compatibility(multi_model, single_dm)

        # Matching pairs succeed
        validate_compatibility(single_model, single_dm)
        validate_compatibility(multi_model, multi_dm)

    def test_auto_checkpoint_falls_back_when_detection_has_empty_val_metrics(self):
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            tuner_config=False,
            checkpoint_monitor="auto",
        )
        det_no_metrics = ObjectDetector(
            backbone=_feat_bb(),
            num_classes=4,
            metrics=[],
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        with pytest.warns(UserWarning, match="train/loss"):
            trainer._resolve_auto_checkpoint(det_no_metrics)
        assert trainer._auto_checkpoint_cb is not None
        assert trainer._auto_checkpoint_cb.monitor == "train/loss"
        assert trainer._auto_checkpoint_cb.mode == "min"

    def test_auto_checkpoint_keeps_val_map_when_metrics_present(self):
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            tuner_config=False,
            checkpoint_monitor="auto",
        )
        det_with_metrics = ObjectDetector(
            backbone=_feat_bb(),
            num_classes=4,
            metrics="default",
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer._resolve_auto_checkpoint(det_with_metrics)
        assert not [w for w in caught if "train/loss" in str(w.message)]
        assert trainer._auto_checkpoint_cb is not None
        assert trainer._auto_checkpoint_cb.monitor == "val/map"
        assert trainer._auto_checkpoint_cb.mode == "max"

    def test_explicit_auto_batch_size_with_multi_device_warns_and_disables(self):
        with pytest.warns(UserWarning, match="auto_batch_size"):
            trainer = AutoTrainer(
                max_epochs=1,
                accelerator="cpu",
                devices=2,
                tuner_config=TunerConfig(auto_lr=False, auto_batch_size=True),
            )
        assert trainer._tuner_config is not None
        assert trainer._tuner_config.auto_batch_size is False

    def test_balanced_sampling_with_ddp_warns_in_fit(self, tmp_path, monkeypatch):
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            tuner_config=False,
        )
        model = ImageClassifier(
            backbone=_cls_bb(),
            num_classes=4,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        dm = ImageDataModule(
            data_dir=tmp_path,
            balanced_sampling=True,
            num_workers=0,
        )
        # Simulate multi-GPU DDP world_size=2 with distributed sampler enabled
        monkeypatch.setattr(
            type(trainer), "world_size", property(lambda self: 2), raising=False
        )
        trainer._data_connector = SimpleNamespace(_use_distributed_sampler=True)
        # Short-circuit super().fit so we only test the warning check
        monkeypatch.setattr(AutoTrainer.__mro__[1], "fit", lambda *args, **kwargs: None)

        with pytest.warns(UserWarning, match="balanced_sampling=True"):
            trainer.fit(model, datamodule=dm)
