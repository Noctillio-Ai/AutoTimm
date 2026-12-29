"""Instance segmentation task as a PyTorch Lightning module."""

from __future__ import annotations

from collections.abc import Callable
import datetime as _dt
import getpass
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import ops

from autotimm.core.backbone import (
    FeatureBackboneConfig,
    get_feature_channels,
)
from autotimm.core.logging import logger
from autotimm.core.metrics import LoggingConfig, MetricConfig, MetricManager
from autotimm.core.utils import seed_everything
from autotimm.data.transform_config import TransformConfig
from autotimm.heads import FPN, DetectionHead, MaskHead
from autotimm.losses import FocalLoss, GIoULoss, get_loss_registry
from autotimm.losses.segmentation import MaskLoss
from autotimm.tasks._fcos_targets import (
    compute_fcos_detection_loss,
    decode_fcos_detections,
)
from autotimm.tasks._utils import (
    CompiledCheckpointMixin,
    _apply_torch_compile,
    _resolve_metrics_arg,
    _sanitize_component_hparam,
    _sanitize_hparam_kwargs,
    _temporary_eval_mode,
    _validate_compile_model,
    _validate_finetuning_args,
    build_param_groups,
    create_custom_metric,
    create_detection_backbone,
    create_optimizer,
    create_scheduler,
    default_metrics_for_task,
)
from autotimm.tasks.backbone_freeze_mixin import BackboneFreezeMixin
from autotimm.tasks.preprocessing_mixin import PreprocessingMixin


class InstanceSegmentor(
    PreprocessingMixin,
    BackboneFreezeMixin,
    CompiledCheckpointMixin,
    pl.LightningModule,
):
    """End-to-end instance segmentation model.

    Combines FCOS-style detection with per-instance mask prediction.

    Architecture: timm backbone → FPN → Detection Head + Mask Head → NMS

    Parameters:
        backbone: A timm model name (str) or a :class:`FeatureBackboneConfig`.
        num_classes: Number of object classes (excluding background).
        cls_loss_fn: Classification loss function. Can be:
            - A string from the loss registry (e.g., 'focal')
            - An instance of nn.Module (custom loss)
            - None (uses FocalLoss with focal_alpha and focal_gamma)
        reg_loss_fn: Regression loss function. Can be:
            - A string from the loss registry (e.g., 'giou')
            - An instance of nn.Module (custom loss)
            - None (uses GIoULoss)
        mask_loss_fn: Mask loss function. Can be:
            - A string from the loss registry (e.g., 'mask')
            - An instance of nn.Module (custom loss)
            - None (uses MaskLoss)
        metrics: A :class:`MetricManager` instance, list of :class:`MetricConfig`
            objects, ``"default"``, or ``None`` (defaults to mask ``MeanAveragePrecision``).
        logging_config: Optional :class:`LoggingConfig` for enhanced logging.
        transform_config: Optional :class:`TransformConfig` for unified transform
            configuration. When provided, enables the ``preprocess()`` method
            for inference-time preprocessing using model-specific normalization.
        lr: Learning rate.
        weight_decay: Weight decay for optimizer.
        optimizer: Optimizer name (any ``torch.optim`` or ``timm.optim`` optimizer),
            dict with ``"class"`` and ``"params"`` keys, an ``Optimizer`` subclass,
            or a factory callable ``fn(params) -> Optimizer``.
        optimizer_kwargs: Additional kwargs for the optimizer.
        scheduler: Scheduler name (built-in or any ``torch.optim.lr_scheduler`` /
            ``timm.scheduler`` class name), dict config, a scheduler class,
            a factory callable ``fn(optimizer) -> Scheduler``, or ``None`` for no scheduler.
        scheduler_kwargs: Extra kwargs forwarded to the LR scheduler.
        fpn_channels: Number of channels in FPN layers.
        head_num_convs: Number of conv layers in detection head branches.
        mask_size: ROI mask resolution (default: 28).
        mask_loss_weight: Weight for mask loss.
        focal_alpha: Alpha parameter for focal loss.
        focal_gamma: Gamma parameter for focal loss.
        cls_loss_weight: Weight for classification loss.
        reg_loss_weight: Weight for regression loss.
        centerness_loss_weight: Weight for centerness loss.
        score_thresh: Score threshold for detections during inference.
        nms_thresh: IoU threshold for NMS.
        max_detections_per_image: Maximum detections to keep per image.
        freeze_backbone: If ``True``, the pretrained backbone is frozen
            (``requires_grad=False`` and kept in eval mode) so only the task
            head is trained. Recommended for transformer backbones (ViT,
            Swin, DeiT, ...) to avoid catastrophic forgetting. Can be toggled
            later via ``model.unfreeze_backbone()`` or
            ``model.freeze_backbone = True/False``.
        roi_pool_size: Size of ROI pooling output (default: 14).
        mask_threshold: Threshold for binarizing predicted masks (default: 0.5).
        strides: FPN output strides. Default (8, 16, 32, 64, 128) for P3-P7.
        regress_ranges: FCOS regression ranges for each FPN level. Defaults to
            the standard FCOS P3-P7 ranges when ``None``.
        compile_model: Whether to apply ``torch.compile()`` to the backbone, FPN, and heads.
            Accepts ``True`` (default), ``False``, or ``"auto"`` (compile when
            supported, silently skip on MPS/Windows or on compile errors).
            Requires PyTorch 2.0+.
        compile_kwargs: Optional dict of kwargs to pass to ``torch.compile()``.
            Common options: ``mode`` (``"default"``, ``"reduce-overhead"``, ``"max-autotune"``),
            ``fullgraph`` (``True``/``False``), ``dynamic`` (``True``/``False``).
        seed: Random seed for reproducibility. If ``None``, no seeding is performed.
            Default is ``42`` for reproducible results.
        deterministic: If ``True`` (default), enables deterministic algorithms in PyTorch for full
            reproducibility (may impact performance). Set to ``False`` for faster training.
        backbone_lr_mult: Learning rate multiplier applied to backbone parameters
            relative to ``lr`` (default ``1.0``). Must be ``> 0``.
        layer_decay: Optional layer-wise learning rate decay factor in ``(0.0, 1.0]``
            for progressive decay from top layers to shallow layers (default ``None``).
        warmup_epochs: Number of linear LR warmup epochs (default ``0``, disabled).
        warmup_start_factor: Initial LR multiplier at the start of warmup in
            ``(0.0, 1.0]`` (default ``0.01``).

    Example:
        >>> model = InstanceSegmentor(
        ...     backbone="resnet50",
        ...     num_classes=80,
        ...     metrics=[
        ...         MetricConfig(
        ...             name="mask_mAP",
        ...             backend="torchmetrics",
        ...             metric_class="MeanAveragePrecision",
        ...             params={"box_format": "xyxy", "iou_type": "segm"},
        ...             stages=["val", "test"],
        ...         ),
        ...     ],
        ...     lr=1e-4,
        ...     mask_loss_weight=1.0,
        ... )
    """

    # No validation loss is logged; best checkpoints follow the default mask mAP.
    default_checkpoint_monitor = ("val/mask_mAP_map", "max")

    def __init__(
        self,
        backbone: str | FeatureBackboneConfig,
        num_classes: int,
        cls_loss_fn: str | nn.Module | None = None,
        reg_loss_fn: str | nn.Module | None = None,
        mask_loss_fn: str | nn.Module | None = None,
        metrics: MetricManager | list[MetricConfig] | str | None = None,
        logging_config: LoggingConfig | None = None,
        transform_config: TransformConfig | None = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        optimizer: (
            str
            | dict[str, Any]
            | type[torch.optim.Optimizer]
            | Callable[..., torch.optim.Optimizer]
        ) = "adamw",
        optimizer_kwargs: dict[str, Any] | None = None,
        scheduler: (
            str | dict[str, Any] | type[Any] | Callable[..., Any] | None
        ) = "cosine",
        scheduler_kwargs: dict[str, Any] | None = None,
        fpn_channels: int = 256,
        head_num_convs: int = 4,
        mask_size: int = 28,
        mask_loss_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        cls_loss_weight: float = 1.0,
        reg_loss_weight: float = 1.0,
        centerness_loss_weight: float = 1.0,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        max_detections_per_image: int = 100,
        freeze_backbone: bool = False,
        roi_pool_size: int = 14,
        mask_threshold: float = 0.5,
        strides: tuple[int, ...] = (8, 16, 32, 64, 128),
        regress_ranges: tuple[tuple[int, int], ...] | None = None,
        compile_model: bool | str = True,
        compile_kwargs: dict[str, Any] | None = None,
        seed: int | None = None,
        deterministic: bool = True,
        backbone_lr_mult: float = 1.0,
        layer_decay: float | None = None,
        warmup_epochs: int = 0,
        warmup_start_factor: float = 0.01,
    ):
        _validate_compile_model(compile_model)
        _validate_finetuning_args(
            backbone_lr_mult=backbone_lr_mult,
            layer_decay=layer_decay,
            warmup_epochs=warmup_epochs,
            warmup_start_factor=warmup_start_factor,
        )

        # Seed for reproducibility
        if seed is not None:
            seed_everything(seed, deterministic=deterministic)
        elif deterministic:
            import warnings

            warnings.warn(
                "deterministic=True has no effect when seed=None. "
                "Set a seed value to enable deterministic behavior.",
                stacklevel=2,
            )

        # Keep the full config for backbone creation, but normalize the
        # `backbone` local to a plain string so save_hyperparameters() stores
        # a serializable value for checkpoint round-trips.
        backbone_input = backbone
        if isinstance(backbone, FeatureBackboneConfig):
            backbone = backbone.model_name
        else:
            backbone = str(backbone)

        optimizer_input = optimizer
        optimizer_kwargs_input = optimizer_kwargs
        scheduler_input = scheduler
        scheduler_kwargs_input = scheduler_kwargs
        optimizer = _sanitize_component_hparam(optimizer, default="adamw")
        optimizer_kwargs = _sanitize_hparam_kwargs(optimizer_kwargs)
        scheduler = _sanitize_component_hparam(scheduler, default=None)
        scheduler_kwargs = _sanitize_hparam_kwargs(scheduler_kwargs)

        super().__init__()
        self.save_hyperparameters(
            ignore=[
                "metrics",
                "logging_config",
                "transform_config",
                "cls_loss_fn",
                "reg_loss_fn",
                "mask_loss_fn",
            ]
        )
        self.hparams.update(
            {
                "backbone_name": backbone,
                "username": getpass.getuser(),
                "timestamp": _dt.datetime.now()
                .astimezone()
                .isoformat(timespec="seconds"),
            }
        )

        self.num_classes = num_classes
        self._lr = lr
        self._weight_decay = weight_decay
        self._optimizer = optimizer_input
        self._optimizer_kwargs = optimizer_kwargs_input or {}
        self._scheduler = scheduler_input
        self._scheduler_kwargs = scheduler_kwargs_input or {}
        self._backbone_lr_mult = backbone_lr_mult
        self._layer_decay = layer_decay
        self._warmup_epochs = warmup_epochs
        self._warmup_start_factor = warmup_start_factor

        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.max_detections_per_image = max_detections_per_image
        self.mask_size = mask_size
        self.mask_threshold = mask_threshold
        self.roi_pool_size = roi_pool_size
        self.strides = strides

        # Default regression ranges for FCOS (P3-P7)
        if regress_ranges is None:
            self.regress_ranges = (
                (-1, 64),
                (64, 128),
                (128, 256),
                (256, 512),
                (512, float("inf")),
            )
        else:
            self.regress_ranges = regress_ranges

        # Build model. Use 3 backbone feature levels (e.g., C3-C5 for 5-stage
        # models, or stages 1-3 for 4-stage models like ConvNeXt/Swin) which,
        # combined with 2 extra FPN levels, gives P3-P7 (5 levels total) —
        # matching `strides`/`regress_ranges` above and ObjectDetector's FCOS
        # convention.
        self.backbone, _ = create_detection_backbone(backbone_input)
        in_channels = get_feature_channels(self.backbone)

        self.fpn = FPN(
            in_channels_list=in_channels,
            out_channels=fpn_channels,
            num_extra_levels=2,
        )

        # Detection head
        self.detection_head = DetectionHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_convs=head_num_convs,
            prior_prob=0.01,
            strides=strides,
        )

        # Mask head
        self.mask_head = MaskHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_convs=4,
            mask_size=mask_size,
        )

        # Losses
        self.cls_loss_weight = cls_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.centerness_loss_weight = centerness_loss_weight
        self.mask_loss_weight = mask_loss_weight

        # Setup classification loss
        if cls_loss_fn is not None:
            if isinstance(cls_loss_fn, str):
                registry = get_loss_registry()
                loss_kwargs = {"reduction": "sum"}
                if cls_loss_fn == "focal":
                    loss_kwargs["alpha"] = focal_alpha
                    loss_kwargs["gamma"] = focal_gamma
                self.focal_loss = registry.get_loss(cls_loss_fn, **loss_kwargs)
            elif isinstance(cls_loss_fn, nn.Module):
                self.focal_loss = cls_loss_fn
            else:
                raise TypeError(
                    f"cls_loss_fn must be a string or nn.Module instance, got {type(cls_loss_fn)}"
                )
        else:
            self.focal_loss = FocalLoss(
                alpha=focal_alpha, gamma=focal_gamma, reduction="sum"
            )

        # Setup regression loss. When the user provides one, it is used on
        # xyxy boxes (relative to each grid point); the default is the
        # -log(IoU) loss on LTRB distances inside compute_fcos_detection_loss.
        self._custom_reg_loss = reg_loss_fn is not None
        if reg_loss_fn is not None:
            if isinstance(reg_loss_fn, str):
                registry = get_loss_registry()
                self.giou_loss = registry.get_loss(reg_loss_fn, reduction="sum")
            elif isinstance(reg_loss_fn, nn.Module):
                self.giou_loss = reg_loss_fn
            else:
                raise TypeError(
                    f"reg_loss_fn must be a string or nn.Module instance, got {type(reg_loss_fn)}"
                )
        else:
            self.giou_loss = GIoULoss(reduction="sum")

        # Setup mask loss
        if mask_loss_fn is not None:
            if isinstance(mask_loss_fn, str):
                registry = get_loss_registry()
                self.mask_loss_fn = registry.get_loss(mask_loss_fn, reduction="mean")
            elif isinstance(mask_loss_fn, nn.Module):
                self.mask_loss_fn = mask_loss_fn
            else:
                raise TypeError(
                    f"mask_loss_fn must be a string or nn.Module instance, got {type(mask_loss_fn)}"
                )
        else:
            self.mask_loss_fn = MaskLoss(reduction="mean")

        # Initialize metrics
        metrics = _resolve_metrics_arg(metrics, "instance_segmentation")
        if metrics is None:
            # Default: use mask mAP for validation and test
            metrics = default_metrics_for_task("instance_segmentation")

        if isinstance(metrics, list):
            self._metric_configs = metrics
            self._use_metric_manager = False
        else:
            self._metric_manager = metrics
            self._use_metric_manager = True

        # Register metrics
        self._register_detection_metrics()

        # Logging configuration
        self._logging_config = logging_config or LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=False,
        )

        # Freeze backbone (requires_grad=False + kept in eval mode) to preserve
        # pretrained weights and avoid catastrophic forgetting.
        self.set_backbone_frozen(freeze_backbone)

        # Apply torch.compile for optimization (PyTorch 2.0+)
        compiled = _apply_torch_compile(
            {
                "backbone": self.backbone,
                "fpn": self.fpn,
                "detection_head": self.detection_head,
                "mask_head": self.mask_head,
            },
            compile_model=compile_model,
            compile_kwargs=compile_kwargs,
        )
        self.backbone = compiled["backbone"]
        self.fpn = compiled["fpn"]
        self.detection_head = compiled["detection_head"]
        self.mask_head = compiled["mask_head"]

        # Setup transforms from config (PreprocessingMixin)
        self._setup_transforms(transform_config, task="segmentation")

    def _register_detection_metrics(self):
        """Register detection/instance segmentation metrics."""
        import torchmetrics
        import torchmetrics.detection

        self.val_metrics = nn.ModuleDict()
        self.test_metrics = nn.ModuleDict()

        if self._use_metric_manager:
            self.val_metrics = self._metric_manager.get_val_metrics()
            self.test_metrics = self._metric_manager.get_test_metrics()
        else:
            for config in self._metric_configs:
                if config.backend == "torchmetrics":
                    if hasattr(torchmetrics.detection, config.metric_class):
                        metric_cls = getattr(
                            torchmetrics.detection, config.metric_class
                        )
                    elif hasattr(torchmetrics, config.metric_class):
                        metric_cls = getattr(torchmetrics, config.metric_class)
                    else:
                        raise ValueError(f"Unknown metric: {config.metric_class}")

                    if "val" in config.stages:
                        self.val_metrics[config.name] = metric_cls(**config.params)
                    if "test" in config.stages:
                        self.test_metrics[config.name] = metric_cls(**config.params)
                elif config.backend == "custom":
                    if "val" in config.stages:
                        self.val_metrics[config.name] = create_custom_metric(
                            config.metric_class, config.params
                        )
                    if "test" in config.stages:
                        self.test_metrics[config.name] = create_custom_metric(
                            config.metric_class, config.params
                        )
                else:
                    raise ValueError(f"Unknown metric backend: {config.backend}")

    def forward(
        self, images: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass through detector (without mask head).

        Args:
            images: Input images [B, C, H, W]

        Returns:
            Tuple of (cls_outputs, reg_outputs, centerness_outputs) per FPN level
        """
        features = self.backbone(images)
        fpn_features = self.fpn(features)
        cls_outputs, reg_outputs, centerness_outputs = self.detection_head(fpn_features)
        return cls_outputs, reg_outputs, centerness_outputs

    def _compute_detection_loss(
        self,
        cls_outputs: list[torch.Tensor],
        reg_outputs: list[torch.Tensor],
        centerness_outputs: list[torch.Tensor],
        target_boxes: list[torch.Tensor],
        target_labels: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FCOS detection losses via per-level target assignment.

        Returns:
            Tuple of (cls_loss, reg_loss, centerness_loss), each already
            normalized by the number of positive samples.
        """
        losses = compute_fcos_detection_loss(
            cls_outputs,
            reg_outputs,
            centerness_outputs,
            target_boxes,
            target_labels,
            self.strides,
            self.regress_ranges,
            self.focal_loss,
            self.num_classes,
            reg_loss_fn=self.giou_loss if self._custom_reg_loss else None,
        )
        return losses["cls_loss"], losses["reg_loss"], losses["centerness_loss"]

    def _compute_mask_loss(
        self,
        fpn_features: list[torch.Tensor],
        pred_boxes: list[torch.Tensor],
        target_boxes: list[torch.Tensor],
        target_labels: list[torch.Tensor],
        target_masks: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute mask prediction loss.

        Args:
            fpn_features: FPN feature pyramids
            pred_boxes: Predicted boxes for each image (list of [N, 4])
            target_boxes: Target boxes for each image (list of [M, 4])
            target_labels: Target labels for each image (list of [M])
            target_masks: Target masks for each image (list of [M, H, W])

        Returns:
            Mask loss value
        """
        device = fpn_features[0].device
        batch_size = len(target_boxes)

        # Use FPN level 0 (P3) for ROI pooling
        feature_map = fpn_features[0]

        all_rois = []
        all_target_masks = []
        all_labels = []

        for i in range(batch_size):
            boxes = target_boxes[i]
            labels = target_labels[i]
            masks = target_masks[i]

            if len(boxes) == 0:
                continue

            # Add batch index to boxes for ROI pooling
            batch_indices = torch.full(
                (len(boxes), 1), i, dtype=boxes.dtype, device=device
            )
            rois = torch.cat([batch_indices, boxes], dim=1)  # [N, 5]

            all_rois.append(rois)
            all_target_masks.append(masks)
            all_labels.append(labels)

        if len(all_rois) == 0:
            # Keep the zero loss attached to the graph so an all-empty batch
            # remains safe to backpropagate even when no other loss contributes.
            return feature_map.sum() * 0.0

        # Concatenate all ROIs
        rois = torch.cat(all_rois, dim=0)  # [total_N, 5]
        target_masks_batch = torch.cat(all_target_masks, dim=0)  # [total_N, H, W]
        labels_batch = torch.cat(all_labels, dim=0)  # [total_N]

        # ROI Align: match rois dtype to feature_map, falling back to float32
        # when the backend lacks a half/bfloat16 roi_align kernel.
        if feature_map.dtype in (torch.float16, torch.bfloat16) and (
            feature_map.device.type == "cpu" or feature_map.dtype == torch.bfloat16
        ):
            roi_features = ops.roi_align(
                feature_map.float(),
                rois.float(),
                output_size=(self.roi_pool_size, self.roi_pool_size),
                spatial_scale=1.0 / self.strides[0],
                aligned=True,
            ).to(dtype=feature_map.dtype)
        else:
            roi_features = ops.roi_align(
                feature_map,
                rois.to(dtype=feature_map.dtype),
                output_size=(self.roi_pool_size, self.roi_pool_size),
                spatial_scale=1.0 / self.strides[0],
                aligned=True,
            )

        # Predict masks
        mask_logits = self.mask_head(
            roi_features
        )  # [total_N, num_classes, H_m, W_m]

        # Select masks for ground truth classes
        N = len(labels_batch)
        indices = torch.arange(N, device=device)
        mask_logits = mask_logits[indices, labels_batch]  # [total_N, H_m, W_m]

        # Safeguard mask_logits spatial size vs (mask_size, mask_size) when
        # roi_pool_size != mask_size // 2
        if mask_logits.shape[-2:] != (self.mask_size, self.mask_size):
            mask_logits = F.interpolate(
                mask_logits.unsqueeze(1),
                size=(self.mask_size, self.mask_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

        # Crop each target mask to its ROI box and resize to the mask head's
        # output resolution — the head predicts within the box, so resizing
        # the full-image mask would misalign every training target.
        instance_idx = torch.arange(
            len(labels_batch), device=device, dtype=torch.float32
        ).unsqueeze(1)
        mask_rois = torch.cat([instance_idx, rois[:, 1:].float()], dim=1)  # [total_N, 5]
        target_masks_resized = ops.roi_align(
            target_masks_batch.unsqueeze(1).float(),  # each mask is its own "image"
            mask_rois,
            output_size=(self.mask_size, self.mask_size),
            spatial_scale=1.0,
            aligned=True,
        ).squeeze(
            1
        )  # [total_N, mask_size, mask_size]
        target_masks_resized = (target_masks_resized >= 0.5).float()

        # Compute mask loss
        loss = self.mask_loss_fn(mask_logits, target_masks_resized)

        return loss

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Training step.

        Args:
            batch: Dict with 'image', 'boxes', 'labels', 'masks'
            batch_idx: Batch index

        Returns:
            Total loss value
        """
        images = batch["image"]
        target_boxes = batch["boxes"]
        target_labels = batch["labels"]
        target_masks = batch["masks"]

        # Get features
        features = self.backbone(images)
        fpn_features = self.fpn(features)

        # Detection forward
        cls_outputs, reg_outputs, centerness_outputs = self.detection_head(fpn_features)

        # Compute detection losses
        cls_loss, reg_loss, centerness_loss = self._compute_detection_loss(
            cls_outputs, reg_outputs, centerness_outputs, target_boxes, target_labels
        )

        # Compute mask loss (using ground truth boxes)
        mask_loss = self._compute_mask_loss(
            fpn_features,
            target_boxes,
            target_boxes,
            target_labels,
            target_masks,
        )

        # Total loss
        total_loss = (
            self.cls_loss_weight * cls_loss
            + self.reg_loss_weight * reg_loss
            + self.centerness_loss_weight * centerness_loss
            + self.mask_loss_weight * mask_loss
        )

        # Log losses
        self.log("train/loss", total_loss, prog_bar=True)
        self.log("train/cls_loss", cls_loss)
        self.log("train/reg_loss", reg_loss)
        self.log("train/centerness_loss", centerness_loss)
        self.log("train/mask_loss", mask_loss)

        # Enhanced logging
        if self._logging_config.log_learning_rate:
            opt = self.optimizers()
            if opt is not None and hasattr(opt, "param_groups"):
                lr = opt.param_groups[0]["lr"]
                self.log("train/lr", lr, on_step=True, on_epoch=False)

        return total_loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        """Validation step.

        Args:
            batch: Dict with 'image', 'boxes', 'labels', 'masks'
            batch_idx: Batch index
        """
        images = batch["image"]

        # Get predictions
        predictions = self.predict(images)

        # Prepare targets for metrics. torchmetrics' MeanAveragePrecision
        # (iou_type="segm") requires boolean masks; the dataset stores masks
        # as float.
        targets = []
        for i in range(len(batch["boxes"])):
            target = {
                "boxes": batch["boxes"][i],
                "labels": batch["labels"][i],
                "masks": batch["masks"][i].bool(),
            }
            targets.append(target)

        # Update metrics
        for metric in self.val_metrics.values():
            metric.update(predictions, targets)

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        """Test step.

        Args:
            batch: Dict with 'image', 'boxes', 'labels', 'masks'
            batch_idx: Batch index
        """
        images = batch["image"]

        # Get predictions
        predictions = self.predict(images)

        # Prepare targets for metrics. torchmetrics' MeanAveragePrecision
        # (iou_type="segm") requires boolean masks; the dataset stores masks
        # as float.
        targets = []
        for i in range(len(batch["boxes"])):
            target = {
                "boxes": batch["boxes"][i],
                "labels": batch["labels"][i],
                "masks": batch["masks"][i].bool(),
            }
            targets.append(target)

        # Update metrics
        for metric in self.test_metrics.values():
            metric.update(predictions, targets)

    def on_validation_epoch_end(self) -> None:
        """Log metrics at end of validation epoch."""
        try:
            is_sanity = getattr(self.trainer, "sanity_checking", False)
        except RuntimeError:
            is_sanity = False
        prefix = "sanity_val" if is_sanity else "val"

        for name, metric in self.val_metrics.items():
            try:
                value = metric.compute()
                if isinstance(value, dict):
                    for k, v in value.items():
                        if isinstance(v, torch.Tensor) and v.numel() != 1:
                            continue
                        self.log(f"{prefix}/{name}_{k}", v, prog_bar=(k == "map"))
                else:
                    self.log(f"{prefix}/{name}", value, prog_bar=True)
            except Exception as e:
                logger.warning(f"Failed to compute/log validation metric '{name}': {e}")
            metric.reset()

    def on_test_epoch_end(self) -> None:
        """Log metrics at end of test epoch."""
        for name, metric in self.test_metrics.items():
            try:
                value = metric.compute()
                if isinstance(value, dict):
                    for k, v in value.items():
                        if isinstance(v, torch.Tensor) and v.numel() != 1:
                            continue
                        self.log(f"test/{name}_{k}", v)
                else:
                    self.log(f"test/{name}", value)
            except Exception as e:
                logger.warning(f"Failed to compute/log test metric '{name}': {e}")
            metric.reset()

    def predict(self, images: Any) -> list[dict[str, torch.Tensor]]:
        """Predict instance segmentation for input images.

        Args:
            images: Input tensor ``[B, 3, H, W]`` (or ``[3, H, W]``), PIL Image,
                numpy array, image path (``str`` / ``Path``), or a sequence thereof.

        Returns:
            List of dicts with 'boxes', 'labels', 'scores', 'masks' for each image
        """
        tensor = self._prepare_predict_tensor(images)
        with _temporary_eval_mode(self), torch.inference_mode():
            features = self.backbone(tensor)
            fpn_features = self.fpn(features)
            cls_outputs, reg_outputs, centerness_outputs = self.detection_head(
                fpn_features
            )
            img_h, img_w = tensor.shape[-2:]
            device = tensor.device

            detections = decode_fcos_detections(
                cls_outputs,
                reg_outputs,
                centerness_outputs,
                self.strides,
                self.num_classes,
                (img_h, img_w),
                self.score_thresh,
                self.nms_thresh,
                self.max_detections_per_image,
            )

            # Predict masks for detected boxes via ROI Align on FPN level 0 (P3),
            # matching the stride/resolution convention used in _compute_mask_loss.
            feature_map = fpn_features[0]
            predictions = []

            for i, det in enumerate(detections):
                boxes = det["boxes"]
                labels = det["labels"]
                scores = det["scores"]

                if len(boxes) == 0:
                    predictions.append(
                        {
                            "boxes": boxes,
                            "labels": labels,
                            "scores": scores,
                            "masks": torch.empty(
                                (0, img_h, img_w),
                                dtype=torch.bool,
                                device=device,
                            ),
                        }
                    )
                    continue

                batch_indices = torch.full(
                    (len(boxes), 1), i, dtype=boxes.dtype, device=device
                )
                rois = torch.cat([batch_indices, boxes], dim=1)  # [N, 5]

                if feature_map.dtype in (torch.float16, torch.bfloat16) and (
                    feature_map.device.type == "cpu"
                    or feature_map.dtype == torch.bfloat16
                ):
                    roi_features = ops.roi_align(
                        feature_map.float(),
                        rois.float(),
                        output_size=(self.roi_pool_size, self.roi_pool_size),
                        spatial_scale=1.0 / self.strides[0],
                        aligned=True,
                    ).to(dtype=feature_map.dtype)
                else:
                    roi_features = ops.roi_align(
                        feature_map,
                        rois.to(dtype=feature_map.dtype),
                        output_size=(self.roi_pool_size, self.roi_pool_size),
                        spatial_scale=1.0 / self.strides[0],
                        aligned=True,
                    )

                mask_logits = self.mask_head(
                    roi_features
                )  # [N, num_classes, mask_size, mask_size]
                indices = torch.arange(len(labels), device=device)
                mask_logits = mask_logits[indices, labels]  # [N, mask_size, mask_size]

                # Paste each ROI mask into its box region (the head predicts
                # within the box, not over the full image).
                mask_probs = mask_logits.float().sigmoid()
                masks = torch.zeros(
                    (len(boxes), img_h, img_w),
                    dtype=torch.bool,
                    device=device,
                )
                for j in range(len(boxes)):
                    x1 = int(boxes[j, 0].floor().clamp(0, img_w - 1))
                    y1 = int(boxes[j, 1].floor().clamp(0, img_h - 1))
                    x2 = int(boxes[j, 2].ceil().clamp(x1 + 1, img_w))
                    y2 = int(boxes[j, 3].ceil().clamp(y1 + 1, img_h))
                    box_mask = F.interpolate(
                        mask_probs[j][None, None],
                        size=(y2 - y1, x2 - x1),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    masks[j, y1:y2, x1:x2] = box_mask > self.mask_threshold

                predictions.append(
                    {
                        "boxes": boxes,
                        "labels": labels,
                        "scores": scores,
                        "masks": masks,
                    }
                )

            return predictions

    def predict_step(self, batch: Any, batch_idx: int) -> list[dict[str, torch.Tensor]]:
        """Prediction step for Trainer.predict().

        Args:
            batch: Input batch
            batch_idx: Batch index

        Returns:
            List of predictions
        """
        if isinstance(batch, dict):
            images = batch["image"]
        elif isinstance(batch, (tuple, list)):
            images = batch[0]
        else:
            images = batch

        return self.predict(images)

    def to_onnx(
        self,
        save_path: str | None = None,
        example_input: torch.Tensor | None = None,
        opset_version: int = 17,
        dynamic_axes: dict[str, dict[int, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        """Export model to ONNX format.

        Exports the detection head only (mask head excluded). Outputs are flattened
        into named tensors (cls_l0..cls_l4, reg_l0..reg_l4, ctr_l0..ctr_l4).

        Args:
            save_path: Path to save the ONNX model. If None, uses a temp file.
            example_input: Example input tensor. If None, uses default shape (1, 3, 224, 224).
            opset_version: ONNX opset version. Default is 17.
            dynamic_axes: Dynamic axes specification. If None, batch dimension is dynamic.
            **kwargs: Additional arguments passed to export_to_onnx.

        Returns:
            Path to the saved ONNX model.

        Example:
            >>> model = InstanceSegmentor(backbone="resnet50", num_classes=80)
            >>> path = model.to_onnx("instance_seg.onnx")
        """
        from autotimm.export import export_to_onnx

        if example_input is None:
            example_input = torch.randn(1, 3, 224, 224, device=self.device)

        if save_path is None:
            import tempfile

            save_path = tempfile.mktemp(suffix=".onnx")

        return export_to_onnx(
            self,
            save_path,
            example_input,
            opset_version=opset_version,
            dynamic_axes=dynamic_axes,
            **kwargs,
        )

    def configure_optimizers(self) -> dict:
        """Configure optimizer and learning rate scheduler."""
        dict_params = (
            self._optimizer.get("params", {})
            if isinstance(self._optimizer, dict)
            else {}
        )
        base_lr = dict_params.get("lr", self._optimizer_kwargs.get("lr", self._lr))
        weight_decay = dict_params.get(
            "weight_decay",
            self._optimizer_kwargs.get("weight_decay", self._weight_decay),
        )
        params = build_param_groups(
            self,
            base_lr=base_lr,
            weight_decay=weight_decay,
            backbone_lr_mult=self._backbone_lr_mult,
            layer_decay=self._layer_decay,
        )
        optimizer = self._create_optimizer(params)

        if self._scheduler is None or self._scheduler == "none":
            return {"optimizer": optimizer}

        scheduler_config = self._create_scheduler(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}

    def _create_optimizer(self, params) -> torch.optim.Optimizer:
        """Create optimizer from config."""
        return create_optimizer(
            self._optimizer,
            params,
            lr=self._lr,
            weight_decay=self._weight_decay,
            optimizer_kwargs=self._optimizer_kwargs,
        )

    def _create_scheduler(self, optimizer: torch.optim.Optimizer) -> dict:
        """Create scheduler config from optimizer."""
        return create_scheduler(
            self._scheduler,
            optimizer,
            module=self,
            lr=self._lr,
            scheduler_kwargs=self._scheduler_kwargs,
            warmup_epochs=self._warmup_epochs,
            warmup_start_factor=self._warmup_start_factor,
            default_cosine_interval="step",
            default_step_size=30,
            default_milestones=(8, 11),
            default_plateau_monitor="val/mask_mAP_map",
            default_plateau_mode="max",
        )
