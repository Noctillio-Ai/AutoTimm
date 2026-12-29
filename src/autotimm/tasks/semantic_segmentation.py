"""Semantic segmentation task as a PyTorch Lightning module."""

from __future__ import annotations

from collections.abc import Callable
import datetime as _dt
import getpass
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn

from autotimm.core.backbone import (
    FeatureBackboneConfig,
    create_feature_backbone,
    get_feature_channels,
)
from autotimm.core.metrics import LoggingConfig, MetricConfig, MetricManager
from autotimm.core.utils import seed_everything
from autotimm.data.transform_config import TransformConfig
from autotimm.heads import DeepLabV3PlusHead, FCNHead
from autotimm.losses import get_loss_registry
from autotimm.losses.segmentation import CombinedSegmentationLoss, DiceLoss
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
    create_optimizer,
    create_scheduler,
)
from autotimm.tasks.backbone_freeze_mixin import BackboneFreezeMixin
from autotimm.tasks.preprocessing_mixin import PreprocessingMixin


class SemanticSegmentor(
    PreprocessingMixin,
    BackboneFreezeMixin,
    CompiledCheckpointMixin,
    pl.LightningModule,
):
    """End-to-end semantic segmentation model backed by a timm backbone.

    Parameters:
        backbone: A timm model name (str) or a :class:`FeatureBackboneConfig`.
        num_classes: Number of segmentation classes.
        head_type: Type of segmentation head ('deeplabv3plus' or 'fcn').
        loss_fn: Loss function to use. Can be:
            - A string from the loss registry (e.g., 'dice', 'focal_pixelwise', 'combined_segmentation')
            - An instance of nn.Module (custom loss)
            - None (uses loss_type parameter for backward compatibility)
        loss_type: [DEPRECATED] Loss function type ('ce', 'dice', 'focal', or 'combined').
            Use loss_fn parameter instead for better flexibility.
        dice_weight: Weight for Dice loss when using 'combined' loss (default: 1.0).
        ce_weight: Weight for cross-entropy loss when using 'combined' loss (default: 1.0).
        ignore_index: Index to ignore in loss computation (default: 255).
        class_weights: Optional per-class weights for CE loss.
        metrics: A :class:`MetricManager` instance, list of :class:`MetricConfig`
            objects, ``"default"`` for sensible segmentation defaults
            (multiclass ``JaccardIndex`` IoU), or ``None`` (no metrics).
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
            ``timm.scheduler`` class name), dict with ``"class"`` and ``"params"``
            keys, a scheduler class, a factory callable ``fn(optimizer) -> Scheduler``,
            or ``None``.
        scheduler_kwargs: Extra kwargs forwarded to the LR scheduler.
        freeze_backbone: If ``True``, the pretrained backbone is frozen
            (``requires_grad=False`` and kept in eval mode) so only the task
            head is trained. Recommended for transformer backbones (ViT,
            Swin, DeiT, ...) to avoid catastrophic forgetting. Can be toggled
            later via ``model.unfreeze_backbone()`` or
            ``model.freeze_backbone = True/False``.
        compile_model: Whether to apply ``torch.compile()`` to the backbone and head.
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
        >>> model = SemanticSegmentor(
        ...     backbone="resnet50",
        ...     num_classes=19,
        ...     head_type="deeplabv3plus",
        ...     metrics=[
        ...         MetricConfig(
        ...             name="iou",
        ...             backend="torchmetrics",
        ...             metric_class="JaccardIndex",
        ...             params={"task": "multiclass", "num_classes": 19, "average": "macro"},
        ...             stages=["val", "test"],
        ...             prog_bar=True,
        ...         ),
        ...     ],
        ...     loss_type="combined",
        ...     dice_weight=1.0,
        ... )
    """

    def __init__(
        self,
        backbone: str | FeatureBackboneConfig,
        num_classes: int,
        head_type: str = "deeplabv3plus",
        loss_fn: str | nn.Module | None = None,
        loss_type: str = "combined",
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        ignore_index: int = 255,
        class_weights: torch.Tensor | None = None,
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
        freeze_backbone: bool = False,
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
        if isinstance(backbone, FeatureBackboneConfig):
            backbone_cfg: FeatureBackboneConfig | str = backbone
            backbone = backbone.model_name
        else:
            backbone = str(backbone)
            backbone_cfg = backbone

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
                "class_weights",
                "loss_fn",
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

        # Create feature backbone
        self.backbone = create_feature_backbone(backbone_cfg)
        in_channels_list = get_feature_channels(self.backbone)

        # Create segmentation head
        if head_type == "deeplabv3plus":
            self.head = DeepLabV3PlusHead(
                in_channels_list=in_channels_list,
                num_classes=num_classes,
            )
        elif head_type == "fcn":
            self.head = FCNHead(
                in_channels=in_channels_list[-1],
                num_classes=num_classes,
            )
        else:
            raise ValueError(
                f"Unknown head_type: {head_type}. Use 'deeplabv3plus' or 'fcn'."
            )

        # Create loss function
        self.loss_type = loss_type
        self.ignore_index = ignore_index

        # Priority: loss_fn > loss_type (for backward compatibility)
        if loss_fn is not None:
            if loss_type != "combined":
                import warnings

                warnings.warn(
                    f"Both loss_fn={loss_fn!r} and loss_type={loss_type!r} were "
                    "provided to SemanticSegmentor. loss_fn takes precedence "
                    "and loss_type will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            # Use provided loss function
            if isinstance(loss_fn, str):
                # Get from registry, resolving aliases first so kwargs match
                registry = get_loss_registry()
                resolved_loss_fn = registry._aliases.get(loss_fn, loss_fn)
                loss_kwargs: dict[str, Any] = {}
                if resolved_loss_fn in [
                    "cross_entropy",
                    "dice",
                    "tversky",
                    "focal_pixelwise",
                    "combined_segmentation",
                    "nll",
                ]:
                    loss_kwargs["ignore_index"] = ignore_index
                if resolved_loss_fn in ["dice", "tversky", "combined_segmentation"]:
                    loss_kwargs["num_classes"] = num_classes
                if resolved_loss_fn == "combined_segmentation":
                    loss_kwargs["ce_weight"] = ce_weight
                    loss_kwargs["dice_weight"] = dice_weight
                    loss_kwargs["class_weights"] = class_weights
                elif resolved_loss_fn == "cross_entropy" and class_weights is not None:
                    loss_kwargs["weight"] = class_weights

                self.criterion = registry.get_loss(loss_fn, **loss_kwargs)
            elif isinstance(loss_fn, nn.Module):
                # Use custom loss instance
                self.criterion = loss_fn
            else:
                raise TypeError(
                    f"loss_fn must be a string or nn.Module instance, got {type(loss_fn)}"
                )
        else:
            # Backward compatibility: use loss_type
            if loss_type == "ce":
                self.criterion = nn.CrossEntropyLoss(
                    weight=class_weights,
                    ignore_index=ignore_index,
                )
            elif loss_type == "dice":
                self.criterion = DiceLoss(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                )
            elif loss_type == "combined":
                self.criterion = CombinedSegmentationLoss(
                    num_classes=num_classes,
                    ce_weight=ce_weight,
                    dice_weight=dice_weight,
                    ignore_index=ignore_index,
                    class_weights=class_weights,
                )
            else:
                from autotimm.losses.segmentation import FocalLossPixelwise

                if loss_type == "focal":
                    self.criterion = FocalLossPixelwise(
                        ignore_index=ignore_index,
                    )
                else:
                    raise ValueError(
                        f"Unknown loss_type: {loss_type}. "
                        f"Use 'ce', 'dice', 'focal', or 'combined'."
                    )

        # Initialize metrics from config
        metrics = _resolve_metrics_arg(
            metrics, "segmentation", ignore_index=ignore_index
        )
        if metrics is None:
            # Create empty metric dicts if no metrics provided
            from torch.nn import ModuleDict

            self._metric_manager = None
            self.train_metrics = ModuleDict()
            self.val_metrics = ModuleDict()
            self.test_metrics = ModuleDict()
        elif isinstance(metrics, list):
            self._metric_manager = MetricManager(
                configs=metrics, num_classes=num_classes
            )
            # Register metrics as ModuleDicts for proper device handling
            self.train_metrics = self._metric_manager.get_train_metrics()
            self.val_metrics = self._metric_manager.get_val_metrics()
            self.test_metrics = self._metric_manager.get_test_metrics()
        else:
            self._metric_manager = metrics
            # Register metrics as ModuleDicts for proper device handling
            self.train_metrics = self._metric_manager.get_train_metrics()
            self.val_metrics = self._metric_manager.get_val_metrics()
            self.test_metrics = self._metric_manager.get_test_metrics()

        # Logging configuration
        self._logging_config = logging_config or LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=False,
        )

        # Store hyperparameters
        self._lr = lr
        self._weight_decay = weight_decay
        self._optimizer = optimizer_input
        self._optimizer_kwargs = optimizer_kwargs_input or {}
        self._scheduler = scheduler_input
        self._scheduler_kwargs = scheduler_kwargs_input or {}
        self._num_classes = num_classes
        self._backbone_lr_mult = backbone_lr_mult
        self._layer_decay = layer_decay
        self._warmup_epochs = warmup_epochs
        self._warmup_start_factor = warmup_start_factor

        # Freeze backbone (requires_grad=False + kept in eval mode) to preserve
        # pretrained weights and avoid catastrophic forgetting.
        self.set_backbone_frozen(freeze_backbone)

        # Apply torch.compile for optimization (PyTorch 2.0+)
        compiled = _apply_torch_compile(
            {"backbone": self.backbone, "head": self.head},
            compile_model=compile_model,
            compile_kwargs=compile_kwargs,
        )
        self.backbone = compiled["backbone"]
        self.head = compiled["head"]

        # Setup transforms from config (PreprocessingMixin)
        self._setup_transforms(transform_config, task="segmentation")

    @property
    def num_classes(self) -> int:
        """Return the number of segmentation classes."""
        return self._num_classes

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass through backbone and head.

        Args:
            images: Input images [B, 3, H, W]

        Returns:
            Segmentation logits [B, num_classes, H', W']
        """
        features = self.backbone(images)
        logits = self.head(features)
        return logits

    def _compute_loss(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """Compute segmentation loss.

        Args:
            logits: Predicted logits [B, C, H, W]
            masks: Ground truth masks [B, H, W]

        Returns:
            Loss value
        """
        logits = self._match_mask_size(logits, masks)
        return self.criterion(logits, masks)

    @staticmethod
    def _match_mask_size(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """Resize logits to the mask resolution if they differ."""
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Training step.

        Args:
            batch: Dict with 'image' [B, 3, H, W] and 'mask' [B, H, W]
            batch_idx: Batch index

        Returns:
            Loss value
        """
        images = batch["image"]
        masks = batch["mask"]

        logits = self(images)
        loss = self._compute_loss(logits, masks)

        # Predictions at mask resolution so metrics see matching shapes
        preds = self._match_mask_size(logits, masks).argmax(dim=1)

        # Log loss
        self.log("train/loss", loss, prog_bar=True)

        # Update and log all train metrics
        if self._metric_manager is not None:
            for name, metric in self.train_metrics.items():
                config = self._metric_manager.get_metric_config("train", name)
                metric.update(preds, masks)
                if config:
                    self.log(
                        f"train/{name}",
                        metric,
                        on_step=config.log_on_step,
                        on_epoch=config.log_on_epoch,
                        prog_bar=config.prog_bar,
                    )

        # Enhanced logging: learning rate
        if self._logging_config.log_learning_rate:
            opt = self.optimizers()
            if opt is not None and hasattr(opt, "param_groups"):
                lr = opt.param_groups[0]["lr"]
                self.log("train/lr", lr, on_step=True, on_epoch=False)

        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        """Validation step.

        Args:
            batch: Dict with 'image' [B, 3, H, W] and 'mask' [B, H, W]
            batch_idx: Batch index
        """
        images = batch["image"]
        masks = batch["mask"]

        logits = self(images)
        loss = self._compute_loss(logits, masks)

        # Predictions at mask resolution so metrics see matching shapes
        preds = self._match_mask_size(logits, masks).argmax(dim=1)

        try:
            is_sanity = getattr(self.trainer, "sanity_checking", False)
        except RuntimeError:
            is_sanity = False
        prefix = "sanity_val" if is_sanity else "val"

        # Log loss
        self.log(f"{prefix}/loss", loss, prog_bar=True)

        # Update and log all val metrics
        if self._metric_manager is not None:
            for name, metric in self.val_metrics.items():
                config = self._metric_manager.get_metric_config("val", name)
                metric.update(preds, masks)
                if config:
                    self.log(
                        f"{prefix}/{name}",
                        metric,
                        on_step=config.log_on_step,
                        on_epoch=config.log_on_epoch,
                        prog_bar=config.prog_bar,
                    )

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        """Test step.

        Args:
            batch: Dict with 'image' [B, 3, H, W] and 'mask' [B, H, W]
            batch_idx: Batch index
        """
        images = batch["image"]
        masks = batch["mask"]

        logits = self(images)
        loss = self._compute_loss(logits, masks)

        # Predictions at mask resolution so metrics see matching shapes
        preds = self._match_mask_size(logits, masks).argmax(dim=1)

        # Log loss
        self.log("test/loss", loss)

        # Update and log all test metrics
        if self._metric_manager is not None:
            for name, metric in self.test_metrics.items():
                config = self._metric_manager.get_metric_config("test", name)
                metric.update(preds, masks)
                if config:
                    self.log(
                        f"test/{name}",
                        metric,
                        on_step=config.log_on_step,
                        on_epoch=config.log_on_epoch,
                        prog_bar=config.prog_bar,
                    )

    def predict(
        self, images: Any, return_logits: bool = False
    ) -> torch.Tensor:
        """Predict segmentation masks for input images.

        Args:
            images: Input tensor ``[B, 3, H, W]`` (or ``[3, H, W]``), PIL Image,
                numpy array, image path (``str`` / ``Path``), or a sequence thereof.
            return_logits: If True, return logits instead of class predictions

        Returns:
            Predicted class indices [B, H, W] or logits [B, C, H, W]
        """
        tensor = self._prepare_predict_tensor(images)
        with _temporary_eval_mode(self), torch.inference_mode():
            logits = self(tensor)
            if logits.shape[-2:] != tensor.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=tensor.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            if return_logits:
                return logits
            return logits.argmax(dim=1)

    def predict_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Prediction step for Trainer.predict().

        Args:
            batch: Input batch (dict or tensor)
            batch_idx: Batch index

        Returns:
            Predicted class indices [B, H, W]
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

        Args:
            save_path: Path to save the ONNX model. If None, uses a temp file.
            example_input: Example input tensor. If None, uses default shape (1, 3, 224, 224).
            opset_version: ONNX opset version. Default is 17.
            dynamic_axes: Dynamic axes specification. If None, batch dimension is dynamic.
            **kwargs: Additional arguments passed to export_to_onnx.

        Returns:
            Path to the saved ONNX model.

        Example:
            >>> model = SemanticSegmentor(backbone="resnet50", num_classes=21)
            >>> path = model.to_onnx("model.onnx")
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
        """Configure optimizer and learning rate scheduler.

        Supports torch.optim, timm optimizers, and custom optimizers/schedulers.
        """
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

        # Create optimizer
        optimizer = self._create_optimizer(params)

        # Return early if no scheduler
        if self._scheduler is None or self._scheduler == "none":
            return {"optimizer": optimizer}

        # Create scheduler
        scheduler_config = self._create_scheduler(optimizer)

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_config,
        }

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
            default_milestones=(30, 60, 90),
            default_plateau_monitor="val/loss",
            default_plateau_mode="min",
        )
