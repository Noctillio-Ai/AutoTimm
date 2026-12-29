"""Image classification task as a PyTorch Lightning module."""

from __future__ import annotations

import datetime as _dt
import getpass
from collections.abc import Callable
from typing import Any

import pytorch_lightning as pl
import torch
import torchmetrics
from torch import nn

from autotimm.core.backbone import (
    BackboneConfig,
    create_backbone,
    get_backbone_out_features,
)
from autotimm.core.metrics import LoggingConfig, MetricConfig, MetricManager
from autotimm.core.utils import seed_everything
from autotimm.data.transform_config import TransformConfig
from autotimm.heads import ClassificationHead
from autotimm.losses import get_loss_registry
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

_PROBABILITY_METRIC_NAMES: frozenset[str] = frozenset(
    {
        "AUROC",
        "BinaryAUROC",
        "MulticlassAUROC",
        "MultilabelAUROC",
        "AveragePrecision",
        "BinaryAveragePrecision",
        "MulticlassAveragePrecision",
        "MultilabelAveragePrecision",
        "CalibrationError",
        "BinaryCalibrationError",
        "MulticlassCalibrationError",
        "ROC",
        "BinaryROC",
        "MulticlassROC",
        "MultilabelROC",
        "PrecisionRecallCurve",
        "BinaryPrecisionRecallCurve",
        "MulticlassPrecisionRecallCurve",
        "MultilabelPrecisionRecallCurve",
        "MultilabelRankingAveragePrecision",
        "MultilabelRankingLoss",
        "MultilabelCoverageError",
    }
)


class ImageClassifier(
    PreprocessingMixin,
    BackboneFreezeMixin,
    CompiledCheckpointMixin,
    pl.LightningModule,
):
    """End-to-end image classifier backed by a timm backbone.

    Parameters:
        backbone: A timm model name (str) or a :class:`BackboneConfig`.
        num_classes: Number of target classes (or labels for multi-label).
        multi_label: If ``True``, use ``BCEWithLogitsLoss`` and sigmoid-based
            predictions for multi-label classification. Default is ``False``.
        threshold: Prediction threshold for multi-label mode. Sigmoid outputs
            above this value are predicted as positive. Default is ``0.5``.
        loss_fn: Loss function to use. Can be:
            - A string from the loss registry (e.g., 'cross_entropy', 'bce', 'mse')
            - An instance of nn.Module (custom loss)
            - None (uses default: CrossEntropyLoss for multi-class, BCEWithLogitsLoss for multi-label)
        metrics: A :class:`MetricManager` instance, list of :class:`MetricConfig`
            objects, ``"default"`` for sensible classification defaults
            (Accuracy + macro F1Score), or ``None`` (no metrics).
        logging_config: Optional :class:`LoggingConfig` for enhanced logging.
        transform_config: Optional :class:`TransformConfig` for unified transform
            configuration. When provided, enables the ``preprocess()`` method
            for inference-time preprocessing using model-specific normalization.
        lr: Learning rate.
        weight_decay: Weight decay for optimizer.
        optimizer: Optimizer name (any ``torch.optim`` or ``timm.optim`` optimizer,
            e.g. ``"adamw"``, ``"sgd"``, ``"radam"``, ``"lion"``), dict with
            ``"class"`` and ``"params"`` keys, a ``torch.optim.Optimizer`` subclass,
            or a factory callable ``fn(params) -> Optimizer``.
        optimizer_kwargs: Additional kwargs for the optimizer (merged with lr and weight_decay).
        scheduler: Scheduler name (``"cosine"``, ``"step"``, ``"multistep"``,
            ``"exponential"``, ``"linear"``, ``"polynomial"``, ``"onecycle"``,
            ``"plateau"``, ``"cosine_with_restarts"``, or any ``torch.optim.lr_scheduler``
            / ``timm.scheduler`` class name), dict with ``"class"`` and ``"params"``
            keys, a scheduler class, a factory callable ``fn(optimizer) -> Scheduler``,
            or ``None`` for no scheduler.
        scheduler_kwargs: Extra kwargs forwarded to the LR scheduler.
        head_dropout: Dropout before the classification linear layer.
        label_smoothing: Label smoothing factor for cross-entropy.
            Not supported with ``multi_label=True`` (raises ``ValueError``).
        freeze_backbone: If ``True``, the pretrained backbone is frozen
            (``requires_grad=False`` and kept in eval mode) so only the task
            head is trained. Recommended for transformer backbones (ViT,
            Swin, DeiT, ...) to avoid catastrophic forgetting. Can be toggled
            later via ``model.unfreeze_backbone()`` or
            ``model.freeze_backbone = True/False``.
        mixup_alpha: If > 0, apply Mixup augmentation with this alpha.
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
        >>> # For training with metrics
        >>> model = ImageClassifier(
        ...     backbone="resnet50",
        ...     num_classes=10,
        ...     metrics=[
        ...         MetricConfig(
        ...             name="accuracy",
        ...             backend="torchmetrics",
        ...             metric_class="Accuracy",
        ...             params={"task": "multiclass"},
        ...             stages=["train", "val", "test"],
        ...             prog_bar=True,
        ...         ),
        ...     ],
        ...     logging_config=LoggingConfig(
        ...         log_learning_rate=True,
        ...         log_gradient_norm=False,
        ...     ),
        ...     transform_config=TransformConfig(use_timm_config=True),
        ... )
        >>>
        >>> # For inference only (no metrics needed)
        >>> model = ImageClassifier(
        ...     backbone="resnet50",
        ...     num_classes=10,
        ...     transform_config=TransformConfig(use_timm_config=True),
        ... )
        >>> # With transform_config, you can preprocess raw images
        >>> from PIL import Image
        >>> img = Image.open("test.jpg")
        >>> tensor = model.preprocess(img)  # Returns (1, 3, 224, 224)
        >>> output = model(tensor)
    """

    def __init__(
        self,
        backbone: str | BackboneConfig,
        num_classes: int,
        multi_label: bool = False,
        threshold: float = 0.5,
        loss_fn: str | nn.Module | None = None,
        metrics: MetricManager | list[MetricConfig] | str | None = None,
        logging_config: LoggingConfig | None = None,
        transform_config: TransformConfig | None = None,
        lr: float = 1e-3,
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
        head_dropout: float = 0.0,
        label_smoothing: float = 0.0,
        freeze_backbone: bool = False,
        mixup_alpha: float = 0.0,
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

        # Validate multi-label + label_smoothing combination
        if multi_label and label_smoothing > 0:
            raise ValueError(
                "label_smoothing is not supported with multi_label=True. "
                "BCEWithLogitsLoss does not support label smoothing."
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
        if isinstance(backbone, BackboneConfig):
            import dataclasses

            if backbone.extra_kwargs.get("features_only"):
                raise ValueError(
                    "BackboneConfig with extra_kwargs={'features_only': True} "
                    "is incompatible with ImageClassifier (which expects pooled "
                    "feature vectors, not multi-scale feature maps). Remove "
                    "'features_only' for classification."
                )

            # The classification head is provided separately, so the backbone
            # must stay headless regardless of the config's num_classes.
            backbone_cfg: BackboneConfig | str = dataclasses.replace(
                backbone, num_classes=0
            )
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
            ignore=["metrics", "logging_config", "transform_config", "loss_fn"]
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

        # Backbone and head
        self.backbone = create_backbone(backbone_cfg)
        in_features = get_backbone_out_features(self.backbone)
        self.head = ClassificationHead(in_features, num_classes, dropout=head_dropout)

        # Multi-label mode
        self._multi_label = multi_label
        self._threshold = threshold

        # Setup loss function
        if loss_fn is not None:
            # Use provided loss function
            if isinstance(loss_fn, str):
                # Get from registry
                registry = get_loss_registry()
                loss_kwargs = {}

                # Handle label_smoothing for cross_entropy
                if loss_fn in ["cross_entropy", "ce"] and label_smoothing > 0:
                    loss_kwargs["label_smoothing"] = label_smoothing

                self.criterion = registry.get_loss(loss_fn, **loss_kwargs)
            elif isinstance(loss_fn, nn.Module):
                # Use custom loss instance
                self.criterion = loss_fn
            else:
                raise TypeError(
                    f"loss_fn must be a string or nn.Module instance, got {type(loss_fn)}"
                )
        else:
            # Default behavior based on multi_label
            if multi_label:
                self.criterion = nn.BCEWithLogitsLoss()
            else:
                self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # Validate compatibility between multi_label, criterion, and label_smoothing
        if not multi_label and isinstance(self.criterion, nn.BCEWithLogitsLoss):
            raise ValueError(
                "BCEWithLogitsLoss ('bce' / 'bce_with_logits') requires "
                "multi_label=True in ImageClassifier because single-label "
                "classification uses 1D integer class indices while "
                "BCEWithLogitsLoss expects float multi-hot targets matching "
                "logits shape."
            )
        if multi_label and isinstance(self.criterion, nn.CrossEntropyLoss):
            import warnings

            warnings.warn(
                "CrossEntropyLoss is being used with multi_label=True. "
                "Multi-label classification uses sigmoid thresholding for "
                "predictions and typically requires BCEWithLogitsLoss "
                "(loss_fn='bce_with_logits' or loss_fn=None).",
                UserWarning,
                stacklevel=2,
            )
        if label_smoothing > 0 and not isinstance(self.criterion, nn.CrossEntropyLoss):
            import warnings

            warnings.warn(
                f"label_smoothing={label_smoothing} is only applied to "
                f"CrossEntropyLoss and has no effect with "
                f"{type(self.criterion).__name__}.",
                UserWarning,
                stacklevel=2,
            )

        # Initialize metrics from config
        metrics = _resolve_metrics_arg(
            metrics, "classification", multi_label=multi_label
        )
        if metrics is not None:
            configs_to_check = (
                metrics
                if isinstance(metrics, list)
                else getattr(metrics, "_configs", [])
            )
            for mcfg in configs_to_check:
                if getattr(mcfg, "backend", None) == "torchmetrics":
                    metric_task = mcfg.params.get("task")
                    if multi_label and metric_task in ("multiclass", "binary"):
                        raise ValueError(
                            f"MetricConfig '{mcfg.name}' has params={{'task': '{metric_task}'}}, "
                            "which is incompatible with multi_label=True. "
                            "Use params={'task': 'multilabel'} instead."
                        )
                    if not multi_label and metric_task == "multilabel":
                        raise ValueError(
                            f"MetricConfig '{mcfg.name}' has params={{'task': 'multilabel'}}, "
                            "which is incompatible with multi_label=False. "
                            "Use params={'task': 'multiclass'} (or 'binary') instead."
                        )
            if isinstance(metrics, list):
                metrics = MetricManager(configs=metrics, num_classes=num_classes)
            self._metric_manager = metrics
            # Register metrics as ModuleDicts for proper device handling
            self.train_metrics = metrics.get_train_metrics()
            self.val_metrics = metrics.get_val_metrics()
            self.test_metrics = metrics.get_test_metrics()
        else:
            self._metric_manager = None
            # Create empty ModuleDicts when no metrics are provided
            self.train_metrics = nn.ModuleDict()
            self.val_metrics = nn.ModuleDict()
            self.test_metrics = nn.ModuleDict()

        # Logging configuration
        self._logging_config = logging_config or LoggingConfig(
            log_learning_rate=False,
            log_gradient_norm=False,
        )

        # For confusion matrix logging (not meaningful for multi-label)
        if self._logging_config.log_confusion_matrix:
            if multi_label:
                import warnings

                warnings.warn(
                    "logging_config.log_confusion_matrix=True is not supported "
                    "for multi-label classification (multi_label=True) and "
                    "will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                self._val_confusion = torchmetrics.ConfusionMatrix(
                    task="multiclass", num_classes=num_classes
                )

        # Store hyperparameters
        self._lr = lr
        self._weight_decay = weight_decay
        self._optimizer = optimizer_input
        self._optimizer_kwargs = optimizer_kwargs_input or {}
        self._scheduler = scheduler_input
        self._scheduler_kwargs = scheduler_kwargs_input or {}
        self._mixup_alpha = mixup_alpha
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
        self._setup_transforms(transform_config, task="classification")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    @staticmethod
    def _metric_requires_probs(
        metric: nn.Module, config: MetricConfig | None = None
    ) -> bool:
        """Return True if *metric* expects continuous probabilities rather than hard labels."""
        if any(
            cls.__name__ in _PROBABILITY_METRIC_NAMES for cls in type(metric).__mro__
        ):
            return True
        if (
            config is not None
            and isinstance(config.metric_class, str)
            and config.metric_class in _PROBABILITY_METRIC_NAMES
        ):
            return True
        top_k = getattr(metric, "top_k", None)
        return bool(top_k is not None and top_k > 1)

    def _update_and_log_metrics(
        self,
        stage: str,
        prefix: str,
        metrics_dict: nn.ModuleDict,
        logits: torch.Tensor,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """Update and log all metrics for *stage*, routing probs vs hard preds."""
        if self._metric_manager is None:
            return

        y_metric = targets.long() if self._multi_label else targets
        probs: torch.Tensor | None = None

        for name, metric in metrics_dict.items():
            config = self._metric_manager.get_metric_config(stage, name)
            if self._metric_requires_probs(metric, config):
                if probs is None:
                    probs = (
                        logits.sigmoid()
                        if self._multi_label
                        else logits.softmax(dim=-1)
                    )
                metric.update(probs, y_metric)
            else:
                metric.update(preds, y_metric)
            if config:
                self.log(
                    f"{prefix}/{name}",
                    metric,
                    on_step=config.log_on_step,
                    on_epoch=config.log_on_epoch,
                    prog_bar=config.prog_bar,
                )

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch

        # BCEWithLogitsLoss requires float targets; metrics receive integer targets
        y_loss = y.float() if self._multi_label else y

        if self._mixup_alpha > 0 and self.training:
            lam = (
                torch.distributions.Beta(self._mixup_alpha, self._mixup_alpha)
                .sample()
                .to(x.device)
            )
            idx = torch.randperm(x.size(0), device=x.device)
            x = lam * x + (1 - lam) * x[idx]
            y_a, y_b = y_loss, y_loss[idx]
            logits = self(x)
            loss = lam * self.criterion(logits, y_a) + (1 - lam) * self.criterion(
                logits, y_b
            )
        else:
            logits = self(x)
            loss = self.criterion(logits, y_loss)

        if self._multi_label:
            preds = (logits.sigmoid() > self._threshold).int()
        else:
            preds = logits.argmax(dim=-1)

        # Log loss
        self.log("train/loss", loss, prog_bar=True)

        # Update and log all train metrics
        self._update_and_log_metrics(
            "train", "train", self.train_metrics, logits, preds, y
        )

        # Enhanced logging: learning rate
        if self._logging_config.log_learning_rate:
            opt = self.optimizers()
            if opt is not None and hasattr(opt, "param_groups"):
                lr = opt.param_groups[0]["lr"]
                self.log("train/lr", lr, on_step=True, on_epoch=False)

        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        x, y = batch

        y_loss = y.float() if self._multi_label else y

        logits = self(x)
        loss = self.criterion(logits, y_loss)

        if self._multi_label:
            preds = (logits.sigmoid() > self._threshold).int()
        else:
            preds = logits.argmax(dim=-1)

        try:
            is_sanity = getattr(self.trainer, "sanity_checking", False)
        except RuntimeError:
            is_sanity = False
        prefix = "sanity_val" if is_sanity else "val"

        # Log loss
        self.log(f"{prefix}/loss", loss, prog_bar=True)

        # Update and log all val metrics
        self._update_and_log_metrics("val", prefix, self.val_metrics, logits, preds, y)

        # Update confusion matrix if enabled (not meaningful for multi-label)
        if self._logging_config.log_confusion_matrix and not self._multi_label:
            self._val_confusion.update(preds, y)

    def on_validation_epoch_end(self) -> None:
        """Log confusion matrix at the end of validation epoch."""
        if not self._logging_config.log_confusion_matrix or self._multi_label:
            return

        try:
            is_sanity = getattr(self.trainer, "sanity_checking", False)
        except RuntimeError:
            is_sanity = False

        try:
            if is_sanity or self.logger is None:
                return

            cm = self._val_confusion.compute()

            # Log as image if matplotlib is available
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig = self._create_confusion_matrix_figure(cm.cpu().numpy())

                # Try to log to tensorboard or other loggers
                if hasattr(self.logger, "experiment") and hasattr(
                    self.logger.experiment, "add_figure"
                ):
                    self.logger.experiment.add_figure(
                        "val/confusion_matrix", fig, self.current_epoch
                    )

                plt.close(fig)
            except ImportError:
                # matplotlib not available, skip confusion matrix visualization
                pass
        finally:
            self._val_confusion.reset()

    def _create_confusion_matrix_figure(self, cm_np: Any) -> Any:
        """Create a professional confusion matrix visualization.

        Parameters:
            cm_np: Confusion matrix as numpy array.

        Returns:
            matplotlib Figure object.
        """
        import matplotlib.pyplot as plt
        import numpy as np

        # Calculate normalized confusion matrix for percentages
        cm_normalized = cm_np.astype("float") / (
            cm_np.sum(axis=1)[:, np.newaxis] + 1e-10
        )

        # Create figure with appropriate size
        fig_size = max(10, min(20, self._num_classes * 0.8))
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))

        # Use a professional color scheme
        cmap = plt.cm.Blues
        im = ax.imshow(
            cm_normalized, interpolation="nearest", cmap=cmap, vmin=0, vmax=1
        )

        # Add colorbar with label
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(
            "Normalized Count (Recall)", rotation=270, labelpad=25, fontsize=12
        )

        # Set ticks and labels
        num_classes = cm_np.shape[0]
        tick_marks = np.arange(num_classes)

        # Create class labels (use class indices if no names available)
        class_labels = [str(i) for i in range(num_classes)]

        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_labels, fontsize=10, rotation=45, ha="right")
        ax.set_yticklabels(class_labels, fontsize=10)

        # Add text annotations to each cell
        thresh = cm_normalized.max() / 2.0
        for i in range(num_classes):
            for j in range(num_classes):
                count = cm_np[i, j]
                percentage = cm_normalized[i, j] * 100

                # Choose text color based on background
                color = "white" if cm_normalized[i, j] > thresh else "black"

                # Display count and percentage
                text_str = f"{int(count)}\n({percentage:.1f}%)"
                ax.text(
                    j,
                    i,
                    text_str,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=max(8, min(12, 100 // num_classes)),
                    weight="bold" if i == j else "normal",
                )

        # Calculate overall accuracy
        accuracy = np.trace(cm_np) / (np.sum(cm_np) + 1e-10) * 100

        # Set labels and title with metrics
        ax.set_xlabel("Predicted Label", fontsize=14, weight="bold")
        ax.set_ylabel("True Label", fontsize=14, weight="bold")
        ax.set_title(
            f"Confusion Matrix - Epoch {self.current_epoch}\n"
            f"Validation Accuracy: {accuracy:.2f}%",
            fontsize=16,
            weight="bold",
            pad=20,
        )

        # Add grid for better readability
        ax.set_xticks(tick_marks - 0.5, minor=True)
        ax.set_yticks(tick_marks - 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.3)

        # Adjust layout to prevent label cutoff
        plt.tight_layout()

        return fig

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        x, y = batch

        y_loss = y.float() if self._multi_label else y

        logits = self(x)
        loss = self.criterion(logits, y_loss)

        if self._multi_label:
            preds = (logits.sigmoid() > self._threshold).int()
        else:
            preds = logits.argmax(dim=-1)

        # Log loss
        self.log("test/loss", loss)

        # Update and log all test metrics
        self._update_and_log_metrics(
            "test", "test", self.test_metrics, logits, preds, y
        )

        return {"preds": preds.detach(), "targets": y_loss.detach()}

    def predict(
        self,
        images: Any,
        return_probs: bool = False,
    ) -> torch.Tensor:
        """Run inference on input images.

        Args:
            images: Input tensor ``[B, 3, H, W]`` (or ``[3, H, W]``), PIL Image,
                numpy array, image path (``str`` / ``Path``), or a sequence thereof.
            return_probs: If ``True``, return probabilities (sigmoid for multi-label,
                softmax for multi-class). Otherwise return raw logits.

        Returns:
            Tensor of shape ``[B, num_classes]``.
        """
        tensor = self._prepare_predict_tensor(images)
        with _temporary_eval_mode(self), torch.inference_mode():
            logits = self(tensor)
            if return_probs:
                if self._multi_label:
                    return logits.sigmoid()
                return logits.softmax(dim=-1)
            return logits

    def predict_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        logits = self(x)
        if self._multi_label:
            return logits.sigmoid()
        return logits.softmax(dim=-1)

    def to_torchscript(
        self,
        save_path: str | None = None,
        example_input: torch.Tensor | None = None,
        method: str = "trace",
        **kwargs: Any,
    ) -> torch.jit.ScriptModule:
        """Export model to TorchScript format.

        Args:
            save_path: Optional path to save the TorchScript model. If None, returns compiled model without saving.
            example_input: Example input tensor for tracing. If None, uses default shape (1, 3, 224, 224).
            method: Export method ("trace" or "script"). Default is "trace".
            **kwargs: Additional arguments passed to export_to_torchscript.

        Returns:
            Compiled TorchScript module.

        Example:
            >>> model = ImageClassifier(backbone="resnet50", num_classes=10)
            >>> scripted = model.to_torchscript("model.pt")
        """
        from autotimm.export import export_to_torchscript

        if example_input is None:
            example_input = torch.randn(1, 3, 224, 224, device=self.device)

        if save_path is None:
            # Return scripted model without saving
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                scripted = export_to_torchscript(
                    self, tmp.name, example_input, method, **kwargs
                )
                import os

                os.unlink(tmp.name)
                return scripted
        else:
            return export_to_torchscript(
                self, save_path, example_input, method, **kwargs
            )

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
            >>> model = ImageClassifier(backbone="resnet50", num_classes=10)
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
