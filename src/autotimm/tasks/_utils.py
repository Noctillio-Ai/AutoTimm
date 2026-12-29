"""Shared internal helpers for AutoTimm task modules."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from autotimm.core.backbone import FeatureBackboneConfig, create_feature_backbone
from autotimm.core.metrics import MetricConfig, MetricManager

_CHECKPOINT_METADATA_KEYS: tuple[str, ...] = (
    "batch_size",
    "class_names",
    "image_size",
    "data_config",
)


@contextmanager
def _temporary_eval_mode(module: nn.Module):
    """Run inference without leaking an evaluation-mode state change."""
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def _normalize_compiled_key(key: str) -> str:
    """Strip ``torch.compile`` ``_orig_mod.`` wrappers from a state_dict key."""
    if key.startswith("_orig_mod."):
        key = key[len("_orig_mod.") :]
    return key.replace("._orig_mod.", ".")


def adapt_compiled_state_dict(
    state_dict: dict[str, Any], target_keys: Iterable[str]
) -> dict[str, Any]:
    """Adapt state_dict keys between compiled (``_orig_mod.``) and uncompiled modules.

    Handles both directions:
    - Compiled checkpoint (``backbone._orig_mod.w``) -> uncompiled model (``backbone.w``)
    - Uncompiled checkpoint (``backbone.w``) -> compiled model (``backbone._orig_mod.w``)
    """
    target_key_set = set(target_keys)
    normalized_to_target = {_normalize_compiled_key(k): k for k in target_key_set}

    adapted: dict[str, Any] = {}
    for key, value in state_dict.items():
        if key in target_key_set:
            adapted[key] = value
        else:
            norm_key = _normalize_compiled_key(key)
            mapped_key = normalized_to_target.get(norm_key, norm_key)
            adapted[mapped_key] = value
    return adapted


def default_metrics_for_task(
    task: str,
    *,
    multi_label: bool = False,
    ignore_index: int | None = None,
) -> list[MetricConfig]:
    """Build sensible default :class:`MetricConfig` lists for a given task.

    Args:
        task: Task identifier. One of ``"classification"`` (or
            ``"image_classification"``), ``"segmentation"`` (or
            ``"semantic_segmentation"``), ``"detection"`` (or
            ``"object_detection"`` / ``"yolox"``), or
            ``"instance_segmentation"``.
        multi_label: For classification, whether to configure multi-label
            metrics instead of multi-class metrics.
        ignore_index: For semantic segmentation, optional class index to ignore.

    Returns:
        List of :class:`MetricConfig` objects ready for :class:`MetricManager`.
    """
    normalized = task.lower()

    if normalized in ("classification", "image_classification"):
        tm_task = "multilabel" if multi_label else "multiclass"
        return [
            MetricConfig(
                name="accuracy",
                backend="torchmetrics",
                metric_class="Accuracy",
                params={"task": tm_task},
                stages=["train", "val", "test"],
                prog_bar=True,
            ),
            MetricConfig(
                name="f1",
                backend="torchmetrics",
                metric_class="F1Score",
                params={"task": tm_task, "average": "macro"},
                stages=["train", "val", "test"],
                prog_bar=False,
            ),
        ]

    if normalized in ("segmentation", "semantic_segmentation"):
        params: dict[str, Any] = {"task": "multiclass"}
        if ignore_index is not None:
            params["ignore_index"] = ignore_index
        return [
            MetricConfig(
                name="iou",
                backend="torchmetrics",
                metric_class="JaccardIndex",
                params=params,
                stages=["val", "test"],
                prog_bar=True,
            ),
        ]

    if normalized in ("detection", "object_detection", "yolox"):
        return [
            MetricConfig(
                name="mAP",
                backend="torchmetrics",
                metric_class="MeanAveragePrecision",
                params={"box_format": "xyxy", "iou_type": "bbox"},
                stages=["val", "test"],
                prog_bar=True,
            ),
        ]

    if normalized == "instance_segmentation":
        return [
            MetricConfig(
                name="mask_mAP",
                backend="torchmetrics",
                metric_class="MeanAveragePrecision",
                params={"box_format": "xyxy", "iou_type": "segm"},
                stages=["val", "test"],
                prog_bar=True,
            ),
        ]

    raise ValueError(
        f"Unknown task for default metrics: {task!r}. Expected one of "
        "'classification', 'segmentation', 'detection', or 'instance_segmentation'."
    )


def _resolve_metrics_arg(
    metrics: MetricManager | list[MetricConfig] | str | None,
    task: str,
    *,
    multi_label: bool = False,
    ignore_index: int | None = None,
) -> MetricManager | list[MetricConfig] | None:
    """Resolve ``metrics='default'`` into a ``list[MetricConfig]``, passing other values through."""
    if isinstance(metrics, str):
        if metrics == "default":
            return default_metrics_for_task(
                task, multi_label=multi_label, ignore_index=ignore_index
            )
        raise ValueError(
            f"Unknown metrics preset: {metrics!r}. Use 'default', a list of "
            "MetricConfig, a MetricManager, or None."
        )
    return metrics


def _validate_compile_model(compile_model: bool | str) -> None:
    """Validate ``compile_model`` argument (must be ``True``, ``False``, or ``'auto'``)."""
    if isinstance(compile_model, bool) or compile_model == "auto":
        return
    raise ValueError(
        f"compile_model must be True, False, or 'auto', got {compile_model!r}."
    )


def _apply_torch_compile(
    modules_dict: dict[str, nn.Module],
    compile_model: bool | str,
    compile_kwargs: dict[str, Any] | None = None,
) -> dict[str, nn.Module]:
    """Optionally apply ``torch.compile()`` to a mapping of submodules.

    Supports ``compile_model`` values:
    - ``False``: Skip compilation; warns if ``compile_kwargs`` was provided.
    - ``True``: Compile modules (PyTorch 2.0+); skips on MPS/Windows where the
      inductor backend is unsupported, without emitting misleading warnings.
    - ``"auto"``: Compile when supported and silently skip on unsupported
      platforms or on compilation errors.
    """
    _validate_compile_model(compile_model)

    if compile_model is False:
        if compile_kwargs is not None:
            warnings.warn(
                "compile_kwargs is ignored when compile_model=False.",
                stacklevel=3,
            )
        return dict(modules_dict)

    # Skip on MPS — the inductor backend generates invalid Metal shaders.
    # Skip on Windows — the inductor backend requires cl.exe (MSVC) which
    # is typically unavailable; compilation is deferred so try/except at
    # init time cannot catch the error.
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    skip_compile = mps_available or sys.platform == "win32"
    if skip_compile:
        return dict(modules_dict)

    if not hasattr(torch, "compile"):
        if compile_model is True:
            warnings.warn(
                "torch.compile is not available. Continuing without compilation. "
                "Ensure you have PyTorch 2.0+ for compile support.",
                stacklevel=3,
            )
        return dict(modules_dict)

    compile_opts = compile_kwargs or {}
    try:
        return {
            name: torch.compile(mod, **compile_opts)
            for name, mod in modules_dict.items()
        }
    except Exception as e:
        if compile_model is True:
            warnings.warn(
                f"torch.compile failed: {e}. Continuing without compilation. "
                f"Ensure you have PyTorch 2.0+ for compile support.",
                stacklevel=3,
            )
        return dict(modules_dict)


def _array_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a 2D/3D numpy image array to an RGB PIL Image."""
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 and arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return img.convert("RGB") if img.mode != "RGB" else img


def _to_pil_images(images: Any) -> list[Image.Image]:
    """Normalize a single image or sequence of images (PIL, ndarray, path) to RGB PIL Images."""
    if isinstance(images, (str, Path)):
        with Image.open(images) as img:
            return [img.convert("RGB")]

    if isinstance(images, Image.Image):
        return [images.convert("RGB") if images.mode != "RGB" else images]

    if isinstance(images, np.ndarray):
        if images.ndim in (2, 3):
            return [_array_to_pil(images)]
        if images.ndim == 4:
            return [_array_to_pil(img) for img in images]
        raise ValueError(
            f"Expected 2D, 3D (H, W, C), or 4D (B, H, W, C) numpy array, got shape {images.shape}."
        )

    if isinstance(images, Sequence):
        if len(images) == 0:
            raise ValueError("images must not be empty.")
        pil_list: list[Image.Image] = []
        for item in images:
            if isinstance(item, (str, Path)):
                with Image.open(item) as img:
                    pil_list.append(img.convert("RGB"))
            elif isinstance(item, Image.Image):
                pil_list.append(item.convert("RGB") if item.mode != "RGB" else item)
            elif isinstance(item, np.ndarray):
                if item.ndim not in (2, 3):
                    raise ValueError(
                        f"Expected 2D or 3D numpy array inside sequence, got shape {item.shape}."
                    )
                pil_list.append(_array_to_pil(item))
            else:
                raise TypeError(
                    f"Unsupported image type in sequence: {type(item).__name__}. "
                    "Expected PIL.Image, numpy.ndarray, str, or Path."
                )
        return pil_list

    raise TypeError(
        f"Unsupported images type: {type(images).__name__}. "
        "Expected torch.Tensor, PIL.Image, numpy.ndarray, str, Path, or a sequence thereof."
    )


def _normalize_hw(size: Any, default: int = 224) -> tuple[int, int]:
    """Normalize an int, 2-tuple ``(H, W)``, or 3-tuple ``(C, H, W)`` into ``(H, W)``."""
    if size is None:
        return (default, default)
    if isinstance(size, int):
        return (size, size)
    if isinstance(size, (tuple, list)):
        if len(size) == 2:
            return (int(size[0]), int(size[1]))
        if len(size) == 3:
            return (int(size[1]), int(size[2]))
    raise ValueError(
        f"Invalid image/input size: {size!r}. Expected int or (H, W) tuple."
    )


def _prepare_predict_tensor(module: Any, images: Any) -> torch.Tensor:
    """Convert raw images (tensor, PIL, ndarray, path, or sequence) into a 4D model input tensor.

    - If ``images`` is already a :class:`torch.Tensor`, ensures it is 4D
      (unsqueezing a 3D tensor) and returns it unchanged to preserve existing
      tensor semantics (device, dtype, normalization).
    - If ``module.has_transforms()`` is ``True``, delegates to
      ``module.preprocess(...)`` and moves the resulting tensor to
      ``module.device``.
    - Otherwise applies a sensible default evaluation pipeline (resizing to
      ``hparams['image_size']`` or keeping the native size when divisible by 32
      for detection/segmentation, ``ToTensor``, and ImageNet / ``data_config``
      normalization) and moves the tensor to ``module.device``.
    """
    if isinstance(images, torch.Tensor):
        if images.dim() == 3:
            return images.unsqueeze(0)
        return images

    if (
        isinstance(images, Sequence)
        and not isinstance(images, (str, bytes))
        and len(images) > 0
        and all(isinstance(x, torch.Tensor) for x in images)
    ):
        items = [x.squeeze(0) if x.dim() == 4 and x.size(0) == 1 else x for x in images]
        return torch.stack(items, dim=0)

    pil_images = _to_pil_images(images)

    if hasattr(module, "has_transforms") and module.has_transforms():
        tensor = module.preprocess(pil_images)
    else:
        from torchvision import transforms as T

        from autotimm.data.transforms import IMAGENET_MEAN, IMAGENET_STD

        hparams = getattr(module, "hparams", {}) or {}
        data_cfg = hparams.get("data_config") or {}
        mean = tuple(data_cfg.get("mean", IMAGENET_MEAN))
        std = tuple(data_cfg.get("std", IMAGENET_STD))

        task_type = getattr(module, "_preprocessing_task", "classification")
        explicit_size = hparams.get("image_size")

        keep_native = False
        if task_type in ("detection", "segmentation") and explicit_size is None:
            sizes = {img.size for img in pil_images}
            if len(sizes) == 1:
                w, h = next(iter(sizes))
                if w >= 32 and h >= 32 and w % 32 == 0 and h % 32 == 0:
                    keep_native = True

        ops_list: list[Any] = []
        if not keep_native:
            target_h, target_w = _normalize_hw(explicit_size, default=224)
            ops_list.append(T.Resize((target_h, target_w)))
        ops_list.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])
        transform = T.Compose(ops_list)
        tensor = torch.stack([transform(img) for img in pil_images], dim=0)

    device = getattr(module, "device", None)
    dtype = getattr(module, "dtype", None)
    if device is not None and dtype is not None and dtype.is_floating_point:
        tensor = tensor.to(device=device, dtype=dtype)
    elif device is not None:
        tensor = tensor.to(device=device)
    return tensor


def _extract_output_shape(obj: Any) -> Any:
    """Recursively extract tensor shapes from nested outputs."""
    if isinstance(obj, torch.Tensor):
        return tuple(obj.shape)
    if isinstance(obj, list):
        return [_extract_output_shape(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_extract_output_shape(item) for item in obj)
    if isinstance(obj, dict):
        return {k: _extract_output_shape(v) for k, v in obj.items()}
    return None


class TaskUtilityMixin:
    """Shared task ergonomics: summary, predict input prep, metadata capture, and norm logging."""

    def _prepare_predict_tensor(self, images: Any) -> torch.Tensor:
        """Prepare raw images or tensors for ``predict()``."""
        return _prepare_predict_tensor(self, images)

    def _capture_datamodule_metadata(self) -> None:
        """Record datamodule & transform metadata into ``self.hparams`` for self-describing checkpoints."""
        try:
            trainer = self.trainer
        except RuntimeError:
            trainer = None

        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is not None:
            batch_size = getattr(dm, "batch_size", None)
            if batch_size is not None:
                self.hparams["batch_size"] = batch_size

            class_names = getattr(dm, "class_names", None)
            if class_names is None:
                class_names = getattr(dm, "label_names", None)
            if class_names is not None:
                self.hparams["class_names"] = list(class_names)

            image_size = getattr(dm, "image_size", None)
            if image_size is not None:
                self.hparams["image_size"] = image_size

        data_cfg: dict[str, Any] | None = None
        if hasattr(self, "has_transforms") and self.has_transforms():
            try:
                data_cfg = self.get_data_config()
            except RuntimeError:
                data_cfg = None
        if data_cfg is None and dm is not None:
            dm_cfg = getattr(dm, "data_config", None) or getattr(
                dm, "_data_config", None
            )
            if isinstance(dm_cfg, dict) and dm_cfg:
                data_cfg = dict(dm_cfg)

        if data_cfg:
            serializable_cfg: dict[str, Any] = {}
            for key in ("mean", "std", "input_size", "interpolation", "crop_pct"):
                if key in data_cfg and data_cfg[key] is not None:
                    val = data_cfg[key]
                    if isinstance(val, tuple):
                        val = list(val)
                    serializable_cfg[key] = val
            if serializable_cfg:
                self.hparams["data_config"] = serializable_cfg
                if "image_size" not in self.hparams and "input_size" in data_cfg:
                    inp = data_cfg["input_size"]
                    if isinstance(inp, (tuple, list)) and len(inp) == 3:
                        self.hparams["image_size"] = (
                            inp[1] if inp[1] == inp[2] else (inp[1], inp[2])
                        )

    def on_fit_start(self) -> None:
        """Capture datamodule and transform metadata when training begins."""
        self._capture_datamodule_metadata()

    def on_before_optimizer_step(self, optimizer: Any) -> None:
        """Hook for gradient norm and weight norm logging."""
        logging_config = getattr(self, "_logging_config", None)
        if logging_config is None:
            return
        if logging_config.log_gradient_norm:
            grad_norm = self._compute_gradient_norm()
            self.log("train/grad_norm", grad_norm, on_step=True, on_epoch=False)
        if logging_config.log_weight_norm:
            weight_norm = self._compute_weight_norm()
            self.log("train/weight_norm", weight_norm, on_step=True, on_epoch=False)

    def lr_scheduler_step(self, scheduler: Any, metric: Any) -> None:
        """Step the LR scheduler, supporting both torch and timm schedulers.

        timm schedulers require ``step(epoch)`` (and optionally ``metric`` for
        ``PlateauLRScheduler``) rather than Lightning's plain ``step()`` call.
        """
        try:
            from timm.scheduler.scheduler import Scheduler as TimmScheduler
        except ImportError:
            TimmScheduler = ()

        if TimmScheduler and isinstance(scheduler, TimmScheduler):
            if metric is None:
                scheduler.step(epoch=self.current_epoch + 1)
            else:
                scheduler.step(epoch=self.current_epoch + 1, metric=metric)
        elif metric is None:
            scheduler.step()
        else:
            scheduler.step(metric)

    @staticmethod
    def _import_class(class_path: str) -> Any:
        """Import a class or callable from a fully qualified dotted path."""
        return import_class(class_path)

    def _compute_gradient_norm(self) -> torch.Tensor:
        """Compute the total L2 gradient norm across all parameters."""
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return torch.tensor(total_norm**0.5, device=self.device)

    def _compute_weight_norm(self) -> torch.Tensor:
        """Compute the total L2 weight norm across all parameters."""
        total_norm = 0.0
        for p in self.parameters():
            param_norm = p.data.norm(2)
            total_norm += param_norm.item() ** 2
        return torch.tensor(total_norm**0.5, device=self.device)

    def summary(
        self,
        input_size: int | tuple[int, int] | None = None,
        run_forward: bool = True,
    ) -> dict[str, Any]:
        """Return a structured and human-readable summary of the model.

        Args:
            input_size: Optional spatial size (``int`` or ``(H, W)``) used for
                the dry-run forward pass. When ``None``, inferred from
                ``data_config``, ``hparams['image_size']``, backbone defaults,
                or ``(224, 224)``.
            run_forward: If ``True`` (default), runs a dry-run forward pass
                under eval + inference mode to capture ``input_shape`` and
                ``output_shape``.

        Returns:
            Dictionary with keys ``task``, ``backbone``, ``num_classes``,
            ``total_params``, ``trainable_params``, ``frozen_params``,
            ``data_config``, ``input_shape``, ``output_shape``, and
            ``formatted``.
        """
        hparams = getattr(self, "hparams", {}) or {}
        task_name = type(self).__name__
        backbone_name = (
            hparams.get("backbone_name")
            or hparams.get("backbone")
            or hparams.get("model_name")
            or getattr(self, "model_name", None)
            or (
                type(getattr(self.backbone, "_orig_mod", self.backbone)).__name__
                if hasattr(self, "backbone")
                else "unknown"
            )
        )
        num_classes = getattr(self, "num_classes", None)
        if num_classes is None:
            num_classes = getattr(self, "_num_classes", hparams.get("num_classes"))

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        data_config: dict[str, Any] | None = None
        if hasattr(self, "get_data_config"):
            try:
                data_config = self.get_data_config()
            except RuntimeError:
                data_config = None
        if data_config is None and "data_config" in hparams:
            data_config = dict(hparams["data_config"])

        input_shape: tuple[int, int, int, int] | None = None
        output_shape: Any = None

        if run_forward:
            if input_size is not None:
                h, w = _normalize_hw(input_size)
            elif data_config and "input_size" in data_cfg_safe(data_config):
                h, w = _normalize_hw(data_config["input_size"])
            elif hparams.get("image_size") is not None:
                h, w = _normalize_hw(hparams["image_size"])
            else:
                backbone_mod = getattr(self, "backbone", None)
                if backbone_mod is not None:
                    backbone_mod = getattr(backbone_mod, "_orig_mod", backbone_mod)
                default_cfg = getattr(backbone_mod, "default_cfg", None)
                if isinstance(default_cfg, dict) and "input_size" in default_cfg:
                    h, w = _normalize_hw(default_cfg["input_size"])
                else:
                    h, w = (224, 224)

            input_shape = (1, 3, h, w)
            dtype = getattr(self, "dtype", torch.float32)
            if not dtype.is_floating_point:
                dtype = torch.float32
            dummy = torch.zeros(input_shape, device=self.device, dtype=dtype)
            with _temporary_eval_mode(self), torch.inference_mode():
                output = self(dummy)
            output_shape = _extract_output_shape(output)

        lines = [
            f"Model Summary: {task_name}",
            f"  Backbone:         {backbone_name}",
            f"  Num classes:      {num_classes}",
            f"  Total params:     {total_params:,}",
            f"  Trainable params: {trainable_params:,}",
            f"  Frozen params:    {frozen_params:,}",
        ]
        if input_shape is not None:
            lines.append(f"  Input shape:      {input_shape}")
            lines.append(f"  Output shape:     {output_shape}")
        if data_config is not None:
            lines.append(
                f"  Data config:      mean={data_config.get('mean')}, "
                f"std={data_config.get('std')}"
            )
        formatted = "\n".join(lines)

        return {
            "task": task_name,
            "backbone": backbone_name,
            "num_classes": num_classes,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "data_config": data_config,
            "input_shape": input_shape,
            "output_shape": output_shape,
            "formatted": formatted,
        }


def data_cfg_safe(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return cfg if isinstance(cfg, dict) else {}


class CompiledCheckpointMixin(TaskUtilityMixin):
    """Mixin for portable compiled checkpoints, ``Tuner.lr_find()`` LR sync, and task utilities.

    - Strips ``_orig_mod.`` prefixes on save and adapts state_dict keys on load
      so checkpoints transfer cleanly between compiled and uncompiled models.
    - Restores captured datamodule/transform metadata from checkpoints into
      ``self.hparams`` on load.
    - Synchronizes ``self._lr`` with ``self.hparams["lr"]`` so both Lightning's
      ``Tuner.lr_find()`` (which updates ``hparams.lr``) and ``AutoTrainer``
      (which sets ``model._lr``) affect ``configure_optimizers()``.
    """

    @property
    def _lr(self) -> float:
        if hasattr(self, "hparams") and "lr" in self.hparams:
            return self.hparams["lr"]
        return self.__dict__.get("_lr_value", 1e-3)

    @_lr.setter
    def _lr(self, value: float) -> None:
        self.__dict__["_lr_value"] = value
        if hasattr(self, "hparams") and "lr" in self.hparams:
            self.hparams["lr"] = value

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Strip ``_orig_mod.`` prefixes so saved checkpoints are portable."""
        super().on_save_checkpoint(checkpoint)
        if "state_dict" in checkpoint:
            checkpoint["state_dict"] = {
                _normalize_compiled_key(k): v
                for k, v in checkpoint["state_dict"].items()
            }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Adapt checkpoint ``state_dict`` keys and restore saved metadata."""
        if "state_dict" in checkpoint:
            checkpoint["state_dict"] = adapt_compiled_state_dict(
                checkpoint["state_dict"], self.state_dict().keys()
            )
        ckpt_hparams = checkpoint.get("hyper_parameters")
        if isinstance(ckpt_hparams, dict) and hasattr(self, "hparams"):
            for key in _CHECKPOINT_METADATA_KEYS:
                if key in ckpt_hparams and key not in self.hparams:
                    self.hparams[key] = ckpt_hparams[key]
        super().on_load_checkpoint(checkpoint)


def create_detection_backbone(
    backbone: str | FeatureBackboneConfig,
) -> tuple[nn.Module, str]:
    """Create a 3-stage feature backbone for detection / instance segmentation.

    - If the user passed a :class:`FeatureBackboneConfig` with a custom
      ``out_indices`` (different from the dataclass default ``(1, 2, 3, 4)``),
      it is respected verbatim.
    - Otherwise (plain string name or default ``FeatureBackboneConfig``), tries
      ``out_indices=(2, 3, 4)`` (C3-C5 for 5-stage models like ResNet) and falls
      back to ``out_indices=(1, 2, 3)`` on ``IndexError`` (strides 8/16/32 for
      4-stage models like ConvNeXt and Swin).

    Returns:
        Tuple of ``(backbone_module, model_name_str)``.
    """
    if isinstance(backbone, FeatureBackboneConfig):
        model_name = backbone.model_name
        user_specified_indices = (
            backbone.out_indices != FeatureBackboneConfig.out_indices
        )
        if user_specified_indices:
            return create_feature_backbone(backbone), model_name
        base_cfg = backbone
    else:
        model_name = str(backbone)
        base_cfg = FeatureBackboneConfig(model_name=model_name)

    try:
        cfg = dataclasses.replace(base_cfg, out_indices=(2, 3, 4))
        return create_feature_backbone(cfg), model_name
    except IndexError:
        cfg = dataclasses.replace(base_cfg, out_indices=(1, 2, 3))
        return create_feature_backbone(cfg), model_name


def get_trainer_stepping_batches(module: Any, default: int = 1000) -> int:
    """Safely read ``module.trainer.estimated_stepping_batches`` with fallback."""
    try:
        steps = module.trainer.estimated_stepping_batches
    except RuntimeError:
        return default
    if steps is None or steps == float("inf") or steps <= 0:
        return default
    return int(steps)


def get_trainer_max_epochs(module: Any, default: int = 100) -> int:
    """Safely read ``module.trainer.max_epochs`` with fallback."""
    try:
        max_epochs = module.trainer.max_epochs
    except RuntimeError:
        return default
    if max_epochs is None or max_epochs <= 0:
        return default
    return int(max_epochs)


def get_trainer_steps_per_epoch(module: Any) -> int | None:
    """Safely derive stepping batches per epoch from the attached trainer."""
    try:
        trainer = module.trainer
    except RuntimeError:
        return None
    if trainer is None:
        return None
    steps = getattr(trainer, "estimated_stepping_batches", None)
    max_epochs = getattr(trainer, "max_epochs", None)
    if (
        steps is None
        or steps == float("inf")
        or steps <= 0
        or max_epochs is None
        or max_epochs <= 0
    ):
        return None
    return max(int(steps) // max(int(max_epochs), 1), 1)


# ---------------------------------------------------------------------------
# Fine-tuning helpers: validation, differential LRs, layer decay, LR warmup
# ---------------------------------------------------------------------------

_NO_WEIGHT_DECAY_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "cls_token",
        "pos_embed",
        "dist_token",
        "reg_token",
        "mask_token",
        "absolute_pos_embed",
        "relative_position_bias_table",
    }
)

_STEM_PREFIXES: tuple[str, ...] = (
    "patch_embed",
    "cls_token",
    "pos_embed",
    "reg_token",
    "dist_token",
    "mask_token",
    "absolute_pos_embed",
    "stem",
    "conv1",
    "bn1",
    "conv_stem",
    "norm_pre",
)

_FINAL_NORM_PREFIXES: tuple[str, ...] = (
    "norm",
    "fc_norm",
    "head_norm",
    "norm_post",
    "head",
    "conv_head",
    "bn2",
)

_HIER_BLOCK_RE = re.compile(r"^(?:layers|stages)[._](\d+)\.blocks\.(\d+)\.")
_HIER_STAGE_RE = re.compile(r"^(?:layers|stages)[._](\d+)\.")
_FLAT_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")
_RESNET_STAGE_RE = re.compile(r"^layer(\d+)\.")
_DARK_STAGE_RE = re.compile(r"^dark(\d+)\.")


def _validate_finetuning_args(
    backbone_lr_mult: float = 1.0,
    layer_decay: float | None = None,
    warmup_epochs: int = 0,
    warmup_start_factor: float = 0.01,
) -> None:
    """Validate fine-tuning hyperparameters upfront."""
    if backbone_lr_mult <= 0:
        raise ValueError(
            f"backbone_lr_mult must be > 0, got {backbone_lr_mult!r}."
        )
    if layer_decay is not None and not (0.0 < layer_decay <= 1.0):
        raise ValueError(
            f"layer_decay must be in (0.0, 1.0], got {layer_decay!r}."
        )
    if warmup_epochs < 0:
        raise ValueError(
            f"warmup_epochs must be >= 0, got {warmup_epochs!r}."
        )
    if not (0.0 < warmup_start_factor <= 1.0):
        raise ValueError(
            f"warmup_start_factor must be in (0.0, 1.0], got {warmup_start_factor!r}."
        )


def _is_no_weight_decay(name: str, param: torch.Tensor) -> bool:
    """Return True for biases, 1D parameters (norms), and token/position embeddings."""
    norm_name = _normalize_compiled_key(name)
    if param.ndim <= 1 or norm_name.endswith(".bias"):
        return True
    leaf = norm_name.rsplit(".", 1)[-1]
    return leaf in _NO_WEIGHT_DECAY_LEAF_NAMES


def _matches_prefix(sub_name: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if (
            sub_name == prefix
            or sub_name.startswith(f"{prefix}.")
            or sub_name.startswith(f"{prefix}_")
        ):
            return True
    return False


def _infer_backbone_layer_map(
    backbone_param_names: list[str],
) -> tuple[dict[str, int], int]:
    """Assign each backbone parameter sub-name a ``layer_id`` in ``[0, num_layers]``.

    Supports ViT/DeiT/EVA/DINOv2/BEiT (``blocks.<k>``), Swin/ConvNeXt/PVT/MaxViT
    (``layers.<s_idx>.blocks.<b_idx>``, ``stages.<s_idx>.blocks.<b_idx>``, and
    ``features_only=True`` variants ``layers_<s_idx>`` / ``stages_<s_idx>``),
    ResNet-family (``layer1..4``), CSPDarknet (``dark2..5``), and falls back
    gracefully for unknown architectures.

    Returns:
        Tuple ``(layer_id_by_subname, num_layers)`` with ``num_layers >= 1``.
    """
    hier_blocks: set[tuple[int, int]] = set()
    hier_stages: set[int] = set()
    flat_blocks: set[int] = set()
    resnet_stages: set[int] = set()
    dark_stages: set[int] = set()

    for sub in backbone_param_names:
        m = _HIER_BLOCK_RE.match(sub)
        if m:
            s_idx, b_idx = int(m.group(1)), int(m.group(2))
            hier_blocks.add((s_idx, b_idx))
            hier_stages.add(s_idx)
            continue
        m = _HIER_STAGE_RE.match(sub)
        if m:
            hier_stages.add(int(m.group(1)))
            continue
        m = _FLAT_BLOCK_RE.match(sub)
        if m:
            flat_blocks.add(int(m.group(1)))
            continue
        m = _RESNET_STAGE_RE.match(sub)
        if m:
            resnet_stages.add(int(m.group(1)))
            continue
        m = _DARK_STAGE_RE.match(sub)
        if m:
            dark_stages.add(int(m.group(1)))

    layer_map: dict[str, int] = {}

    if hier_blocks:
        sorted_blocks = sorted(hier_blocks)
        block_to_id = {pair: idx + 1 for idx, pair in enumerate(sorted_blocks)}
        # First block ID per stage (for stage-level downsample layers)
        stage_first_id: dict[int, int] = {}
        for (s_idx, b_idx), lid in block_to_id.items():
            if s_idx not in stage_first_id:
                stage_first_id[s_idx] = lid
        num_layers = len(sorted_blocks)

        for sub in backbone_param_names:
            if _matches_prefix(sub, _STEM_PREFIXES):
                layer_map[sub] = 0
                continue
            m = _HIER_BLOCK_RE.match(sub)
            if m:
                layer_map[sub] = block_to_id[(int(m.group(1)), int(m.group(2)))]
                continue
            m = _HIER_STAGE_RE.match(sub)
            if m:
                s_idx = int(m.group(1))
                layer_map[sub] = stage_first_id.get(s_idx, 1)
                continue
            if _matches_prefix(sub, _FINAL_NORM_PREFIXES):
                layer_map[sub] = num_layers
                continue
            layer_map[sub] = 0
        return layer_map, num_layers

    if hier_stages:
        sorted_stages = sorted(hier_stages)
        stage_to_id = {s_idx: idx + 1 for idx, s_idx in enumerate(sorted_stages)}
        num_layers = len(sorted_stages)

        for sub in backbone_param_names:
            if _matches_prefix(sub, _STEM_PREFIXES):
                layer_map[sub] = 0
                continue
            m = _HIER_STAGE_RE.match(sub)
            if m:
                layer_map[sub] = stage_to_id[int(m.group(1))]
                continue
            if _matches_prefix(sub, _FINAL_NORM_PREFIXES):
                layer_map[sub] = num_layers
                continue
            layer_map[sub] = 0
        return layer_map, num_layers

    if flat_blocks:
        max_block = max(flat_blocks)
        num_layers = max_block + 1

        for sub in backbone_param_names:
            if _matches_prefix(sub, _STEM_PREFIXES):
                layer_map[sub] = 0
                continue
            m = _FLAT_BLOCK_RE.match(sub)
            if m:
                layer_map[sub] = int(m.group(1)) + 1
                continue
            if _matches_prefix(sub, _FINAL_NORM_PREFIXES):
                layer_map[sub] = num_layers
                continue
            layer_map[sub] = 0
        return layer_map, num_layers

    if resnet_stages:
        sorted_stages = sorted(resnet_stages)
        stage_to_id = {s_idx: idx + 1 for idx, s_idx in enumerate(sorted_stages)}
        num_layers = len(sorted_stages)

        for sub in backbone_param_names:
            if _matches_prefix(sub, _STEM_PREFIXES):
                layer_map[sub] = 0
                continue
            m = _RESNET_STAGE_RE.match(sub)
            if m:
                layer_map[sub] = stage_to_id[int(m.group(1))]
                continue
            if _matches_prefix(sub, _FINAL_NORM_PREFIXES):
                layer_map[sub] = num_layers
                continue
            layer_map[sub] = 0
        return layer_map, num_layers

    if dark_stages:
        sorted_stages = sorted(dark_stages)
        stage_to_id = {s_idx: idx + 1 for idx, s_idx in enumerate(sorted_stages)}
        num_layers = len(sorted_stages)

        for sub in backbone_param_names:
            if _matches_prefix(sub, _STEM_PREFIXES):
                layer_map[sub] = 0
                continue
            m = _DARK_STAGE_RE.match(sub)
            if m:
                layer_map[sub] = stage_to_id[int(m.group(1))]
                continue
            if _matches_prefix(sub, _FINAL_NORM_PREFIXES):
                layer_map[sub] = num_layers
                continue
            layer_map[sub] = 0
        return layer_map, num_layers

    # Fallback: order distinct top-level children of the backbone sequentially
    top_children: list[str] = []
    for sub in backbone_param_names:
        top = sub.split(".", 1)[0]
        if top not in top_children:
            top_children.append(top)

    if len(top_children) <= 1:
        num_layers = 1
        for sub in backbone_param_names:
            layer_map[sub] = 0
        return layer_map, num_layers

    child_to_id = {child: idx for idx, child in enumerate(top_children)}
    num_layers = len(top_children) - 1
    for sub in backbone_param_names:
        top = sub.split(".", 1)[0]
        layer_map[sub] = child_to_id[top]
    return layer_map, num_layers


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    backbone_lr_mult: float = 1.0,
    layer_decay: float | None = None,
) -> list[Any]:
    """Build optimizer parameter list or parameter groups with differential LR / layer decay.

    Args:
        model: Task model containing a ``backbone`` submodule and task head(s).
        base_lr: Base learning rate (applied to non-backbone parameters).
        weight_decay: Weight decay for 2D+ weight parameters.
        backbone_lr_mult: Multiplier applied to backbone learning rates
            (default ``1.0``).
        layer_decay: Optional layer-wise learning rate decay factor in
            ``(0.0, 1.0]``. When ``None`` and ``backbone_lr_mult == 1.0``,
            returns a plain list of trainable parameters for full backwards
            compatibility.

    Returns:
        Either ``list[nn.Parameter]`` (when ``backbone_lr_mult == 1.0`` and
        ``layer_decay is None``) or ``list[dict[str, Any]]`` parameter groups.
    """
    _validate_finetuning_args(
        backbone_lr_mult=backbone_lr_mult,
        layer_decay=layer_decay,
    )

    if backbone_lr_mult == 1.0 and layer_decay is None:
        return [p for p in model.parameters() if p.requires_grad]

    if layer_decay is None:
        backbone_params: list[nn.Parameter] = []
        other_params: list[nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            norm_name = _normalize_compiled_key(name)
            if norm_name.startswith("backbone."):
                backbone_params.append(param)
            else:
                other_params.append(param)

        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append(
                {
                    "params": backbone_params,
                    "lr": base_lr * backbone_lr_mult,
                    "weight_decay": weight_decay,
                    "lr_scale": backbone_lr_mult,
                }
            )
        if other_params:
            groups.append(
                {
                    "params": other_params,
                    "lr": base_lr,
                    "weight_decay": weight_decay,
                    "lr_scale": 1.0,
                }
            )
        return groups

    # Collect all backbone sub-names (even frozen ones) for consistent layer numbering
    all_backbone_subs: list[str] = []
    for name, _ in model.named_parameters():
        norm_name = _normalize_compiled_key(name)
        if norm_name.startswith("backbone."):
            all_backbone_subs.append(norm_name[len("backbone.") :])

    layer_map, num_layers = _infer_backbone_layer_map(all_backbone_subs)
    head_layer_id = num_layers + 1

    # Group trainable parameters by (layer_id, lr, weight_decay)
    grouped: dict[tuple[int, float, float], dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        norm_name = _normalize_compiled_key(name)
        wd = 0.0 if _is_no_weight_decay(norm_name, param) else weight_decay

        if norm_name.startswith("backbone."):
            sub = norm_name[len("backbone.") :]
            layer_id = layer_map.get(sub, 0)
            scale = backbone_lr_mult * (layer_decay ** (head_layer_id - layer_id))
        else:
            layer_id = head_layer_id
            scale = 1.0

        lr = base_lr * scale
        key = (layer_id, lr, wd)
        if key not in grouped:
            grouped[key] = {
                "params": [],
                "lr": lr,
                "weight_decay": wd,
                "lr_scale": scale,
            }
        grouped[key]["params"].append(param)

    # Sort deterministically from shallowest layer -> deepest layer -> head
    return [grouped[k] for k in sorted(grouped.keys())]


def wrap_scheduler_with_warmup(
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    interval: str,
    warmup_epochs: int,
    warmup_start_factor: float = 0.01,
    steps_per_epoch: int | None = None,
) -> Any:
    """Wrap an LR scheduler with linear warmup via :class:`SequentialLR`.

    Args:
        optimizer: Optimizer associated with *scheduler*.
        scheduler: Main learning rate scheduler to run after warmup.
        interval: Stepping interval (``"epoch"`` or ``"step"``).
        warmup_epochs: Number of warmup epochs (``0`` disables warmup).
        warmup_start_factor: Initial LR multiplier at the start of warmup,
            in ``(0.0, 1.0]``.
        steps_per_epoch: Steps per epoch when ``interval == "step"``. Falls
            back to ``warmup_epochs`` steps if unavailable.

    Returns:
        Wrapped :class:`torch.optim.lr_scheduler.SequentialLR`, or *scheduler*
        unchanged when warmup is disabled or the scheduler manages its own
        schedule (``ReduceLROnPlateau``, ``OneCycleLR``, timm schedulers, or
        ``YOLOXLRScheduler``).
    """
    if warmup_epochs <= 0:
        return scheduler

    # Schedulers incompatible with SequentialLR or with built-in warmup
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        warnings.warn(
            f"warmup_epochs={warmup_epochs} is ignored for ReduceLROnPlateau "
            "because ReduceLROnPlateau requires a monitored metric and cannot "
            "be wrapped in SequentialLR. Pass warmup_epochs=0 to silence this "
            "warning.",
            UserWarning,
            stacklevel=3,
        )
        return scheduler

    if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
        warnings.warn(
            f"warmup_epochs={warmup_epochs} is ignored for OneCycleLR because "
            "OneCycleLR manages its own warmup phase via pct_start. Pass "
            "warmup_epochs=0 to silence this warning.",
            UserWarning,
            stacklevel=3,
        )
        return scheduler

    try:
        from timm.scheduler.scheduler import Scheduler as TimmScheduler

        if isinstance(scheduler, TimmScheduler):
            return scheduler
    except ImportError:
        pass

    try:
        from autotimm.models.yolox_scheduler import YOLOXLRScheduler, YOLOXWarmupLR

        if isinstance(scheduler, (YOLOXLRScheduler, YOLOXWarmupLR)):
            return scheduler
    except ImportError:
        pass

    if interval == "step":
        if steps_per_epoch is not None and steps_per_epoch > 0:
            warmup_iters = int(warmup_epochs * steps_per_epoch)
        else:
            warmup_iters = int(warmup_epochs)
    else:
        warmup_iters = int(warmup_epochs)

    warmup_iters = max(warmup_iters, 1)

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_iters,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, scheduler],
        milestones=[warmup_iters],
    )


# ---------------------------------------------------------------------------
# Shared custom metric, optimizer, scheduler & hparams serialization helpers
# ---------------------------------------------------------------------------

_TIMM_OPTIMIZER_ALIASES: dict[str, str] = {
    "novograd": "NvNovoGrad",
}


def import_class(class_path: str) -> Any:
    """Import a class or callable from a fully qualified dotted path."""
    if not isinstance(class_path, str) or "." not in class_path:
        raise ValueError(
            "Class path must be fully qualified (e.g., 'torch.optim.Adam'), "
            f"got: {class_path!r}"
        )
    module_path, attr_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if *fn* accepts *kwarg* by name or via ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _class_to_import_path(cls: type) -> str | None:
    """Return dotted import path for a top-level importable class, else ``None``."""
    module = getattr(cls, "__module__", None)
    qualname = getattr(cls, "__qualname__", None)
    if not module or not qualname:
        return None
    if module == "__main__" or "<locals>" in qualname:
        return None
    return f"{module}.{qualname}"


def _sanitize_hparam_value(value: Any) -> tuple[bool, Any]:
    """Check and recursively sanitize a value so it is pickle- and YAML-safe."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True, value
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            ok, clean = _sanitize_hparam_value(item)
            if not ok:
                return False, None
            items.append(clean)
        return True, tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if not isinstance(k, (str, int, float, bool)):
                continue
            ok, clean = _sanitize_hparam_value(v)
            if ok:
                cleaned[k] = clean
        return True, cleaned
    return False, None


def _sanitize_hparam_kwargs(
    kwargs: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return a checkpoint-safe copy of an optimizer/scheduler kwargs dict."""
    if kwargs is None:
        return None
    _, cleaned = _sanitize_hparam_value(kwargs)
    return cleaned


def _sanitize_component_hparam(value: Any, default: Any = None) -> Any:
    """Normalize an optimizer or scheduler arg for ``save_hyperparameters()``.

    - ``None`` and ``str`` pass through unchanged.
    - ``dict`` configs are preserved with any non-serializable values stripped
      from ``params`` (and top-level class objects converted to dotted paths).
    - Top-level importable classes are stored as ``{"class": "pkg.mod.Cls"}``
      so checkpoints remain pickle/YAML-safe and round-trip cleanly.
    - Local classes, lambdas, closures, and other callables fall back to
      *default* so ``torch.save`` / ``ModelCheckpoint`` never raise
      ``PicklingError``.
    """
    if value is None or isinstance(value, str):
        return value

    if isinstance(value, dict):
        cls_ref = value.get("class")
        if isinstance(cls_ref, str):
            cls_path: str | None = cls_ref
        elif isinstance(cls_ref, type):
            cls_path = _class_to_import_path(cls_ref)
        else:
            cls_path = None
        if cls_path is None:
            return default
        sanitized: dict[str, Any] = {"class": cls_path}
        for k, v in value.items():
            if k == "class":
                continue
            if k == "params" and isinstance(v, dict):
                sanitized["params"] = _sanitize_hparam_kwargs(v)
            else:
                ok, clean = _sanitize_hparam_value(v)
                if ok:
                    sanitized[k] = clean
        return sanitized

    if isinstance(value, type):
        cls_path = _class_to_import_path(value)
        if cls_path is not None:
            return {"class": cls_path}
        return default

    return default


def create_custom_metric(
    metric_class: (
        str | type[nn.Module] | nn.Module | Callable[..., nn.Module]
    ),
    params: dict[str, Any] | None = None,
) -> nn.Module:
    """Create a custom metric from a dotted path, class, callable, or ``nn.Module``.

    Pre-instantiated ``nn.Module`` instances are deep-copied so each stage
    maintains isolated state.
    """
    if isinstance(metric_class, nn.Module):
        return copy.deepcopy(metric_class)

    call_params = dict(params or {})

    if callable(metric_class):
        return metric_class(**call_params)

    if isinstance(metric_class, str):
        metric_cls = import_class(metric_class)
        return metric_cls(**call_params)

    raise ValueError(
        "custom metric_class must be a fully qualified path "
        "(e.g., 'mypackage.metrics.CustomMetric'), a class/callable, "
        f"or an nn.Module instance, got: {metric_class!r}"
    )


def _resolve_optimizer_class(name: str) -> type[torch.optim.Optimizer] | None:
    """Resolve an optimizer string across built-in shortcuts, ``torch.optim``, and ``timm.optim``."""
    key = name.strip().lower()

    shortcuts: dict[str, type[torch.optim.Optimizer]] = {
        "adamw": torch.optim.AdamW,
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
        "rmsprop": torch.optim.RMSprop,
    }
    if key in shortcuts:
        return shortcuts[key]

    # Dynamic lookup across all torch.optim.Optimizer subclasses
    for attr_name, obj in vars(torch.optim).items():
        if (
            isinstance(obj, type)
            and issubclass(obj, torch.optim.Optimizer)
            and obj is not torch.optim.Optimizer
        ):
            if (
                attr_name.lower() == key
                or attr_name.replace("Optimizer", "").lower() == key
            ):
                return obj

    # Dynamic lookup across all timm.optim Optimizer subclasses
    try:
        import timm.optim as timm_optim

        alias_name = _TIMM_OPTIMIZER_ALIASES.get(key)
        if alias_name is not None:
            alias_cls = getattr(timm_optim, alias_name, None)
            if isinstance(alias_cls, type) and issubclass(
                alias_cls, torch.optim.Optimizer
            ):
                return alias_cls

        for attr_name, obj in vars(timm_optim).items():
            if (
                isinstance(obj, type)
                and issubclass(obj, torch.optim.Optimizer)
                and obj is not torch.optim.Optimizer
            ):
                if (
                    attr_name.lower() == key
                    or attr_name.replace("Optimizer", "").lower() == key
                ):
                    return obj
    except ImportError:
        pass

    return None


def _instantiate_optimizer_class(
    optimizer_cls: type[torch.optim.Optimizer],
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    extra_kwargs: dict[str, Any],
    default_sgd_nesterov: bool = False,
) -> torch.optim.Optimizer:
    """Instantiate an optimizer class with signature-safe default injection."""
    opt_kwargs: dict[str, Any] = {}
    if _accepts_kwarg(optimizer_cls, "lr"):
        opt_kwargs["lr"] = lr
    if _accepts_kwarg(optimizer_cls, "weight_decay"):
        opt_kwargs["weight_decay"] = weight_decay
    opt_kwargs.update(extra_kwargs)

    if optimizer_cls is torch.optim.SGD:
        opt_kwargs.setdefault("momentum", 0.9)
        if default_sgd_nesterov and opt_kwargs.get("momentum", 0.0) > 0:
            opt_kwargs.setdefault("nesterov", True)

    return optimizer_cls(params, **opt_kwargs)


def create_optimizer(
    optimizer: (
        str
        | dict[str, Any]
        | type[torch.optim.Optimizer]
        | Callable[..., torch.optim.Optimizer]
    ),
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    optimizer_kwargs: dict[str, Any] | None = None,
    default_sgd_nesterov: bool = False,
) -> torch.optim.Optimizer:
    """Create an optimizer from a string name, dict config, class, or factory callable.

    Supports:
    - Built-in shortcuts (``"adamw"``, ``"adam"``, ``"sgd"``, ``"rmsprop"``)
    - Dynamic case-insensitive lookup across all ``torch.optim`` and ``timm.optim`` classes
    - Dict config ``{"class": "pkg.mod.MyOptim", "params": {...}}``
    - Direct ``torch.optim.Optimizer`` subclass
    - Factory callable ``fn(params)`` or ``fn(params, **optimizer_kwargs)``
    """
    extra_kwargs = dict(optimizer_kwargs or {})

    if isinstance(optimizer, dict):
        cls_ref = optimizer["class"]
        opt_params = dict(optimizer.get("params", {}))
        merged = dict(extra_kwargs)
        merged.update(opt_params)
        optimizer_cls = (
            import_class(cls_ref) if isinstance(cls_ref, str) else cls_ref
        )
        if isinstance(optimizer_cls, type) and issubclass(
            optimizer_cls, torch.optim.Optimizer
        ):
            return _instantiate_optimizer_class(
                optimizer_cls,
                params,
                lr=lr,
                weight_decay=weight_decay,
                extra_kwargs=merged,
                default_sgd_nesterov=default_sgd_nesterov,
            )
        if callable(optimizer_cls):
            opt_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(optimizer_cls, "lr"):
                opt_kwargs["lr"] = lr
            if _accepts_kwarg(optimizer_cls, "weight_decay"):
                opt_kwargs["weight_decay"] = weight_decay
            opt_kwargs.update(merged)
            return optimizer_cls(params, **opt_kwargs)
        raise TypeError(
            f"optimizer['class'] must resolve to a callable, got {type(optimizer_cls).__name__}"
        )

    if isinstance(optimizer, type) and issubclass(optimizer, torch.optim.Optimizer):
        return _instantiate_optimizer_class(
            optimizer,
            params,
            lr=lr,
            weight_decay=weight_decay,
            extra_kwargs=extra_kwargs,
            default_sgd_nesterov=default_sgd_nesterov,
        )

    if callable(optimizer):
        opt = optimizer(params, **extra_kwargs) if extra_kwargs else optimizer(params)
        if not isinstance(opt, torch.optim.Optimizer):
            raise TypeError(
                "Custom optimizer factory must return a torch.optim.Optimizer "
                f"instance, got {type(opt).__name__}."
            )
        return opt

    if isinstance(optimizer, str):
        optimizer_cls = _resolve_optimizer_class(optimizer)
        if optimizer_cls is None:
            raise ValueError(
                f"Unknown optimizer: {optimizer}. "
                "Use a torch.optim optimizer name, timm.optim optimizer name, "
                "a dict with 'class' and 'params' keys, an Optimizer subclass, "
                "or a factory callable."
            )
        return _instantiate_optimizer_class(
            optimizer_cls,
            params,
            lr=lr,
            weight_decay=weight_decay,
            extra_kwargs=extra_kwargs,
            default_sgd_nesterov=default_sgd_nesterov,
        )

    raise TypeError(
        "optimizer must be a string, dict, torch.optim.Optimizer subclass, "
        f"or callable, got {type(optimizer).__name__}."
    )


def _is_plateau_scheduler(scheduler: Any) -> bool:
    """Return True if *scheduler* is a PyTorch or timm plateau scheduler."""
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        return True
    try:
        from timm.scheduler import PlateauLRScheduler

        if isinstance(scheduler, PlateauLRScheduler):
            return True
    except ImportError:
        pass
    return False


def _is_timm_scheduler(obj: Any) -> bool:
    """Return True if *obj* is a timm scheduler class or instance."""
    try:
        from timm.scheduler.scheduler import Scheduler as TimmScheduler
    except ImportError:
        return False
    if isinstance(obj, type):
        return issubclass(obj, TimmScheduler)
    return isinstance(obj, TimmScheduler)


def _default_interval_for_scheduler_instance(scheduler: Any) -> str:
    """Infer sensible default Lightning stepping interval for a scheduler instance."""
    if isinstance(
        scheduler,
        (
            torch.optim.lr_scheduler.OneCycleLR,
            torch.optim.lr_scheduler.CyclicLR,
        ),
    ):
        return "step"
    return "epoch"


def _resolve_scheduler_class(name: str) -> type | None:
    """Dynamically resolve a scheduler class name across ``torch.optim.lr_scheduler`` and ``timm.scheduler``."""
    key = name.strip().lower()

    lr_mod = torch.optim.lr_scheduler
    base_lr_sched = getattr(lr_mod, "LRScheduler", getattr(lr_mod, "_LRScheduler", ()))
    plateau_cls = lr_mod.ReduceLROnPlateau

    for attr_name, obj in vars(lr_mod).items():
        if attr_name.startswith("_") or not isinstance(obj, type):
            continue
        if (
            issubclass(obj, (base_lr_sched, plateau_cls))
            and obj is not base_lr_sched
        ):
            if attr_name.lower() == key:
                return obj

    try:
        import timm.scheduler as timm_scheduler
        from timm.scheduler.scheduler import Scheduler as TimmScheduler

        for attr_name, obj in vars(timm_scheduler).items():
            if (
                not attr_name.startswith("_")
                and isinstance(obj, type)
                and issubclass(obj, TimmScheduler)
                and obj is not TimmScheduler
            ):
                if attr_name.lower() == key:
                    return obj
    except ImportError:
        pass

    return None


def _apply_known_scheduler_defaults(
    sched_cls: type,
    sched_kwargs: dict[str, Any],
    *,
    module: Any,
    optimizer: torch.optim.Optimizer,
    lr: float,
    interval: str,
    warmup_epochs: int,
    warmup_start_factor: float,
    default_step_size: int,
    default_milestones: list[int],
    default_plateau_mode: str,
) -> None:
    """Populate sensible defaults for missing required kwargs on known torch/timm schedulers."""
    lr_mod = torch.optim.lr_scheduler

    if sched_cls is lr_mod.CosineAnnealingLR:
        if "T_max" not in sched_kwargs:
            sched_kwargs["T_max"] = (
                get_trainer_max_epochs(module)
                if interval == "epoch"
                else get_trainer_stepping_batches(module)
            )
    elif sched_cls is lr_mod.CosineAnnealingWarmRestarts:
        sched_kwargs.setdefault("T_0", 10)
    elif sched_cls is lr_mod.StepLR:
        sched_kwargs.setdefault("step_size", default_step_size)
    elif sched_cls is lr_mod.MultiStepLR:
        sched_kwargs.setdefault("milestones", list(default_milestones))
    elif sched_cls is lr_mod.ExponentialLR:
        sched_kwargs.setdefault("gamma", 0.95)
    elif sched_cls is lr_mod.OneCycleLR:
        sched_kwargs.setdefault("max_lr", lr * 10)
        if "total_steps" not in sched_kwargs and "epochs" not in sched_kwargs:
            sched_kwargs["total_steps"] = get_trainer_stepping_batches(module)
    elif sched_cls is lr_mod.CyclicLR:
        sched_kwargs.setdefault("base_lr", lr / 10.0)
        sched_kwargs.setdefault("max_lr", lr)
        if "cycle_momentum" not in sched_kwargs and "momentum" not in getattr(
            optimizer, "defaults", {}
        ):
            sched_kwargs["cycle_momentum"] = False
    elif sched_cls is lr_mod.ReduceLROnPlateau:
        sched_kwargs.setdefault("mode", default_plateau_mode)
    elif _is_timm_scheduler(sched_cls):
        cls_name = sched_cls.__name__
        if cls_name in ("CosineLRScheduler", "PolyLRScheduler", "TanhLRScheduler"):
            if "t_initial" not in sched_kwargs:
                sched_kwargs["t_initial"] = get_trainer_max_epochs(module)
        elif cls_name == "StepLRScheduler":
            sched_kwargs.setdefault("decay_t", default_step_size)
        elif cls_name == "MultiStepLRScheduler":
            sched_kwargs.setdefault("decay_t", list(default_milestones))
        elif cls_name == "PlateauLRScheduler":
            sched_kwargs.setdefault("mode", default_plateau_mode)

        if warmup_epochs > 0 and "warmup_t" not in sched_kwargs and _accepts_kwarg(
            sched_cls, "warmup_t"
        ):
            sched_kwargs["warmup_t"] = warmup_epochs
            if _accepts_kwarg(sched_cls, "warmup_lr_init"):
                sched_kwargs.setdefault("warmup_lr_init", lr * warmup_start_factor)
            if _accepts_kwarg(sched_cls, "warmup_prefix"):
                sched_kwargs.setdefault("warmup_prefix", True)


def create_scheduler(
    scheduler: str | dict[str, Any] | type | Callable[..., Any],
    optimizer: torch.optim.Optimizer,
    *,
    module: Any,
    lr: float,
    scheduler_kwargs: dict[str, Any] | None = None,
    warmup_epochs: int = 0,
    warmup_start_factor: float = 0.01,
    default_cosine_interval: str = "step",
    default_step_size: int = 30,
    default_milestones: Sequence[int] = (30, 60, 90),
    default_plateau_monitor: str = "val/loss",
    default_plateau_mode: str = "min",
    default_total_epochs: int | None = None,
    default_no_aug_epochs: int = 15,
) -> dict[str, Any]:
    """Create a Lightning ``lr_scheduler`` configuration dictionary.

    Supports:
    - Built-in shortcuts (``"cosine"``, ``"step"``, ``"multistep"``,
      ``"exponential"``, ``"linear"``, ``"polynomial"``, ``"onecycle"``,
      ``"plateau"``, ``"cosine_with_restarts"``, ``"yolox"``)
    - Dynamic case-insensitive lookup across all ``torch.optim.lr_scheduler``
      and ``timm.scheduler`` classes
    - Dict config ``{"class": "pkg.mod.MyScheduler", "params": {...}}``
    - Direct scheduler class
    - Factory callable ``fn(optimizer)`` or ``fn(optimizer, **scheduler_kwargs)``
    """
    sched_kwargs = dict(scheduler_kwargs or {})
    explicit_interval = sched_kwargs.pop("interval", None)
    frequency = sched_kwargs.pop("frequency", 1)
    explicit_monitor = sched_kwargs.pop("monitor", None)
    milestones_default = list(default_milestones)

    def _finalize(
        sched_obj: Any,
        interval: str,
        monitor: str | None = None,
        apply_warmup: bool = True,
    ) -> dict[str, Any]:
        if apply_warmup and warmup_epochs > 0:
            steps_per_epoch = (
                get_trainer_steps_per_epoch(module) if interval == "step" else None
            )
            sched_obj = wrap_scheduler_with_warmup(
                optimizer,
                sched_obj,
                interval=interval,
                warmup_epochs=warmup_epochs,
                warmup_start_factor=warmup_start_factor,
                steps_per_epoch=steps_per_epoch,
            )
        cfg: dict[str, Any] = {
            "scheduler": sched_obj,
            "interval": interval,
            "frequency": frequency,
        }
        resolved_monitor = monitor
        if resolved_monitor is None and _is_plateau_scheduler(sched_obj):
            resolved_monitor = default_plateau_monitor
        if (
            explicit_monitor is None
            and _is_plateau_scheduler(sched_obj)
            and resolved_monitor is not None
            and resolved_monitor != "val/loss"
            and hasattr(module, "val_metrics")
            and len(module.val_metrics) == 0
            and not hasattr(module, "val_map")
        ):
            warnings.warn(
                f"Plateau scheduler defaults to monitoring '{resolved_monitor}', "
                f"but {type(module).__name__} has no validation metrics configured, "
                "so that metric will not be logged. Pass metrics='default', "
                "explicit MetricConfig, or scheduler_kwargs={'monitor': 'train/loss', 'mode': 'min'}.",
                UserWarning,
                stacklevel=3,
            )
        if resolved_monitor is not None:
            cfg["monitor"] = resolved_monitor
        return cfg

    # 1. Dict config: {"class": "path.to.Scheduler", "params": {...}}
    if isinstance(scheduler, dict):
        cls_ref = scheduler["class"]
        sched_params = dict(scheduler.get("params", {}))
        if "interval" in sched_params and explicit_interval is None:
            explicit_interval = sched_params.pop("interval")
        if "frequency" in sched_params:
            frequency = sched_params.pop("frequency")
        if "monitor" in sched_params and explicit_monitor is None:
            explicit_monitor = sched_params.pop("monitor")
        sched_kwargs.update(sched_params)

        scheduler_cls = import_class(cls_ref) if isinstance(cls_ref, str) else cls_ref
        interval = explicit_interval if explicit_interval is not None else "epoch"
        if isinstance(scheduler_cls, type):
            _apply_known_scheduler_defaults(
                scheduler_cls,
                sched_kwargs,
                module=module,
                optimizer=optimizer,
                lr=lr,
                interval=interval,
                warmup_epochs=warmup_epochs,
                warmup_start_factor=warmup_start_factor,
                default_step_size=default_step_size,
                default_milestones=milestones_default,
                default_plateau_mode=default_plateau_mode,
            )
        sched_obj = scheduler_cls(optimizer, **sched_kwargs)
        interval = (
            explicit_interval
            if explicit_interval is not None
            else _default_interval_for_scheduler_instance(sched_obj)
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    # 2. Direct scheduler class
    if isinstance(scheduler, type):
        provisional_interval = (
            explicit_interval if explicit_interval is not None else "epoch"
        )
        _apply_known_scheduler_defaults(
            scheduler,
            sched_kwargs,
            module=module,
            optimizer=optimizer,
            lr=lr,
            interval=provisional_interval,
            warmup_epochs=warmup_epochs,
            warmup_start_factor=warmup_start_factor,
            default_step_size=default_step_size,
            default_milestones=milestones_default,
            default_plateau_mode=default_plateau_mode,
        )
        sched_obj = scheduler(optimizer, **sched_kwargs)
        interval = (
            explicit_interval
            if explicit_interval is not None
            else _default_interval_for_scheduler_instance(sched_obj)
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    # 3. Factory callable
    if callable(scheduler):
        result = (
            scheduler(optimizer, **sched_kwargs)
            if sched_kwargs
            else scheduler(optimizer)
        )
        if isinstance(result, dict) and "scheduler" in result:
            cfg = dict(result)
            interval = cfg.setdefault("interval", explicit_interval or "epoch")
            cfg.setdefault("frequency", frequency)
            if explicit_monitor is not None and "monitor" not in cfg:
                cfg["monitor"] = explicit_monitor
            elif "monitor" not in cfg and _is_plateau_scheduler(cfg["scheduler"]):
                cfg["monitor"] = default_plateau_monitor
            if warmup_epochs > 0:
                steps_per_epoch = (
                    get_trainer_steps_per_epoch(module) if interval == "step" else None
                )
                cfg["scheduler"] = wrap_scheduler_with_warmup(
                    optimizer,
                    cfg["scheduler"],
                    interval=interval,
                    warmup_epochs=warmup_epochs,
                    warmup_start_factor=warmup_start_factor,
                    steps_per_epoch=steps_per_epoch,
                )
            return cfg
        interval = (
            explicit_interval
            if explicit_interval is not None
            else _default_interval_for_scheduler_instance(result)
        )
        return _finalize(result, interval=interval, monitor=explicit_monitor)

    if not isinstance(scheduler, str):
        raise TypeError(
            "scheduler must be a string, dict, scheduler class, callable, or None, "
            f"got {type(scheduler).__name__}."
        )

    # 4. String shortcuts and dynamic torch / timm scheduler lookup
    scheduler_name = scheduler.strip().lower()

    if scheduler_name == "yolox":
        from autotimm.models.yolox_scheduler import YOLOXLRScheduler

        total_ep = (
            default_total_epochs
            if default_total_epochs is not None
            else get_trainer_max_epochs(module)
        )
        sched_obj = YOLOXLRScheduler(
            optimizer,
            total_epochs=sched_kwargs.pop("total_epochs", total_ep),
            warmup_epochs=sched_kwargs.pop("warmup_epochs", warmup_epochs),
            no_aug_epochs=sched_kwargs.pop("no_aug_epochs", default_no_aug_epochs),
            min_lr_ratio=sched_kwargs.pop("min_lr_ratio", 0.05),
            scheduler_type=sched_kwargs.pop("scheduler_type", "cosine"),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(
            sched_obj, interval=interval, monitor=explicit_monitor, apply_warmup=False
        )

    if scheduler_name == "cosine":
        interval = (
            explicit_interval
            if explicit_interval is not None
            else default_cosine_interval
        )
        steps_per_epoch = (
            get_trainer_steps_per_epoch(module) if interval == "step" else None
        )
        if "T_max" in sched_kwargs:
            total_iters = sched_kwargs.pop("T_max")
        elif interval == "epoch":
            total_iters = (
                default_total_epochs
                if default_total_epochs is not None
                else get_trainer_max_epochs(module)
            )
        else:
            total_iters = get_trainer_stepping_batches(module)
        if warmup_epochs > 0:
            warmup_iters = (
                warmup_epochs * steps_per_epoch
                if interval == "step" and steps_per_epoch is not None
                else warmup_epochs
            )
            t_max = max(total_iters - warmup_iters, 1)
        else:
            t_max = total_iters
        sched_obj = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            **sched_kwargs,
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "step":
        sched_obj = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_kwargs.pop("step_size", default_step_size),
            gamma=sched_kwargs.pop("gamma", 0.1),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "multistep":
        sched_obj = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=sched_kwargs.pop("milestones", milestones_default),
            gamma=sched_kwargs.pop("gamma", 0.1),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "exponential":
        sched_obj = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=sched_kwargs.pop("gamma", 0.95),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "linear":
        interval = explicit_interval if explicit_interval is not None else "epoch"
        steps_per_epoch = (
            get_trainer_steps_per_epoch(module) if interval == "step" else None
        )
        if "total_iters" in sched_kwargs:
            total_iters = sched_kwargs.pop("total_iters")
        elif interval == "epoch":
            total_iters = (
                default_total_epochs
                if default_total_epochs is not None
                else get_trainer_max_epochs(module)
            )
        else:
            total_iters = get_trainer_stepping_batches(module)
        if warmup_epochs > 0:
            warmup_iters = (
                warmup_epochs * steps_per_epoch
                if interval == "step" and steps_per_epoch is not None
                else warmup_epochs
            )
            total_iters = max(total_iters - warmup_iters, 1)
        sched_obj = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=sched_kwargs.pop("start_factor", 1.0),
            end_factor=sched_kwargs.pop("end_factor", 0.0),
            total_iters=total_iters,
            **sched_kwargs,
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "polynomial":
        interval = explicit_interval if explicit_interval is not None else "epoch"
        steps_per_epoch = (
            get_trainer_steps_per_epoch(module) if interval == "step" else None
        )
        if "total_iters" in sched_kwargs:
            total_iters = sched_kwargs.pop("total_iters")
        elif interval == "epoch":
            total_iters = (
                default_total_epochs
                if default_total_epochs is not None
                else get_trainer_max_epochs(module)
            )
        else:
            total_iters = get_trainer_stepping_batches(module)
        if warmup_epochs > 0:
            warmup_iters = (
                warmup_epochs * steps_per_epoch
                if interval == "step" and steps_per_epoch is not None
                else warmup_epochs
            )
            total_iters = max(total_iters - warmup_iters, 1)
        sched_obj = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=total_iters,
            power=sched_kwargs.pop("power", 1.0),
            **sched_kwargs,
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "onecycle":
        total_steps = (
            sched_kwargs.pop("total_steps")
            if "total_steps" in sched_kwargs
            else get_trainer_stepping_batches(module)
        )
        sched_obj = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=sched_kwargs.pop("max_lr", lr * 10),
            total_steps=total_steps,
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "step"
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    if scheduler_name == "plateau":
        monitor = (
            explicit_monitor
            if explicit_monitor is not None
            else default_plateau_monitor
        )
        sched_obj = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=sched_kwargs.pop("mode", default_plateau_mode),
            factor=sched_kwargs.pop("factor", 0.1),
            patience=sched_kwargs.pop("patience", 10),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(sched_obj, interval=interval, monitor=monitor)

    if scheduler_name == "cosine_with_restarts":
        try:
            import timm.scheduler as timm_scheduler
        except ImportError as e:
            raise ImportError(
                "timm is required for the 'cosine_with_restarts' scheduler."
            ) from e

        t_initial = (
            sched_kwargs.pop("t_initial")
            if "t_initial" in sched_kwargs
            else get_trainer_max_epochs(module)
        )
        if warmup_epochs > 0 and "warmup_t" not in sched_kwargs:
            sched_kwargs["warmup_t"] = warmup_epochs
            sched_kwargs.setdefault("warmup_lr_init", lr * warmup_start_factor)
            sched_kwargs.setdefault("warmup_prefix", True)
        sched_obj = timm_scheduler.CosineLRScheduler(
            optimizer,
            t_initial=t_initial,
            cycle_limit=sched_kwargs.pop("cycle_limit", 1),
            **sched_kwargs,
        )
        interval = explicit_interval if explicit_interval is not None else "epoch"
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    # Dynamic fallback across all torch.optim.lr_scheduler and timm.scheduler classes
    resolved_cls = _resolve_scheduler_class(scheduler_name)
    if resolved_cls is not None:
        provisional_interval = (
            explicit_interval if explicit_interval is not None else "epoch"
        )
        _apply_known_scheduler_defaults(
            resolved_cls,
            sched_kwargs,
            module=module,
            optimizer=optimizer,
            lr=lr,
            interval=provisional_interval,
            warmup_epochs=warmup_epochs,
            warmup_start_factor=warmup_start_factor,
            default_step_size=default_step_size,
            default_milestones=milestones_default,
            default_plateau_mode=default_plateau_mode,
        )
        sched_obj = resolved_cls(optimizer, **sched_kwargs)
        interval = (
            explicit_interval
            if explicit_interval is not None
            else _default_interval_for_scheduler_instance(sched_obj)
        )
        return _finalize(sched_obj, interval=interval, monitor=explicit_monitor)

    raise ValueError(
        f"Unknown scheduler: {scheduler}. "
        "Use a built-in scheduler name, a torch.optim.lr_scheduler class name, "
        "a timm.scheduler class name, a dict with 'class' and 'params' keys, "
        "a scheduler class, or a factory callable."
    )
