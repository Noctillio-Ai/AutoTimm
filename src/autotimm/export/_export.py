"""Model export utilities for TorchScript and ONNX formats.

This module provides utilities to export trained AutoTimm models to various formats
for deployment, including TorchScript (.pt files) and ONNX (.onnx files) for
production inference across multiple runtimes and platforms.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import importlib
import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from autotimm.core.logging import logger

try:
    import onnx
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import onnxsim

    HAS_ONNXSIM = True
except ImportError:
    HAS_ONNXSIM = False


def _check_onnx_deps() -> None:
    """Check that ONNX dependencies are installed."""
    if not HAS_ONNX:
        raise ImportError(
            "ONNX export requires 'onnx' and 'onnxruntime' packages. "
            "Install them with: pip install onnx onnxruntime"
        )


def _get_jit_fn(name: str, fallback_module: str) -> Any:
    """Resolve a TorchScript API from ``torch.jit`` with PyTorch 2.16+ fallback.

    PyTorch 2.16 removed ``trace``, ``script``, ``save``, ``load``, and
    ``optimize_for_inference`` from the top-level ``torch.jit`` namespace while
    keeping their implementations in internal submodules.
    """
    fn = getattr(torch.jit, name, None)
    if fn is not None:
        return fn

    mod = importlib.import_module(fallback_module)
    fn = getattr(mod, name, None)
    if fn is None:
        raise RuntimeError(
            f"torch.jit.{name} is not available in PyTorch {torch.__version__}."
        )
    return fn


def _onnx_supports_dynamo_arg() -> bool:
    """Return True when ``torch.onnx.export`` accepts a ``dynamo`` parameter."""
    try:
        sig = inspect.signature(torch.onnx.export)
    except (TypeError, ValueError):
        return False
    return "dynamo" in sig.parameters


def _onnx_uses_dynamo_default() -> bool:
    """Return True when ``torch.onnx.export`` defaults to the dynamo exporter and its deps are importable."""
    try:
        sig = inspect.signature(torch.onnx.export)
    except (TypeError, ValueError):
        return False
    dynamo_param = sig.parameters.get("dynamo")
    if not (
        dynamo_param is not None
        and dynamo_param.default is True
        and "dynamic_shapes" in sig.parameters
        and hasattr(torch, "export")
        and hasattr(torch.export, "Dim")
    ):
        return False
    try:
        import onnxscript  # noqa: F401
    except ImportError:
        return False
    return True


@contextlib.contextmanager
def _lightning_export_mode(model: nn.Module):
    """Context manager to temporarily make Lightning modules TorchScript-compatible.

    Temporarily replaces problematic properties with None during export.
    """
    # Check if it's a Lightning module
    is_lightning = any("LightningModule" in cls.__name__ for cls in type(model).__mro__)

    if not is_lightning:
        yield
        return

    # Temporarily replace trainer property
    original_trainer = type(model).trainer

    try:
        # Replace with a simple property that returns None
        type(model).trainer = property(lambda self: None)
        yield
    finally:
        # Restore original property
        type(model).trainer = original_trainer


def _unwrap_compiled(module: nn.Module) -> nn.Module:
    """Unwrap a ``torch.compile``-wrapped module if ``_orig_mod`` is present."""
    while getattr(module, "_orig_mod", None) is not None:
        module = module._orig_mod
    return module


def _flatten_tensors(output: Any) -> list[torch.Tensor] | None:
    """Recursively flatten nested tuples/lists of tensors, skipping ``None``.

    Returns ``None`` if *output* is not a tensor or contains an unsupported
    non-tensor element.
    """
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, (tuple, list)):
        flat: list[torch.Tensor] = []
        for item in output:
            if item is None:
                continue
            sub = _flatten_tensors(item)
            if sub is None:
                return None
            flat.extend(sub)
        return flat
    return None


class _ForwardWrapper(nn.Module):
    """Wrapper to export only the forward method, avoiding Lightning module issues.

    This wrapper creates a clean module containing only the essential components
    needed for inference (backbone and head), avoiding problematic attributes like
    metrics, logging configs, and other Lightning-specific state.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = _unwrap_compiled(model.backbone)
        self.head = _unwrap_compiled(model.head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


class _DetectionForwardWrapper(nn.Module):
    """Wrapper for ObjectDetector models (FCOS and YOLOX) that flattens list outputs.

    ONNX does not support nested list outputs, so this wrapper converts the
    (cls_outputs, reg_outputs[, centerness_outputs]) lists into flat named tensors.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = _unwrap_compiled(model.backbone)
        self.fpn = _unwrap_compiled(model.fpn)
        self.head = _unwrap_compiled(model.head)
        self.is_yolox = (
            getattr(model, "detection_arch", "fcos") == "yolox"
            or type(self.head).__name__ == "YOLOXHead"
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.backbone(x)
        fpn_features = self.fpn(features)
        if self.is_yolox:
            cls_outputs, reg_outputs = self.head(fpn_features)
            return (*cls_outputs, *reg_outputs)
        cls_outputs, reg_outputs, centerness_outputs = self.head(fpn_features)
        return (*cls_outputs, *reg_outputs, *centerness_outputs)


class _InstanceDetectionForwardWrapper(nn.Module):
    """Wrapper for instance segmentation models that flattens detection outputs.

    Exports the detection head only (mask head excluded), flattening
    (cls_outputs, reg_outputs, centerness_outputs) into named tensors.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = _unwrap_compiled(model.backbone)
        self.fpn = _unwrap_compiled(model.fpn)
        self.detection_head = _unwrap_compiled(model.detection_head)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.backbone(x)
        fpn_features = self.fpn(features)
        cls_outputs, reg_outputs, centerness_outputs = self.detection_head(fpn_features)
        return (*cls_outputs, *reg_outputs, *centerness_outputs)


class _YOLOXForwardWrapper(nn.Module):
    """Wrapper for YOLOX detection models that flattens list outputs to named tensors.

    Converts (cls_outputs, reg_outputs) lists into flat named tensors.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = _unwrap_compiled(model.backbone)
        self.neck = _unwrap_compiled(model.neck)
        self.head = _unwrap_compiled(model.head)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.backbone(x)
        pafpn_outputs = self.neck(features)
        cls_outputs, reg_outputs = self.head(pafpn_outputs)
        return (*cls_outputs, *reg_outputs)


def _get_detection_output_names(model: nn.Module) -> list[str]:
    """Get flattened output names for detection models."""
    model_class_name = type(model).__name__

    if model_class_name == "YOLOXDetector":
        num_levels = len(getattr(model, "strides", range(3)))
        return [
            f"{prefix}_l{i}"
            for prefix in ("cls", "reg")
            for i in range(num_levels)
        ]

    raw_head = getattr(model, "head", None)
    unwrapped_head = _unwrap_compiled(raw_head) if raw_head is not None else None
    is_yolox = getattr(model, "detection_arch", "fcos") == "yolox" or (
        unwrapped_head is not None and type(unwrapped_head).__name__ == "YOLOXHead"
    )
    num_levels = len(getattr(model, "strides", range(5)))
    prefixes = ("cls", "reg") if is_yolox else ("cls", "reg", "ctr")
    return [f"{prefix}_l{i}" for prefix in prefixes for i in range(num_levels)]


_EXPORT_METADATA_KEY = "autotimm_metadata"
_TORCHSCRIPT_METADATA_FILE = "autotimm_metadata.json"


def _to_json_safe(value: Any) -> Any:
    """Convert common Python/NumPy/Torch values into JSON-serializable objects."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    return str(value)


def _extract_export_metadata(model: nn.Module) -> dict[str, Any]:
    """Extract self-describing JSON-serializable metadata from a model.

    Collects fields when available: ``task_class``, ``backbone``,
    ``backbone_name``, ``model_name``, ``num_classes``, ``class_names``,
    ``image_size``, ``data_config`` (``mean``, ``std``, ``interpolation``,
    ``crop_pct``, ``input_size``), and ``autotimm_version``.
    """
    metadata: dict[str, Any] = {
        "task_class": type(model).__name__,
    }

    hparams = getattr(model, "hparams", None)
    hp: Mapping[str, Any] = hparams if isinstance(hparams, Mapping) else {}

    # Backbone / model identifiers (only string names, never nn.Module objects)
    for key in ("backbone", "backbone_name", "model_name"):
        val = hp.get(key)
        if val is None:
            attr_val = getattr(model, key, None)
            if isinstance(attr_val, str):
                val = attr_val
        elif not isinstance(val, str) and hasattr(val, "model_name"):
            val = getattr(val, "model_name", None)
        if isinstance(val, str) and val:
            metadata[key] = val

    # num_classes
    num_classes = getattr(model, "num_classes", None)
    if not (isinstance(num_classes, int) and not isinstance(num_classes, bool)):
        hp_nc = hp.get("num_classes")
        num_classes = (
            hp_nc if isinstance(hp_nc, int) and not isinstance(hp_nc, bool) else None
        )
    if num_classes is not None:
        metadata["num_classes"] = int(num_classes)

    # class_names
    class_names = getattr(model, "class_names", None)
    if class_names is None:
        class_names = hp.get("class_names")
    if isinstance(class_names, (list, tuple)) and len(class_names) > 0:
        metadata["class_names"] = [str(c) for c in class_names]

    # data_config (mean, std, interpolation, crop_pct, input_size)
    raw_data_config: Any = None
    get_dc = getattr(model, "get_data_config", None)
    if callable(get_dc):
        try:
            raw_data_config = get_dc()
        except Exception:
            raw_data_config = None
    if not isinstance(raw_data_config, Mapping) or not raw_data_config:
        raw_data_config = getattr(model, "_data_config", None)

    if isinstance(raw_data_config, Mapping) and raw_data_config:
        dc: dict[str, Any] = {}
        for k in ("mean", "std", "interpolation", "crop_pct", "input_size"):
            if k in raw_data_config and raw_data_config[k] is not None:
                dc[k] = _to_json_safe(raw_data_config[k])
        if dc:
            metadata["data_config"] = dc

    # image_size (direct attr/hparams, transform_config, or data_config input_size)
    img_size = getattr(model, "image_size", None)
    if img_size is None:
        img_size = hp.get("image_size")
    if img_size is None:
        tc = getattr(model, "_transform_config", None)
        if tc is not None:
            img_size = getattr(tc, "image_size", None)
    if img_size is None and "data_config" in metadata:
        input_size = metadata["data_config"].get("input_size")
        if isinstance(input_size, list) and len(input_size) == 3:
            h, w = input_size[1], input_size[2]
            img_size = int(h) if h == w else [int(h), int(w)]

    if isinstance(img_size, int) and not isinstance(img_size, bool):
        metadata["image_size"] = int(img_size)
    elif isinstance(img_size, (list, tuple)) and len(img_size) > 0:
        metadata["image_size"] = [_to_json_safe(v) for v in img_size]

    try:
        from autotimm import __version__ as autotimm_version
    except Exception:
        autotimm_version = "unknown"
    metadata["autotimm_version"] = str(autotimm_version)

    return metadata


def _jit_save_supports_extra_files(jit_save_fn: Any) -> bool:
    """Return True if *jit_save_fn* accepts an ``_extra_files`` keyword argument."""
    try:
        sig = inspect.signature(jit_save_fn)
    except (TypeError, ValueError):
        return False
    return "_extra_files" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _get_export_wrapper(model: nn.Module) -> nn.Module | None:
    """Get the appropriate forward wrapper for a model, or None for simple models."""
    model_class_name = type(model).__name__

    if model_class_name == "ObjectDetector":
        return _DetectionForwardWrapper(model)
    elif model_class_name == "InstanceSegmentor":
        return _InstanceDetectionForwardWrapper(model)
    elif model_class_name == "YOLOXDetector":
        return _YOLOXForwardWrapper(model)
    return None


def export_to_torchscript(
    model: nn.Module,
    save_path: str | Path,
    example_input: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    method: str = "trace",
    optimize: bool = True,
    wrap_model: bool = True,
) -> torch.jit.ScriptModule:
    """Export a PyTorch model to TorchScript format.

    TorchScript allows models to be serialized and run without Python dependencies,
    making them suitable for production deployment, mobile devices, and C++ environments.

    Args:
        model: The PyTorch model to export. Should be in eval mode.
        save_path: Path where the TorchScript model will be saved (.pt extension recommended).
        example_input: Example input tensor(s) for tracing. Required if method="trace".
            Should match the expected input shape and type for the model.
        method: Export method. Options:
            - "trace": Uses torch.jit.trace (recommended for most models, requires example_input)
            - "script": Uses torch.jit.script (works without example_input but may fail on dynamic code)
        optimize: If True (default), applies TorchScript optimizations for inference.
        wrap_model: If True (default), wraps PyTorch Lightning modules to avoid compatibility issues.

    Returns:
        The compiled TorchScript module.

    Raises:
        ValueError: If method="trace" but example_input is not provided.
        RuntimeError: If TorchScript compilation fails.

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.export import export_to_torchscript
        >>> import torch
        >>>
        >>> # Load trained model
        >>> model = ImageClassifier.load_from_checkpoint("model.ckpt")
        >>> model.eval()
        >>>
        >>> # Export with tracing (recommended)
        >>> example_input = torch.randn(1, 3, 224, 224)
        >>> scripted_model = export_to_torchscript(
        ...     model,
        ...     "model.pt",
        ...     example_input=example_input,
        ...     method="trace"
        ... )
        >>>
        >>> # Load and use the exported model
        >>> loaded_model = torch.jit.load("model.pt")
        >>> output = loaded_model(example_input)

    Note:
        - Models with torch.compile enabled should be exported after loading
        - Tracing is generally more reliable than scripting for complex models
        - The exported model is optimized for inference (forward pass only)
        - Training-specific features (optimizer, scheduler) are not included
    """
    save_path = Path(save_path)

    # Ensure model is in eval mode
    was_training = model.training
    model.eval()

    try:
        # Use context manager to make Lightning modules TorchScript-compatible
        with _lightning_export_mode(model):
            # Wrap the model if requested (default for Lightning modules)
            is_lightning = any(
                "LightningModule" in cls.__name__ for cls in type(model).__mro__
            )
            if wrap_model and is_lightning:
                detection_wrapper = _get_export_wrapper(model)
                if detection_wrapper is not None:
                    model_to_export = detection_wrapper
                else:
                    model_to_export = _ForwardWrapper(model)
            else:
                model_to_export = model

            if method == "trace":
                if example_input is None:
                    raise ValueError(
                        "example_input is required when method='trace'. "
                        "Provide a sample input tensor with the expected shape."
                    )

                jit_trace = _get_jit_fn("trace", "torch.jit._trace")
                with torch.inference_mode():
                    scripted_model = jit_trace(model_to_export, example_input)

            elif method == "script":
                # Note: scripting is less reliable for complex models
                jit_script = _get_jit_fn("script", "torch.jit._script")
                scripted_model = jit_script(model_to_export)

            else:
                raise ValueError(f"Unknown method: {method}. Use 'trace' or 'script'.")

        # Save the model before optimization (optimize_for_inference can produce
        # frozen modules that fail to deserialize with torch.jit.load)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        jit_save = _get_jit_fn("save", "torch.jit._serialization")
        metadata = _extract_export_metadata(model)
        if metadata and _jit_save_supports_extra_files(jit_save):
            jit_save(
                scripted_model,
                str(save_path),
                _extra_files={_TORCHSCRIPT_METADATA_FILE: json.dumps(metadata)},
            )
        else:
            jit_save(scripted_model, str(save_path))

        # Optimize for inference (in-memory only)
        if optimize:
            try:
                jit_optimize = _get_jit_fn(
                    "optimize_for_inference", "torch.jit._freeze"
                )
                scripted_model = jit_optimize(scripted_model)
            except RuntimeError as e:
                warnings.warn(
                    f"torch.jit.optimize_for_inference failed: {e}. "
                    "Falling back to non-optimized model. "
                    "Set optimize=False to suppress this warning.",
                    stacklevel=2,
                )

        logger.success(f"Model exported to TorchScript: {save_path}")
        return scripted_model

    except Exception as e:
        raise RuntimeError(
            f"Failed to export model to TorchScript: {e}\n"
            f"Try using method='trace' with a valid example_input, "
            f"or ensure your model is compatible with TorchScript."
        ) from e

    finally:
        # Restore training mode
        if was_training:
            model.train()


def load_torchscript(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> torch.jit.ScriptModule:
    """Load a TorchScript model.

    Args:
        path: Path to the TorchScript model file (.pt).
        device: Device to load the model on ("cpu", "cuda", etc.).

    Returns:
        The loaded TorchScript module ready for inference.

    Example:
        >>> from autotimm.export import load_torchscript
        >>> import torch
        >>>
        >>> # Load model
        >>> model = load_torchscript("model.pt", device="cuda")
        >>>
        >>> # Run inference
        >>> with torch.no_grad():
        ...     output = model(torch.randn(1, 3, 224, 224).cuda())
    """
    jit_load = _get_jit_fn("load", "torch.jit._serialization")
    model = jit_load(str(path), map_location=device)
    model.eval()
    return model


def export_checkpoint_to_torchscript(
    checkpoint_path: str | Path,
    save_path: str | Path,
    model_class: type[nn.Module],
    example_input: torch.Tensor | tuple[torch.Tensor, ...],
    method: str = "trace",
    load_kwargs: dict[str, Any] | None = None,
    **export_kwargs: Any,
) -> torch.jit.ScriptModule:
    """Export a Lightning checkpoint directly to TorchScript.

    Convenience function that loads a checkpoint and exports it in one step.

    Args:
        checkpoint_path: Path to the PyTorch Lightning checkpoint (.ckpt).
        save_path: Path where the TorchScript model will be saved (.pt).
        model_class: The AutoTimm model class (e.g., ImageClassifier, ObjectDetector).
        example_input: Example input tensor(s) for tracing.
        method: Export method ("trace" or "script").
        load_kwargs: Additional kwargs to pass to model_class.load_from_checkpoint().
        **export_kwargs: Additional kwargs to pass to export_to_torchscript().

    Returns:
        The compiled TorchScript module.

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.export import export_checkpoint_to_torchscript
        >>> import torch
        >>>
        >>> # Export checkpoint to TorchScript
        >>> scripted_model = export_checkpoint_to_torchscript(
        ...     checkpoint_path="model.ckpt",
        ...     save_path="model.pt",
        ...     model_class=ImageClassifier,
        ...     example_input=torch.randn(1, 3, 224, 224),
        ... )
    """
    load_kwargs = load_kwargs or {}

    # Load the checkpoint on CPU to avoid device mismatches during tracing
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    model = model_class.load_from_checkpoint(
        str(checkpoint_path), map_location="cpu", **load_kwargs
    )

    # Export to TorchScript
    return export_to_torchscript(
        model=model,
        save_path=save_path,
        example_input=example_input,
        method=method,
        **export_kwargs,
    )


def validate_torchscript_export(
    original_model: nn.Module,
    scripted_model: torch.jit.ScriptModule,
    example_input: torch.Tensor | tuple[torch.Tensor, ...],
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> bool:
    """Validate that TorchScript export produces identical outputs to the original model.

    Args:
        original_model: The original PyTorch model.
        scripted_model: The exported TorchScript model.
        example_input: Input tensor(s) to test with.
        rtol: Relative tolerance for comparison.
        atol: Absolute tolerance for comparison.

    Returns:
        True if outputs match within tolerance, False otherwise.

    Example:
        >>> from autotimm.export import export_to_torchscript, validate_torchscript_export
        >>> import torch
        >>>
        >>> example_input = torch.randn(1, 3, 224, 224)
        >>> scripted = export_to_torchscript(model, "model.pt", example_input)
        >>>
        >>> # Validate export
        >>> is_valid = validate_torchscript_export(model, scripted, example_input)
        >>> print(f"Export valid: {is_valid}")
    """
    original_model.eval()
    scripted_model.eval()

    with torch.inference_mode():
        if isinstance(example_input, tuple):
            original_output = original_model(*example_input)
            scripted_output = scripted_model(*example_input)
        else:
            original_output = original_model(example_input)
            scripted_output = scripted_model(example_input)

    flat_original = _flatten_tensors(original_output)
    flat_scripted = _flatten_tensors(scripted_output)
    if flat_original is None or flat_scripted is None:
        warnings.warn(
            f"Cannot validate output type: {type(original_output)}. "
            "Manual validation recommended.",
            stacklevel=2,
        )
        return False

    if len(flat_original) != len(flat_scripted):
        return False
    return all(
        o.shape == s.shape
        and torch.allclose(o.detach().cpu(), s.detach().cpu(), rtol=rtol, atol=atol)
        for o, s in zip(flat_original, flat_scripted)
    )


def export_to_onnx(
    model: nn.Module,
    save_path: str | Path,
    example_input: torch.Tensor,
    opset_version: int = 17,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    wrap_model: bool = True,
    simplify: bool = False,
) -> str:
    """Export a PyTorch model to ONNX format.

    ONNX enables deployment to ONNX Runtime, TensorRT, OpenVINO, CoreML, and
    other inference engines across platforms.

    Args:
        model: The PyTorch model to export.
        save_path: Path where the ONNX model will be saved (.onnx extension recommended).
        example_input: Example input tensor for tracing. Required for ONNX export.
        opset_version: ONNX opset version. Default is 17.
        dynamic_axes: Dynamic axes specification. If None, batch dimension is made dynamic.
        input_names: Names for input tensors. Defaults to ["input"].
        output_names: Names for output tensors. Defaults to ["output"] for simple models,
            or per-level names for detection models.
        wrap_model: If True (default), wraps PyTorch Lightning modules to avoid
            compatibility issues.
        simplify: If True, simplifies the ONNX graph using onnxsim (requires
            onnx-simplifier package). Default is False.

    Returns:
        The save path as a string.

    Raises:
        ImportError: If onnx or onnxruntime packages are not installed.
        ValueError: If example_input is not provided.
        RuntimeError: If ONNX export fails.

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.export import export_to_onnx
        >>> import torch
        >>>
        >>> model = ImageClassifier(backbone="resnet18", num_classes=10)
        >>> model.eval()
        >>> example_input = torch.randn(1, 3, 224, 224)
        >>> export_to_onnx(model, "model.onnx", example_input)
    """
    _check_onnx_deps()
    save_path = Path(save_path)

    if input_names is None:
        input_names = ["input"]

    # Determine wrapper and output names for detection models
    is_lightning = any("LightningModule" in cls.__name__ for cls in type(model).__mro__)
    detection_wrapper = (
        _get_export_wrapper(model) if wrap_model and is_lightning else None
    )

    if output_names is None:
        if detection_wrapper is not None:
            output_names = _get_detection_output_names(model)
        else:
            output_names = ["output"]

    use_dynamo_shapes = dynamic_axes is None and _onnx_uses_dynamo_default()

    # Auto-generate dynamic_axes for batch dimension on legacy torch.onnx.export
    if dynamic_axes is None and not use_dynamo_shapes:
        dynamic_axes = {name: {0: "batch_size"} for name in input_names}
        for name in output_names:
            dynamic_axes[name] = {0: "batch_size"}

    # Ensure model is in eval mode
    was_training = model.training
    model.eval()

    try:
        if example_input is None:
            raise ValueError(
                "example_input is required for ONNX export. "
                "Provide a sample input tensor with the expected shape."
            )

        with _lightning_export_mode(model):
            if detection_wrapper is not None:
                model_to_export = detection_wrapper
            elif wrap_model and is_lightning:
                model_to_export = _ForwardWrapper(model)
            else:
                model_to_export = model

            model_to_export.eval()

            save_path.parent.mkdir(parents=True, exist_ok=True)

            if use_dynamo_shapes:
                batch_dim = torch.export.Dim("batch_size")
                if isinstance(example_input, (tuple, list)):
                    export_args = tuple(example_input)
                    dynamic_shapes = tuple({0: batch_dim} for _ in export_args)
                else:
                    export_args = (example_input,)
                    dynamic_shapes = ({0: batch_dim},)

                torch.onnx.export(
                    model_to_export,
                    export_args,
                    str(save_path),
                    opset_version=opset_version,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_shapes=dynamic_shapes,
                )
            else:
                legacy_kwargs: dict[str, Any] = {}
                if _onnx_supports_dynamo_arg():
                    legacy_kwargs["dynamo"] = False
                torch.onnx.export(
                    model_to_export,
                    example_input,
                    str(save_path),
                    opset_version=opset_version,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    **legacy_kwargs,
                )

        # Optional simplification
        if simplify:
            if not HAS_ONNXSIM:
                warnings.warn(
                    "onnx-simplifier not installed. Skipping simplification. "
                    "Install with: pip install onnx-simplifier",
                    stacklevel=2,
                )
            else:
                onnx_model = onnx.load(str(save_path))
                simplified, check = onnxsim.simplify(onnx_model)
                if check:
                    onnx.save(simplified, str(save_path))
                else:
                    warnings.warn(
                        "ONNX simplification could not be validated. "
                        "Using original model.",
                        stacklevel=2,
                    )

        # Embed self-describing AutoTimm metadata into ONNX metadata_props
        metadata = _extract_export_metadata(model)
        if HAS_ONNX and metadata and save_path.is_file():
            onnx_model = onnx.load(str(save_path))
            meta_json = json.dumps(metadata)
            existing_prop = next(
                (
                    p
                    for p in onnx_model.metadata_props
                    if p.key == _EXPORT_METADATA_KEY
                ),
                None,
            )
            if existing_prop is not None:
                existing_prop.value = meta_json
            else:
                prop = onnx_model.metadata_props.add()
                prop.key = _EXPORT_METADATA_KEY
                prop.value = meta_json
            onnx.save(onnx_model, str(save_path))

        file_size_mb = save_path.stat().st_size / (1024 * 1024)
        logger.success(f"Model exported to ONNX: {save_path} ({file_size_mb:.1f} MB)")
        return str(save_path)

    except Exception as e:
        raise RuntimeError(
            f"Failed to export model to ONNX: {e}\n"
            f"Ensure your model is compatible with ONNX export "
            f"(opset_version={opset_version})."
        ) from e

    finally:
        if was_training:
            model.train()


def load_onnx(
    path: str | Path,
    providers: list[str] | None = None,
) -> Any:
    """Load an ONNX model and create an inference session.

    Args:
        path: Path to the ONNX model file (.onnx).
        providers: ONNX Runtime execution providers. Defaults to ["CPUExecutionProvider"].

    Returns:
        An onnxruntime.InferenceSession ready for inference.

    Example:
        >>> from autotimm.export import load_onnx
        >>> import numpy as np
        >>>
        >>> session = load_onnx("model.onnx")
        >>> input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
        >>> outputs = session.run(None, {"input": input_data})
    """
    _check_onnx_deps()

    if providers is None:
        providers = ["CPUExecutionProvider"]

    # Validate the model
    onnx_model = onnx.load(str(path))
    onnx.checker.check_model(onnx_model)

    return ort.InferenceSession(str(path), providers=providers)


def validate_onnx_export(
    original_model: nn.Module,
    onnx_path: str | Path,
    example_input: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> bool:
    """Validate that ONNX export produces outputs matching the original model.

    Args:
        original_model: The original PyTorch model.
        onnx_path: Path to the exported ONNX model.
        example_input: Input tensor to test with.
        rtol: Relative tolerance for comparison.
        atol: Absolute tolerance for comparison.

    Returns:
        True if outputs match within tolerance, False otherwise.

    Example:
        >>> from autotimm.export import export_to_onnx, validate_onnx_export
        >>> import torch
        >>>
        >>> example_input = torch.randn(1, 3, 224, 224)
        >>> export_to_onnx(model, "model.onnx", example_input)
        >>> is_valid = validate_onnx_export(model, "model.onnx", example_input)
    """
    _check_onnx_deps()

    original_model.eval()

    # Get PyTorch output
    with torch.inference_mode():
        if isinstance(example_input, tuple):
            original_output = original_model(*example_input)
        else:
            original_output = original_model(example_input)

    # Get ONNX output
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if isinstance(example_input, tuple):
        ort_inputs = {
            inp.name: t.detach().cpu().numpy()
            for inp, t in zip(session.get_inputs(), example_input)
        }
    else:
        input_name = session.get_inputs()[0].name
        ort_inputs = {input_name: example_input.detach().cpu().numpy()}
    onnx_outputs = session.run(None, ort_inputs)

    # Compare outputs
    flat_original = _flatten_tensors(original_output)
    if flat_original is None:
        warnings.warn(
            f"Cannot validate output type: {type(original_output)}. "
            "Manual validation recommended.",
            stacklevel=2,
        )
        return False

    if len(flat_original) != len(onnx_outputs):
        return False
    for o, s in zip(flat_original, onnx_outputs):
        o_np = o.detach().cpu().numpy()
        if o_np.shape != s.shape or not np.allclose(o_np, s, rtol=rtol, atol=atol):
            return False
    return True


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    save_path: str | Path,
    model_class: type[nn.Module],
    example_input: torch.Tensor,
    opset_version: int = 17,
    load_kwargs: dict[str, Any] | None = None,
    **export_kwargs: Any,
) -> str:
    """Export a Lightning checkpoint directly to ONNX.

    Convenience function that loads a checkpoint and exports it in one step.

    Args:
        checkpoint_path: Path to the PyTorch Lightning checkpoint (.ckpt).
        save_path: Path where the ONNX model will be saved (.onnx).
        model_class: The AutoTimm model class (e.g., ImageClassifier, ObjectDetector).
        example_input: Example input tensor for export.
        opset_version: ONNX opset version. Default is 17.
        load_kwargs: Additional kwargs to pass to model_class.load_from_checkpoint().
        **export_kwargs: Additional kwargs to pass to export_to_onnx().

    Returns:
        The save path as a string.

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.export import export_checkpoint_to_onnx
        >>> import torch
        >>>
        >>> path = export_checkpoint_to_onnx(
        ...     checkpoint_path="model.ckpt",
        ...     save_path="model.onnx",
        ...     model_class=ImageClassifier,
        ...     example_input=torch.randn(1, 3, 224, 224),
        ... )
    """
    _check_onnx_deps()
    load_kwargs = load_kwargs or {}

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    model = model_class.load_from_checkpoint(
        str(checkpoint_path), map_location="cpu", **load_kwargs
    )

    return export_to_onnx(
        model=model,
        save_path=save_path,
        example_input=example_input,
        opset_version=opset_version,
        **export_kwargs,
    )


def load_export_metadata(path: str | Path) -> dict[str, Any]:
    """Load embedded AutoTimm metadata from an exported ONNX or TorchScript file.

    Args:
        path: Path to an exported ``.onnx`` or TorchScript (``.pt``/``.ts``) file.

    Returns:
        Dictionary of embedded metadata, or ``{}`` if no AutoTimm metadata is
        present in the file.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ImportError: If reading an ``.onnx`` file without ``onnx`` installed.
    """
    export_path = Path(path)
    if not export_path.is_file():
        raise FileNotFoundError(f"Export file not found: {export_path}")

    suffix = export_path.suffix.lower()
    if suffix == ".onnx":
        _check_onnx_deps()
        onnx_model = onnx.load(str(export_path))
        for prop in onnx_model.metadata_props:
            if prop.key == _EXPORT_METADATA_KEY and prop.value:
                parsed = json.loads(prop.value)
                return parsed if isinstance(parsed, dict) else {}
        return {}

    jit_load = _get_jit_fn("load", "torch.jit._serialization")
    extra_files: dict[str, Any] = {_TORCHSCRIPT_METADATA_FILE: ""}
    jit_load(str(export_path), map_location="cpu", _extra_files=extra_files)
    raw = extra_files.get(_TORCHSCRIPT_METADATA_FILE)
    if not raw:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


__all__ = [
    "export_checkpoint_to_onnx",
    "export_checkpoint_to_torchscript",
    "export_to_onnx",
    "export_to_torchscript",
    "load_export_metadata",
    "load_onnx",
    "load_torchscript",
    "validate_onnx_export",
    "validate_torchscript_export",
]
