"""Base interpreter class for all interpretation methods."""

from abc import ABC, abstractmethod

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch import nn


class BaseInterpreter(ABC):
    """
    Base class for all interpretation methods.

    This class provides common functionality for model interpretation including:
    - Hook registration for capturing activations and gradients
    - Layer resolution (by name or auto-detection)
    - Image preprocessing
    - Cleanup utilities

    Args:
        model: PyTorch model to interpret
        target_layer: Layer to use for interpretation. Can be:
            - None: Auto-detect best layer
            - str: Layer name (e.g., "backbone.layer4")
            - nn.Module: Direct layer reference
        use_cuda: Whether to use CUDA if available

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.interpretation import GradCAM
        >>> model = ImageClassifier(backbone="resnet18", num_classes=10)
        >>> explainer = GradCAM(model, target_layer="backbone.layer4")
        >>> heatmap = explainer(image, target_class=5)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: str | nn.Module | None = None,
        use_cuda: bool = True,
        device: torch.device | str | None = None,
        *,
        _preserve_model_state: bool = False,
    ):
        self.model = model
        if not _preserve_model_state:
            self.model.eval()

        # Set device
        if device is not None:
            self.device = torch.device(device)
        elif _preserve_model_state:
            model_device = getattr(model, "device", None)
            if isinstance(model_device, torch.device):
                self.device = model_device
            else:
                try:
                    self.device = next(model.parameters()).device
                except StopIteration:
                    self.device = torch.device("cpu")
        else:
            self.device = torch.device(
                "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
            )

        if not _preserve_model_state:
            self.model.to(self.device)
            # Unwrap torch.compile'd modules so hooks and gradients work correctly
            self._unwrap_compiled_modules()

        # Resolve target layer
        self.target_layer = self._resolve_target_layer(target_layer)

        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        self._hooks = []

    def _unwrap_compiled_modules(self):
        """Replace any torch.compile'd model or submodules with their originals.

        Compiled modules may not propagate gradients to non-parameter leaf
        tensors and may not fire forward/backward hooks correctly.
        """
        orig_top = getattr(self.model, "_orig_mod", None)
        if isinstance(orig_top, nn.Module):
            self.model = orig_top

        def _unwrap_recursive(parent: nn.Module, visited: set[int]) -> None:
            parent_id = id(parent)
            if parent_id in visited:
                return
            visited.add(parent_id)
            for name, child in list(parent.named_children()):
                orig = getattr(child, "_orig_mod", None)
                if isinstance(orig, nn.Module):
                    setattr(parent, name, orig)
                    child = orig
                _unwrap_recursive(child, visited)

        _unwrap_recursive(self.model, set())

    def _resolve_target_layer(self, target_layer: str | nn.Module | None) -> nn.Module:
        """
        Resolve target layer from string, module, or auto-detect.

        Args:
            target_layer: Layer specification

        Returns:
            Resolved layer module
        """
        if target_layer is None:
            return self._auto_detect_target_layer()
        elif isinstance(target_layer, str):
            return self._get_layer_by_name(target_layer)
        else:
            return target_layer

    def _auto_detect_target_layer(self) -> nn.Module:
        """
        Auto-detect best layer for visualization.

        Finds the last convolutional layer in the model, which typically
        provides the best visualization quality.

        Returns:
            Last convolutional layer

        Raises:
            ValueError: If no convolutional layer is found
        """
        target_layer = None

        # Search for last Conv2d layer
        for _, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                target_layer = module

        if target_layer is None:
            raise ValueError(
                "Could not auto-detect target layer. "
                "Please specify target_layer explicitly."
            )

        return target_layer

    def _get_layer_by_name(self, name: str) -> nn.Module:
        """
        Get layer by name from model.

        Args:
            name: Layer name (e.g., "backbone.layer4")

        Returns:
            Layer module

        Raises:
            AttributeError: If layer name is invalid
        """
        parts = name.split(".")
        module = self.model

        try:
            for part in parts:
                module = getattr(module, part)
        except AttributeError as exc:
            raise AttributeError(
                f"Layer '{name}' not found in model. "
                f"Available layers: {list(dict(self.model.named_modules()).keys())}"
            ) from exc

        return module

    def _register_hooks(self):
        """Register forward hook and tensor grad hook to capture activations and gradients."""
        self.activations = None
        self.gradients = None

        def save_grad(grad):
            self.gradients = grad.detach()

        def forward_hook(module, input, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            self.activations = tensor.detach()
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                tensor.register_hook(save_grad)

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))

    def _remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def _preprocess_image(
        self, image: Image.Image | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """
        Preprocess image to tensor format suitable for model.

        Uses the model's own ``preprocess()`` method when available (from
        ``PreprocessingMixin``) so that resizing and normalization match
        training exactly.  Falls back to resolving the backbone data config
        from timm, and finally to ImageNet defaults.

        Args:
            image: Input image as PIL Image, numpy array, or tensor

        Returns:
            Preprocessed tensor with shape (1, C, H, W)
        """
        # Convert to PIL Image if numpy array
        if isinstance(image, np.ndarray):
            if image.dtype in [np.float32, np.float64]:
                if image.max() <= 1.0 and image.min() >= 0.0:
                    image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
                else:
                    image = np.clip(image, 0, 255).astype(np.uint8)
            image = Image.fromarray(image)

        # If already a tensor, detach & clone so caller tensors are never mutated
        if isinstance(image, torch.Tensor):
            tensor = image.detach().clone()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            return tensor.to(self.device)

        # 1. Try model.preprocess() — uses backbone-specific transforms
        if hasattr(self.model, "preprocess"):
            try:
                tensor = self.model.preprocess(image)
                return tensor.to(self.device)
            except Exception:
                pass

        # Ensure RGB PIL image for 3-channel normalization fallbacks
        if isinstance(image, Image.Image) and image.mode != "RGB":
            image = image.convert("RGB")

        # 2. Try building transforms from the model's backbone data config
        try:
            from autotimm.data.timm_transforms import resolve_backbone_data_config

            backbone_name = ""
            if hasattr(self.model, "hparams"):
                backbone_name = str(
                    getattr(self.model.hparams, "backbone", "")
                    or getattr(self.model.hparams, "backbone_name", "")
                )
            if backbone_name:
                cfg = resolve_backbone_data_config(backbone_name)
                mean = cfg.get("mean", (0.485, 0.456, 0.406))
                std = cfg.get("std", (0.229, 0.224, 0.225))
                input_size = cfg.get("input_size", (3, 224, 224))
                crop_pct = cfg.get("crop_pct", 0.875)
                img_size = input_size[-1]
                resize_size = int(img_size / crop_pct)

                transform = T.Compose(
                    [
                        T.Resize(
                            resize_size, interpolation=T.InterpolationMode.BICUBIC
                        ),
                        T.CenterCrop(img_size),
                        T.ToTensor(),
                        T.Normalize(mean=mean, std=std),
                    ]
                )
                tensor = transform(image).unsqueeze(0)
                return tensor.to(self.device)
        except Exception:
            pass

        # 3. Fallback: ImageNet defaults
        transform = T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        tensor = transform(image).unsqueeze(0)
        return tensor.to(self.device)

    @abstractmethod
    def explain(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate explanation for input image.

        Args:
            image: Input image
            target_class: Target class to explain (None = predicted class)
            **kwargs: Additional method-specific arguments

        Returns:
            Heatmap as numpy array in [0, 1]
        """

    def __call__(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Convenience method for explain()."""
        return self.explain(image, target_class, **kwargs)

    def get_target_layer_name(self) -> str:
        """
        Get the name of the current target layer.

        Returns:
            Layer name string
        """
        for name, module in self.model.named_modules():
            if module is self.target_layer:
                return name
        return "unknown"

    def set_target_layer(self, target_layer: str | nn.Module):
        """
        Change the target layer for interpretation.

        Args:
            target_layer: New target layer (name or module)
        """
        self._remove_hooks()  # Remove old hooks
        self.target_layer = self._resolve_target_layer(target_layer)

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Remove hooks when exiting context manager."""
        self._remove_hooks()
        return False

    def __del__(self):
        """Cleanup hooks on deletion."""
        if hasattr(self, "_hooks"):
            self._remove_hooks()

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"{self.__class__.__name__}("
            f"model={self.model.__class__.__name__}, "
            f"target_layer={self.get_target_layer_name()}, "
            f"device={self.device})"
        )
