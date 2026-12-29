"""Shared image, numpy, and tensor conversion utilities for interpretation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _ensure_rgb_channels(arr: np.ndarray) -> np.ndarray:
    """Ensure a 2D or 3D image array has shape ``(H, W, 3)``."""
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def to_rgb_uint8_numpy(
    image: str | Path | Image.Image | np.ndarray,
) -> np.ndarray:
    """Convert a path, PIL Image, or numpy array to a ``uint8`` RGB ``(H, W, 3)`` array.

    Floating-point arrays in ``[0, 1]`` are scaled by 255; other numeric arrays
    are clipped to ``[0, 255]`` and cast to ``uint8``. Grayscale and RGBA inputs
    are converted to 3-channel RGB.
    """
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as pil_img:
            return np.array(pil_img.convert("RGB"))

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        return np.array(rgb)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.size == 0:
            arr = arr.astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            if float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return _ensure_rgb_channels(arr)

    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def to_rgb_pil(
    image: str | Path | Image.Image | np.ndarray | torch.Tensor,
) -> Image.Image:
    """Convert a path, PIL Image, numpy array, or tensor to an RGB ``PIL.Image``."""
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as pil_img:
            return pil_img.convert("RGB")

    if isinstance(image, Image.Image):
        return image.convert("RGB") if image.mode != "RGB" else image

    if isinstance(image, np.ndarray):
        return Image.fromarray(to_rgb_uint8_numpy(image))

    if isinstance(image, torch.Tensor):
        return Image.fromarray(to_display_rgb_uint8(image))

    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def to_display_rgb_uint8(
    image: str | Path | Image.Image | np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Convert a path, PIL Image, numpy array, or 3D/4D tensor to a ``uint8`` HWC RGB array.

    Unlike :func:`to_rgb_uint8_numpy`, this helper also accepts normalized
    tensors/arrays (e.g., ImageNet mean/std normalized floats with negative
    values or values in ``(1, 10]``) and min-max stretches them to ``[0, 255]``
    for clean visualization.
    """
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as pil_img:
            return np.array(pil_img.convert("RGB"))

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        return np.array(rgb)

    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        arr = tensor.numpy()
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
            arr = arr.transpose(1, 2, 0)
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    if arr.size == 0:
        arr = arr.astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr_min = float(arr.min())
        arr_max = float(arr.max())
        if arr_min < 0.0 or (arr_max > 1.0 and arr_max <= 10.0):
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            else:
                arr = np.zeros_like(arr)
        elif arr_max <= 1.0:
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return _ensure_rgb_channels(arr)


__all__ = [
    "to_display_rgb_uint8",
    "to_rgb_pil",
    "to_rgb_uint8_numpy",
]
