"""Canonical image conversion helpers shared across AutoTimm.

Provides consistent conversion between PIL images, NumPy arrays (uint8,
float32/float64 in ``[0, 1]`` or ``[0, 255]``, grayscale, RGBA), and PyTorch
tensors (3D CHW, 4D BCHW, normalized or unnormalized, GPU/grad-attached) into
standard RGB ``PIL.Image`` or contiguous ``(H, W, 3)`` ``uint8`` NumPy arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ImageInput = Image.Image | np.ndarray | torch.Tensor | str | Path


def _array_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert a NumPy image array to ``uint8`` in ``[0, 255]``.

    Handles:
    - ``uint8`` arrays (returned as-is)
    - ``bool`` arrays (mapped to ``{0, 255}``)
    - integer arrays (clipped to ``[0, 255]``)
    - float arrays in ``[0, 1]`` (scaled by 255)
    - float arrays in ``[0, 255]`` (rounded and clipped to ``[0, 255]``)
    - normalized float arrays with negative values or values > 255 (min-max
      rescaled into ``[0, 255]``)
    """
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size == 0:
            return arr.astype(np.uint8)
        arr_f = np.nan_to_num(
            arr.astype(np.float32, copy=False),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        lo = float(arr_f.min())
        hi = float(arr_f.max())
        if lo < 0.0 or hi > 255.0:
            if hi > lo:
                arr_f = (arr_f - lo) / (hi - lo)
            else:
                arr_f = np.zeros_like(arr_f)
            return np.rint(np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        if hi <= 1.0:
            return np.rint(np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.rint(np.clip(arr_f, 0.0, 255.0)).astype(np.uint8)

    raise TypeError(f"Unsupported image array dtype: {arr.dtype}")


def _ensure_rgb_channels(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D/3D HWC array to contiguous 3-channel RGB ``(H, W, 3)``."""
    if arr.ndim == 2:
        return np.ascontiguousarray(np.stack([arr, arr, arr], axis=-1))
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            return np.ascontiguousarray(np.repeat(arr, 3, axis=-1))
        if channels == 3:
            return np.ascontiguousarray(arr)
        if channels == 4:
            return np.ascontiguousarray(arr[:, :, :3])
    raise ValueError(
        f"Expected 2D grayscale or 3D image with 1, 3, or 4 channels, "
        f"got shape {arr.shape}."
    )


def tensor_to_numpy_image(
    tensor: torch.Tensor,
    *,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert a PyTorch image tensor to a contiguous ``(H, W, 3)`` ``uint8`` NumPy array.

    Supports:
    - 4D batched tensors ``(B, C, H, W)`` or ``(B, H, W, C)`` (uses the first item)
    - 3D tensors ``(C, H, W)`` or ``(H, W, C)`` with 1, 3, or 4 channels
    - 2D grayscale tensors ``(H, W)``
    - Tensors on any device or with ``requires_grad=True`` (detached and moved to CPU)
    - ``float16``/``bfloat16``/``float32``/``float64`` in ``[0, 1]``, ``[0, 255]``,
      or normalized ranges (e.g. ImageNet normalization)

    Args:
        tensor: Input PyTorch tensor.
        mean: Optional per-channel normalization mean to undo before scaling
            (e.g. ``(0.485, 0.456, 0.406)``).
        std: Optional per-channel normalization std to undo before scaling
            (e.g. ``(0.229, 0.224, 0.225)``).

    Returns:
        Contiguous ``uint8`` NumPy array of shape ``(H, W, 3)`` in RGB order.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a torch.Tensor, got {type(tensor).__name__}.")

    t = tensor.detach().cpu()

    if t.ndim == 4:
        if t.shape[0] == 0:
            raise ValueError(
                "Cannot convert empty 4D batch tensor (batch size 0) to image."
            )
        t = t[0]

    if t.ndim == 3:
        # Standard PyTorch layout is CHW when dim 0 is a valid channel count,
        # unless the tensor is clearly HWC (e.g. (H, W, 3) where H != W and H == 4).
        if t.shape[0] in (1, 3, 4) and (
            t.shape[2] not in (1, 3, 4) or t.shape[1] == t.shape[2]
        ):
            t = t.permute(1, 2, 0)
        elif t.shape[2] in (1, 3, 4):
            pass
        else:
            raise ValueError(
                f"Expected 3D image tensor with 1, 3, or 4 channels, "
                f"got shape {tuple(tensor.shape)}."
            )
    elif t.ndim != 2:
        raise ValueError(
            f"Expected 2D, 3D, or 4D image tensor, got {t.ndim}D tensor "
            f"with shape {tuple(tensor.shape)}."
        )

    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.to(torch.float32)

    arr = t.numpy()

    if mean is not None or std is not None:
        arr_f = arr.astype(np.float32, copy=True)
        if std is not None:
            arr_f = arr_f * np.asarray(std, dtype=np.float32)
        if mean is not None:
            arr_f = arr_f + np.asarray(mean, dtype=np.float32)
        arr_u8 = np.rint(np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        arr_u8 = _array_to_uint8(arr)

    return _ensure_rgb_channels(arr_u8)


def to_rgb_uint8_numpy(image: ImageInput) -> np.ndarray:
    """Convert any supported image representation to an RGB ``uint8`` NumPy array.

    Handles:
    - File path (``str`` or ``Path``)
    - ``PIL.Image.Image`` (any mode: RGB, RGBA, L, LA, P, CMYK, etc.)
    - ``torch.Tensor`` (2D/3D/4D, CHW/HWC, GPU/grad-attached, normalized or unnormalized)
    - ``np.ndarray`` (2D/3D/4D, HWC/CHW, uint8, int, float32/float64 in ``[0, 1]``
      or ``[0, 255]`` or normalized, grayscale, RGBA)

    Args:
        image: Input image.

    Returns:
        Contiguous ``uint8`` NumPy array of shape ``(H, W, 3)`` in RGB order.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return np.ascontiguousarray(pil_img.convert("RGB"), dtype=np.uint8)

    if isinstance(image, Image.Image):
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    if isinstance(image, torch.Tensor):
        return tensor_to_numpy_image(image)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 4:
            if arr.shape[0] == 0:
                raise ValueError(
                    "Cannot convert empty 4D batch array (batch size 0) to image."
                )
            arr = arr[0]

        if (
            arr.ndim == 3
            and arr.shape[0] in (1, 3, 4)
            and arr.shape[2] not in (1, 3, 4)
        ):
            arr = np.transpose(arr, (1, 2, 0))

        arr_u8 = _array_to_uint8(arr)
        return _ensure_rgb_channels(arr_u8)

    raise TypeError(
        f"Expected PIL.Image, numpy.ndarray, torch.Tensor, or path, "
        f"got {type(image).__name__}."
    )


def to_rgb_pil(image: ImageInput) -> Image.Image:
    """Convert any supported image representation to an RGB ``PIL.Image.Image``.

    Args:
        image: Input image (path, ``PIL.Image``, ``np.ndarray``, or ``torch.Tensor``).

    Returns:
        ``PIL.Image.Image`` in ``"RGB"`` mode.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return pil_img.convert("RGB")

    if isinstance(image, Image.Image):
        return image if image.mode == "RGB" else image.convert("RGB")

    if isinstance(image, (np.ndarray, torch.Tensor)):
        return Image.fromarray(to_rgb_uint8_numpy(image), mode="RGB")

    raise TypeError(
        f"Expected PIL.Image, numpy.ndarray, torch.Tensor, or path, "
        f"got {type(image).__name__}."
    )


__all__ = [
    "tensor_to_numpy_image",
    "to_rgb_pil",
    "to_rgb_uint8_numpy",
]
