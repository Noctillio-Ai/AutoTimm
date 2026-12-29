"""Shared image loading and size validation helpers for AutoTimm datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

VALID_IMAGE_BACKENDS: tuple[str, ...] = ("auto", "pil", "opencv")
ImageBackend = Literal["auto", "pil", "opencv"]
ImageSize = int | tuple[int, int]


def validate_image_backend(image_backend: str) -> str:
    """Validate and normalize an ``image_backend`` argument.

    Args:
        image_backend: Backend name (case-insensitive): ``"auto"``, ``"pil"``,
            or ``"opencv"``.

    Returns:
        Normalized lowercase backend string.

    Raises:
        ValueError: If ``image_backend`` is not one of the valid options.
    """
    if not isinstance(image_backend, str):
        raise ValueError(
            f"Invalid image_backend {image_backend!r}. "
            f"Choose from: {', '.join(VALID_IMAGE_BACKENDS)}."
        )
    normalized = image_backend.lower()
    if normalized not in VALID_IMAGE_BACKENDS:
        raise ValueError(
            f"Invalid image_backend '{image_backend}'. "
            f"Choose from: {', '.join(VALID_IMAGE_BACKENDS)}."
        )
    return normalized


def resolve_image_backend(
    image_backend: str,
    transform_backend: str = "torchvision",
) -> str:
    """Resolve ``image_backend`` to a concrete loader backend (``"pil"`` or ``"opencv"``).

    When ``image_backend == "auto"``:
        - Returns ``"opencv"`` if ``transform_backend == "albumentations"``.
        - Returns ``"pil"`` otherwise.

    Args:
        image_backend: ``"auto"``, ``"pil"``, or ``"opencv"`` (case-insensitive).
        transform_backend: Transform pipeline backend (``"torchvision"`` or
            ``"albumentations"``).

    Returns:
        Concrete image backend string: ``"pil"`` or ``"opencv"``.
    """
    normalized = validate_image_backend(image_backend)
    if normalized == "auto":
        return "opencv" if transform_backend == "albumentations" else "pil"
    return normalized


def load_image(
    path: str | Path,
    backend: str = "pil",
    as_numpy: bool = False,
) -> Any:
    """Load an RGB image from disk using PIL or OpenCV.

    Args:
        path: Path to the image file.
        backend: Concrete loader backend (``"pil"`` or ``"opencv"``, case-insensitive).
        as_numpy: If ``True``, return an RGB ``np.ndarray`` of shape ``(H, W, 3)``
            and dtype ``uint8``. If ``False``, return a ``PIL.Image.Image`` in
            ``"RGB"`` mode.

    Returns:
        ``PIL.Image.Image`` when ``as_numpy=False``, else ``np.ndarray``.

    Raises:
        ValueError: If ``backend`` is not ``"pil"`` or ``"opencv"``.
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If the file exists but cannot be decoded as an image.
    """
    if not isinstance(backend, str) or backend.lower() not in ("pil", "opencv"):
        raise ValueError(
            f"Invalid image loader backend {backend!r}. Choose from: pil, opencv."
        )
    backend_norm = backend.lower()
    path_obj = Path(path)

    if backend_norm == "pil":
        if not path_obj.exists():
            raise FileNotFoundError(f"Image file not found: {path_obj}")
        from PIL import Image, ImageOps

        try:
            with Image.open(path_obj) as img:
                img = ImageOps.exif_transpose(img)
                rgb_img = img.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load image: {path_obj}") from exc

        if as_numpy:
            return np.array(rgb_img)
        return rgb_img

    # OpenCV backend
    import cv2

    img_bgr = cv2.imread(str(path_obj), cv2.IMREAD_COLOR)
    if img_bgr is None:
        if not path_obj.exists():
            raise FileNotFoundError(f"Image file not found: {path_obj}")
        raise RuntimeError(f"Failed to load image: {path_obj}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if as_numpy:
        return img_rgb

    from PIL import Image

    return Image.fromarray(img_rgb)


def is_albumentations_transform(transform: Any) -> bool:
    """Return ``True`` if *transform* appears to be an Albumentations pipeline."""
    if transform is None:
        return False
    return hasattr(transform, "processors") or (
        hasattr(transform, "__class__")
        and transform.__class__.__module__.startswith("albumentations")
    )


def load_image_opencv_pil(path: str | Path) -> Any:
    """Top-level picklable loader that decodes via OpenCV and returns a PIL RGB image.

    Used as a custom ``loader`` for ``torchvision.datasets.ImageFolder`` when
    ``image_backend="opencv"`` is combined with ``transform_backend="torchvision"``.
    """
    return load_image(path, backend="opencv", as_numpy=False)


def normalize_image_size(image_size: int | tuple[int, int]) -> tuple[int, int]:
    """Validate ``image_size`` and return it as a ``(height, width)`` tuple.

    Args:
        image_size: Positive integer (square ``(size, size)``) or a 2-tuple of
            positive integers ``(height, width)``.

    Returns:
        ``(height, width)`` tuple of positive integers.

    Raises:
        ValueError: If ``image_size`` is not a positive int or 2-tuple of
            positive ints.
    """
    if isinstance(image_size, bool):
        raise ValueError(
            f"image_size must be a positive int or (height, width) tuple, "
            f"got {image_size!r}"
        )
    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        return (image_size, image_size)

    if isinstance(image_size, (tuple, list)) and len(image_size) == 2:
        h, w = image_size
        if (
            isinstance(h, bool)
            or isinstance(w, bool)
            or not isinstance(h, int)
            or not isinstance(w, int)
        ):
            raise ValueError(
                f"image_size tuple must contain positive ints, got {image_size!r}"
            )
        if h <= 0 or w <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        return (h, w)

    raise ValueError(
        f"image_size must be a positive int or (height, width) tuple, "
        f"got {image_size!r}"
    )


def sync_datamodule_image_size(
    image_size: int | tuple[int, int],
    default_image_size: int,
    transform_config: Any,
    dm_name: str,
) -> tuple[int | tuple[int, int], Any]:
    """Reconcile a DataModule's ``image_size`` with ``transform_config.image_size``.

    Rules:
    - If *transform_config* is ``None``, returns normalized *image_size* as-is.
    - If both sides already match, returns them unchanged.
    - If the DataModule's *image_size* was explicitly overridden from
      *default_image_size* while ``transform_config.image_size`` is still its
      default (``224``), propagates the DataModule's size into a copy of
      *transform_config* so both stay in sync.
    - If the DataModule's *image_size* is at its default, adopts
      ``transform_config.image_size``.
    - If *both* were explicitly set to different non-default values, emits a
      ``UserWarning`` and uses ``transform_config.image_size`` (which takes
      precedence).
    """
    h, w = normalize_image_size(image_size)
    dm_size: int | tuple[int, int] = (
        image_size if isinstance(image_size, int) else (h, w)
    )
    if transform_config is None:
        return dm_size, None

    tc_size = transform_config.image_size
    if normalize_image_size(dm_size) == normalize_image_size(tc_size):
        return tc_size, transform_config

    dm_is_default = dm_size == default_image_size
    tc_is_default = tc_size == 224

    if not dm_is_default and tc_is_default:
        return dm_size, transform_config.with_overrides(image_size=dm_size)

    if dm_is_default:
        return tc_size, transform_config

    import warnings

    warnings.warn(
        f"{dm_name} image_size ({dm_size}) differs from "
        f"TransformConfig.image_size ({tc_size}). "
        f"TransformConfig takes precedence; using image_size={tc_size}.",
        UserWarning,
        stacklevel=3,
    )
    return tc_size, transform_config
