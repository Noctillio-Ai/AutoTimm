"""Transform presets for segmentation tasks."""

from __future__ import annotations

from autotimm.data._image_io import normalize_image_size

SEGMENTATION_PRESETS: tuple[str, ...] = ("default", "strong", "light")


def _require_albumentations():
    """Lazy import albumentations to avoid hard dependency."""
    try:
        import albumentations

        return albumentations
    except ImportError:
        raise ImportError(
            "Albumentations is required for segmentation transforms. "
            "Install with: pip install albumentations"
        ) from None


def segmentation_train_transforms(
    image_size: int | tuple[int, int] = 512,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ignore_index: int = 255,
):
    """Training transforms for semantic segmentation.

    Applies data augmentation including random scaling, cropping, flipping,
    and color jittering. Masks are automatically transformed with nearest
    interpolation to preserve class indices.

    Args:
        image_size: Target image size (int for square, or (height, width) tuple)
        mean: Normalization mean for RGB channels
        std: Normalization standard deviation for RGB channels
        ignore_index: Mask fill value for padded pixels (default: 255)

    Returns:
        Albumentations composition of transforms
    """
    A = _require_albumentations()
    from albumentations.pytorch import ToTensorV2

    h, w = normalize_image_size(image_size)
    return A.Compose(
        [
            A.RandomScale(scale_limit=0.5, p=0.5),
            A.PadIfNeeded(
                min_height=h,
                min_width=w,
                border_mode=0,
                fill=0,
                fill_mask=ignore_index,
            ),
            A.RandomCrop(height=h, width=w),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
                p=0.5,
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def segmentation_eval_transforms(
    image_size: int | tuple[int, int] = 512,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
):
    """Evaluation transforms for semantic segmentation.

    No augmentation, only resizing and normalization.

    Args:
        image_size: Target image size (int for square, or (height, width) tuple)
        mean: Normalization mean for RGB channels
        std: Normalization standard deviation for RGB channels

    Returns:
        Albumentations composition of transforms
    """
    A = _require_albumentations()
    from albumentations.pytorch import ToTensorV2

    h, w = normalize_image_size(image_size)
    return A.Compose(
        [
            A.Resize(height=h, width=w),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def instance_segmentation_transforms(
    image_size: int | tuple[int, int] = 640,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    train: bool = True,
    preset: str = "default",
):
    """Transforms for instance segmentation with bounding boxes and masks.

    Args:
        image_size: Target image size (int for square, or (height, width) tuple)
        mean: Normalization mean for RGB channels
        std: Normalization standard deviation for RGB channels
        train: Whether to apply training augmentation
        preset: Augmentation preset when ``train=True`` ('default', 'strong', 'light')

    Returns:
        Albumentations composition of transforms
    """
    A = _require_albumentations()
    from albumentations.pytorch import ToTensorV2

    h, w = normalize_image_size(image_size)
    if train:
        if preset == "strong":
            transforms = [
                A.RandomScale(scale_limit=0.5, p=0.7),
                A.PadIfNeeded(
                    min_height=h,
                    min_width=w,
                    border_mode=0,
                    fill=0,
                    fill_mask=0,
                ),
                A.RandomCrop(height=h, width=w),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    translate_percent=(-0.1, 0.1),
                    scale=(0.85, 1.15),
                    rotate=(-15, 15),
                    fill=0,
                    fill_mask=0,
                    p=0.5,
                ),
                A.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1,
                    p=0.7,
                ),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            ]
        elif preset == "light":
            transforms = [
                A.Resize(height=h, width=w),
                A.HorizontalFlip(p=0.5),
            ]
        elif preset == "default":
            transforms = [
                A.RandomScale(scale_limit=0.3, p=0.5),
                A.PadIfNeeded(
                    min_height=h,
                    min_width=w,
                    border_mode=0,
                    fill=0,
                    fill_mask=0,
                ),
                A.RandomCrop(height=h, width=w),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.05,
                    p=0.5,
                ),
            ]
        else:
            raise ValueError(
                f"Unknown instance segmentation preset '{preset}'. "
                f"Choose from: default, strong, light."
            )
    else:
        transforms = [
            A.Resize(height=h, width=w),
        ]

    transforms.extend(
        [
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
            min_visibility=0.3,
        ),
    )


def get_segmentation_preset(
    preset: str = "default",
    image_size: int | tuple[int, int] = 512,
    train: bool = True,
    ignore_index: int = 255,
):
    """Get segmentation transform preset by name.

    Args:
        preset: Preset name ('default', 'strong', 'light')
        image_size: Target image size (int for square, or (height, width) tuple)
        train: Whether to get training or eval transforms
        ignore_index: Mask fill value for padded pixels (default: 255)

    Returns:
        Albumentations composition of transforms
    """
    if preset not in SEGMENTATION_PRESETS:
        raise ValueError(
            f"Unknown segmentation preset '{preset}'. "
            f"Choose from: {', '.join(SEGMENTATION_PRESETS)}."
        )

    if not train:
        return segmentation_eval_transforms(image_size=image_size)

    A = _require_albumentations()
    from albumentations.pytorch import ToTensorV2

    h, w = normalize_image_size(image_size)
    if preset == "strong":
        strong_ops = [
            A.RandomScale(scale_limit=0.75, p=0.7),
            A.PadIfNeeded(
                min_height=h,
                min_width=w,
                border_mode=0,
                fill=0,
                fill_mask=ignore_index,
            ),
            A.RandomCrop(height=h, width=w),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
        ]
        # RandomRotate90 swaps H and W on non-square images, which breaks
        # batch collation when image_size is a rectangular (H, W) tuple.
        if h == w:
            strong_ops.append(A.RandomRotate90(p=0.5))
        strong_ops.extend(
            [
                A.ColorJitter(
                    brightness=0.5,
                    contrast=0.5,
                    saturation=0.5,
                    hue=0.15,
                    p=0.7,
                ),
                A.GaussianBlur(blur_limit=(3, 9), p=0.5),
                A.GaussNoise(std_range=(0.01, 0.03), p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
        return A.Compose(strong_ops)
    elif preset == "light":
        return A.Compose(
            [
                A.Resize(height=h, width=w),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
    else:  # default
        return segmentation_train_transforms(
            image_size=image_size, ignore_index=ignore_index
        )
