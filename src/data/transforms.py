"""Image preprocessing and receipt augmentation transforms for FairShare OCR.

Core PIL resize + right-padding and NumPy normalization work without PyTorch so
geometry and preprocessing can be tested and inspected in lightweight Python
environments. When PyTorch is installed, tensor outputs are produced directly.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
GRAYSCALE_MEAN: tuple[float] = (0.5,)
GRAYSCALE_STD: tuple[float] = (0.5,)

_RESAMPLE_BICUBIC = (
    Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
)


def default_norm_stats(channels: int = 3) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return default normalization mean and std for the given channel count."""
    if channels == 3:
        return IMAGENET_MEAN, IMAGENET_STD
    if channels == 1:
        return GRAYSCALE_MEAN, GRAYSCALE_STD
    raise ValueError(f"Unsupported channels={channels}; expected 1 or 3.")


def convert_image_channels(image: Image.Image, channels: int = 3) -> Image.Image:
    """Convert a PIL image to RGB (channels=3) or grayscale L (channels=1)."""
    if channels == 3:
        return image.convert("RGB")
    if channels == 1:
        return image.convert("L")
    raise ValueError(f"Unsupported channels={channels}; expected 1 or 3.")


def compute_resized_width(
    orig_width: int,
    orig_height: int,
    image_height: int = 48,
    max_image_width: int = 384,
    keep_aspect_ratio: bool = True,
) -> int:
    """Compute target width preserving aspect ratio, capped at max_image_width."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({orig_width}, {orig_height})."
        )
    if image_height <= 0 or max_image_width <= 0:
        raise ValueError(
            f"Target dimensions must be positive, got height={image_height}, "
            f"max_width={max_image_width}."
        )
    if not keep_aspect_ratio:
        return max_image_width

    scale = image_height / float(orig_height)
    scaled_width = int(round(orig_width * scale))
    return max(1, min(max_image_width, scaled_width))


def resize_and_pad_pil(
    image: Image.Image,
    image_height: int = 48,
    max_image_width: int = 384,
    channels: int = 3,
    pad_value: int = 255,
    keep_aspect_ratio: bool = True,
    pad_to_max_width: bool = True,
) -> tuple[Image.Image, int]:
    """Resize a PIL image to target height (capped width) and optionally right-pad.

    Args:
        image: Input PIL image.
        image_height: Target height in pixels.
        max_image_width: Maximum allowed width in pixels.
        channels: Output channels (3 for RGB, 1 for grayscale).
        pad_value: Pixel fill value in [0, 255] for right-padding.
        keep_aspect_ratio: Whether to preserve original aspect ratio.
        pad_to_max_width: If True, right-pad the resized image to max_image_width.

    Returns:
        Tuple of ``(processed_pil_image, valid_width)``, where ``valid_width`` is
        the unpadded resized width (<= ``max_image_width``).
    """
    if not (0 <= pad_value <= 255):
        raise ValueError(f"pad_value must be in [0, 255], got {pad_value}.")

    converted = convert_image_channels(image, channels=channels)
    orig_width, orig_height = converted.size
    valid_width = compute_resized_width(
        orig_width=orig_width,
        orig_height=orig_height,
        image_height=image_height,
        max_image_width=max_image_width,
        keep_aspect_ratio=keep_aspect_ratio,
    )

    resized = converted.resize((valid_width, image_height), resample=_RESAMPLE_BICUBIC)
    if not pad_to_max_width or valid_width >= max_image_width:
        return resized, valid_width

    mode = "RGB" if channels == 3 else "L"
    fill: int | tuple[int, int, int] = (
        (pad_value, pad_value, pad_value) if channels == 3 else pad_value
    )
    canvas = Image.new(mode, (max_image_width, image_height), color=fill)
    canvas.paste(resized, (0, 0))
    return canvas, valid_width


def apply_receipt_augmentations(
    image: Image.Image,
    brightness_jitter: float = 0.15,
    contrast_jitter: float = 0.15,
    blur_prob: float = 0.2,
    blur_radius_range: tuple[float, float] = (0.3, 1.0),
    rng: random.Random | None = None,
) -> Image.Image:
    """Apply mild photometric/blur augmentations suitable for thermal receipts."""
    gen = rng if rng is not None else random
    out = image

    if brightness_jitter > 0:
        factor = gen.uniform(max(0.1, 1.0 - brightness_jitter), 1.0 + brightness_jitter)
        out = ImageEnhance.Brightness(out).enhance(factor)

    if contrast_jitter > 0:
        factor = gen.uniform(max(0.1, 1.0 - contrast_jitter), 1.0 + contrast_jitter)
        out = ImageEnhance.Contrast(out).enhance(factor)

    if blur_prob > 0 and gen.random() < blur_prob:
        lo, hi = blur_radius_range
        radius = gen.uniform(lo, hi)
        if radius > 0:
            out = out.filter(ImageFilter.GaussianBlur(radius=radius))

    return out


def pil_to_normalized_array(
    image: Image.Image,
    channels: int = 3,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Convert a PIL image into a float32 CHW NumPy array, optionally normalized."""
    converted = convert_image_channels(image, channels=channels)
    arr = np.asarray(converted, dtype=np.float32) / 255.0
    if channels == 1:
        if arr.ndim == 2:
            arr = arr[None, :, :]
        else:
            arr = arr[:, :, :1].transpose(2, 0, 1)
    else:
        arr = arr.transpose(2, 0, 1)

    if normalize:
        default_mean, default_std = default_norm_stats(channels)
        m = np.asarray(mean if mean is not None else default_mean, dtype=np.float32)[:, None, None]
        s = np.asarray(std if std is not None else default_std, dtype=np.float32)[:, None, None]
        arr = (arr - m) / s

    return np.ascontiguousarray(arr, dtype=np.float32)


def pil_to_normalized_tensor(
    image: Image.Image,
    channels: int = 3,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    normalize: bool = True,
) -> Any:
    """Convert a PIL image into a float32 CHW PyTorch tensor (requires torch)."""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for pil_to_normalized_tensor; "
            "use pil_to_normalized_array or install torch."
        )
    arr = pil_to_normalized_array(
        image,
        channels=channels,
        mean=mean,
        std=std,
        normalize=normalize,
    )
    return torch.from_numpy(arr)


def normalized_pad_values(
    pad_value: int = 255,
    channels: int = 3,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    normalize: bool = True,
) -> tuple[float, ...]:
    """Compute per-channel normalized float values corresponding to ``pad_value``."""
    base = float(pad_value) / 255.0
    if not normalize:
        return tuple(base for _ in range(channels))
    default_mean, default_std = default_norm_stats(channels)
    m = mean if mean is not None else default_mean
    s = std if std is not None else default_std
    return tuple((base - float(mv)) / float(sv) for mv, sv in zip(m, s))


class ReceiptImageTransform:
    """End-to-end receipt crop transform returning a CHW tensor or NumPy array.

    Supports aspect-ratio-preserving resize, optional right-padding, optional
    mild training augmentations, channel conversion, and ImageNet normalization.
    """

    def __init__(
        self,
        image_height: int = 48,
        max_image_width: int = 384,
        channels: int = 3,
        pad_value: int = 255,
        keep_aspect_ratio: bool = True,
        pad_to_max_width: bool = False,
        augment: bool = False,
        normalize: bool = True,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        brightness_jitter: float = 0.15,
        contrast_jitter: float = 0.15,
        blur_prob: float = 0.2,
        blur_radius_range: tuple[float, float] = (0.3, 1.0),
        return_tensor: bool | None = None,
        return_width: bool = False,
        seed: int | None = None,
    ) -> None:
        self.image_height = image_height
        self.max_image_width = max_image_width
        self.channels = channels
        self.pad_value = pad_value
        self.keep_aspect_ratio = keep_aspect_ratio
        self.pad_to_max_width = pad_to_max_width
        self.augment = augment
        self.normalize = normalize
        default_mean, default_std = default_norm_stats(channels)
        self.mean = tuple(mean) if mean is not None else default_mean
        self.std = tuple(std) if std is not None else default_std
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        self.blur_prob = blur_prob
        self.blur_radius_range = blur_radius_range
        self.return_tensor = TORCH_AVAILABLE if return_tensor is None else return_tensor
        self.return_width = return_width
        self._rng = random.Random(seed) if seed is not None else None

    @property
    def pad_fill_values(self) -> tuple[float, ...]:
        """Per-channel fill values matching ``pad_value`` in transformed space."""
        return normalized_pad_values(
            pad_value=self.pad_value,
            channels=self.channels,
            mean=self.mean,
            std=self.std,
            normalize=self.normalize,
        )

    def __call__(self, image: Image.Image) -> Any:
        processed, valid_width = resize_and_pad_pil(
            image,
            image_height=self.image_height,
            max_image_width=self.max_image_width,
            channels=self.channels,
            pad_value=self.pad_value,
            keep_aspect_ratio=self.keep_aspect_ratio,
            pad_to_max_width=self.pad_to_max_width,
        )
        if self.augment:
            processed = apply_receipt_augmentations(
                processed,
                brightness_jitter=self.brightness_jitter,
                contrast_jitter=self.contrast_jitter,
                blur_prob=self.blur_prob,
                blur_radius_range=self.blur_radius_range,
                rng=self._rng,
            )

        if self.return_tensor:
            output = pil_to_normalized_tensor(
                processed,
                channels=self.channels,
                mean=self.mean,
                std=self.std,
                normalize=self.normalize,
            )
        else:
            output = pil_to_normalized_array(
                processed,
                channels=self.channels,
                mean=self.mean,
                std=self.std,
                normalize=self.normalize,
            )

        if self.return_width:
            return output, valid_width
        return output


def build_train_transform(
    image_height: int = 48,
    max_image_width: int = 384,
    channels: int = 3,
    pad_value: int = 255,
    keep_aspect_ratio: bool = True,
    pad_to_max_width: bool = False,
    return_tensor: bool | None = None,
    return_width: bool = False,
    seed: int | None = None,
) -> ReceiptImageTransform:
    """Build the default training transform with mild receipt augmentations."""
    return ReceiptImageTransform(
        image_height=image_height,
        max_image_width=max_image_width,
        channels=channels,
        pad_value=pad_value,
        keep_aspect_ratio=keep_aspect_ratio,
        pad_to_max_width=pad_to_max_width,
        augment=True,
        normalize=True,
        return_tensor=return_tensor,
        return_width=return_width,
        seed=seed,
    )


def build_eval_transform(
    image_height: int = 48,
    max_image_width: int = 384,
    channels: int = 3,
    pad_value: int = 255,
    keep_aspect_ratio: bool = True,
    pad_to_max_width: bool = False,
    return_tensor: bool | None = None,
    return_width: bool = False,
) -> ReceiptImageTransform:
    """Build the deterministic validation/test transform."""
    return ReceiptImageTransform(
        image_height=image_height,
        max_image_width=max_image_width,
        channels=channels,
        pad_value=pad_value,
        keep_aspect_ratio=keep_aspect_ratio,
        pad_to_max_width=pad_to_max_width,
        augment=False,
        normalize=True,
        return_tensor=return_tensor,
        return_width=return_width,
    )


def build_transforms_from_config(
    cfg: dict[str, Any],
    *,
    pad_to_max_width: bool = False,
    return_tensor: bool | None = None,
    return_width: bool = False,
) -> tuple[ReceiptImageTransform, ReceiptImageTransform]:
    """Create ``(train_transform, eval_transform)`` from a loaded YAML config dict."""
    data_cfg = cfg.get("data", {})
    common = dict(
        image_height=int(data_cfg.get("image_height", 48)),
        max_image_width=int(data_cfg.get("max_image_width", 384)),
        channels=int(data_cfg.get("channels", 3)),
        pad_value=int(data_cfg.get("pad_value", 255)),
        keep_aspect_ratio=bool(data_cfg.get("keep_aspect_ratio", True)),
        pad_to_max_width=pad_to_max_width,
        return_tensor=return_tensor,
        return_width=return_width,
    )
    seed = cfg.get("project", {}).get("seed")
    return build_train_transform(**common, seed=seed), build_eval_transform(**common)
