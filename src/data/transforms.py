"""Image preprocessing and receipt augmentation transforms for FairShare OCR.

Core PIL resize + right-padding and NumPy normalization work without PyTorch so
geometry and preprocessing can be tested and inspected in lightweight Python
environments. When PyTorch is installed, tensor outputs are produced directly.
"""

from __future__ import annotations

import io
import math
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
_TRANSFORM_AFFINE = (
    Image.Transform.AFFINE if hasattr(Image, "Transform") else Image.AFFINE
)
_TRANSFORM_PERSPECTIVE = (
    Image.Transform.PERSPECTIVE if hasattr(Image, "Transform") else Image.PERSPECTIVE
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


def _fill_color_for_mode(mode: str, pad_value: int) -> int | tuple[int, ...]:
    """Return a PIL fill color matching ``mode`` for scalar ``pad_value``."""
    v = int(max(0, min(255, pad_value)))
    if mode == "L":
        return v
    if mode == "RGB":
        return (v, v, v)
    if mode == "RGBA":
        return (v, v, v, 255)
    return v


def _solve_perspective_coeffs(
    dst_points: Sequence[tuple[float, float]],
    src_points: Sequence[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8 perspective transform coefficients mapping dst -> src for PIL."""
    matrix: list[list[float]] = []
    rhs: list[float] = []
    for (x_dst, y_dst), (x_src, y_src) in zip(dst_points, src_points):
        matrix.append([x_dst, y_dst, 1.0, 0.0, 0.0, 0.0, -x_src * x_dst, -x_src * y_dst])
        rhs.append(x_src)
        matrix.append([0.0, 0.0, 0.0, x_dst, y_dst, 1.0, -y_src * x_dst, -y_src * y_dst])
        rhs.append(y_src)
    coeffs = np.linalg.solve(
        np.asarray(matrix, dtype=np.float64),
        np.asarray(rhs, dtype=np.float64),
    )
    return tuple(float(c) for c in coeffs.tolist())


def _apply_width_jitter(
    image: Image.Image,
    width_jitter: float,
    max_image_width: int | None,
    gen: random.Random,
) -> Image.Image:
    """Horizontally scale width by ``1 +/- width_jitter`` before optional width cap."""
    orig_w, orig_h = image.size
    if orig_w <= 1 or width_jitter <= 0:
        return image
    scale = gen.uniform(max(0.5, 1.0 - width_jitter), 1.0 + width_jitter)
    new_w = max(1, int(round(orig_w * scale)))
    if max_image_width is not None and max_image_width > 0:
        new_w = min(int(max_image_width), new_w)
    if new_w == orig_w:
        return image
    return image.resize((new_w, orig_h), resample=_RESAMPLE_BICUBIC)


def _apply_rotation(
    image: Image.Image,
    rotation_deg: float,
    pad_value: int,
    gen: random.Random,
) -> Image.Image:
    """Apply mild in-plane rotation preserving image dimensions."""
    if rotation_deg <= 0:
        return image
    angle = gen.uniform(-rotation_deg, rotation_deg)
    if abs(angle) < 1e-4:
        return image
    fill = _fill_color_for_mode(image.mode, pad_value)
    return image.rotate(angle, resample=_RESAMPLE_BICUBIC, expand=False, fillcolor=fill)


def _apply_shear(
    image: Image.Image,
    shear_deg: float,
    pad_value: int,
    gen: random.Random,
) -> Image.Image:
    """Apply mild horizontal shear around vertical center."""
    if shear_deg <= 0:
        return image
    angle = gen.uniform(-shear_deg, shear_deg)
    if abs(angle) < 1e-4:
        return image
    shear = math.tan(math.radians(angle))
    w, h = image.size
    fill = _fill_color_for_mode(image.mode, pad_value)
    coeffs = (1.0, shear, -shear * (h / 2.0), 0.0, 1.0, 0.0)
    return image.transform(
        (w, h),
        _TRANSFORM_AFFINE,
        coeffs,
        resample=_RESAMPLE_BICUBIC,
        fillcolor=fill,
    )


def _apply_perspective(
    image: Image.Image,
    strength: float,
    pad_value: int,
    gen: random.Random,
) -> Image.Image:
    """Apply mild random perspective warp while keeping text legible."""
    w, h = image.size
    if strength <= 0 or w < 4 or h < 4:
        return image
    dx_max = float(min(w, h)) * strength
    dy_max = float(h) * strength
    dst = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    src = [
        (x + gen.uniform(-dx_max, dx_max), y + gen.uniform(-dy_max, dy_max))
        for x, y in dst
    ]
    try:
        coeffs = _solve_perspective_coeffs(dst, src)
    except np.linalg.LinAlgError:  # pragma: no cover - degenerate corner sample
        return image
    fill = _fill_color_for_mode(image.mode, pad_value)
    return image.transform(
        (w, h),
        _TRANSFORM_PERSPECTIVE,
        coeffs,
        resample=_RESAMPLE_BICUBIC,
        fillcolor=fill,
    )


def _apply_gaussian_noise(
    image: Image.Image,
    noise_std: float,
    gen: random.Random,
) -> Image.Image:
    """Add deterministic zero-mean Gaussian pixel noise in [0, 255]."""
    if noise_std <= 0:
        return image
    arr = np.asarray(image, dtype=np.float32)
    np_rng = np.random.default_rng(gen.randrange(0, 2**32))
    noise = np_rng.normal(0.0, float(noise_std), size=arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(noisy, mode=image.mode)


def _apply_jpeg_compression(
    image: Image.Image,
    quality_range: tuple[int, int],
    gen: random.Random,
) -> Image.Image:
    """Simulate JPEG compression artifacts via an in-memory roundtrip."""
    lo, hi = int(quality_range[0]), int(quality_range[1])
    lo = max(1, min(95, lo))
    hi = max(lo, min(95, hi))
    quality = gen.randint(lo, hi)
    orig_mode = image.mode
    enc_img = image if orig_mode in ("RGB", "L") else image.convert("RGB")
    buf = io.BytesIO()
    enc_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        decoded.load()
        out = decoded.convert(orig_mode) if decoded.mode != orig_mode else decoded.copy()
    return out


def _apply_random_erasing(
    image: Image.Image,
    area_ratio_range: tuple[float, float],
    pad_value: int,
    gen: random.Random,
) -> Image.Image:
    """Occlude a small rectangular patch to improve robustness to faded/smudged print."""
    w, h = image.size
    if w < 8 or h < 8:
        return image
    lo, hi = float(area_ratio_range[0]), float(area_ratio_range[1])
    if hi <= 0:
        return image
    lo = max(0.001, min(lo, hi))
    target_area = gen.uniform(lo, hi) * float(w * h)
    min_ph = max(2, int(round(h * 0.10)))
    max_ph = max(min_ph, int(round(h * 0.35)))
    ph = min(h - 1, gen.randint(min_ph, max_ph))
    max_pw = max(2, min(w - 1, int(round(w * 0.15))))
    pw = max(2, min(max_pw, int(round(target_area / float(ph)))))
    if pw >= w or ph >= h:
        return image

    x0 = gen.randint(0, w - pw)
    y0 = gen.randint(0, h - ph)
    arr = np.array(image, copy=True)
    # Fill with either paper white (pad_value) or mean intensity (thermal fade).
    if gen.random() < 0.5:
        fill_val = int(max(0, min(255, pad_value)))
        arr[y0 : y0 + ph, x0 : x0 + pw] = fill_val
    else:
        if arr.ndim == 2:
            arr[y0 : y0 + ph, x0 : x0 + pw] = int(round(float(arr.mean())))
        else:
            mean_color = np.round(arr.mean(axis=(0, 1))).astype(np.uint8)
            arr[y0 : y0 + ph, x0 : x0 + pw] = mean_color
    return Image.fromarray(arr, mode=image.mode)


def apply_receipt_augmentations(
    image: Image.Image,
    brightness_jitter: float = 0.15,
    contrast_jitter: float = 0.15,
    blur_prob: float = 0.2,
    blur_radius_range: tuple[float, float] = (0.3, 1.0),
    rng: random.Random | None = None,
    width_jitter: float = 0.0,
    width_jitter_prob: float = 0.5,
    max_image_width: int | None = None,
    rotation_deg: float = 3.0,
    rotation_prob: float = 0.3,
    shear_deg: float = 3.0,
    shear_prob: float = 0.3,
    perspective_strength: float = 0.04,
    perspective_prob: float = 0.25,
    noise_std: float = 6.0,
    noise_prob: float = 0.3,
    jpeg_prob: float = 0.25,
    jpeg_quality_range: tuple[int, int] = (45, 85),
    erasing_prob: float = 0.2,
    erasing_area_ratio_range: tuple[float, float] = (0.01, 0.04),
    pad_value: int = 255,
) -> Image.Image:
    """Apply geometric and photometric augmentations tailored for thermal receipts.

    Pure Pillow/NumPy implementation that works with or without PyTorch and is
    fully deterministic when ``rng`` is a seeded ``random.Random`` instance.
    Includes optional horizontal width jitter (before ``max_image_width`` cap),
    mild rotation/shear (+/-3 deg), mild perspective warp, brightness/contrast
    jitter, Gaussian blur, Gaussian noise, JPEG compression artifacts, and
    small random erasing patches.
    """
    gen = rng if rng is not None else random
    out = image

    if width_jitter > 0 and width_jitter_prob > 0 and gen.random() < width_jitter_prob:
        out = _apply_width_jitter(out, width_jitter, max_image_width, gen)

    if rotation_deg > 0 and rotation_prob > 0 and gen.random() < rotation_prob:
        out = _apply_rotation(out, rotation_deg, pad_value, gen)

    if shear_deg > 0 and shear_prob > 0 and gen.random() < shear_prob:
        out = _apply_shear(out, shear_deg, pad_value, gen)

    if (
        perspective_strength > 0
        and perspective_prob > 0
        and gen.random() < perspective_prob
    ):
        out = _apply_perspective(out, perspective_strength, pad_value, gen)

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

    if noise_std > 0 and noise_prob > 0 and gen.random() < noise_prob:
        out = _apply_gaussian_noise(out, noise_std, gen)

    if jpeg_prob > 0 and gen.random() < jpeg_prob:
        out = _apply_jpeg_compression(out, jpeg_quality_range, gen)

    if erasing_prob > 0 and gen.random() < erasing_prob:
        out = _apply_random_erasing(out, erasing_area_ratio_range, pad_value, gen)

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
        width_jitter: float = 0.15,
        width_jitter_prob: float = 0.5,
        rotation_deg: float = 3.0,
        rotation_prob: float = 0.3,
        shear_deg: float = 3.0,
        shear_prob: float = 0.3,
        perspective_strength: float = 0.04,
        perspective_prob: float = 0.25,
        noise_std: float = 6.0,
        noise_prob: float = 0.3,
        jpeg_prob: float = 0.25,
        jpeg_quality_range: tuple[int, int] = (45, 85),
        erasing_prob: float = 0.2,
        erasing_area_ratio_range: tuple[float, float] = (0.01, 0.04),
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
        self.width_jitter = width_jitter
        self.width_jitter_prob = width_jitter_prob
        self.rotation_deg = rotation_deg
        self.rotation_prob = rotation_prob
        self.shear_deg = shear_deg
        self.shear_prob = shear_prob
        self.perspective_strength = perspective_strength
        self.perspective_prob = perspective_prob
        self.noise_std = noise_std
        self.noise_prob = noise_prob
        self.jpeg_prob = jpeg_prob
        self.jpeg_quality_range = jpeg_quality_range
        self.erasing_prob = erasing_prob
        self.erasing_area_ratio_range = erasing_area_ratio_range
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
        # Resize first without right-padding so width jitter & spatial warps operate
        # cleanly on the actual text region before applying max_image_width cap/padding.
        processed, valid_width = resize_and_pad_pil(
            image,
            image_height=self.image_height,
            max_image_width=self.max_image_width,
            channels=self.channels,
            pad_value=self.pad_value,
            keep_aspect_ratio=self.keep_aspect_ratio,
            pad_to_max_width=False,
        )
        if self.augment:
            processed = apply_receipt_augmentations(
                processed,
                brightness_jitter=self.brightness_jitter,
                contrast_jitter=self.contrast_jitter,
                blur_prob=self.blur_prob,
                blur_radius_range=self.blur_radius_range,
                rng=self._rng,
                width_jitter=self.width_jitter,
                width_jitter_prob=self.width_jitter_prob,
                max_image_width=self.max_image_width,
                rotation_deg=self.rotation_deg,
                rotation_prob=self.rotation_prob,
                shear_deg=self.shear_deg,
                shear_prob=self.shear_prob,
                perspective_strength=self.perspective_strength,
                perspective_prob=self.perspective_prob,
                noise_std=self.noise_std,
                noise_prob=self.noise_prob,
                jpeg_prob=self.jpeg_prob,
                jpeg_quality_range=self.jpeg_quality_range,
                erasing_prob=self.erasing_prob,
                erasing_area_ratio_range=self.erasing_area_ratio_range,
                pad_value=self.pad_value,
            )
            valid_width = int(processed.size[0])

        if self.pad_to_max_width and valid_width < self.max_image_width:
            mode = "RGB" if self.channels == 3 else "L"
            fill = _fill_color_for_mode(mode, self.pad_value)
            canvas = Image.new(mode, (self.max_image_width, self.image_height), color=fill)
            canvas.paste(processed, (0, 0))
            processed = canvas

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
        max_image_width=int(data_cfg.get("max_image_width", 800)),
        channels=int(data_cfg.get("channels", 3)),
        pad_value=int(data_cfg.get("pad_value", 255)),
        keep_aspect_ratio=bool(data_cfg.get("keep_aspect_ratio", True)),
        pad_to_max_width=pad_to_max_width,
        return_tensor=return_tensor,
        return_width=return_width,
    )
    seed = cfg.get("project", {}).get("seed")
    augment = bool(data_cfg.get("augment", True))
    train_tf = (
        build_train_transform(**common, seed=seed)
        if augment
        else ReceiptImageTransform(**common, augment=False, normalize=True, seed=seed)
    )
    return train_tf, build_eval_transform(**common)
