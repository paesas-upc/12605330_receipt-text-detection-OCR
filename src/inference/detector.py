"""Off-the-shelf text detector plug-ins for FairShare receipt OCR inference.

Provides a unified :class:`TextDetector` interface with:
- :class:`ProjectionTextDetector`: pure Pillow/NumPy horizontal-band + horizontal-trim
  line detector that runs on CPU with zero heavy dependencies and handles thermal
  receipt illumination gradients via local background subtraction.
- :class:`EasyOCRTextDetector`: thin detection-only wrapper around ``easyocr``.
- :class:`PaddleOCRTextDetector`: thin detection-only wrapper around ``paddleocr``.
- :func:`create_text_detector`: factory supporting ``'auto'``, ``'easyocr'``,
  ``'paddleocr'``, and ``'projection'``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter

_RESAMPLE_BILINEAR = (
    Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
)


@dataclass(frozen=True)
class DetectedBox:
    """Axis-aligned bounding box for a detected text region in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0

    @property
    def width(self) -> int:
        return max(0, int(self.x2) - int(self.x1))

    @property
    def height(self) -> int:
        return max(0, int(self.y2) - int(self.y1))

    @property
    def center_x(self) -> float:
        return 0.5 * (float(self.x1) + float(self.x2))

    @property
    def center_y(self) -> float:
        return 0.5 * (float(self.y1) + float(self.y2))

    @property
    def area(self) -> int:
        return self.width * self.height

    def crop(self, image: Image.Image, padding: int = 0) -> Image.Image:
        """Crop this bounding box from ``image`` with optional pixel ``padding``."""
        img_w, img_h = image.size
        pad = max(0, int(padding))
        left = max(0, min(img_w - 1, int(self.x1) - pad))
        top = max(0, min(img_h - 1, int(self.y1) - pad))
        right = max(left + 1, min(img_w, int(self.x2) + pad))
        bottom = max(top + 1, min(img_h, int(self.y2) + pad))
        return image.crop((left, top, right, bottom))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the bounding box to a JSON-friendly dictionary."""
        return {
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "confidence": float(self.confidence),
        }


def sort_boxes_reading_order(
    boxes: Sequence[DetectedBox],
    line_overlap_ratio: float = 0.5,
) -> list[DetectedBox]:
    """Sort boxes top-to-bottom, then left-to-right within the same visual line.

    Boxes whose vertical centers fall within ``line_overlap_ratio`` of the
    current row's height are grouped onto the same visual line and sorted by
    ``x1`` ascending.
    """
    if len(boxes) <= 1:
        return list(boxes)

    ordered_by_y = sorted(boxes, key=lambda b: (b.y1, b.x1))
    rows: list[list[DetectedBox]] = []

    for box in ordered_by_y:
        if not rows:
            rows.append([box])
            continue
        current_row = rows[-1]
        row_center_y = sum(b.center_y for b in current_row) / len(current_row)
        row_height = max(1.0, sum(b.height for b in current_row) / len(current_row))
        tolerance = max(1.0, min(row_height, float(max(1, box.height))) * line_overlap_ratio)
        if abs(box.center_y - row_center_y) <= tolerance:
            current_row.append(box)
        else:
            rows.append([box])

    result: list[DetectedBox] = []
    for row in rows:
        row.sort(key=lambda b: (b.x1, b.y1))
        result.extend(row)
    return result


class TextDetector(ABC):
    """Abstract base class for receipt text line/box detectors."""

    @abstractmethod
    def detect(self, image: Image.Image) -> list[DetectedBox]:
        """Detect text regions in ``image`` sorted top-to-bottom, left-to-right."""


def _find_true_runs(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Return ``[(start, end), ...]`` half-open index runs of True values in a 1D bool array.

    Adjacent runs separated by at most ``max_gap`` False elements are merged.
    """
    if mask.size == 0 or not bool(mask.any()):
        return []

    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []

    breaks = np.where(np.diff(idx) > (max_gap + 1))[0]
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks] + 1, [idx[-1] + 1]))
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]


class ProjectionTextDetector(TextDetector):
    """Pure Pillow/NumPy horizontal-band + horizontal-trim receipt line detector.

    Handles uneven receipt illumination by subtracting a locally smoothed
    background estimate before computing horizontal and vertical ink
    projections. Requires only Pillow and NumPy.
    """

    def __init__(
        self,
        *,
        max_working_dim: int = 1200,
        min_ink_contrast: float = 18.0,
        threshold_std_scale: float = 0.6,
        min_row_ink_ratio: float = 0.004,
        min_col_ink_ratio: float = 0.05,
        min_line_height: int = 6,
        min_line_width: int = 8,
        merge_vertical_gap: int = 2,
        padding_x: int = 4,
        padding_y: int = 2,
    ) -> None:
        self.max_working_dim = int(max_working_dim)
        self.min_ink_contrast = float(min_ink_contrast)
        self.threshold_std_scale = float(threshold_std_scale)
        self.min_row_ink_ratio = float(min_row_ink_ratio)
        self.min_col_ink_ratio = float(min_col_ink_ratio)
        self.min_line_height = int(min_line_height)
        self.min_line_width = int(min_line_width)
        self.merge_vertical_gap = int(merge_vertical_gap)
        self.padding_x = int(padding_x)
        self.padding_y = int(padding_y)

    def _estimate_ink_mask(self, gray_img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        """Compute illumination-normalized ink contrast map and binary ink mask."""
        w, h = gray_img.size
        gray_arr = np.asarray(gray_img, dtype=np.float32)

        # Estimate slowly-varying local paper illumination with a large box blur.
        bg_radius = max(12, min(w, h) // 16)
        bg_img = gray_img.filter(ImageFilter.BoxBlur(radius=bg_radius))
        bg_arr = np.asarray(bg_img, dtype=np.float32)

        # Ink is darker than the surrounding paper background.
        diff = np.maximum(0.0, bg_arr - gray_arr)
        max_diff = float(diff.max()) if diff.size > 0 else 0.0
        if max_diff < self.min_ink_contrast:
            return diff, np.zeros_like(diff, dtype=bool)

        # Adaptive threshold combining minimum contrast floor and distribution spread.
        mean_diff = float(diff.mean())
        std_diff = float(diff.std())
        adaptive_thresh = mean_diff + self.threshold_std_scale * std_diff
        # Cap threshold so high-contrast synthetic images with dense text stay sensitive.
        thresh = max(self.min_ink_contrast, min(adaptive_thresh, max_diff * 0.5))
        ink_mask = diff >= thresh
        return diff, ink_mask

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        """Detect horizontal text line boxes sorted top-to-bottom, left-to-right."""
        orig_w, orig_h = image.size
        if orig_w <= 0 or orig_h <= 0:
            return []

        gray = image.convert("L")
        scale = 1.0
        if self.max_working_dim > 0 and max(orig_w, orig_h) > self.max_working_dim:
            scale = float(self.max_working_dim) / float(max(orig_w, orig_h))
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
            work_gray = gray.resize((work_w, work_h), resample=_RESAMPLE_BILINEAR)
        else:
            work_w, work_h = orig_w, orig_h
            work_gray = gray

        diff, ink_mask = self._estimate_ink_mask(work_gray)
        if not bool(ink_mask.any()):
            return []

        # 1. Horizontal projection -> candidate vertical line bands.
        row_counts = ink_mask.sum(axis=1)
        min_row_pixels = max(2, int(round(work_w * self.min_row_ink_ratio)))
        active_rows = row_counts >= min_row_pixels
        bands = _find_true_runs(active_rows, max_gap=self.merge_vertical_gap)

        inv_scale_x = float(orig_w) / float(work_w)
        inv_scale_y = float(orig_h) / float(work_h)
        min_h_work = max(2, int(round(self.min_line_height * scale)))
        min_w_work = max(2, int(round(self.min_line_width * scale)))

        boxes: list[DetectedBox] = []
        for y1_w, y2_w in bands:
            band_h = y2_w - y1_w
            if band_h < min_h_work:
                continue

            # 2. Vertical projection within band -> horizontal trim.
            band_ink = ink_mask[y1_w:y2_w, :]
            col_counts = band_ink.sum(axis=0)
            min_col_pixels = max(1, int(round(band_h * self.min_col_ink_ratio)))
            active_cols = np.flatnonzero(col_counts >= min_col_pixels)
            if active_cols.size == 0:
                continue

            x1_w = int(active_cols[0])
            x2_w = int(active_cols[-1]) + 1
            if (x2_w - x1_w) < min_w_work:
                continue

            # Map back to original pixel coordinates with small padding.
            x1 = max(0, int(np.floor(x1_w * inv_scale_x)) - self.padding_x)
            y1 = max(0, int(np.floor(y1_w * inv_scale_y)) - self.padding_y)
            x2 = min(orig_w, int(np.ceil(x2_w * inv_scale_x)) + self.padding_x)
            y2 = min(orig_h, int(np.ceil(y2_w * inv_scale_y)) + self.padding_y)

            if (x2 - x1) < self.min_line_width or (y2 - y1) < self.min_line_height:
                continue

            # Confidence heuristic from mean ink contrast inside the trimmed band.
            band_diff = diff[y1_w:y2_w, x1_w:x2_w]
            band_mask = band_ink[:, x1_w:x2_w]
            ink_strength = float(band_diff[band_mask].mean()) if bool(band_mask.any()) else 0.0
            confidence = float(min(1.0, max(0.1, ink_strength / 128.0)))

            boxes.append(
                DetectedBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence)
            )

        return sort_boxes_reading_order(boxes)


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    confidence: float = 1.0,
) -> DetectedBox | None:
    """Convert float coordinates to a clamped :class:`DetectedBox`, or None if degenerate."""
    ix1 = max(0, min(img_w - 1, int(round(min(x1, x2)))))
    iy1 = max(0, min(img_h - 1, int(round(min(y1, y2)))))
    ix2 = max(0, min(img_w, int(round(max(x1, x2)))))
    iy2 = max(0, min(img_h, int(round(max(y1, y2)))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return DetectedBox(x1=ix1, y1=iy1, x2=ix2, y2=iy2, confidence=float(confidence))


class EasyOCRTextDetector(TextDetector):
    """Thin detection-only wrapper around ``easyocr.Reader``."""

    def __init__(
        self,
        languages: Sequence[str] = ("ko", "en"),
        gpu: bool = False,
        **reader_kwargs: Any,
    ) -> None:
        try:
            import easyocr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "EasyOCRTextDetector requires the 'easyocr' package. "
                "Install it with: pip install easyocr"
            ) from exc

        try:
            self._reader = easyocr.Reader(
                list(languages),
                gpu=gpu,
                recognizer=False,
                **reader_kwargs,
            )
        except TypeError:
            # Compatibility with older easyocr versions without recognizer kwarg.
            self._reader = easyocr.Reader(
                list(languages),
                gpu=gpu,
                **reader_kwargs,
            )

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        """Run EasyOCR text detection only and return sorted :class:`DetectedBox` list."""
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        arr = np.asarray(rgb)

        horizontal_list, free_list = self._reader.detect(arr)
        boxes: list[DetectedBox] = []

        if horizontal_list:
            h_entries = horizontal_list[0] if isinstance(horizontal_list[0], list) else horizontal_list
            for entry in h_entries:
                if len(entry) >= 4:
                    x_min, x_max, y_min, y_max = entry[:4]
                    box = _clamp_box(x_min, y_min, x_max, y_max, img_w, img_h, confidence=1.0)
                    if box is not None:
                        boxes.append(box)

        if free_list:
            f_entries = free_list[0] if isinstance(free_list[0], list) else free_list
            for poly in f_entries:
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                    box = _clamp_box(
                        float(pts[:, 0].min()),
                        float(pts[:, 1].min()),
                        float(pts[:, 0].max()),
                        float(pts[:, 1].max()),
                        img_w,
                        img_h,
                        confidence=1.0,
                    )
                    if box is not None:
                        boxes.append(box)

        return sort_boxes_reading_order(boxes)


class PaddleOCRTextDetector(TextDetector):
    """Thin detection-only wrapper around ``paddleocr.PaddleOCR``."""

    def __init__(
        self,
        lang: str = "korean",
        use_gpu: bool = False,
        **ocr_kwargs: Any,
    ) -> None:
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PaddleOCRTextDetector requires the 'paddleocr' package. "
                "Install it with: pip install paddleocr"
            ) from exc

        try:
            self._ocr = PaddleOCR(
                use_angle_cls=False,
                lang=lang,
                det=True,
                rec=False,
                use_gpu=use_gpu,
                show_log=False,
                **ocr_kwargs,
            )
        except TypeError:
            # Compatibility with PaddleOCR v3+ signature changes.
            self._ocr = PaddleOCR(lang=lang, **ocr_kwargs)

    def detect(self, image: Image.Image) -> list[DetectedBox]:
        """Run PaddleOCR detection only and return sorted :class:`DetectedBox` list."""
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        arr = np.asarray(rgb)

        raw = self._ocr.ocr(arr, det=True, rec=False, cls=False)
        boxes: list[DetectedBox] = []
        if not raw:
            return boxes

        page = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], list) else raw
        for item in page or []:
            poly = item[0] if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], (list, tuple, np.ndarray)) else item
            pts = np.asarray(poly, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                box = _clamp_box(
                    float(pts[:, 0].min()),
                    float(pts[:, 1].min()),
                    float(pts[:, 0].max()),
                    float(pts[:, 1].max()),
                    img_w,
                    img_h,
                    confidence=1.0,
                )
                if box is not None:
                    boxes.append(box)

        return sort_boxes_reading_order(boxes)


def create_text_detector(backend: str = "auto", **kwargs: Any) -> TextDetector:
    """Create a :class:`TextDetector` by backend name.

    Args:
        backend: One of ``'auto'`` (tries ``easyocr`` -> ``paddleocr`` ->
            ``projection``), ``'easyocr'``, ``'paddleocr'``, or ``'projection'``.
        **kwargs: Forwarded to the selected detector constructor.

    Returns:
        Instantiated :class:`TextDetector`.
    """
    normalized = str(backend).strip().lower()
    if normalized == "auto":
        for cls in (EasyOCRTextDetector, PaddleOCRTextDetector):
            try:
                return cls(**kwargs)
            except ImportError:
                continue
        return ProjectionTextDetector(**kwargs)

    if normalized == "easyocr":
        return EasyOCRTextDetector(**kwargs)
    if normalized == "paddleocr":
        return PaddleOCRTextDetector(**kwargs)
    if normalized == "projection":
        return ProjectionTextDetector(**kwargs)

    raise ValueError(
        f"Unsupported text detector backend {backend!r}. "
        "Expected one of: 'auto', 'easyocr', 'paddleocr', 'projection'."
    )


__all__ = [
    "DetectedBox",
    "EasyOCRTextDetector",
    "PaddleOCRTextDetector",
    "ProjectionTextDetector",
    "TextDetector",
    "create_text_detector",
    "sort_boxes_reading_order",
]
