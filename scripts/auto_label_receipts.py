#!/usr/bin/env python3
"""Auto-crop and pre-label raw personal receipt photos for manual review.

Pipeline (Step A of personal receipt fine-tuning):
1. Load raw receipt photos (``.jpg``, ``.jpeg``, ``.png``, ``.webp``) from ``--input-dir``.
2. Fix phone EXIF orientation via :func:`PIL.ImageOps.exif_transpose`.
3. Detect & pre-label text lines with EasyOCR (when ``--backend easyocr`` or ``auto``
   with ``easyocr`` installed) or fall back to :class:`ProjectionTextDetector` (with
   empty draft text).
4. Save each cropped line as ``<receipt_id>_<idx:03d>.jpg`` and
   ``<receipt_id>_<idx:03d>.txt`` under ``--output-dir`` together with
   ``draft_manifest.json`` for review in ``scripts/review_labels.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

# Allow running directly as `python3 scripts/auto_label_receipts.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference.detector import DetectedBox, ProjectionTextDetector  # noqa: E402

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MANIFEST_FILENAME = "draft_manifest.json"
_RECEIPT_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class DetectedLineDraft:
    """Single detected text line with its bounding box, draft text, and confidence."""

    box: DetectedBox
    draft_text: str
    confidence: float


def is_easyocr_available() -> bool:
    """Return True if the ``easyocr`` package is importable in the current environment."""
    return importlib.util.find_spec("easyocr") is not None


def list_receipt_images(input_dir: Path) -> list[Path]:
    """Return sorted raw receipt image paths under ``input_dir``."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    images = [
        path
        for path in sorted(input_dir.iterdir(), key=lambda p: p.name.lower())
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return images


def sanitize_receipt_id(stem: str, used_ids: set[str]) -> str:
    """Sanitize an image filename stem into a unique filesystem-safe receipt ID."""
    cleaned = _RECEIPT_ID_SANITIZE_RE.sub("_", stem).strip("_")
    if not cleaned:
        cleaned = "receipt"

    candidate = cleaned
    suffix = 2
    while candidate in used_ids:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def load_oriented_rgb_image(image_path: Path) -> Image.Image:
    """Load an image, apply EXIF orientation transpose, and convert to RGB."""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        rgb.load()
        return rgb.copy()


def sort_drafts_reading_order(
    drafts: Sequence[DetectedLineDraft],
    line_overlap_ratio: float = 0.5,
) -> list[DetectedLineDraft]:
    """Sort detected line drafts top-to-bottom, then left-to-right within each row."""
    if len(drafts) <= 1:
        return list(drafts)

    ordered = sorted(drafts, key=lambda d: (d.box.y1, d.box.x1))
    rows: list[list[DetectedLineDraft]] = []

    for item in ordered:
        if not rows:
            rows.append([item])
            continue
        current_row = rows[-1]
        row_center_y = sum(d.box.center_y for d in current_row) / len(current_row)
        row_height = max(1.0, sum(d.box.height for d in current_row) / len(current_row))
        tolerance = max(
            1.0,
            min(row_height, float(max(1, item.box.height))) * line_overlap_ratio,
        )
        if abs(item.box.center_y - row_center_y) <= tolerance:
            current_row.append(item)
        else:
            rows.append([item])

    result: list[DetectedLineDraft] = []
    for row in rows:
        row.sort(key=lambda d: (d.box.x1, d.box.y1))
        result.extend(row)
    return result


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    confidence: float,
) -> DetectedBox | None:
    ix1 = max(0, min(img_w - 1, int(round(min(x1, x2)))))
    iy1 = max(0, min(img_h - 1, int(round(min(y1, y2)))))
    ix2 = max(0, min(img_w, int(round(max(x1, x2)))))
    iy2 = max(0, min(img_h, int(round(max(y1, y2)))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return DetectedBox(x1=ix1, y1=iy1, x2=ix2, y2=iy2, confidence=float(confidence))


def _normalize_draft_text(text: Any) -> str:
    """Normalize OCR draft text to single-line NFC UTF-8."""
    normalized = unicodedata.normalize("NFC", str(text))
    return " ".join(normalized.splitlines()).strip()


def detect_lines_easyocr(
    image: Image.Image,
    reader: Any,
    *,
    min_confidence: float = 0.20,
    min_height: int = 10,
) -> list[DetectedLineDraft]:
    """Detect and pre-label text lines using an ``easyocr.Reader`` instance."""
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    arr = np.asarray(rgb)

    raw_results = reader.readtext(arr, detail=1, paragraph=False)
    drafts: list[DetectedLineDraft] = []

    for entry in raw_results or []:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        poly, text, conf = entry[0], entry[1], entry[2]
        confidence = float(conf)
        if confidence < min_confidence:
            continue

        pts = np.asarray(poly, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            continue

        box = _clamp_box(
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
            img_w,
            img_h,
            confidence=confidence,
        )
        if box is None or box.height < min_height:
            continue

        drafts.append(
            DetectedLineDraft(
                box=box,
                draft_text=_normalize_draft_text(text),
                confidence=confidence,
            )
        )

    return sort_drafts_reading_order(drafts)


def detect_lines_projection(
    image: Image.Image,
    detector: ProjectionTextDetector,
    *,
    min_confidence: float = 0.20,
    min_height: int = 10,
) -> list[DetectedLineDraft]:
    """Detect text lines with :class:`ProjectionTextDetector` and empty draft text."""
    boxes = detector.detect(image)
    drafts: list[DetectedLineDraft] = []
    for box in boxes:
        if box.height < min_height or float(box.confidence) < min_confidence:
            continue
        drafts.append(
            DetectedLineDraft(
                box=box,
                draft_text="",
                confidence=float(box.confidence),
            )
        )
    return sort_drafts_reading_order(drafts)


def _resolve_backend(backend: str, *, has_injected_reader: bool = False) -> str:
    normalized = str(backend).strip().lower()
    if normalized == "auto":
        if has_injected_reader or is_easyocr_available():
            return "easyocr"
        return "projection"
    if normalized in ("easyocr", "projection"):
        return normalized
    raise ValueError(
        f"Unsupported backend {backend!r}. Expected one of: 'auto', 'easyocr', 'projection'."
    )


def _create_easyocr_reader(languages: Sequence[str], *, gpu: bool) -> Any:
    try:
        import easyocr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Backend 'easyocr' requires the 'easyocr' package. "
            "Install it with `pip install easyocr` or use `--backend projection`."
        ) from exc

    return easyocr.Reader(list(languages), gpu=bool(gpu))


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def auto_label_receipts(
    input_dir: Path,
    output_dir: Path,
    *,
    languages: Sequence[str] = ("de", "en"),
    backend: str = "auto",
    min_confidence: float = 0.20,
    min_height: int = 10,
    padding: int = 2,
    gpu: bool = False,
    easyocr_reader: Any | None = None,
) -> dict[str, Any]:
    """Run auto-cropping and draft pre-labeling on all receipt photos in ``input_dir``.

    Returns a summary dictionary containing the resolved backend, receipt/crop counts,
    manifest path, and list of generated manifest records.
    """
    image_paths = list_receipt_images(input_dir)
    resolved_backend = _resolve_backend(backend, has_injected_reader=easyocr_reader is not None)

    reader = easyocr_reader
    projection_detector: ProjectionTextDetector | None = None
    if resolved_backend == "easyocr":
        if reader is None:
            reader = _create_easyocr_reader(languages, gpu=gpu)
    else:
        projection_detector = ProjectionTextDetector(min_line_height=max(4, int(min_height)))

    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for image_path in image_paths:
        receipt_id = sanitize_receipt_id(image_path.stem, used_ids)
        rgb_image = load_oriented_rgb_image(image_path)

        if resolved_backend == "easyocr":
            drafts = detect_lines_easyocr(
                rgb_image,
                reader,
                min_confidence=min_confidence,
                min_height=min_height,
            )
        else:
            assert projection_detector is not None
            drafts = detect_lines_projection(
                rgb_image,
                projection_detector,
                min_confidence=min_confidence,
                min_height=min_height,
            )

        for idx, draft in enumerate(drafts):
            crop_name = f"{receipt_id}_{idx:03d}.jpg"
            txt_name = f"{receipt_id}_{idx:03d}.txt"
            crop_path = output_dir / crop_name
            txt_path = output_dir / txt_name

            crop_img = draft.box.crop(rgb_image, padding=padding).convert("RGB")
            crop_img.save(crop_path, format="JPEG", quality=95)
            txt_path.write_text(draft.draft_text, encoding="utf-8")

            records.append(
                {
                    "crop_file": crop_name,
                    "receipt_id": receipt_id,
                    "draft_text": draft.draft_text,
                    "text": draft.draft_text,
                    "confidence": round(float(draft.confidence), 4),
                    "box": {
                        "x1": int(draft.box.x1),
                        "y1": int(draft.box.y1),
                        "x2": int(draft.box.x2),
                        "y2": int(draft.box.y2),
                    },
                    "status": "pending",
                }
            )

    manifest_path = output_dir / MANIFEST_FILENAME
    _atomic_write_json(manifest_path, records)

    return {
        "backend": resolved_backend,
        "num_receipts": len(image_paths),
        "num_crops": len(records),
        "manifest_path": str(manifest_path),
        "records": records,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for auto-cropping and pre-labeling receipts."""
    parser = argparse.ArgumentParser(
        description=(
            "Auto-crop raw receipt photos into single-line strips and pre-label them "
            "using EasyOCR (or ProjectionTextDetector fallback) for manual review."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing raw receipt photos (.jpg, .jpeg, .png, .webp).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for cropped line .jpg/.txt files and draft_manifest.json.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["de", "en"],
        help="EasyOCR language codes (default: de en).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("auto", "easyocr", "projection"),
        default="auto",
        help="Detection/pre-labeling backend (default: auto -> easyocr if installed else projection).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.20,
        help="Minimum detection/OCR confidence to keep a line (default: 0.20).",
    )
    parser.add_argument(
        "--min-height",
        type=int,
        default=10,
        help="Minimum bounding box height in pixels (default: 10).",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=2,
        help="Pixel padding around each detected box when cropping (default: 2).",
    )
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable GPU acceleration for EasyOCR (default: --no-gpu).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    try:
        summary = auto_label_receipts(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            languages=args.languages,
            backend=args.backend,
            min_confidence=args.min_confidence,
            min_height=args.min_height,
            padding=args.padding,
            gpu=args.gpu,
        )
    except (FileNotFoundError, NotADirectoryError, ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {summary['num_receipts']} receipts -> {summary['num_crops']} line crops "
        f"(backend={summary['backend']})."
    )
    print(f"Draft manifest written to: {summary['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
