"""Horizontal projection-profile splitting for multi-line KORIE column crops."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, UnidentifiedImageError

from src.data.splits import SampleRecord


def ctc_min_length(text: str) -> int:
    """Return the minimum CTC timestep length required to emit ``text``.

    Consecutive identical characters require an intervening CTC blank, so each
    adjacent duplicate adds 1 to ``len(text)``.
    """
    return len(text) + sum(1 for a, b in zip(text, text[1:]) if a == b)


def is_multiline_candidate(
    width: int,
    height: int,
    text: str,
    image_height: int = 48,
    downsample_factor: int = 4,
) -> bool:
    """Return True if a crop is likely a multi-line column crop or CTC-infeasible.

    A sample is flagged when either:
    1. It is portrait-oriented (``height > width``) with at least 2 whitespace-
       separated tokens, or
    2. Its required CTC sequence length exceeds the expected feature sequence
       length after resizing to ``image_height`` and downsampling by
       ``downsample_factor``.
    """
    if width <= 0 or height <= 0 or image_height <= 0 or downsample_factor <= 0:
        return False

    if height > width and len(text.split()) >= 2:
        return True

    scaled_width = round(width * image_height / height)
    seq_len = math.ceil(scaled_width / downsample_factor)
    return ctc_min_length(text) > seq_len


def detect_horizontal_line_bands(
    image: Image.Image,
    min_line_height: int = 6,
    min_gap: int = 2,
    pad: int = 2,
) -> list[tuple[int, int]]:
    """Detect contiguous horizontal text-line bands ``(y0, y1)`` via row ink projection.

    Uses grayscale conversion and a local per-row paper background estimate so
    that faint thermal receipt ink and vertical illumination gradients are
    handled cleanly without collapsing on solid synthetic test bars.
    """
    if min_line_height < 1:
        raise ValueError(f"min_line_height must be >= 1, got {min_line_height}")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")
    if pad < 0:
        raise ValueError(f"pad must be >= 0, got {pad}")

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.ndim != 2:
        return []
    height, width = gray.shape
    if height == 0 or width == 0:
        return []

    # Estimate local paper brightness per row with a vertical rolling 75th percentile
    # of per-row 90th percentiles. This tracks illumination gradients on thermal paper
    # while remaining robust when a synthetic test draws a full-width dark bar.
    row_p90 = np.percentile(gray, 90, axis=1)
    win = max(15, min(height, height // 3) | 1)
    if win > height:
        win = height if (height % 2 == 1) else max(1, height - 1)
    half = win // 2
    padded = np.pad(row_p90, (half, half), mode="edge")
    windows = sliding_window_view(padded, win)[:height]
    local_bg = np.percentile(windows, 75, axis=1).astype(np.float32)
    local_bg = np.maximum(local_bg, row_p90)

    darkness = np.clip(local_bg[:, None] - gray, 0.0, 255.0)
    max_dark = float(darkness.max())
    if max_dark < 8.0:
        return []

    # Suppress background paper texture / JPEG ringing with an adaptive floor.
    noise_floor = max(8.0, 0.15 * max_dark)
    row_ink = np.mean(np.where(darkness >= noise_floor, darkness, 0.0), axis=1)
    if float(row_ink.max()) <= 0.0:
        return []

    nonzero = row_ink[row_ink > 0.0]
    peak = float(np.percentile(nonzero, 90))
    row_thresh = max(0.5, 0.12 * peak)
    active = row_ink >= row_thresh

    raw_bands: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for y, is_active in enumerate(active):
        if is_active and not in_run:
            start = y
            in_run = True
        elif not is_active and in_run:
            raw_bands.append((start, y))
            in_run = False
    if in_run:
        raw_bands.append((start, height))

    # Merge bands separated by fewer than min_gap blank rows.
    merged: list[tuple[int, int]] = []
    for y0, y1 in raw_bands:
        if merged and (y0 - merged[-1][1]) < min_gap:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    # Filter out thin noise bands and apply vertical padding clamped to [0, height].
    bands: list[tuple[int, int]] = []
    for y0, y1 in merged:
        if (y1 - y0) >= min_line_height:
            bands.append((max(0, y0 - pad), min(height, y1 + pad)))

    return bands


def split_multiline_crop(
    image: Image.Image,
    text: str,
    *,
    min_line_height: int = 6,
    min_gap: int = 2,
    pad: int = 2,
) -> list[tuple[Image.Image, str]] | None:
    """Split a multi-line crop into ``(crop_i, token_i)`` pairs on exact band match.

    Splits ``text`` on whitespace into tokens and detects horizontal line bands.
    Returns ``[(crop_i, token_i), ...]`` ONLY when ``len(tokens) >= 2`` and
    ``len(bands) == len(tokens)``; otherwise returns ``None``.
    """
    tokens = text.split()
    if len(tokens) < 2:
        return None

    bands = detect_horizontal_line_bands(
        image,
        min_line_height=min_line_height,
        min_gap=min_gap,
        pad=pad,
    )
    if len(bands) != len(tokens):
        return None

    width = image.width
    return [
        (image.crop((0, y0, width, y1)), token)
        for (y0, y1), token in zip(bands, tokens)
    ]


def _resolve_image_path(image_path: str, data_root: Path | None) -> Path:
    raw = Path(image_path)
    if raw.is_absolute() or data_root is None:
        return raw
    candidate = data_root / raw
    if candidate.exists():
        return candidate
    if raw.exists():
        return raw
    return candidate


def expand_multiline_records(
    records: Sequence[SampleRecord],
    output_dir: str | Path,
    *,
    data_root: str | Path | None = None,
    image_height: int = 48,
    downsample_factor: int = 4,
    keep_unmatched: bool = False,
    min_line_height: int = 6,
    min_gap: int = 2,
    pad: int = 2,
) -> tuple[list[SampleRecord], dict[str, Any]]:
    """Expand multi-line column crop records into saved single-line ``.jpg`` crops.

    - Single-line records are preserved with ``source_type="single_line"``.
    - Multi-line candidates whose detected horizontal bands exactly match their
      whitespace-separated tokens are cropped and saved as ``.jpg`` files under
      ``output_dir``, emitting ``SampleRecord`` entries with
      ``source_type="split_from_multiline"`` and the original ``receipt_id`` and
      ``field_type``.
    - Unmatched multi-line candidates are skipped by default, or retained with
      ``source_type="multiline_unsplit"`` when ``keep_unmatched=True``.
    """
    out_root = Path(output_dir)
    root_path = Path(data_root) if data_root is not None else None

    expanded: list[SampleRecord] = []
    single_line_records = 0
    multiline_candidates = 0
    multiline_matched = 0
    multiline_unmatched = 0
    recovered_lines = 0
    kept_unmatched = 0
    skipped_unmatched = 0
    unreadable_images = 0

    for rec in records:
        img_path = _resolve_image_path(rec.image_path, root_path)
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                if not is_multiline_candidate(
                    width,
                    height,
                    rec.text,
                    image_height=image_height,
                    downsample_factor=downsample_factor,
                ):
                    expanded.append(
                        SampleRecord(
                            image_path=rec.image_path,
                            text=rec.text,
                            receipt_id=rec.receipt_id,
                            split=rec.split,
                            field_type=rec.field_type,
                            source_type="single_line",
                        )
                    )
                    single_line_records += 1
                    continue

                multiline_candidates += 1
                parts = split_multiline_crop(
                    img,
                    rec.text,
                    min_line_height=min_line_height,
                    min_gap=min_gap,
                    pad=pad,
                )
        except (FileNotFoundError, OSError, UnidentifiedImageError):
            unreadable_images += 1
            expanded.append(
                SampleRecord(
                    image_path=rec.image_path,
                    text=rec.text,
                    receipt_id=rec.receipt_id,
                    split=rec.split,
                    field_type=rec.field_type,
                    source_type="single_line",
                )
            )
            continue

        if parts is not None:
            multiline_matched += 1
            split_dir = out_root / rec.split
            split_dir.mkdir(parents=True, exist_ok=True)
            orig_stem = Path(rec.image_path).stem
            for line_idx, (crop, token) in enumerate(parts):
                crop_path = split_dir / f"{orig_stem}_line{line_idx:03d}.jpg"
                to_save = crop if crop.mode in ("RGB", "L") else crop.convert("RGB")
                to_save.save(crop_path, format="JPEG", quality=95)
                expanded.append(
                    SampleRecord(
                        image_path=str(crop_path),
                        text=token,
                        receipt_id=rec.receipt_id,
                        split=rec.split,
                        field_type=rec.field_type,
                        source_type="split_from_multiline",
                    )
                )
            recovered_lines += len(parts)
        else:
            multiline_unmatched += 1
            if keep_unmatched:
                expanded.append(
                    SampleRecord(
                        image_path=rec.image_path,
                        text=rec.text,
                        receipt_id=rec.receipt_id,
                        split=rec.split,
                        field_type=rec.field_type,
                        source_type="multiline_unsplit",
                    )
                )
                kept_unmatched += 1
            else:
                skipped_unmatched += 1

    stats: dict[str, Any] = {
        "input_records": len(records),
        "output_records": len(expanded),
        "single_line_records": single_line_records,
        "multiline_candidates": multiline_candidates,
        "multiline_matched": multiline_matched,
        "multiline_unmatched": multiline_unmatched,
        "recovered_lines": recovered_lines,
        "kept_unmatched": kept_unmatched,
        "skipped_unmatched": skipped_unmatched,
        "unreadable_images": unreadable_images,
        "match_rate": (
            multiline_matched / multiline_candidates if multiline_candidates > 0 else 0.0
        ),
    }
    return expanded, stats
