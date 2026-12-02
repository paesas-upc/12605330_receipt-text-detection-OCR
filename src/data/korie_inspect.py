"""KORIE dataset inspection, verification, and vocabulary analysis utilities."""

from __future__ import annotations

import csv
import json
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    from PIL import Image, UnidentifiedImageError

    _HAS_PIL = True
except ImportError:  # pragma: no cover - exercised only without Pillow
    Image = None  # type: ignore[assignment]
    UnidentifiedImageError = Exception  # type: ignore[assignment,misc]
    _HAS_PIL = False

KORIE_GITHUB_URL = "https://github.com/MahmoudSalah/KORIE"
KORIE_PAPER_URL = "https://www.mdpi.com/2227-7390/14/1/187"
CORU_FALLBACK_URL = "https://huggingface.co/datasets/abdoelsayed/CORU"

CANONICAL_SPLITS = ("train", "val", "test")
SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
GENERIC_DIR_NAMES = frozenset(
    {
        "img",
        "imgs",
        "image",
        "images",
        "crop",
        "crops",
        "ocr",
        "train",
        "training",
        "val",
        "valid",
        "validation",
        "dev",
        "test",
        "testing",
        "data",
        "korie",
    }
)
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


@dataclass(slots=True)
class CropRecord:
    """Single OCR crop annotation record."""

    split: str
    receipt_id: str
    image_path: Path
    transcription: str | None
    source_file: str = ""
    raw_id: str = ""


@dataclass(slots=True)
class SplitStats:
    """Verification and count summary for a single dataset split."""

    split: str
    crop_count: int = 0
    receipt_count: int = 0
    valid_image_count: int = 0
    missing_image_count: int = 0
    unreadable_image_count: int = 0
    empty_transcription_count: int = 0
    nfc_changed_count: int = 0
    missing_image_examples: list[str] = field(default_factory=list)
    unreadable_image_examples: list[str] = field(default_factory=list)
    empty_transcription_examples: list[str] = field(default_factory=list)


@dataclass(slots=True)
class VocabStats:
    """Character vocabulary statistics computed on NFC-normalized text."""

    vocab_size: int = 0
    total_chars: int = 0
    nfc_changed_samples: int = 0
    min_length: int = 0
    max_length: int = 0
    mean_length: float = 0.0
    median_length: float = 0.0
    category_counts: dict[str, int] = field(default_factory=dict)
    char_frequencies: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class DisjointnessReport:
    """Receipt-level train/val/test split disjointness result."""

    is_disjoint: bool
    receipt_counts: dict[str, int]
    total_unique_receipts: int
    overlaps: dict[str, list[str]]


@dataclass(slots=True)
class InspectionReport:
    """Full KORIE dataset inspection and verification report."""

    root_dir: str
    exists: bool
    detected_format: str
    pillow_available: bool
    splits: dict[str, SplitStats]
    disjointness: DisjointnessReport
    vocab: VocabStats
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to a JSON-serializable dictionary."""
        return asdict(self)


def get_download_instructions(target_dir: str | Path | None = None) -> str:
    """Return human-readable download instructions and reference URLs for KORIE."""
    dest = str(target_dir) if target_dir is not None else "data/korie"
    return (
        "KORIE Dataset Download & Setup Guide\n"
        "====================================\n"
        f"- Official GitHub repository: {KORIE_GITHUB_URL}\n"
        f"- Paper (Mathematics 2026):   {KORIE_PAPER_URL}\n"
        f"- Fallback dataset (CORU):    {CORU_FALLBACK_URL}\n\n"
        "KORIE Archives (Google Drive links in GitHub README.md):\n"
        "  - OCR Dataset (word-level crops + transcriptions, ~17,587 crops):\n"
        "      Train (~58.4 MB), Val (~19.1 MB), Test (~18.6 MB)\n"
        "  - Key Information Detection:\n"
        "      Train (~1 GB), Val (~346 MB), Test (~332 MB)\n"
        "  - Item Information Extraction:\n"
        "      Train, Val, Test (2,886 annotations)\n"
        "  - Expected receipt counts: 748 (paper) to 774 (GitHub v1.0 README),\n"
        "    partitioned at receipt level (~60% Train / 20% Val / 20% Test).\n\n"
        "Expected local setup:\n"
        f"  1. Clone {KORIE_GITHUB_URL} (for splits/, Samples/, evaluation/) and open\n"
        "     README.md to download the Google Drive OCR/Detection archives.\n"
        f"  2. Extract the archive(s) into: {dest}\n"
        "  3. Re-run this inspector against that directory to verify receipt counts,\n"
        "     train/val/test receipt disjointness, crop image paths, and NFC vocab.\n\n"
        "Fallback (CORU / ReceiptSense, publicly accessible without auth):\n"
        "  datasets.load_dataset('abdoelsayed/CORU', 'ocr')\n"
    )


def infer_receipt_id(image_path: Path, explicit_receipt_id: str | None = None) -> str:
    """Infer a receipt-level identifier from an explicit field or crop path."""
    if explicit_receipt_id is not None and str(explicit_receipt_id).strip():
        return str(explicit_receipt_id).strip()

    parent_name = image_path.parent.name
    if parent_name and parent_name.lower() not in GENERIC_DIR_NAMES:
        return parent_name

    stem = image_path.stem
    # Match common crop suffixes like receipt_001_crop_02, receipt_001_line3, receipt_001_002
    match = re.match(r"^(.+?)(?:_(?:crop|line|box|word|text)[_-]?\d+|[_-]\d+)$", stem, re.IGNORECASE)
    if match:
        return match.group(1)
    # Match KORIE flat crop naming like IMG00001_MerchantAddress -> IMG00001
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem


def _normalize_split_name(name: str) -> str | None:
    return SPLIT_ALIASES.get(name.strip().lower())


def _resolve_image_path(raw_path: str, base_dirs: Iterable[Path]) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    bases = list(base_dirs)
    for base in bases:
        resolved = base / candidate
        if resolved.exists():
            return resolved
    return (bases[0] / candidate) if bases else candidate


def _extract_record_fields(item: dict[str, Any]) -> tuple[str | None, str | None, str | None, str | None]:
    """Extract (image_path, transcription, receipt_id, split) from a dict record."""
    img_keys = ("image_path", "crop_path", "image", "img_path", "img", "file_name", "filename", "path")
    text_keys = ("transcription", "text", "label", "gt", "word", "content", "value")
    receipt_keys = ("receipt_id", "receipt", "doc_id", "document_id", "image_id", "parent_id")
    split_keys = ("split", "subset", "partition")

    raw_img = next((str(item[k]) for k in img_keys if item.get(k) not in (None, "")), None)
    raw_text = next((item[k] for k in text_keys if k in item), None)
    if raw_text is not None and not isinstance(raw_text, str):
        raw_text = str(raw_text)
    raw_receipt = next((str(item[k]) for k in receipt_keys if item.get(k) not in (None, "")), None)
    raw_split = next((str(item[k]) for k in split_keys if item.get(k) not in (None, "")), None)
    return raw_img, raw_text, raw_receipt, raw_split


def _parse_json_or_jsonl(
    file_path: Path,
    default_split: str | None,
    base_dirs: list[Path],
) -> list[CropRecord]:
    """Parse JSON (list/dict) or JSONL annotations into CropRecord objects."""
    raw_content = file_path.read_text(encoding="utf-8").strip()
    if not raw_content:
        return []

    records: list[CropRecord] = []
    if file_path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_content.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_content)
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            # Support {"train": [...], "val": [...], "test": [...]} or {"annotations": [...]}
            split_items: list[dict[str, Any]] = []
            found_split_dict = False
            for key, val in parsed.items():
                norm_split = _normalize_split_name(key)
                if norm_split and isinstance(val, list):
                    found_split_dict = True
                    for entry in val:
                        if isinstance(entry, dict):
                            split_items.append({**entry, "split": entry.get("split", norm_split)})
            if found_split_dict:
                items = split_items
            elif isinstance(parsed.get("annotations"), list):
                items = parsed["annotations"]
            elif isinstance(parsed.get("samples"), list):
                items = parsed["samples"]
            elif isinstance(parsed.get("data"), list):
                items = parsed["data"]
            else:
                items = [parsed]
        else:
            items = []

    for entry in items:
        if not isinstance(entry, dict):
            continue
        # Support receipt-level JSON containing nested lines/crops
        nested = entry.get("crops") or entry.get("lines") or entry.get("ocr")
        if isinstance(nested, list) and not any(
            k in entry for k in ("crop_path", "transcription", "text", "label")
        ):
            parent_receipt = entry.get("receipt_id") or entry.get("id") or file_path.stem
            parent_split = _normalize_split_name(str(entry.get("split", ""))) or default_split
            if parent_split is None:
                continue
            for sub in nested:
                if not isinstance(sub, dict):
                    continue
                raw_img, raw_text, raw_receipt, raw_split = _extract_record_fields(sub)
                split = _normalize_split_name(raw_split or "") or parent_split
                if raw_img is None:
                    continue
                resolved = _resolve_image_path(raw_img, base_dirs)
                records.append(
                    CropRecord(
                        split=split,
                        receipt_id=infer_receipt_id(resolved, raw_receipt or str(parent_receipt)),
                        image_path=resolved,
                        transcription=raw_text,
                        source_file=str(file_path),
                    )
                )
            continue

        raw_img, raw_text, raw_receipt, raw_split = _extract_record_fields(entry)
        split = _normalize_split_name(raw_split or "") or default_split
        if split is None or raw_img is None:
            continue
        resolved = _resolve_image_path(raw_img, base_dirs)
        records.append(
            CropRecord(
                split=split,
                receipt_id=infer_receipt_id(resolved, raw_receipt),
                image_path=resolved,
                transcription=raw_text,
                source_file=str(file_path),
            )
        )
    return records


def _parse_delimited_file(
    file_path: Path,
    default_split: str,
    base_dirs: list[Path],
) -> list[CropRecord]:
    """Parse TSV, CSV, or PaddleOCR-style `path\\ttext` label files."""
    records: list[CropRecord] = []
    suffix = file_path.suffix.lower()
    text = file_path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return records

    delimiter = "," if suffix == ".csv" else "\t"
    # Check if first line is a CSV/TSV header
    first_parts = next(csv.reader([lines[0]], delimiter=delimiter))
    lower_parts = [p.strip().lower() for p in first_parts]
    has_header = any(h in lower_parts for h in ("image", "image_path", "crop_path", "path", "file_name")) and any(
        h in lower_parts for h in ("text", "transcription", "label", "gt")
    )

    if has_header:
        reader = csv.DictReader(lines, delimiter=delimiter)
        for row in reader:
            norm_row = {k.strip().lower(): v for k, v in row.items() if k is not None}
            raw_img, raw_text, raw_receipt, raw_split = _extract_record_fields(norm_row)
            if raw_img is None:
                continue
            split = _normalize_split_name(raw_split or "") or default_split
            resolved = _resolve_image_path(raw_img, base_dirs)
            records.append(
                CropRecord(
                    split=split,
                    receipt_id=infer_receipt_id(resolved, raw_receipt),
                    image_path=resolved,
                    transcription=raw_text,
                    source_file=str(file_path),
                )
            )
        return records

    for line in lines:
        if "\t" in line:
            parts = line.split("\t", 1)
        elif suffix == ".csv":
            parts = next(csv.reader([line], delimiter=","))
        else:
            parts = line.split(None, 1)
        if not parts:
            continue
        raw_img = parts[0].strip()
        raw_text = parts[1] if len(parts) > 1 else ""
        resolved = _resolve_image_path(raw_img, base_dirs)
        records.append(
            CropRecord(
                split=default_split,
                receipt_id=infer_receipt_id(resolved, None),
                image_path=resolved,
                transcription=raw_text,
                source_file=str(file_path),
            )
        )
    return records


def _load_split_subdirs(
    search_root: Path,
    splits: dict[str, list[CropRecord]],
    formats_seen: list[str],
    prefix: str = "",
) -> None:
    """Load split subdirectories (`train/`, `val/`, `test/`) under `search_root`."""
    for child in sorted(search_root.iterdir()):
        if not child.is_dir():
            continue
        canon = _normalize_split_name(child.name)
        if canon is None:
            continue
        base_dirs = [
            child,
            child / "images",
            child / "crops",
            search_root,
            search_root / "images",
            search_root / "crops",
        ]
        manifest_candidates = [
            child / name
            for name in (
                "annotations.json",
                "labels.json",
                "gt.json",
                "metadata.jsonl",
                "annotations.jsonl",
                "labels.jsonl",
                "gt.txt",
                "labels.txt",
                "rec_gt.txt",
                "labels.tsv",
                "labels.csv",
            )
            if (child / name).is_file()
        ]
        if manifest_candidates:
            for mf in manifest_candidates:
                if mf.suffix.lower() in (".json", ".jsonl"):
                    splits[canon].extend(_parse_json_or_jsonl(mf, canon, base_dirs))
                else:
                    splits[canon].extend(_parse_delimited_file(mf, canon, base_dirs))
            formats_seen.append(f"{prefix}split-dir:{child.name}")
            continue

        # Fallback inside split dir: paired images/ + labels/*.txt sidecars
        # or flat co-located <stem>.<img_ext> + <stem>.txt pairs
        img_dir = child / "images" if (child / "images").is_dir() else child
        lbl_dir = child / "labels" if (child / "labels").is_dir() else None
        if lbl_dir is not None:
            for img_file in sorted(img_dir.rglob("*")):
                if img_file.is_file() and img_file.suffix.lower() in IMAGE_EXTENSIONS:
                    txt_file = lbl_dir / f"{img_file.stem}.txt"
                    text = txt_file.read_text(encoding="utf-8").strip() if txt_file.is_file() else None
                    splits[canon].append(
                        CropRecord(
                            split=canon,
                            receipt_id=infer_receipt_id(img_file, None),
                            image_path=img_file,
                            transcription=text,
                            source_file=str(txt_file if txt_file.is_file() else img_file),
                        )
                    )
            formats_seen.append(f"{prefix}split-sidecar:{child.name}")
            continue

        img_files = [
            img_file
            for img_file in sorted(img_dir.rglob("*"))
            if img_file.is_file() and img_file.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if img_files:
            for img_file in img_files:
                txt_file = img_file.with_suffix(".txt")
                text = txt_file.read_text(encoding="utf-8").strip() if txt_file.is_file() else None
                splits[canon].append(
                    CropRecord(
                        split=canon,
                        receipt_id=infer_receipt_id(img_file, None),
                        image_path=img_file,
                        transcription=text,
                        source_file=str(txt_file if txt_file.is_file() else img_file),
                    )
                )
            formats_seen.append(f"{prefix}split-colocated:{child.name}")


def load_korie_splits(root_dir: str | Path) -> tuple[dict[str, list[CropRecord]], str, list[str]]:
    """Load KORIE crop records grouped by canonical split (`train`, `val`, `test`).

    Supports multiple common dataset layouts:
      1. Split subdirectories (`train/`, `val/` or `valid/`, `test/`), either directly
         under `root_dir` or under `root_dir/ocr/`, containing JSON/JSONL/TXT/TSV/CSV
         manifests, `images/` + `labels/` text sidecars, or flat co-located
         `<stem>.<img_ext>` + `<stem>.txt` pairs.
      2. Top-level split manifest files (`train.json`, `val.jsonl`, `gt_train.txt`, etc.).
      3. Single top-level manifest (`annotations.json`, `splits.json`, `metadata.jsonl`)
         with per-record `split` fields or split-keyed dictionaries.
    """
    root = Path(root_dir)
    splits: dict[str, list[CropRecord]] = {s: [] for s in CANONICAL_SPLITS}
    warnings: list[str] = []
    formats_seen: list[str] = []

    if not root.exists() or not root.is_dir():
        return splits, "missing", [f"Dataset directory does not exist: {root}"]

    # Strategy 1: Split subdirectories (e.g., root/train or root/ocr/train)
    _load_split_subdirs(root, splits, formats_seen)
    if any(splits.values()):
        return splits, "+".join(formats_seen), warnings

    ocr_dir = root / "ocr"
    if ocr_dir.is_dir():
        _load_split_subdirs(ocr_dir, splits, formats_seen, prefix="ocr/")
        if any(splits.values()):
            return splits, "+".join(formats_seen), warnings

    # Strategy 2: Top-level or splits/ split-named files (e.g., train.json, splits/val.txt, rec_gt_test.txt)
    top_base_dirs = [root, root / "images", root / "crops", root / "ocr"]
    search_dirs = [root] + ([root / "splits"] if (root / "splits").is_dir() else [])
    for search_dir in search_dirs:
        for file_path in sorted(search_dir.iterdir()):
            if not file_path.is_file():
                continue
            stem_lower = file_path.stem.lower()
            matched_split: str | None = None
            for alias, canon in SPLIT_ALIASES.items():
                if stem_lower == alias or stem_lower.endswith(f"_{alias}") or stem_lower.startswith(f"{alias}_"):
                    matched_split = canon
                    break
            if matched_split is None:
                continue
            if file_path.suffix.lower() in (".json", ".jsonl"):
                splits[matched_split].extend(_parse_json_or_jsonl(file_path, matched_split, top_base_dirs))
                formats_seen.append(f"top-manifest:{file_path.name}")
            elif file_path.suffix.lower() in (".txt", ".tsv", ".csv"):
                splits[matched_split].extend(_parse_delimited_file(file_path, matched_split, top_base_dirs))
                formats_seen.append(f"top-delimited:{file_path.name}")
        if any(splits.values()):
            return splits, "+".join(formats_seen), warnings

    # Strategy 3: Single unified manifest (annotations.json, splits.json, metadata.jsonl)
    for name in ("annotations.json", "splits.json", "metadata.jsonl", "labels.json"):
        candidate = root / name
        if candidate.is_file():
            records = _parse_json_or_jsonl(candidate, None, top_base_dirs)
            for rec in records:
                if rec.split in splits:
                    splits[rec.split].append(rec)
            if any(splits.values()):
                return splits, f"unified:{name}", warnings

    warnings.append(
        f"No recognized KORIE split manifests found under {root}. "
        "Supported layouts: train/val/test subdirs, top-level split manifests, or annotations.json."
    )
    return splits, "unrecognized", warnings


def verify_split_disjointness(splits: dict[str, list[CropRecord]]) -> DisjointnessReport:
    """Check receipt-level disjointness across train, val, and test splits."""
    receipt_sets: dict[str, set[str]] = {
        split: {rec.receipt_id for rec in records} for split, records in splits.items()
    }
    receipt_counts = {split: len(rset) for split, rset in receipt_sets.items()}
    all_receipts: set[str] = set().union(*receipt_sets.values()) if receipt_sets else set()

    overlaps: dict[str, list[str]] = {}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in pairs:
        shared = sorted(receipt_sets.get(left, set()) & receipt_sets.get(right, set()))
        overlaps[f"{left}&{right}"] = shared

    is_disjoint = all(len(shared) == 0 for shared in overlaps.values())
    return DisjointnessReport(
        is_disjoint=is_disjoint,
        receipt_counts=receipt_counts,
        total_unique_receipts=len(all_receipts),
        overlaps=overlaps,
    )


def _classify_char(ch: str) -> str:
    code = ord(ch)
    if (
        0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0x1100 <= code <= 0x11FF  # Hangul Jamo
        or 0x3130 <= code <= 0x318F  # Hangul Compatibility Jamo
    ):
        return "hangul"
    if ch.isspace():
        return "whitespace"
    if ch.isdigit():
        return "digit"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "latin"
    cat = unicodedata.category(ch)
    if cat.startswith(("P", "S")):
        return "punctuation_or_symbol"
    return "other"


def compute_vocab_stats(transcriptions: Iterable[str | None]) -> VocabStats:
    """Compute NFC-normalized character vocabulary and length statistics."""
    char_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    lengths: list[int] = []
    nfc_changed = 0

    for text in transcriptions:
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        if not stripped:
            continue
        nfc_text = unicodedata.normalize("NFC", text)
        if nfc_text != text:
            nfc_changed += 1
        lengths.append(len(nfc_text))
        char_counter.update(nfc_text)
        for ch in nfc_text:
            category_counter[_classify_char(ch)] += 1

    sorted_freqs = dict(sorted(char_counter.items(), key=lambda kv: (-kv[1], ord(kv[0]))))
    return VocabStats(
        vocab_size=len(sorted_freqs),
        total_chars=sum(sorted_freqs.values()),
        nfc_changed_samples=nfc_changed,
        min_length=min(lengths) if lengths else 0,
        max_length=max(lengths) if lengths else 0,
        mean_length=round(statistics.mean(lengths), 2) if lengths else 0.0,
        median_length=round(statistics.median(lengths), 2) if lengths else 0.0,
        category_counts=dict(sorted(category_counter.items())),
        char_frequencies=sorted_freqs,
    )


def _validate_image(path: Path, verify_images: bool) -> str | None:
    """Return None if valid, 'missing' if absent/empty, or 'unreadable' if corrupt."""
    if not path.is_file() or path.stat().st_size == 0:
        return "missing"
    if verify_images and _HAS_PIL and Image is not None:
        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            return "unreadable"
    return None


def inspect_korie_dataset(
    root_dir: str | Path,
    *,
    verify_images: bool = True,
    expected_receipts: int | None = None,
    max_examples: int = 10,
) -> InspectionReport:
    """Inspect a local KORIE directory and return a full verification report."""
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return InspectionReport(
            root_dir=str(root),
            exists=False,
            detected_format="missing",
            pillow_available=_HAS_PIL,
            splits={s: SplitStats(split=s) for s in CANONICAL_SPLITS},
            disjointness=DisjointnessReport(
                is_disjoint=True,
                receipt_counts={s: 0 for s in CANONICAL_SPLITS},
                total_unique_receipts=0,
                overlaps={"train&val": [], "train&test": [], "val&test": []},
            ),
            vocab=VocabStats(),
            errors=[f"Directory not found: {root}"],
            passed=False,
        )

    splits, detected_format, load_warnings = load_korie_splits(root)
    warnings = list(load_warnings)
    errors: list[str] = []

    if verify_images and not _HAS_PIL:
        warnings.append("Pillow (PIL) is not installed; image header decoding was skipped.")

    split_stats: dict[str, SplitStats] = {}
    all_transcriptions: list[str | None] = []

    for split_name in CANONICAL_SPLITS:
        records = splits.get(split_name, [])
        stats = SplitStats(split=split_name, crop_count=len(records))
        receipt_ids: set[str] = set()

        for rec in records:
            receipt_ids.add(rec.receipt_id)
            img_err = _validate_image(rec.image_path, verify_images=verify_images)
            if img_err == "missing":
                stats.missing_image_count += 1
                if len(stats.missing_image_examples) < max_examples:
                    stats.missing_image_examples.append(str(rec.image_path))
            elif img_err == "unreadable":
                stats.unreadable_image_count += 1
                if len(stats.unreadable_image_examples) < max_examples:
                    stats.unreadable_image_examples.append(str(rec.image_path))
            else:
                stats.valid_image_count += 1

            if rec.transcription is None or not str(rec.transcription).strip():
                stats.empty_transcription_count += 1
                if len(stats.empty_transcription_examples) < max_examples:
                    stats.empty_transcription_examples.append(str(rec.image_path))
            else:
                if unicodedata.normalize("NFC", rec.transcription) != rec.transcription:
                    stats.nfc_changed_count += 1
            all_transcriptions.append(rec.transcription)

        stats.receipt_count = len(receipt_ids)
        split_stats[split_name] = stats

    disjointness = verify_split_disjointness(splits)
    vocab = compute_vocab_stats(all_transcriptions)

    total_crops = sum(st.crop_count for st in split_stats.values())
    if total_crops == 0:
        errors.append("No crop records were loaded from any split.")
    for split_name, st in split_stats.items():
        if st.crop_count == 0:
            warnings.append(f"Split '{split_name}' has 0 crop records.")
        if st.missing_image_count > 0:
            errors.append(f"Split '{split_name}' has {st.missing_image_count} missing/empty crop images.")
        if st.unreadable_image_count > 0:
            errors.append(f"Split '{split_name}' has {st.unreadable_image_count} unreadable crop images.")
        if st.empty_transcription_count > 0:
            errors.append(f"Split '{split_name}' has {st.empty_transcription_count} empty/missing transcriptions.")

    if not disjointness.is_disjoint:
        leaks = {k: len(v) for k, v in disjointness.overlaps.items() if v}
        errors.append(f"Receipt-level split leakage detected: {leaks}")

    if expected_receipts is not None and disjointness.total_unique_receipts != expected_receipts:
        warnings.append(
            f"Expected {expected_receipts} unique receipts, found {disjointness.total_unique_receipts}."
        )

    passed = len(errors) == 0
    return InspectionReport(
        root_dir=str(root),
        exists=True,
        detected_format=detected_format,
        pillow_available=_HAS_PIL,
        splits=split_stats,
        disjointness=disjointness,
        vocab=vocab,
        warnings=warnings,
        errors=errors,
        passed=passed,
    )


def format_summary(report: InspectionReport, top_k_chars: int = 15) -> str:
    """Format an InspectionReport into a concise human-readable summary."""
    lines = [
        "KORIE Dataset Inspection Summary",
        "================================",
        f"Root directory : {report.root_dir}",
        f"Exists         : {report.exists}",
        f"Format         : {report.detected_format}",
        f"Status         : {'PASS' if report.passed else 'FAIL'}",
        "",
        "Split Breakdown:",
    ]
    for name in CANONICAL_SPLITS:
        st = report.splits.get(name, SplitStats(split=name))
        lines.append(
            f"  - {name:<5} | receipts={st.receipt_count:>4} | crops={st.crop_count:>6} | "
            f"valid_img={st.valid_image_count:>6} | missing={st.missing_image_count} | "
            f"unreadable={st.unreadable_image_count} | empty_txt={st.empty_transcription_count}"
        )

    lines.extend(
        [
            "",
            "Receipt-Level Disjointness:",
            f"  - Total unique receipts : {report.disjointness.total_unique_receipts}",
            f"  - Disjoint splits       : {report.disjointness.is_disjoint}",
        ]
    )
    for pair, shared in report.disjointness.overlaps.items():
        if shared:
            lines.append(f"  - Overlap {pair}: {len(shared)} receipts (e.g. {shared[:5]})")

    v = report.vocab
    top_chars = ", ".join(f"{repr(ch)}:{cnt}" for ch, cnt in list(v.char_frequencies.items())[:top_k_chars])
    lines.extend(
        [
            "",
            "Vocabulary (Unicode NFC):",
            f"  - Unique chars (vocab)  : {v.vocab_size}",
            f"  - Total chars           : {v.total_chars}",
            f"  - NFC-normalized diffs  : {v.nfc_changed_samples}",
            f"  - Length (min/med/mean/max): {v.min_length} / {v.median_length} / {v.mean_length} / {v.max_length}",
            f"  - Categories            : {v.category_counts}",
            f"  - Top chars             : {top_chars}",
        ]
    )

    if report.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  ! {w}" for w in report.warnings)

    if report.errors:
        lines.append("")
        lines.append("Errors:")
        lines.extend(f"  x {e}" for e in report.errors)

    return "\n".join(lines)
