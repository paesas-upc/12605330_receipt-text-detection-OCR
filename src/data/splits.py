"""KORIE dataset split loading, receipt-disjoint splitting, and portable manifests."""

from __future__ import annotations

import json
import os
import random
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.data.korie_inspect import CANONICAL_SPLITS, load_korie_splits


def infer_field_type(image_path: str | Path) -> str | None:
    """Infer KORIE field type from filename stem after the first underscore.

    For example, ``IMG00001_Item_Unit_Price.jpg`` -> ``"Item_Unit_Price"``.
    Returns ``None`` when the filename stem contains no underscore.
    """
    stem = Path(image_path).stem
    if "_" not in stem:
        return None
    _, field_type = stem.split("_", 1)
    return field_type or None


@dataclass(slots=True)
class SampleRecord:
    """Single OCR crop sample belonging to a receipt and dataset split."""

    image_path: str
    text: str
    receipt_id: str
    split: str
    field_type: str | None = None
    source_type: str = "single_line"

    def __post_init__(self) -> None:
        self.image_path = str(self.image_path)
        if self.field_type is None:
            self.field_type = infer_field_type(self.image_path)
        if not self.source_type:
            self.source_type = "single_line"

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SampleRecord:
        """Deserialize a SampleRecord from a dictionary."""
        raw_field_type = data.get("field_type")
        field_type = str(raw_field_type) if raw_field_type is not None else None
        raw_source_type = data.get("source_type")
        source_type = str(raw_source_type) if raw_source_type is not None else "single_line"
        return cls(
            image_path=str(data["image_path"]),
            text=str(data["text"]),
            receipt_id=str(data["receipt_id"]),
            split=str(data["split"]),
            field_type=field_type,
            source_type=source_type,
        )


def load_official_korie_splits(
    data_dir: str | Path,
    *,
    normalize_nfc: bool = True,
) -> dict[str, list[SampleRecord]]:
    """Load official KORIE OCR splits from ``data_dir`` (e.g., ``data/korie``).

    Reads ``<data_dir>/ocr/{train,val,test}/<stem>.<img_ext>`` + ``<stem>.txt``
    (and any other KORIE layout supported by :func:`src.data.korie_inspect.load_korie_splits`).
    """
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"KORIE data directory not found: {root}")

    raw_splits, _detected_format, _warnings = load_korie_splits(root)
    splits: dict[str, list[SampleRecord]] = {split: [] for split in CANONICAL_SPLITS}

    for split_name in CANONICAL_SPLITS:
        for crop in raw_splits.get(split_name, []):
            if crop.transcription is None:
                continue
            text = crop.transcription.strip()
            if normalize_nfc:
                text = unicodedata.normalize("NFC", text)
            splits[split_name].append(
                SampleRecord(
                    image_path=str(crop.image_path),
                    text=text,
                    receipt_id=crop.receipt_id,
                    split=split_name,
                )
            )
        splits[split_name].sort(key=lambda rec: (rec.receipt_id, rec.image_path))

    return splits


def _allocate_split_counts(
    total: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int]:
    """Compute integer receipt counts for (train, val, test) summing to ``total``."""
    ratios = [train_ratio, val_ratio, test_ratio]
    if any(r < 0.0 for r in ratios):
        raise ValueError(
            f"Split ratios must be non-negative, got ({train_ratio}, {val_ratio}, {test_ratio})"
        )
    ratio_sum = sum(ratios)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.6f} "
            f"({train_ratio}, {val_ratio}, {test_ratio})"
        )

    if total == 0:
        return 0, 0, 0

    raw_counts = [
        int(round(total * train_ratio)),
        int(round(total * val_ratio)),
        int(round(total * test_ratio)),
    ]
    # Adjust rounding drift on the largest active split.
    diff = total - sum(raw_counts)
    if diff != 0:
        largest_idx = max(range(3), key=lambda i: ratios[i])
        raw_counts[largest_idx] += diff

    # When enough receipts exist, guarantee at least 1 receipt for every split with ratio > 0.
    active_indices = [i for i, r in enumerate(ratios) if r > 0.0]
    if total >= len(active_indices):
        for idx in active_indices:
            if raw_counts[idx] == 0:
                donor = max(active_indices, key=lambda i: raw_counts[i])
                if raw_counts[donor] > 1:
                    raw_counts[donor] -= 1
                    raw_counts[idx] += 1

    return raw_counts[0], raw_counts[1], raw_counts[2]


def build_receipt_disjoint_splits(
    records: Iterable[SampleRecord] | Mapping[str, Sequence[SampleRecord]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Partition records into receipt-disjoint train/val/test splits.

    All crops sharing a ``receipt_id`` are assigned to the same split so that
    zero receipts overlap across ``train``, ``val``, and ``test``.
    """
    if isinstance(records, Mapping):
        flat_records: list[SampleRecord] = [
            rec for split_records in records.values() for rec in split_records
        ]
    else:
        flat_records = list(records)

    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in flat_records:
        grouped[rec.receipt_id].append(rec)

    receipt_ids = sorted(grouped.keys())
    n_train, n_val, _n_test = _allocate_split_counts(
        len(receipt_ids), train_ratio, val_ratio, test_ratio
    )

    rng = random.Random(seed)
    rng.shuffle(receipt_ids)

    split_receipt_ids = {
        "train": receipt_ids[:n_train],
        "val": receipt_ids[n_train : n_train + n_val],
        "test": receipt_ids[n_train + n_val :],
    }

    result: dict[str, list[SampleRecord]] = {split: [] for split in CANONICAL_SPLITS}
    for split_name in CANONICAL_SPLITS:
        for receipt_id in split_receipt_ids[split_name]:
            for rec in grouped[receipt_id]:
                result[split_name].append(
                    SampleRecord(
                        image_path=rec.image_path,
                        text=rec.text,
                        receipt_id=rec.receipt_id,
                        split=split_name,
                        field_type=rec.field_type,
                        source_type=rec.source_type,
                    )
                )
        result[split_name].sort(key=lambda rec: (rec.receipt_id, rec.image_path))

    return result


def check_receipt_disjointness(
    splits: Mapping[str, Sequence[SampleRecord]],
) -> dict[str, Any]:
    """Verify receipt-level disjointness across train/val/test splits."""
    receipt_sets: dict[str, set[str]] = {
        split: {rec.receipt_id for rec in splits.get(split, [])}
        for split in CANONICAL_SPLITS
    }
    receipt_counts = {split: len(rset) for split, rset in receipt_sets.items()}
    crop_counts = {split: len(splits.get(split, [])) for split in CANONICAL_SPLITS}
    all_receipts: set[str] = set().union(*receipt_sets.values()) if receipt_sets else set()

    overlaps: dict[str, list[str]] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"{left}&{right}"] = sorted(receipt_sets[left] & receipt_sets[right])

    is_disjoint = all(len(shared) == 0 for shared in overlaps.values())
    return {
        "is_disjoint": is_disjoint,
        "receipt_counts": receipt_counts,
        "crop_counts": crop_counts,
        "total_unique_receipts": len(all_receipts),
        "total_crops": sum(crop_counts.values()),
        "overlaps": overlaps,
    }


def _to_portable_relative_path(image_path: str, anchor: Path) -> str:
    """Convert ``image_path`` to a POSIX relative path anchored at ``anchor``."""
    raw = Path(image_path)
    if not raw.is_absolute():
        # If already relative to anchor (and not cwd), preserve as normalized POSIX path.
        if (anchor / raw).exists() and not raw.exists():
            return Path(os.path.normpath(str(raw))).as_posix()
        resolved = raw.resolve()
    else:
        resolved = raw.resolve()
    return Path(os.path.relpath(resolved, anchor)).as_posix()


def save_split_manifest(
    splits: Mapping[str, Sequence[SampleRecord]],
    path: str | Path,
    base_dir: str | Path | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save split manifest JSON with portable relative POSIX image paths.

    Paths are stored relative to ``base_dir`` when provided (recommended for
    Colab/Google Drive portability, e.g., ``base_dir="data/korie"``), or
    relative to the manifest file's parent directory when ``base_dir`` is ``None``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anchor = Path(base_dir).resolve() if base_dir is not None else out_path.resolve().parent

    serialized_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, records in splits.items():
        serialized_splits[split_name] = [
            {
                "image_path": _to_portable_relative_path(rec.image_path, anchor),
                "text": rec.text,
                "receipt_id": rec.receipt_id,
                "split": rec.split,
                "field_type": rec.field_type,
                "source_type": rec.source_type,
            }
            for rec in records
        ]

    payload: dict[str, Any] = {
        "version": 1,
        "metadata": dict(metadata) if metadata is not None else {},
        "splits": serialized_splits,
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_split_manifest(
    path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, list[SampleRecord]]:
    """Load split manifest JSON and resolve relative paths against ``base_dir``.

    When ``base_dir`` is ``None``, relative image paths are resolved against the
    manifest file's parent directory.
    """
    in_path = Path(path)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    raw_splits = payload["splits"] if isinstance(payload, dict) and "splits" in payload else payload
    anchor = Path(base_dir).resolve() if base_dir is not None else in_path.resolve().parent

    splits: dict[str, list[SampleRecord]] = {}
    for split_name, entries in raw_splits.items():
        loaded_records: list[SampleRecord] = []
        for entry in entries:
            raw_img = Path(entry["image_path"])
            resolved_img = raw_img if raw_img.is_absolute() else (anchor / raw_img).resolve()
            raw_field_type = entry.get("field_type")
            field_type = str(raw_field_type) if raw_field_type is not None else None
            raw_source_type = entry.get("source_type")
            source_type = str(raw_source_type) if raw_source_type is not None else "single_line"
            loaded_records.append(
                SampleRecord(
                    image_path=str(resolved_img),
                    text=str(entry["text"]),
                    receipt_id=str(entry["receipt_id"]),
                    split=str(entry.get("split", split_name)),
                    field_type=field_type,
                    source_type=source_type,
                )
            )
        splits[split_name] = loaded_records

    return splits
