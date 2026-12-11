"""KORIE Information Extraction (IE) annotation loader and F1 evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata

from src.parsing.rule_based import _extract_date, _extract_time
from src.parsing.schema import ParsedReceipt, ReceiptItem, parse_number


_HEADER_FIELDS: tuple[str, ...] = (
    "merchant_name",
    "transaction_date",
    "transaction_time",
    "subtotal",
    "total_tax",
    "total",
)
_ITEM_FIELDS: tuple[str, ...] = (
    "item_name",
    "item_quantity",
    "item_unit_price",
    "item_total_price",
)
_ALL_FIELDS: tuple[str, ...] = _HEADER_FIELDS + _ITEM_FIELDS

_PUNCT_SPACE_RE = re.compile(r"[\s\-_.,:;/'\"()\[\]{}]+")

# Canonical mapping from KORIE entity labels (lowercased) to normalized keys.
_ENTITY_LABEL_MAP: dict[str, str] = {
    "merchantname": "merchant_name",
    "merchant_name": "merchant_name",
    "merchant": "merchant_name",
    "store": "merchant_name",
    "transactiondate": "transaction_date",
    "transaction_date": "transaction_date",
    "date": "transaction_date",
    "transactiontime": "transaction_time",
    "transaction_time": "transaction_time",
    "time": "transaction_time",
    "subtotal": "subtotal",
    "sub_total": "subtotal",
    "totaltax": "total_tax",
    "total_tax": "total_tax",
    "tax": "total_tax",
    "vat": "total_tax",
    "total": "total",
    "grandtotal": "total",
    "grand_total": "total",
    "item": "item_name",
    "description": "item_name",
    "name": "item_name",
    "item_name": "item_name",
    "quantity": "item_quantity",
    "qty": "item_quantity",
    "price": "item_unit_price",
    "unitprice": "item_unit_price",
    "unit_price": "item_unit_price",
    "totalprice": "item_total_price",
    "total_price": "item_total_price",
    "unit": "item_unit",
}


def _normalize_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = _PUNCT_SPACE_RE.sub("", text)
    return text if text else None


def _normalize_date(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = _extract_date(text)
    if parsed is not None:
        return parsed
    return _normalize_text(text)


def _normalize_time(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = _extract_time(text)
    if parsed is not None:
        return parsed
    return _normalize_text(text)


def _times_match(pred: str, ref: str) -> bool:
    if pred == ref:
        return True
    # Allow HH:MM to match HH:MM:SS when one side omits seconds.
    return pred[:5] == ref[:5] and (len(pred) == 5 or len(ref) == 5)


def _numbers_match(pred: float, ref: float, abs_tol: float = 1e-2) -> bool:
    return abs(pred - ref) <= max(abs_tol, 1e-4 * max(abs(pred), abs(ref)))


def _is_entity_list(value: Any) -> bool:
    """Return True if ``value`` looks like a list of ``{label, text}`` entity dicts."""
    if not isinstance(value, list) or not value:
        return False
    first = value[0]
    if not isinstance(first, Mapping):
        return False
    has_label = any(k in first for k in ("label", "entity", "tag", "category", "type"))
    has_text = any(k in first for k in ("text", "value", "word", "content"))
    return has_label and has_text


def _extract_lines_from_record(raw: Mapping[str, Any]) -> list[str]:
    """Extract OCR text lines from a raw annotation dict if available."""
    for key in ("lines", "ocr_lines", "raw_lines", "text_lines"):
        val = raw.get(key)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    for key in ("text", "ocr_text", "raw_text"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return [line.strip() for line in val.splitlines() if line.strip()]
    return []


def _synthesize_lines(normalized: Mapping[str, Any]) -> list[str]:
    """Build fallback OCR-like text lines when an annotation JSON lacks raw lines."""
    lines: list[str] = []
    if normalized.get("merchant_name"):
        lines.append(str(normalized["merchant_name"]))
    date_part = normalized.get("transaction_date")
    time_part = normalized.get("transaction_time")
    if date_part and time_part:
        lines.append(f"{date_part} {time_part}")
    elif date_part:
        lines.append(str(date_part))
    elif time_part:
        lines.append(str(time_part))

    for item in normalized.get("items", []):
        name = item.get("name") or ""
        qty = item.get("quantity")
        unit_p = item.get("unit_price")
        total_p = item.get("total_price")
        parts: list[str] = [str(name)] if name else []
        if unit_p is not None and qty is not None and total_p is not None:
            parts.extend([f"{unit_p:g}", f"{qty:g}", f"{total_p:g}"])
        elif total_p is not None:
            if qty is not None and qty != 1.0:
                parts.append(f"{qty:g} x")
            parts.append(f"{total_p:g}")
        elif unit_p is not None:
            parts.append(f"{unit_p:g}")
        if parts:
            lines.append(" ".join(parts))

    if normalized.get("subtotal") is not None:
        lines.append(f"Subtotal {normalized['subtotal']:g}")
    if normalized.get("total_tax") is not None:
        lines.append(f"Tax {normalized['total_tax']:g}")
    if normalized.get("total") is not None:
        lines.append(f"Total {normalized['total']:g}")
    return lines


def _parse_entities_into_record(
    entities: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """Convert a list of ``{label, text}`` KORIE entities into a canonical dict."""
    record: dict[str, Any] = {
        "merchant_name": None,
        "transaction_date": None,
        "transaction_time": None,
        "subtotal": None,
        "total_tax": None,
        "total": None,
        "items": [],
    }
    entity_texts: list[str] = []
    item_names: list[str] = []
    item_qtys: list[float | None] = []
    item_units: list[str | None] = []
    item_unit_prices: list[float | None] = []
    item_total_prices: list[float | None] = []

    for ent in entities:
        raw_label = (
            ent.get("label")
            or ent.get("entity")
            or ent.get("tag")
            or ent.get("category")
            or ent.get("type")
            or ""
        )
        raw_text = (
            ent.get("text")
            or ent.get("value")
            or ent.get("word")
            or ent.get("content")
            or ""
        )
        text = str(raw_text).strip()
        if text:
            entity_texts.append(text)
        label_key = _ENTITY_LABEL_MAP.get(str(raw_label).strip().lower())
        if not label_key or not text:
            continue

        if label_key in ("merchant_name", "transaction_date", "transaction_time"):
            if record[label_key] is None:
                record[label_key] = text
        elif label_key in ("subtotal", "total_tax", "total"):
            num = parse_number(text)
            if num is not None:
                record[label_key] = num
        elif label_key == "item_name":
            item_names.append(text)
        elif label_key == "item_quantity":
            item_qtys.append(parse_number(text))
        elif label_key == "item_unit":
            item_units.append(text)
        elif label_key == "item_unit_price":
            item_unit_prices.append(parse_number(text))
        elif label_key == "item_total_price":
            item_total_prices.append(parse_number(text))

    n_items = max(
        len(item_names),
        len(item_qtys),
        len(item_unit_prices),
        len(item_total_prices),
        0,
    )
    items: list[dict[str, Any]] = []
    for idx in range(n_items):
        items.append(
            {
                "name": item_names[idx] if idx < len(item_names) else "",
                "quantity": item_qtys[idx] if idx < len(item_qtys) else None,
                "unit": item_units[idx] if idx < len(item_units) else None,
                "unit_price": (
                    item_unit_prices[idx] if idx < len(item_unit_prices) else None
                ),
                "total_price": (
                    item_total_prices[idx] if idx < len(item_total_prices) else None
                ),
            }
        )
    record["items"] = items
    return record, entity_texts


def _normalize_reference_record(
    raw: Mapping[str, Any],
    *,
    default_id: str = "",
) -> dict[str, Any]:
    """Normalize any supported KORIE / canonical annotation dict into standard form."""
    lines = _extract_lines_from_record(raw)
    sample_id = str(
        raw.get("id")
        or raw.get("receipt_id")
        or raw.get("image_id")
        or raw.get("filename")
        or default_id
    )

    # Unwrap nested gt_parse / ground_truth / fields containers if present.
    source: Mapping[str, Any] = raw
    for wrapper_key in ("gt_parse", "ground_truth", "fields", "parsed"):
        nested = raw.get(wrapper_key)
        if isinstance(nested, Mapping):
            source = nested
            break

    # Case A: Entity-list layout (e.g. {"entities": [{"label": ..., "text": ...}]}).
    for ent_key in ("entities", "annotations", "form", "spans"):
        ent_val = source.get(ent_key)
        if _is_entity_list(ent_val):
            parsed, ent_texts = _parse_entities_into_record(ent_val)
            parsed["id"] = sample_id
            parsed["lines"] = lines if lines else ent_texts
            return parsed

    # Case B: Flat or nested KORIE / canonical schema.
    receipt = ParsedReceipt.from_dict(source)
    items_list: list[dict[str, Any]] = [item.to_dict() for item in receipt.items]

    # Also support parallel KORIE column arrays:
    # e.g. {"Description": [...], "Quantity": [...], "Price": [...], "TotalPrice": [...]}
    if not items_list:
        raw_names = (
            source.get("Description")
            or source.get("Item")
            or source.get("description")
            or source.get("item")
        )
        raw_qtys = source.get("Quantity") or source.get("quantity")
        raw_prices = source.get("Price") or source.get("unit_price")
        raw_totals = source.get("TotalPrice") or source.get("total_price")

        def _as_list(val: Any) -> list[Any]:
            if val is None:
                return []
            return list(val) if isinstance(val, list) else [val]

        names_l = _as_list(raw_names)
        qtys_l = _as_list(raw_qtys)
        prices_l = _as_list(raw_prices)
        totals_l = _as_list(raw_totals)
        n_parallel = max(len(names_l), len(qtys_l), len(prices_l), len(totals_l), 0)
        for idx in range(n_parallel):
            items_list.append(
                {
                    "name": str(names_l[idx]).strip() if idx < len(names_l) else "",
                    "quantity": (
                        parse_number(qtys_l[idx]) if idx < len(qtys_l) else None
                    ),
                    "unit": None,
                    "unit_price": (
                        parse_number(prices_l[idx]) if idx < len(prices_l) else None
                    ),
                    "total_price": (
                        parse_number(totals_l[idx]) if idx < len(totals_l) else None
                    ),
                }
            )

    normalized: dict[str, Any] = {
        "id": sample_id,
        "merchant_name": receipt.merchant_name,
        "transaction_date": receipt.transaction_date,
        "transaction_time": receipt.transaction_time,
        "subtotal": receipt.subtotal,
        "total_tax": receipt.total_tax,
        "total": receipt.total,
        "items": items_list,
    }
    normalized["lines"] = lines if lines else _synthesize_lines(normalized)
    return normalized


def _extract_records_from_json_payload(
    payload: Any,
    *,
    source_stem: str,
) -> list[dict[str, Any]]:
    """Extract one or more normalized reference records from a decoded JSON payload."""
    if isinstance(payload, list):
        if _is_entity_list(payload):
            return [
                _normalize_reference_record(
                    {"entities": payload}, default_id=source_stem
                )
            ]
        records: list[dict[str, Any]] = []
        for idx, elem in enumerate(payload):
            if isinstance(elem, Mapping):
                records.append(
                    _normalize_reference_record(
                        elem, default_id=f"{source_stem}_{idx}"
                    )
                )
        return records

    if isinstance(payload, Mapping):
        # Check if this dict is a wrapper around a list of receipts.
        for container_key in ("samples", "receipts", "data", "records", "annotations"):
            val = payload.get(container_key)
            if isinstance(val, list) and val and not _is_entity_list(val):
                if isinstance(val[0], Mapping):
                    return [
                        _normalize_reference_record(
                            elem, default_id=f"{source_stem}_{idx}"
                        )
                        for idx, elem in enumerate(val)
                        if isinstance(elem, Mapping)
                    ]
        return [_normalize_reference_record(payload, default_id=source_stem)]

    return []


_CSV_BARCODE_RE = re.compile(r"^(?:\[\d+\]|\d{7,})$")
_CSV_LEADING_IDX_RE = re.compile(r"^\s*\d{1,3}(?:[*.)]\s*|\s+)")
_CSV_NUMERIC_SEG_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*[#*])?$")


def _extract_csv_item_name(raw_item_line: str) -> str:
    """Extract clean item name from a KORIE comma-separated ``Item_Name`` row."""
    segments = [seg.strip() for seg in raw_item_line.split(", ") if seg.strip()]
    for seg in segments:
        cleaned = seg.rstrip("#* ").strip()
        if not cleaned:
            continue
        if _CSV_BARCODE_RE.match(cleaned) or _CSV_NUMERIC_SEG_RE.match(cleaned):
            continue
        name = _CSV_LEADING_IDX_RE.sub("", cleaned).strip()
        if name:
            return name
    return raw_item_line.strip()


def _load_korie_ie_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Load KORIE Item Information Extraction CSV grouped by ``image_name``."""
    grouped: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            image_name = (
                row.get("image_name")
                or row.get("Image_Name")
                or row.get("receipt_id")
                or f"{csv_path.stem}_{row_idx}"
            ).strip()
            raw_line = (row.get("Item_Name") or row.get("item_name") or "").strip()
            if not raw_line:
                continue

            qty = parse_number(row.get("Number of units") or row.get("Quantity"))
            unit_price = parse_number(row.get("Price"))
            total_price = parse_number(row.get("Total Price") or row.get("TotalPrice"))
            unit = (
                (row.get("Unit") or "").strip()
                or (row.get("Weight") or "").strip()
                or (row.get("Size of units") or "").strip()
                or (row.get("Pack") or "").strip()
                or None
            )

            entry = grouped.setdefault(
                image_name,
                {
                    "id": image_name,
                    "merchant_name": None,
                    "transaction_date": None,
                    "transaction_time": None,
                    "subtotal": None,
                    "total_tax": None,
                    "total": None,
                    "items": [],
                    "lines": [],
                },
            )
            entry["lines"].append(raw_line)
            entry["items"].append(
                {
                    "name": _extract_csv_item_name(raw_line),
                    "quantity": qty,
                    "unit": unit,
                    "unit_price": unit_price,
                    "total_price": total_price,
                }
            )
    return list(grouped.values())


def _is_json_file_content(file_path: Path) -> bool:
    """Peek at the first non-whitespace character to distinguish JSON from CSV."""
    with file_path.open("r", encoding="utf-8-sig") as fh:
        while True:
            chunk = fh.read(256)
            if not chunk:
                return False
            stripped = chunk.lstrip()
            if stripped:
                return stripped[0] in ("{", "[")


def load_korie_ie_annotations(path: str | Path) -> list[dict[str, Any]]:
    """Load KORIE Information Extraction annotations from JSON/CSV files or a directory.

    Supports:
    - KORIE's official Item Information Extraction CSV format (columns
      ``image_name,Item_Name,...,Number of units,Price,Total Price,...``),
      including when downloaded with a ``.csv`` or ``.json`` extension.
    - A single ``.json`` file containing a list of receipt annotations, a wrapped
      dict (``samples``/``receipts``/``data``/``annotations``), or a single receipt.
    - A directory containing per-receipt ``.json`` and/or ``.csv`` files.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"KORIE IE annotation path does not exist: {target}")

    data_files: list[Path]
    if target.is_dir():
        data_files = sorted(
            set(target.rglob("*.json")) | set(target.rglob("*.csv"))
        )
    else:
        data_files = [target]

    records: list[dict[str, Any]] = []
    for data_file in data_files:
        if data_file.suffix.lower() == ".csv" or not _is_json_file_content(data_file):
            records.extend(_load_korie_ie_csv(data_file))
        else:
            with data_file.open("r", encoding="utf-8-sig") as fh:
                payload = json.load(fh)
            records.extend(
                _extract_records_from_json_payload(payload, source_stem=data_file.stem)
            )
    return records


def _coerce_prediction(pred: ParsedReceipt | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(pred, ParsedReceipt):
        return pred.to_dict()
    return _normalize_reference_record(pred)


def _match_text_multiset(preds: list[str], refs: list[str]) -> int:
    """Greedy 1-to-1 exact normalized text matching."""
    remaining = list(refs)
    matched = 0
    for p in preds:
        if p in remaining:
            remaining.remove(p)
            matched += 1
    return matched


def _match_number_multiset(preds: list[float], refs: list[float]) -> int:
    """Greedy 1-to-1 numeric matching within tolerance."""
    used: list[bool] = [False] * len(refs)
    matched = 0
    for p in preds:
        for idx, r in enumerate(refs):
            if not used[idx] and _numbers_match(p, r):
                used[idx] = True
                matched += 1
                break
    return matched


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    return precision, recall, f1


def evaluate_structured_extraction(
    predictions: Sequence[ParsedReceipt | Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate structured receipt predictions against KORIE IE references.

    Returns a dictionary containing:
    - ``precision``: micro-averaged precision across all header & item fields
    - ``recall``: micro-averaged recall across all header & item fields
    - ``overall_f1``: micro-averaged F1 across all header & item fields
    - ``per_field_f1``: mapping of field name -> F1 float
    - ``per_field``: detailed per-field ``precision``, ``recall``, ``f1``, ``tp``, ``fp``, ``fn``
    - ``num_samples``: number of evaluated receipts
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: got {len(predictions)} predictions and "
            f"{len(references)} references."
        )

    counts: dict[str, dict[str, int]] = {
        field_name: {"tp": 0, "fp": 0, "fn": 0} for field_name in _ALL_FIELDS
    }

    for raw_pred, raw_ref in zip(predictions, references):
        pred = _coerce_prediction(raw_pred)
        ref = _normalize_reference_record(raw_ref)

        # Header text/date/time fields.
        for field_name, norm_fn, eq_fn in (
            ("merchant_name", _normalize_text, lambda a, b: a == b),
            ("transaction_date", _normalize_date, lambda a, b: a == b),
            ("transaction_time", _normalize_time, _times_match),
        ):
            p_val = norm_fn(pred.get(field_name))
            r_val = norm_fn(ref.get(field_name))
            if p_val is None and r_val is None:
                continue
            if p_val is not None and r_val is None:
                counts[field_name]["fp"] += 1
            elif p_val is None and r_val is not None:
                counts[field_name]["fn"] += 1
            elif eq_fn(p_val, r_val):
                counts[field_name]["tp"] += 1
            else:
                counts[field_name]["fp"] += 1
                counts[field_name]["fn"] += 1

        # Header numeric fields.
        for field_name in ("subtotal", "total_tax", "total"):
            p_num = parse_number(pred.get(field_name))
            r_num = parse_number(ref.get(field_name))
            if p_num is None and r_num is None:
                continue
            if p_num is not None and r_num is None:
                counts[field_name]["fp"] += 1
            elif p_num is None and r_num is not None:
                counts[field_name]["fn"] += 1
            elif _numbers_match(p_num, r_num):
                counts[field_name]["tp"] += 1
            else:
                counts[field_name]["fp"] += 1
                counts[field_name]["fn"] += 1

        # Item-level fields (order-independent 1-to-1 multiset matching).
        pred_items = [
            it.to_dict() if isinstance(it, ReceiptItem) else dict(it)
            for it in (pred.get("items") or [])
        ]
        ref_items = [
            it.to_dict() if isinstance(it, ReceiptItem) else dict(it)
            for it in (ref.get("items") or [])
        ]

        pred_names = [
            n for n in (_normalize_text(it.get("name")) for it in pred_items) if n
        ]
        ref_names = [
            n for n in (_normalize_text(it.get("name")) for it in ref_items) if n
        ]
        m_names = _match_text_multiset(pred_names, ref_names)
        counts["item_name"]["tp"] += m_names
        counts["item_name"]["fp"] += len(pred_names) - m_names
        counts["item_name"]["fn"] += len(ref_names) - m_names

        for eval_key, item_key in (
            ("item_quantity", "quantity"),
            ("item_unit_price", "unit_price"),
            ("item_total_price", "total_price"),
        ):
            p_nums = [
                v for v in (parse_number(it.get(item_key)) for it in pred_items) if v is not None
            ]
            r_nums = [
                v for v in (parse_number(it.get(item_key)) for it in ref_items) if v is not None
            ]
            matched = _match_number_multiset(p_nums, r_nums)
            counts[eval_key]["tp"] += matched
            counts[eval_key]["fp"] += len(p_nums) - matched
            counts[eval_key]["fn"] += len(r_nums) - matched

    total_tp = sum(c["tp"] for c in counts.values())
    total_fp = sum(c["fp"] for c in counts.values())
    total_fn = sum(c["fn"] for c in counts.values())
    precision, recall, overall_f1 = _compute_prf(total_tp, total_fp, total_fn)

    per_field_f1: dict[str, float] = {}
    per_field: dict[str, dict[str, Any]] = {}
    for field_name, c in counts.items():
        fp_p, fp_r, fp_f1 = _compute_prf(c["tp"], c["fp"], c["fn"])
        per_field_f1[field_name] = fp_f1
        per_field[field_name] = {
            "precision": fp_p,
            "recall": fp_r,
            "f1": fp_f1,
            "tp": c["tp"],
            "fp": c["fp"],
            "fn": c["fn"],
        }

    return {
        "precision": precision,
        "recall": recall,
        "overall_f1": overall_f1,
        "per_field_f1": per_field_f1,
        "per_field": per_field,
        "num_samples": len(predictions),
    }
