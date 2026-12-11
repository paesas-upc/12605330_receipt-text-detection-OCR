"""Canonical data structures for structured receipt information extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping


_CURRENCY_RE = re.compile(r"(?:KRW|EUR|USD|GBP|원|₩|€|\$|£)", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"-?\d[\d.,]*")


def parse_number(value: Any) -> float | None:
    """Parse a numeric value from int/float or Korean/European currency strings.

    Handles:
    - Korean / US thousands commas: ``"1,500"``, ``"12,000원"``, ``"₩4,500"`` -> ``1500.0``
    - European decimal commas: ``"2,50"``, ``"€ 12,90"`` -> ``2.5``, ``12.9``
    - Mixed separators: ``"1.234,50"`` -> ``1234.5``, ``"1,234.50"`` -> ``1234.5``
    - Plain numbers: ``4.5``, ``100``, ``"3.49"``
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if value != value:  # NaN check
            return None
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    cleaned = _CURRENCY_RE.sub("", text).strip()
    match = _NUM_TOKEN_RE.search(cleaned)
    if not match:
        return None
    token = match.group(0)

    has_comma = "," in token
    has_dot = "." in token

    if has_comma and has_dot:
        # Whichever separator appears last is the decimal separator.
        if token.rfind(",") > token.rfind("."):
            normalized = token.replace(".", "").replace(",", ".")
        else:
            normalized = token.replace(",", "")
    elif has_comma:
        parts = token.split(",")
        if len(parts) > 2:
            # Multiple commas -> thousands separators (e.g. 1,234,567).
            normalized = token.replace(",", "")
        else:
            left, right = parts
            left_digits = left.lstrip("-")
            if len(right) == 3 and 1 <= len(left_digits) <= 3:
                # e.g. 1,500 or 12,000 -> thousands separator.
                normalized = token.replace(",", "")
            else:
                # e.g. 2,50 or 12,5 -> European decimal comma.
                normalized = token.replace(",", ".")
    elif has_dot:
        parts = token.split(".")
        if len(parts) > 2:
            # Multiple dots -> European thousands separators (e.g. 1.000.000).
            normalized = token.replace(".", "")
        else:
            normalized = token
    else:
        normalized = token

    try:
        return float(normalized)
    except ValueError:
        return None


def _first_present(data: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first non-None value matching any key in ``keys``."""
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _to_str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


@dataclass
class ReceiptItem:
    """A single line item extracted from a receipt."""

    name: str
    quantity: float | None = 1.0
    unit: str | None = None
    unit_price: float | None = None
    total_price: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the item to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "quantity": self.quantity,
            "unit": self.unit,
            "unit_price": self.unit_price,
            "total_price": self.total_price,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReceiptItem:
        """Create a ``ReceiptItem`` from canonical or KORIE-style dictionary keys."""
        raw_name = _first_present(
            data,
            ("name", "Name", "item", "Item", "description", "Description"),
        )
        name = str(raw_name).strip() if raw_name is not None else ""

        raw_qty = _first_present(data, ("quantity", "Quantity", "qty", "Qty"))
        quantity = parse_number(raw_qty) if raw_qty is not None else None
        if raw_qty is None and "quantity" not in data and "Quantity" not in data:
            quantity = 1.0

        unit = _to_str_or_none(_first_present(data, ("unit", "Unit")))
        unit_price = parse_number(
            _first_present(data, ("unit_price", "unitPrice", "Price", "price"))
        )
        total_price = parse_number(
            _first_present(
                data,
                ("total_price", "totalPrice", "TotalPrice", "line_total", "amount"),
            )
        )

        return cls(
            name=name,
            quantity=quantity,
            unit=unit,
            unit_price=unit_price,
            total_price=total_price,
        )


@dataclass
class ParsedReceipt:
    """Structured information extracted from a receipt's OCR lines."""

    merchant_name: str | None = None
    transaction_date: str | None = None
    transaction_time: str | None = None
    subtotal: float | None = None
    total_tax: float | None = None
    total: float | None = None
    items: list[ReceiptItem] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)
    parser_name: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the receipt to a JSON-compatible dictionary."""
        return {
            "merchant_name": self.merchant_name,
            "transaction_date": self.transaction_date,
            "transaction_time": self.transaction_time,
            "subtotal": self.subtotal,
            "total_tax": self.total_tax,
            "total": self.total,
            "items": [item.to_dict() for item in self.items],
            "raw_lines": list(self.raw_lines),
            "parser_name": self.parser_name,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParsedReceipt:
        """Create a ``ParsedReceipt`` from canonical or KORIE-style dictionary keys."""
        merchant_name = _to_str_or_none(
            _first_present(data, ("merchant_name", "MerchantName", "merchant", "store"))
        )
        transaction_date = _to_str_or_none(
            _first_present(data, ("transaction_date", "TransactionDate", "date", "Date"))
        )
        transaction_time = _to_str_or_none(
            _first_present(data, ("transaction_time", "TransactionTime", "time", "Time"))
        )
        subtotal = parse_number(
            _first_present(data, ("subtotal", "Subtotal", "SubTotal"))
        )
        total_tax = parse_number(
            _first_present(data, ("total_tax", "TotalTax", "tax", "Tax", "vat", "VAT"))
        )
        total = parse_number(
            _first_present(data, ("total", "Total", "grand_total", "GrandTotal"))
        )

        raw_items = _first_present(data, ("items", "Items", "line_items"))
        items: list[ReceiptItem] = []
        if isinstance(raw_items, list):
            for entry in raw_items:
                if isinstance(entry, ReceiptItem):
                    items.append(entry)
                elif isinstance(entry, Mapping):
                    item = ReceiptItem.from_dict(entry)
                    if item.name or item.total_price is not None or item.unit_price is not None:
                        items.append(item)

        raw_lines_val = _first_present(data, ("raw_lines", "lines", "ocr_lines"))
        raw_lines = (
            [str(line) for line in raw_lines_val]
            if isinstance(raw_lines_val, list)
            else []
        )

        parser_name = (
            _to_str_or_none(_first_present(data, ("parser_name", "parser"))) or "unknown"
        )

        return cls(
            merchant_name=merchant_name,
            transaction_date=transaction_date,
            transaction_time=transaction_time,
            subtotal=subtotal,
            total_tax=total_tax,
            total=total,
            items=items,
            raw_lines=raw_lines,
            parser_name=parser_name,
        )
