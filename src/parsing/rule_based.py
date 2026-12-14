"""Rule-based baseline parser for Korean and European/English receipts."""

from __future__ import annotations

import re
from typing import Sequence

from src.parsing.base import ReceiptParser
from src.parsing.schema import ParsedReceipt, ReceiptItem, parse_number


# Date and time patterns (ISO, slash/dot DMY/YMD, Korean YYYY년 MM월 DD일).
_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(20\d{2})\s*[.\-/년]\s*(\d{1,2})\s*[.\-/월]\s*(\d{1,2})일?\b"),
    re.compile(r"\b(\d{1,2})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(20\d{2})\b"),
    re.compile(r"\b(\d{2})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(\d{1,2})\b"),
)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b")

# Separator / decoration lines.
_SEPARATOR_RE = re.compile(r"^[\s\-_=*~.#:+/|\\]+$")
_PURE_NUMBER_OR_CODE_RE = re.compile(r"^[\d\s\-/:.,#()]+$")

# Lines unlikely to be merchant names in the header.
_NON_MERCHANT_RE = re.compile(
    r"(?:^|\b)("
    r"영수증|고객용|가맹점용|매출전표|신용카드|현금영수증|사업자(?:등록)?번호|대표자|"
    r"전화|연락처|주소|주문번호|거래일시|판매일시|발행일시|POS|NO\.|TEL|FAX|PHONE|"
    r"RECEIPT|INVOICE|TAX\s*INVOICE|TICKET|FACTURA|CIF|NIF|VAT\s*NO|ABN|"
    r"DATE|TIME|CASHIER|STORE\s*#|ORDER\s*#"
    r")(?:\b|[:\s]|$)",
    re.IGNORECASE,
)

# Table header lines to ignore during item extraction.
_TABLE_HEADER_RE = re.compile(
    r"(?:품명|상품명|메뉴명|단가|수량|금액|합계금액|"
    r"\b(?:ITEM|ITEMS|DESCRIPTION|QTY|QUANTITY|PRICE|UNIT\s*PRICE|AMOUNT|"
    r"CANT|CANTIDAD|DESCRIPCION|PRECIO|IMPORTE|ARTICULO|PRODUCTO)\b)",
    re.IGNORECASE,
)

# Payment / footer metadata lines that are not line items.
_NON_ITEM_LINE_RE = re.compile(
    r"(?:거스름돈|받은\s*금액|거스름|현금|카드\s*결제|신용\s*카드|체크\s*카드|"
    r"승인\s*번호|카드\s*번호|할부|포인트|적립|할인|에누리|봉사료|배달비|면세|과세|"
    r"사업자|전화|TEL|FAX|POS|대표자|주소|거래일시|영수증|감사합니다|"
    r"STRASSE|GASSE|PLATZ|"
    r"\b(?:CASH|CHANGE|CHANGE\s*DUE|CARD|VISA|MASTERCARD|AMEX|DEBIT|CREDIT|"
    r"TARJETA|EFECTIVO|CAMBIO|ENTREGADO|AUTH|APPROVAL|REF|TERMINAL|THANK\s*YOU|"
    r"GRACIAS|CIF|NIF|IBAN|WWW\.|HTTP|"
    r"WIEN|AS-ZEIT|BELEG|TRACE-NR|VU-NR|BON-NR|RE-NR|KASSA|UHRZEIT|"
    r"KUNDENBELEG|BEZAHLUNG|GEGEBEN|BETRAG)\b|POS:)",
    re.IGNORECASE,
)

# Summary field keyword matchers (checked in specific order: subtotal & tax before total).
_SUBTOTAL_RE = re.compile(
    r"(?:소\s*계|공급\s*가액|과세\s*물품\s*가액|과세\s*금액|물품\s*가액|순\s*매출|"
    r"\b(?:SUB\s*-?\s*TOTAL|BASE\s+IMPONIBLE|NET\s*TOTAL|NETTO|SOUS\s*-?\s*TOTAL)\b)",
    re.IGNORECASE,
)
_TAX_RE = re.compile(
    r"(?:부가\s*세|부가가치세|세\s*액|"
    r"\b(?:TOTAL\s*TAX|TAX|VAT|IVA|MWST|TVA|IGIC|GST|HST)\b)",
    re.IGNORECASE,
)
_TOTAL_STRONG_RE = re.compile(
    r"(?:총\s*합\s*계|합\s*계|총\s*액|결제\s*금액|청구\s*금액|받을\s*금액|판매\s*합계|총\s*결제|"
    r"\b(?:GRAND\s+TOTAL|TOTAL\s+A\s+PAGAR|IMPORTE\s+TOTAL|AMOUNT\s+DUE|"
    r"TOTAL\s+DUE|TOTAL\s+EUR|TOTAL|GESAMT|SUMME|TOTALE)\b)",
    re.IGNORECASE,
)

# Price token (matches 1,500 / 12,000원 / 2,50 € / 3.49 / EUR 4.50 / ₩5,000).
_PRICE_PATTERN = (
    r"(?:(?:₩|€|\$|£|EUR|KRW|USD)\s*)?"
    r"-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?"
    r"(?:\s*(?:원|₩|€|\$|£|EUR|KRW|USD))?"
)
_PERCENT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_PRICE_TOKEN_RE = re.compile(
    r"(?:(?:₩|€|\$|£|EUR|KRW|USD)\s*)?"
    r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:[.,]\d{1,2})?"
    r"(?:\s*(?:원|₩|€|\$|£|EUR|KRW|USD))?",
    re.IGNORECASE,
)

# Leading quantity pattern: "2 x Espresso 4.50" or "3x Croissant 0,85 2,55 €".
_LEADING_QTY_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s*(?:[xX×*]|개|ea|EA|pcs|PCS|ud|UD)?\s*[xX×]\s+(.+)$"
)
_LEADING_COMPACT_QTY_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)[xX×]\s+(.+)$"
)

# Trailing "qty x unit_price total_price" e.g. "Cafe Latte 2 x 3.50 7.00".
_TRAILING_QTY_X_PRICE_RE = re.compile(
    rf"^(.+?)\s+(\d+(?:[.,]\d+)?)\s*[xX×]\s*({_PRICE_PATTERN})\s+({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)
# Trailing "qty x unit_price" e.g. "Cafe Latte 2 x 3.50".
_TRAILING_QTY_X_SINGLE_RE = re.compile(
    rf"^(.+?)\s+(\d+(?:[.,]\d+)?)\s*[xX×]\s*({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)
# Trailing 3 numeric columns: "<name> <num1> <num2> <num3>" (Korean: unit_price qty total_price OR qty unit_price total_price).
_TRAILING_THREE_NUMS_RE = re.compile(
    rf"^(.+?)\s+({_PRICE_PATTERN})\s+(\d+(?:[.,]\d+)?(?:\s*(?:개|ea|EA|병|잔|봉|팩|kg|g|ml|L))?)\s+({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)
_TRAILING_QTY_UNIT_PRICE_RE = re.compile(
    rf"^(.+?)\s+(\d+(?:[.,]\d+)?)\s*(개|ea|EA|pcs|PCS|병|잔|봉|팩|kg|g|ml|L|ud|UD)\s+({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)
_TRAILING_TWO_NUMS_RE = re.compile(
    rf"^(.+?)\s+({_PRICE_PATTERN})\s+({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)
_TRAILING_ONE_NUM_RE = re.compile(
    rf"^(.+?)\s+({_PRICE_PATTERN})\s*$",
    re.IGNORECASE,
)

_UNIT_EXTRACT_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*([a-zA-Z가-힣]+)?$")
_LEADING_INDEX_RE = re.compile(r"^\s*(?:\d{1,3}(?:[*.)]\s*|\s+)|[*•\-]\s+)")
_COMMA_BARCODE_RE = re.compile(r"^(?:\[\d+\]|\d{7,})$")
_COMMA_NUM_SEG_RE = re.compile(
    r"^(?:(?:₩|€|\$|£|EUR|KRW|USD)\s*)?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:원|₩|€|\$|£|EUR|KRW|USD))?(?:\s*[#*])?$",
    re.IGNORECASE,
)


def _extract_rightmost_amount(line: str) -> float | None:
    """Extract the rightmost monetary amount from a summary line, ignoring percentages."""
    without_pct = _PERCENT_RE.sub(" ", line)
    matches = list(_PRICE_TOKEN_RE.finditer(without_pct))
    if not matches:
        return None
    for match in reversed(matches):
        val = parse_number(match.group(0))
        if val is not None:
            return val
    return None


def _extract_date(text: str) -> str | None:
    """Extract and normalize the first date found in ``text`` as YYYY-MM-DD."""
    # Pattern 1: YYYY-MM-DD / YYYY.MM.DD / YYYY년 MM월 DD일
    m = _DATE_PATTERNS[0].search(text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # Pattern 2: DD/MM/YYYY or DD.MM.YYYY
    m = _DATE_PATTERNS[1].search(text)
    if m:
        d1, d2, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d2 <= 12 and 1 <= d1 <= 31:
            return f"{year:04d}-{d2:02d}-{d1:02d}"
        if 1 <= d1 <= 12 and 1 <= d2 <= 31:
            return f"{year:04d}-{d1:02d}-{d2:02d}"

    # Pattern 3: YY-MM-DD
    m = _DATE_PATTERNS[2].search(text)
    if m:
        yy, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{2000 + yy:04d}-{month:02d}-{day:02d}"

    return None


def _extract_time(text: str) -> str | None:
    """Extract the first HH:MM(:SS) timestamp found in ``text``."""
    m = _TIME_RE.search(text)
    if not m:
        return None
    hour, minute, second = int(m.group(1)), int(m.group(2)), m.group(3)
    if second is not None:
        return f"{hour:02d}:{minute:02d}:{int(second):02d}"
    return f"{hour:02d}:{minute:02d}"


def _clean_item_name(raw_name: str) -> str:
    """Strip bullet/index prefixes and trailing punctuation from an item name."""
    name = _LEADING_INDEX_RE.sub("", raw_name).strip()
    name = re.sub(r"[\s.:·\-]+$", "", name).strip()
    return name


def _looks_like_valid_item_name(name: str) -> bool:
    """Return True if ``name`` contains at least one alphabetic or Hangul character."""
    if not name or len(name) < 1:
        return False
    if _PURE_NUMBER_OR_CODE_RE.match(name):
        return False
    return bool(re.search(r"[A-Za-z가-힣\u00C0-\u024F]", name))


def _is_close(a: float, b: float, tol: float = 0.05) -> bool:
    return abs(a - b) <= max(tol, 0.01 * max(abs(a), abs(b)))


class RuleBasedReceiptParser(ReceiptParser):
    """Regex and heuristic parser supporting Korean and European/English receipts."""

    name: str = "rule_based"

    def parse(
        self,
        lines: Sequence[str],
        *,
        raw_text: str | None = None,
    ) -> ParsedReceipt:
        normalized_lines = self._normalize_lines(lines, raw_text=raw_text)
        if not normalized_lines:
            return ParsedReceipt(raw_lines=[], parser_name=self.name)

        merchant_name: str | None = None
        transaction_date: str | None = None
        transaction_time: str | None = None
        subtotal: float | None = None
        total_tax: float | None = None
        total: float | None = None
        items: list[ReceiptItem] = []

        merchant_line_idx: int | None = None
        total_line_idx: int | None = None
        summary_line_indices: set[int] = set()

        # Pass 1: Extract date, time, merchant header, and summary amounts.
        for idx, line in enumerate(normalized_lines):
            if _SEPARATOR_RE.match(line):
                continue

            if transaction_date is None:
                found_date = _extract_date(line)
                if found_date is not None:
                    transaction_date = found_date

            if transaction_time is None:
                found_time = _extract_time(line)
                if found_time is not None:
                    transaction_time = found_time

            if merchant_name is None and idx < 6:
                if (
                    not _NON_MERCHANT_RE.search(line)
                    and not _PURE_NUMBER_OR_CODE_RE.match(line)
                    and not _TABLE_HEADER_RE.search(line)
                    and _extract_date(line) is None
                    and _looks_like_valid_item_name(line)
                    and self._parse_item_line(line) is None
                ):
                    merchant_name = line.strip()
                    merchant_line_idx = idx

            # Summary lines: check subtotal and tax before total so "SUBTOTAL"
            # is not misclassified as "TOTAL".
            if _SUBTOTAL_RE.search(line):
                amount = _extract_rightmost_amount(line)
                if amount is not None:
                    subtotal = amount
                    summary_line_indices.add(idx)
                continue

            if _TAX_RE.search(line):
                amount = _extract_rightmost_amount(line)
                if amount is not None:
                    total_tax = amount
                    summary_line_indices.add(idx)
                continue

            if _TOTAL_STRONG_RE.search(line):
                amount = _extract_rightmost_amount(line)
                if amount is not None:
                    total = amount
                    if total_line_idx is None:
                        total_line_idx = idx
                    summary_line_indices.add(idx)
                continue

        # Pass 2: Extract line items from remaining lines.
        for idx, line in enumerate(normalized_lines):
            if total_line_idx is not None and idx > total_line_idx:
                break
            if idx == merchant_line_idx or idx in summary_line_indices:
                continue
            if _SEPARATOR_RE.match(line) or _PURE_NUMBER_OR_CODE_RE.match(line):
                continue
            if _TABLE_HEADER_RE.search(line) or _NON_ITEM_LINE_RE.search(line):
                continue
            if _extract_date(line) is not None and _extract_time(line) is not None:
                continue

            item = self._parse_item_line(line)
            if item is not None:
                items.append(item)

        return ParsedReceipt(
            merchant_name=merchant_name,
            transaction_date=transaction_date,
            transaction_time=transaction_time,
            subtotal=subtotal,
            total_tax=total_tax,
            total=total,
            items=items,
            raw_lines=normalized_lines,
            parser_name=self.name,
        )

    def _parse_comma_separated_item(self, line: str) -> ReceiptItem | None:
        """Parse KORIE comma-separated item rows like ``01 냉동완두콩, 2,490, 1, 2,490``."""
        if ", " not in line:
            return None
        segments = [seg.strip() for seg in line.split(", ") if seg.strip()]
        if len(segments) < 3:
            return None

        name: str | None = None
        nums: list[float] = []
        for seg in segments:
            cleaned = seg.rstrip("#* ").strip()
            if not cleaned or _COMMA_BARCODE_RE.match(cleaned):
                continue
            if _COMMA_NUM_SEG_RE.match(cleaned):
                val = parse_number(cleaned)
                if val is not None:
                    nums.append(val)
                continue
            candidate_name = _clean_item_name(cleaned)
            if name is None and _looks_like_valid_item_name(candidate_name):
                name = candidate_name

        if name is None or not nums:
            return None

        if len(nums) >= 3:
            n1, n2, n3 = nums[0], nums[1], nums[2]
            if _is_close(n1 * n2, n3):
                if n2 <= 99 and n1 >= n2:
                    return ReceiptItem(name=name, quantity=n2, unit_price=n1, total_price=n3)
                return ReceiptItem(name=name, quantity=n1, unit_price=n2, total_price=n3)
            if n2 <= 99 and n1 > 0:
                return ReceiptItem(name=name, quantity=n2, unit_price=n1, total_price=n3)
        if len(nums) == 2:
            n1, n2 = nums[0], nums[1]
            if 1 <= n1 <= 99 and n2 >= n1:
                return ReceiptItem(
                    name=name,
                    quantity=n1,
                    unit_price=round(n2 / n1, 2),
                    total_price=n2,
                )
            return ReceiptItem(name=name, quantity=1.0, unit_price=n1, total_price=n2)
        return ReceiptItem(name=name, quantity=1.0, total_price=nums[0])

    def _parse_item_line(self, line: str) -> ReceiptItem | None:
        """Attempt to parse a single receipt line into a ``ReceiptItem``."""
        comma_item = self._parse_comma_separated_item(line)
        if comma_item is not None:
            return comma_item

        # Strip optional trailing European VAT class suffix attached to a price (e.g., "21,90B").
        line = re.sub(r"(\d[.,]\d{2})\s*[A-D]\s*$", r"\1", line)

        # 1. Leading quantity: "2 x Espresso 4.50" or "3x Croissant 0,85 2,55 €"
        m_lead = _LEADING_QTY_RE.match(line) or _LEADING_COMPACT_QTY_RE.match(line)
        if m_lead:
            qty = parse_number(m_lead.group(1))
            rest = m_lead.group(2).strip()
            if qty is not None and qty > 0:
                m_two = _TRAILING_TWO_NUMS_RE.match(rest)
                if m_two:
                    name = _clean_item_name(m_two.group(1))
                    p1 = parse_number(m_two.group(2))
                    p2 = parse_number(m_two.group(3))
                    if _looks_like_valid_item_name(name) and p1 is not None and p2 is not None:
                        if _is_close(qty * p1, p2):
                            return ReceiptItem(
                                name=name,
                                quantity=qty,
                                unit_price=p1,
                                total_price=p2,
                            )
                m_one = _TRAILING_ONE_NUM_RE.match(rest)
                if m_one:
                    name = _clean_item_name(m_one.group(1))
                    price = parse_number(m_one.group(2))
                    if _looks_like_valid_item_name(name) and price is not None:
                        return ReceiptItem(
                            name=name,
                            quantity=qty,
                            unit_price=round(price / qty, 2) if qty > 0 else None,
                            total_price=price,
                        )

        # 2. Trailing "<name> <qty> x <unit_price> <total_price>"
        m_tqx = _TRAILING_QTY_X_PRICE_RE.match(line)
        if m_tqx:
            name = _clean_item_name(m_tqx.group(1))
            qty = parse_number(m_tqx.group(2))
            unit_p = parse_number(m_tqx.group(3))
            total_p = parse_number(m_tqx.group(4))
            if _looks_like_valid_item_name(name) and qty is not None and total_p is not None:
                return ReceiptItem(
                    name=name,
                    quantity=qty,
                    unit_price=unit_p,
                    total_price=total_p,
                )

        # 3. Trailing "<name> <qty> x <unit_price>"
        m_tqxs = _TRAILING_QTY_X_SINGLE_RE.match(line)
        if m_tqxs:
            name = _clean_item_name(m_tqxs.group(1))
            qty = parse_number(m_tqxs.group(2))
            unit_p = parse_number(m_tqxs.group(3))
            if _looks_like_valid_item_name(name) and qty is not None and unit_p is not None:
                return ReceiptItem(
                    name=name,
                    quantity=qty,
                    unit_price=unit_p,
                    total_price=round(qty * unit_p, 2),
                )

        # 4. Trailing 3 numeric columns: "<name> <num1> <num2> <num3>"
        #    Common on Korean receipts: "아메리카노 4,500 2 9,000" (unit_price, qty, total)
        #    or European: "Coffee 2 3.50 7.00" (qty, unit_price, total).
        m_three = _TRAILING_THREE_NUMS_RE.match(line)
        if m_three:
            name = _clean_item_name(m_three.group(1))
            n1 = parse_number(m_three.group(2))
            n2_raw = m_three.group(3).strip()
            n3 = parse_number(m_three.group(4))
            unit_match = _UNIT_EXTRACT_RE.match(n2_raw)
            n2 = parse_number(unit_match.group(1)) if unit_match else parse_number(n2_raw)
            unit = unit_match.group(2) if unit_match and unit_match.group(2) else None

            if (
                _looks_like_valid_item_name(name)
                and n1 is not None
                and n2 is not None
                and n3 is not None
                and _is_close(n1 * n2, n3)
            ):
                # Decide whether (n1=unit_price, n2=qty) or (n1=qty, n2=unit_price).
                if unit is not None or (n2 <= 99 and n1 >= n2):
                    return ReceiptItem(
                        name=name,
                        quantity=n2,
                        unit=unit,
                        unit_price=n1,
                        total_price=n3,
                    )
                return ReceiptItem(
                    name=name,
                    quantity=n1,
                    unit=unit,
                    unit_price=n2,
                    total_price=n3,
                )

        # 5. Trailing "<name> <qty><unit> <total_price>" e.g. "우유 2개 5,600원"
        m_qu = _TRAILING_QTY_UNIT_PRICE_RE.match(line)
        if m_qu:
            name = _clean_item_name(m_qu.group(1))
            qty = parse_number(m_qu.group(2))
            unit = m_qu.group(3).strip()
            total_p = parse_number(m_qu.group(4))
            if _looks_like_valid_item_name(name) and qty is not None and total_p is not None:
                return ReceiptItem(
                    name=name,
                    quantity=qty,
                    unit=unit,
                    unit_price=round(total_p / qty, 2) if qty > 0 else None,
                    total_price=total_p,
                )

        # 6. Trailing "<name> <qty> <total_price>" or "<name> <unit_price> <total_price>"
        m_two = _TRAILING_TWO_NUMS_RE.match(line)
        if m_two:
            name = _clean_item_name(m_two.group(1))
            n1_str = m_two.group(2).strip()
            n1 = parse_number(n1_str)
            n2 = parse_number(m_two.group(3))
            if _looks_like_valid_item_name(name) and n1 is not None and n2 is not None:
                if re.fullmatch(r"\d{1,2}", n1_str) and 1 <= n1 <= 50:
                    return ReceiptItem(
                        name=name,
                        quantity=n1,
                        unit_price=round(n2 / n1, 2),
                        total_price=n2,
                    )
                if n1 > 0 and n2 >= n1:
                    inferred_qty = int(round(n2 / n1))
                    if 1 <= inferred_qty <= 50 and _is_close(inferred_qty * n1, n2):
                        return ReceiptItem(
                            name=name,
                            quantity=float(inferred_qty),
                            unit_price=n1,
                            total_price=n2,
                        )

        # 7. Simple 2-column line: "<name> <price>"
        m_one = _TRAILING_ONE_NUM_RE.match(line)
        if m_one:
            name = _clean_item_name(m_one.group(1))
            price_token = m_one.group(2).strip()
            price = parse_number(price_token)
            if _looks_like_valid_item_name(name) and price is not None and price > 0:
                # Avoid mistaking trailing store numbers or postal codes for prices
                # unless the token looks like a price (has decimal, comma, currency, or >= 100).
                has_price_cue = bool(
                    re.search(r"[.,₩€$£원]|EUR|KRW|USD", price_token, re.IGNORECASE)
                    or price >= 100
                )
                if has_price_cue:
                    return ReceiptItem(
                        name=name,
                        quantity=1.0,
                        total_price=price,
                    )

        return None
