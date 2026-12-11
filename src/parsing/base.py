"""Abstract base class for receipt information extraction parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from src.parsing.schema import ParsedReceipt


class ReceiptParser(ABC):
    """Base interface for parsers turning OCR text lines into a ``ParsedReceipt``."""

    name: str = "base"

    @abstractmethod
    def parse(
        self,
        lines: Sequence[str],
        *,
        raw_text: str | None = None,
    ) -> ParsedReceipt:
        """Parse OCR text lines into a structured ``ParsedReceipt``."""

    @staticmethod
    def _normalize_lines(
        lines: Sequence[str],
        raw_text: str | None = None,
    ) -> list[str]:
        """Clean non-empty OCR lines, falling back to splitting ``raw_text``."""
        source: Sequence[str] = lines
        if not source and raw_text:
            source = raw_text.splitlines()
        cleaned: list[str] = []
        for line in source:
            text = str(line).strip()
            if text:
                cleaned.append(text)
        return cleaned
