"""Data loading, inspection, and verification utilities for FairShare OCR."""

from src.data.korie_inspect import (
    CORU_FALLBACK_URL,
    KORIE_GITHUB_URL,
    KORIE_PAPER_URL,
    CropRecord,
    InspectionReport,
    SplitStats,
    VocabStats,
    compute_vocab_stats,
    format_summary,
    get_download_instructions,
    inspect_korie_dataset,
    load_korie_splits,
    verify_split_disjointness,
)

__all__ = [
    "CORU_FALLBACK_URL",
    "KORIE_GITHUB_URL",
    "KORIE_PAPER_URL",
    "CropRecord",
    "InspectionReport",
    "SplitStats",
    "VocabStats",
    "compute_vocab_stats",
    "format_summary",
    "get_download_instructions",
    "inspect_korie_dataset",
    "load_korie_splits",
    "verify_split_disjointness",
]
