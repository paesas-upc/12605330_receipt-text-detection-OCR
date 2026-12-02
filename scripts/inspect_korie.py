#!/usr/bin/env python3
"""CLI tool to inspect and verify a local KORIE receipt OCR dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python3 scripts/inspect_korie.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.korie_inspect import (  # noqa: E402
    format_summary,
    get_download_instructions,
    inspect_korie_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Inspect and verify a local KORIE dataset directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/korie"),
        help="Path to the local KORIE dataset root directory (default: data/korie).",
    )
    parser.add_argument(
        "-o",
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the full JSON inspection report.",
    )
    parser.add_argument(
        "--expected-receipts",
        type=int,
        default=None,
        help="Optional expected unique receipt count (e.g., 748 or 774 for full KORIE).",
    )
    parser.add_argument(
        "--no-verify-images",
        action="store_true",
        help="Skip Pillow image header verification (only check file existence and size).",
    )
    parser.add_argument(
        "--top-chars",
        type=int,
        default=15,
        help="Number of top frequent characters to display in the summary (default: 15).",
    )
    parser.add_argument(
        "--print-download-info",
        action="store_true",
        help="Print KORIE/CORU download instructions and exit.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status (1) if any verification check fails.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the KORIE inspection CLI and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.print_download_info:
        print(get_download_instructions(args.data_dir))
        return 0

    report = inspect_korie_dataset(
        args.data_dir,
        verify_images=not args.no_verify_images,
        expected_receipts=args.expected_receipts,
    )
    print(format_summary(report, top_k_chars=args.top_chars))

    if not report.exists:
        print()
        print(get_download_instructions(args.data_dir))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report written to: {args.json_out}")

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
