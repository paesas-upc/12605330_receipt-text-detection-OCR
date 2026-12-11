#!/usr/bin/env python3
"""Evaluate structured receipt parsers on KORIE Information Extraction (IE) annotations."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# Allow running directly as `python3 scripts/eval_ie.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.parsing import (  # noqa: E402
    DEFAULT_QWEN_MODEL_ID,
    ParsedReceipt,
    QwenReceiptParser,
    ReceiptParser,
    RuleBasedReceiptParser,
    evaluate_structured_extraction,
    load_korie_ie_annotations,
)

# Published zero-shot baseline from data/korie/README.md (lines 77-82).
KORIE_PUBLISHED_IE_BASELINE: dict[str, Any] = {
    "name": "KORIE Published Baseline (Zero-shot Qwen2.5-3B-Instruct)",
    "overall_accuracy": 0.2316,
    "overall_f1": 0.2500,
    "source": "data/korie/README.md",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for KORIE IE evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RuleBasedReceiptParser and/or QwenReceiptParser on KORIE "
            "Information Extraction (IE) annotations."
        ),
    )
    parser.add_argument(
        "--ie-dir",
        type=Path,
        required=True,
        help="Path to KORIE IE annotation JSON file or directory of JSON annotations.",
    )
    parser.add_argument(
        "--parser",
        type=str,
        choices=("rule_based", "qwen", "both"),
        default="rule_based",
        help="Parser(s) to evaluate: 'rule_based', 'qwen', or 'both' (default: rule_based).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_QWEN_MODEL_ID,
        help=f"HuggingFace model ID for QwenReceiptParser (default: {DEFAULT_QWEN_MODEL_ID}).",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit bitsandbytes quantization for QwenReceiptParser.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on the number of IE samples to evaluate.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to save the Markdown comparison table.",
    )
    return parser


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100.0:.2f}%"


def evaluate_single_parser(
    parser_obj: ReceiptParser,
    references: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run a parser over all reference annotations and compute IE metrics."""
    start = time.perf_counter()
    predictions: list[ParsedReceipt] = []
    fallback_count = 0

    for ref in references:
        lines = ref.get("lines") or []
        pred = parser_obj.parse(lines)
        if pred.parser_name.endswith("_fallback"):
            fallback_count += 1
        predictions.append(pred)

    elapsed_sec = time.perf_counter() - start
    metrics = evaluate_structured_extraction(predictions, references)
    return {
        "parser_name": parser_obj.name,
        "num_samples": metrics["num_samples"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "overall_f1": metrics["overall_f1"],
        "per_field_f1": metrics["per_field_f1"],
        "per_field": metrics["per_field"],
        "fallback_count": fallback_count,
        "elapsed_sec": round(elapsed_sec, 4),
    }


def format_markdown_report(
    results: Sequence[Mapping[str, Any]],
    *,
    ie_dir: Path,
    num_samples: int,
    include_korie_baseline: bool = True,
) -> str:
    """Format a Markdown comparison report including the KORIE published baseline."""
    lines: list[str] = [
        "# KORIE Information Extraction (IE) Evaluation",
        "",
        f"- **Dataset path:** `{ie_dir}`",
        f"- **Evaluated samples:** {num_samples}",
        "",
        "## Overall Comparison",
        "",
        "| Parser / Baseline | Samples | Precision | Recall | Overall F1 | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in results:
        elapsed = row.get("elapsed_sec")
        elapsed_str = f"{elapsed:.2f}" if isinstance(elapsed, (int, float)) else "—"
        lines.append(
            f"| {row['parser_name']} | {row['num_samples']} | "
            f"{_fmt_pct(row['precision'])} | {_fmt_pct(row['recall'])} | "
            f"{_fmt_pct(row['overall_f1'])} | {elapsed_str} |"
        )

    if include_korie_baseline:
        baseline_f1 = KORIE_PUBLISHED_IE_BASELINE["overall_f1"]
        baseline_acc = KORIE_PUBLISHED_IE_BASELINE["overall_accuracy"]
        lines.append(
            f"| {KORIE_PUBLISHED_IE_BASELINE['name']} | KORIE Test | — | — | "
            f"**{baseline_f1 * 100.0:.1f}%** (Acc {baseline_acc * 100.0:.2f}%) | — |"
        )

    if results:
        field_names = list(results[0].get("per_field_f1", {}).keys())
        if field_names:
            lines.extend(
                [
                    "",
                    "## Per-Field F1 Breakdown",
                    "",
                    "| Field | " + " | ".join(str(r["parser_name"]) for r in results) + " |",
                    "| --- | " + " | ".join("---:" for _ in results) + " |",
                ]
            )
            for field in field_names:
                vals = [_fmt_pct(r.get("per_field_f1", {}).get(field)) for r in results]
                lines.append(f"| `{field}` | " + " | ".join(vals) + " |")

    lines.extend(
        [
            "",
            "> **Note:** KORIE published zero-shot baseline (Qwen2.5-3B-Instruct, Overall F1: 25.0%, "
            "Overall Accuracy: 23.16%) is reported in `data/korie/README.md` across all 17 KORIE entity "
            "types; local evaluation above measures our canonical 10-field FairShare schema "
            "(6 header fields + 4 item fields).",
        ]
    )
    return "\n".join(lines) + "\n"


def evaluate_ie(
    ie_dir: Path,
    *,
    parser_choice: str = "rule_based",
    model_id: str = DEFAULT_QWEN_MODEL_ID,
    load_in_4bit: bool = True,
    max_samples: int | None = None,
    parsers: Sequence[ReceiptParser] | None = None,
) -> tuple[dict[str, Any], str]:
    """Load KORIE IE annotations, evaluate requested parsers, and return (payload, markdown)."""
    references = load_korie_ie_annotations(ie_dir)
    if max_samples is not None:
        if max_samples < 0:
            raise ValueError(f"max_samples must be non-negative, got {max_samples}.")
        references = references[:max_samples]

    if not references:
        raise ValueError(f"No KORIE IE annotations found in {ie_dir}.")

    active_parsers: list[ReceiptParser] = []
    if parsers is not None:
        active_parsers = list(parsers)
    else:
        if parser_choice in ("rule_based", "both"):
            active_parsers.append(RuleBasedReceiptParser())
        if parser_choice in ("qwen", "both"):
            active_parsers.append(
                QwenReceiptParser(
                    model_id=model_id,
                    load_in_4bit=load_in_4bit,
                )
            )
        if not active_parsers:
            raise ValueError(
                f"Unsupported parser choice '{parser_choice}'. Choose 'rule_based', 'qwen', or 'both'."
            )

    results = [evaluate_single_parser(p, references) for p in active_parsers]
    markdown_report = format_markdown_report(
        results,
        ie_dir=ie_dir,
        num_samples=len(references),
        include_korie_baseline=True,
    )
    payload: dict[str, Any] = {
        "ie_dir": str(ie_dir),
        "num_samples": len(references),
        "parser_choice": parser_choice,
        "model_id": model_id if parser_choice in ("qwen", "both") else None,
        "load_in_4bit": load_in_4bit if parser_choice in ("qwen", "both") else None,
        "results": results,
        "korie_published_baseline": dict(KORIE_PUBLISHED_IE_BASELINE),
    }
    return payload, markdown_report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)

    try:
        payload, markdown_report = evaluate_ie(
            ie_dir=args.ie_dir,
            parser_choice=args.parser,
            model_id=args.model_id,
            load_in_4bit=not args.no_4bit,
            max_samples=args.max_samples,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown_report, encoding="utf-8")

    print(markdown_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
