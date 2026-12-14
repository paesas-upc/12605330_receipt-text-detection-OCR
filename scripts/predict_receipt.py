#!/usr/bin/env python3
"""End-to-end receipt OCR & structured parsing CLI.

Runs: Receipt photo -> TextDetector -> ReceiptOCRPredictor -> ReceiptParser -> Structured JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

# Allow running directly as `python3 scripts/predict_receipt.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inference import (  # noqa: E402
    ReceiptOCRPredictor,
    RecognizedLine,
    SUPPORTED_DECODE_STRATEGIES,
    TORCH_AVAILABLE,
    TextDetector,
    create_text_detector,
    merge_recognized_lines_by_row,
)
from src.parsing import (  # noqa: E402
    DEFAULT_QWEN_MODEL_ID,
    QwenReceiptParser,
    ReceiptParser,
    RuleBasedReceiptParser,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for end-to-end receipt prediction."""
    parser = argparse.ArgumentParser(
        description=(
            "Run end-to-end receipt inference: "
            "Photo -> TextDetector -> ReceiptOCRPredictor -> ReceiptParser -> Structured JSON."
        ),
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to full receipt image (PNG/JPG/etc.).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained OCR checkpoint (.pt, e.g. checkpoints/best.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to experiment YAML config (auto-discovered near checkpoint if omitted).",
    )
    parser.add_argument(
        "--vocab-path",
        type=Path,
        default=None,
        help="Optional path to CharVocab JSON (auto-discovered near checkpoint if omitted).",
    )
    parser.add_argument(
        "--detector",
        type=str,
        choices=("auto", "easyocr", "paddleocr", "projection"),
        default="auto",
        help="Text detector backend (default: auto -> easyocr -> paddleocr -> projection).",
    )
    parser.add_argument(
        "--parser",
        type=str,
        choices=("rule_based", "qwen"),
        default="rule_based",
        help="Structured receipt parser backend (default: rule_based).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_QWEN_MODEL_ID,
        help=f"HuggingFace model ID when --parser=qwen (default: {DEFAULT_QWEN_MODEL_ID}).",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization when --parser=qwen.",
    )
    parser.add_argument(
        "--decode-strategy",
        type=str,
        choices=SUPPORTED_DECODE_STRATEGIES,
        default="greedy",
        help="CTC decoding strategy: 'greedy' or 'beam_search' (default: greedy).",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=5,
        help="Beam width when --decode-strategy=beam_search (default: 5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cpu', 'cuda', 'mps'; default: auto).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the structured JSON output.",
    )
    return parser


def _build_receipt_parser(
    parser_name: str,
    *,
    model_id: str = DEFAULT_QWEN_MODEL_ID,
    load_in_4bit: bool = True,
) -> ReceiptParser:
    if parser_name == "rule_based":
        return RuleBasedReceiptParser()
    if parser_name == "qwen":
        return QwenReceiptParser(
            model_id=model_id,
            load_in_4bit=load_in_4bit,
        )
    raise ValueError(f"Unsupported parser '{parser_name}'. Choose 'rule_based' or 'qwen'.")


def run_predict_receipt(
    image_path: Path,
    *,
    checkpoint_path: Path | None = None,
    config_path: Path | None = None,
    vocab_path: Path | None = None,
    detector_backend: str = "auto",
    parser_name: str = "rule_based",
    model_id: str = DEFAULT_QWEN_MODEL_ID,
    load_in_4bit: bool = True,
    decode_strategy: str = "greedy",
    beam_width: int = 5,
    device: str = "auto",
    detector: TextDetector | None = None,
    predictor: ReceiptOCRPredictor | None = None,
    receipt_parser: ReceiptParser | None = None,
) -> dict[str, Any]:
    """Execute the full receipt pipeline and return a JSON-serializable result dict."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")

    active_detector = detector or create_text_detector(backend=detector_backend)

    if predictor is None:
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required when predictor is not provided.")
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is required to load an OCR checkpoint and run ReceiptOCRPredictor. "
                "Install torch and torchvision (e.g. `pip install -r requirements.txt`)."
            )
        active_predictor = ReceiptOCRPredictor.from_checkpoint(
            checkpoint_path,
            vocab_path=vocab_path,
            config_path=config_path,
            device=device,
        )
    else:
        active_predictor = predictor

    active_parser = receipt_parser or _build_receipt_parser(
        parser_name,
        model_id=model_id,
        load_in_4bit=load_in_4bit,
    )

    with Image.open(image_path) as img:
        rgb_image = ImageOps.exif_transpose(img).convert("RGB")

    recognized_lines: list[RecognizedLine] = active_predictor.predict_receipt(
        rgb_image,
        detector=active_detector,
        decode_strategy=decode_strategy,
        beam_width=beam_width,
    )
    merged_rows = merge_recognized_lines_by_row(recognized_lines)
    parsed = active_parser.parse(merged_rows)

    return {
        "image_path": str(image_path),
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "detector": type(active_detector).__name__,
        "detector_backend": detector_backend,
        "parser": parsed.parser_name,
        "decode_strategy": decode_strategy,
        "beam_width": beam_width,
        "num_boxes": len(recognized_lines),
        "merged_rows": merged_rows,
        "lines": [line.to_dict() for line in recognized_lines],
        "parsed_receipt": parsed.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)

    try:
        result = run_predict_receipt(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            vocab_path=args.vocab_path,
            detector_backend=args.detector,
            parser_name=args.parser,
            model_id=args.model_id,
            load_in_4bit=not args.no_4bit,
            decode_strategy=args.decode_strategy,
            beam_width=args.beam_width,
            device=args.device,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        f"Detected {result['num_boxes']} text boxes using {result['detector']} "
        f"(decode={result['decode_strategy']}, parser={result['parser']})."
    )
    print(json.dumps(result["parsed_receipt"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
