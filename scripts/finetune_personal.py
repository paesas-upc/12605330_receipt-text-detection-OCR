#!/usr/bin/env python3
"""Step C CLI: Vocab expansion, weight-preserving fine-tuning, and Zero-Shot vs. Fine-Tuned evaluation.

Workflow:
  1. Load approved personal receipt line crops from ``<crops-dir>/draft_manifest.json``
     (or ``.jpg``+``.txt`` pairs if no manifest exists; always excludes ``status='skipped'``).
  2. Build strict receipt-disjoint ``train/val/test`` splits (default ``15/3/6``) and save
     ``personal_splits.json``.
  3. Evaluate **Zero-Shot** (pre-trained KORIE checkpoint + base KORIE vocab) on the test split.
  4. Expand the vocabulary strictly from the personal ``train`` split and save ``personal_vocab.json``.
  5. Transfer backbone, sequence head, and shared classifier rows via
     :func:`src.models.transfer.adapt_ocr_model_for_expanded_vocab`.
  6. Fine-tune with :class:`src.engine.Trainer` selecting ``best.pt`` by ``val_cer``.
  7. Evaluate **Fine-Tuned** ``best.pt`` on the exact same test split and write
     ``personal_comparison.json`` and ``personal_comparison.md``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# Allow running directly as `python3 scripts/finetune_personal.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data import (  # noqa: E402
    CharVocab,
    SampleRecord,
    check_receipt_disjointness,
    create_dataloaders,
    normalize_text,
    save_split_manifest,
)
from src.engine import (  # noqa: E402
    TORCH_AVAILABLE,
    CheckpointManager,
    ExperimentLogger,
    Trainer,
    load_config,
    restore_checkpoint_state,
    save_config,
    set_by_dotted_key,
    set_seed,
)
from src.evaluation import classify_script_type, evaluate_predictions_by_subset  # noqa: E402
from src.models import (  # noqa: E402
    adapt_ocr_model_for_expanded_vocab,
    build_exact_receipt_splits,
    build_model_from_config,
    expand_vocab_and_build_mapping,
)

_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for personal receipt fine-tuning."""
    parser = argparse.ArgumentParser(
        description=(
            "Expand vocabulary from personal receipt training crops, transfer KORIE OCR weights, "
            "fine-tune on personal receipts, and compare Zero-Shot vs. Fine-Tuned test CER/WER."
        ),
    )
    parser.add_argument(
        "--crops-dir",
        type=Path,
        required=True,
        help=(
            "Directory containing cropped receipt lines (draft_manifest.json and/or "
            "<receipt_id>_<idx>.jpg + .txt pairs)."
        ),
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        required=True,
        help="Path to pre-trained KORIE model checkpoint (.pt, e.g. checkpoints/best.pt).",
    )
    parser.add_argument(
        "--base-vocab",
        type=Path,
        default=None,
        help=(
            "Path to base KORIE CharVocab JSON (auto-discovered as vocab.json near "
            "--base-checkpoint if omitted)."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/personal_finetune.yaml"),
        help="Path to fine-tuning YAML config (default: configs/personal_finetune.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for splits, expanded vocab, checkpoints, logs, and comparison reports.",
    )
    parser.add_argument(
        "--train-receipts",
        type=int,
        default=15,
        help="Target number of unique receipts in train split (default: 15).",
    )
    parser.add_argument(
        "--val-receipts",
        type=int,
        default=3,
        help="Target number of unique receipts in val split (default: 3).",
    )
    parser.add_argument(
        "--test-receipts",
        type=int,
        default=6,
        help="Target number of unique receipts in test split (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for receipt-disjoint splitting and fine-tuning (default: 42).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of fine-tuning epochs (default: 30).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Mini-batch size for fine-tuning and evaluation (default: 16).",
    )
    parser.add_argument(
        "--decode-strategy",
        type=str,
        choices=("greedy", "beam_search"),
        default="greedy",
        help="CTC decoding strategy for test evaluation ('greedy' or 'beam_search'; default: greedy).",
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
        help="Compute device ('auto', 'cuda', or 'cpu'; default: auto).",
    )
    parser.add_argument(
        "--include-pending",
        action="store_true",
        help=(
            "Include records with status='pending' in draft_manifest.json "
            "(default: only status='approved'; status='skipped' is always excluded)."
        ),
    )
    return parser


def infer_receipt_id_from_filename(path: str | Path) -> str:
    """Infer receipt identifier from a crop filename like ``receipt_01_003.jpg`` -> ``receipt_01``."""
    stem = Path(path).stem
    if "_" not in stem:
        return stem
    prefix, suffix = stem.rsplit("_", 1)
    if suffix.isdigit() and prefix:
        return prefix
    first_prefix, _ = stem.split("_", 1)
    return first_prefix or stem


def _resolve_crop_image_path(crops_dir: Path, raw_crop_file: str) -> Path:
    raw = Path(raw_crop_file)
    if raw.is_absolute():
        return raw
    direct = crops_dir / raw
    if direct.is_file():
        return direct
    by_name = crops_dir / raw.name
    if by_name.is_file():
        return by_name
    return direct


def load_personal_crop_records(
    crops_dir: str | Path,
    *,
    include_pending: bool = False,
    unicode_normalization: str | None = "NFC",
) -> tuple[list[SampleRecord], dict[str, Any]]:
    """Load personal receipt line crops from ``draft_manifest.json`` or ``.jpg``+``.txt`` pairs.

    When ``<crops-dir>/draft_manifest.json`` exists:
      - Always excludes ``status == 'skipped'``.
      - Includes ``status == 'approved'`` (and ``status == 'pending'`` only when
        ``include_pending=True``).
    When no manifest exists:
      - Loads every image file in ``crops_dir`` that has a non-empty matching ``.txt`` sidecar.
    """
    root = Path(crops_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Personal crops directory not found: {root}")

    manifest_path = root / "draft_manifest.json"
    records: list[SampleRecord] = []
    stats: dict[str, Any] = {
        "source": "draft_manifest.json" if manifest_path.is_file() else "image_txt_pairs",
        "include_pending": bool(include_pending),
        "total_manifest_entries": 0,
        "loaded_records": 0,
        "excluded_skipped": 0,
        "excluded_pending": 0,
        "excluded_missing_image": 0,
        "excluded_empty_text": 0,
    }

    if manifest_path.is_file():
        raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw_payload, list):
            entries = raw_payload
        elif isinstance(raw_payload, dict):
            entries = raw_payload.get("records", raw_payload.get("items", []))
            if not isinstance(entries, list):
                raise ValueError(
                    f"Unsupported draft_manifest.json format at {manifest_path}: "
                    "expected a JSON list or dict with 'records'/'items' list."
                )
        else:
            raise ValueError(
                f"Unsupported draft_manifest.json format at {manifest_path}: "
                f"got {type(raw_payload).__name__}."
            )

        stats["total_manifest_entries"] = len(entries)
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            status = str(entry.get("status", "pending")).strip().lower()
            if status == "skipped":
                stats["excluded_skipped"] += 1
                continue
            if status != "approved" and not include_pending:
                stats["excluded_pending"] += 1
                continue

            raw_file = entry.get("crop_file") or entry.get("image_path")
            if not raw_file:
                stats["excluded_missing_image"] += 1
                continue
            img_path = _resolve_crop_image_path(root, str(raw_file))
            if not img_path.is_file():
                stats["excluded_missing_image"] += 1
                continue

            text_val = entry.get("text")
            if text_val is None or (status == "pending" and not str(text_val).strip()):
                txt_path = img_path.with_suffix(".txt")
                if txt_path.is_file():
                    text_val = txt_path.read_text(encoding="utf-8")
                if text_val is None or not str(text_val).strip():
                    text_val = entry.get("draft_text", "")
            text = str(text_val).strip()
            if unicode_normalization:
                text = normalize_text(text, unicode_normalization)
            if not text:
                stats["excluded_empty_text"] += 1
                continue

            raw_rid = entry.get("receipt_id")
            receipt_id = str(raw_rid).strip() if raw_rid else infer_receipt_id_from_filename(img_path)
            records.append(
                SampleRecord(
                    image_path=str(img_path.resolve()),
                    text=text,
                    receipt_id=receipt_id,
                    split="all",
                    source_type="single_line",
                )
            )
    else:
        image_files = sorted(
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        stats["total_manifest_entries"] = len(image_files)
        for img_path in image_files:
            txt_path = img_path.with_suffix(".txt")
            if not txt_path.is_file():
                continue
            text = txt_path.read_text(encoding="utf-8").strip()
            if unicode_normalization:
                text = normalize_text(text, unicode_normalization)
            if not text:
                stats["excluded_empty_text"] += 1
                continue
            receipt_id = infer_receipt_id_from_filename(img_path)
            records.append(
                SampleRecord(
                    image_path=str(img_path.resolve()),
                    text=text,
                    receipt_id=receipt_id,
                    split="all",
                    source_type="single_line",
                )
            )

    records.sort(key=lambda rec: (rec.receipt_id, rec.image_path))
    stats["loaded_records"] = len(records)
    stats["unique_receipts"] = len({rec.receipt_id for rec in records})

    if not records:
        hint = (
            " Review labels with `python3 scripts/review_labels.py --crops-dir ...` "
            "or pass `--include-pending` to include unreviewed drafts."
            if manifest_path.is_file() and stats["excluded_pending"] > 0 and not include_pending
            else ""
        )
        raise ValueError(
            f"No usable personal receipt crops found in {root} "
            f"(stats={stats}).{hint}"
        )

    return records, stats


def resolve_base_vocab_path(base_vocab: Path | None, base_checkpoint: Path) -> Path:
    """Resolve the base KORIE vocab JSON path, auto-discovering near ``base_checkpoint``."""
    if base_vocab is not None:
        if not base_vocab.is_file():
            raise FileNotFoundError(f"Base vocab JSON not found: {base_vocab}")
        return base_vocab

    candidates = [
        base_checkpoint.parent / "vocab.json",
        base_checkpoint.parent.parent / "vocab.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Could not auto-discover base vocab.json near {base_checkpoint} "
        f"(checked: {[str(c) for c in candidates]}). Pass --base-vocab explicitly."
    )


def _compute_script_subset_metrics(
    predictions: Sequence[Mapping[str, Any]],
    *,
    unicode_normalization: str | None = "NFC",
) -> dict[str, dict[str, dict[str, Any]]]:
    pred_texts = [str(item.get("prediction", "")) for item in predictions]
    ref_texts = [str(item.get("reference", "")) for item in predictions]
    image_paths = [str(item.get("image_path", "")) for item in predictions]
    return evaluate_predictions_by_subset(
        pred_texts,
        ref_texts,
        image_paths=image_paths,
        unicode_normalization=unicode_normalization,
    )


def _extract_overall_metrics(eval_result: Mapping[str, Any]) -> dict[str, Any]:
    raw_loss = eval_result.get("loss")
    loss_val: float | None = None
    if raw_loss is not None:
        parsed_loss = float(raw_loss)
        if math.isfinite(parsed_loss):
            loss_val = parsed_loss
    return {
        "cer": float(eval_result.get("cer", 0.0)),
        "wer": float(eval_result.get("wer", 0.0)),
        "exact_match": float(eval_result.get("exact_match", 0.0)),
        "loss": loss_val,
        "num_samples": int(eval_result.get("num_samples", 0)),
        "char_edits": int(eval_result.get("char_edits", 0)),
        "total_chars": int(eval_result.get("total_chars", 0)),
        "word_edits": int(eval_result.get("word_edits", 0)),
        "total_words": int(eval_result.get("total_words", 0)),
    }


def _extract_subset_entry(
    subset_metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
    subset_name: str,
) -> dict[str, Any]:
    entry = subset_metrics.get("script_type", {}).get(subset_name)
    if not entry:
        return {
            "cer": None,
            "wer": None,
            "exact_match": None,
            "num_samples": 0,
            "char_edits": 0,
            "total_chars": 0,
        }
    return {
        "cer": float(entry["cer"]),
        "wer": float(entry["wer"]),
        "exact_match": float(entry["exact_match"]),
        "num_samples": int(entry["num_samples"]),
        "char_edits": int(entry["char_edits"]),
        "total_chars": int(entry["total_chars"]),
    }


def _metric_delta(
    zero_shot_val: float | None,
    finetuned_val: float | None,
) -> dict[str, float | None]:
    if zero_shot_val is None or finetuned_val is None:
        return {"abs_delta": None, "rel_change": None}
    abs_delta = float(finetuned_val) - float(zero_shot_val)
    rel_change = (abs_delta / float(zero_shot_val)) if abs(float(zero_shot_val)) > 1e-12 else None
    return {
        "abs_delta": abs_delta,
        "rel_change": rel_change,
    }


def build_comparison_payload(
    *,
    metadata: Mapping[str, Any],
    load_stats: Mapping[str, Any],
    disjoint_info: Mapping[str, Any],
    base_vocab: CharVocab,
    expanded_vocab: CharVocab,
    base_test_oov: Mapping[str, Any],
    expanded_test_oov: Mapping[str, Any],
    transfer_stats: Mapping[str, Any],
    train_summary: Mapping[str, Any],
    zero_shot_result: Mapping[str, Any],
    zero_shot_subsets: Mapping[str, Mapping[str, Mapping[str, Any]]],
    finetuned_result: Mapping[str, Any],
    finetuned_subsets: Mapping[str, Mapping[str, Mapping[str, Any]]],
    zero_shot_predictions: Sequence[Mapping[str, Any]],
    finetuned_predictions: Sequence[Mapping[str, Any]],
    max_sample_examples: int = 15,
) -> dict[str, Any]:
    """Assemble the structured JSON payload for ``personal_comparison.json``."""
    zs_overall = _extract_overall_metrics(zero_shot_result)
    ft_overall = _extract_overall_metrics(finetuned_result)

    zs_digits = _extract_subset_entry(zero_shot_subsets, "digits_only")
    ft_digits = _extract_subset_entry(finetuned_subsets, "digits_only")
    zs_latin = _extract_subset_entry(zero_shot_subsets, "latin_or_mixed")
    ft_latin = _extract_subset_entry(finetuned_subsets, "latin_or_mixed")

    sample_examples: list[dict[str, Any]] = []
    for zs_item, ft_item in list(zip(zero_shot_predictions, finetuned_predictions))[
        :max_sample_examples
    ]:
        ref = str(ft_item.get("reference", zs_item.get("reference", "")))
        zs_pred = str(zs_item.get("prediction", ""))
        ft_pred = str(ft_item.get("prediction", ""))
        sample_examples.append(
            {
                "receipt_id": str(ft_item.get("receipt_id", "")),
                "image_file": Path(str(ft_item.get("image_path", ""))).name,
                "script_type": classify_script_type(ref),
                "reference": ref,
                "zero_shot_prediction": zs_pred,
                "finetuned_prediction": ft_pred,
            }
        )

    return {
        "metadata": dict(metadata),
        "data_loading": dict(load_stats),
        "splits": dict(disjoint_info),
        "vocabulary": {
            "base_vocab_size": len(base_vocab),
            "expanded_vocab_size": len(expanded_vocab),
            "added_tokens": len(expanded_vocab) - len(base_vocab),
            "added_chars": expanded_vocab.itos[len(base_vocab) :],
            "base_test_oov": dict(base_test_oov),
            "expanded_test_oov": dict(expanded_test_oov),
        },
        "transfer": dict(transfer_stats),
        "training": dict(train_summary),
        "zero_shot": {
            "overall": zs_overall,
            "digits_only": zs_digits,
            "latin_or_mixed": zs_latin,
            "subsets": {k: dict(v) for k, v in zero_shot_subsets.items()},
        },
        "finetuned": {
            "overall": ft_overall,
            "digits_only": ft_digits,
            "latin_or_mixed": ft_latin,
            "subsets": {k: dict(v) for k, v in finetuned_subsets.items()},
        },
        "deltas": {
            "overall_cer": _metric_delta(zs_overall["cer"], ft_overall["cer"]),
            "overall_wer": _metric_delta(zs_overall["wer"], ft_overall["wer"]),
            "overall_exact_match": _metric_delta(
                zs_overall["exact_match"], ft_overall["exact_match"]
            ),
            "digits_only_cer": _metric_delta(zs_digits["cer"], ft_digits["cer"]),
            "latin_or_mixed_cer": _metric_delta(zs_latin["cer"], ft_latin["cer"]),
        },
        "sample_examples": sample_examples,
    }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value) * 100.0:.2f}%"


def _fmt_pp_delta(zero_shot_val: float | None, finetuned_val: float | None) -> str:
    if zero_shot_val is None or finetuned_val is None:
        return "N/A"
    delta_pp = (float(finetuned_val) - float(zero_shot_val)) * 100.0
    sign = "+" if delta_pp >= 0 else ""
    return f"{sign}{delta_pp:.2f} pp"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def format_comparison_markdown(payload: Mapping[str, Any]) -> str:
    """Format ``personal_comparison.json`` payload into a concise Markdown report."""
    splits = payload.get("splits", {})
    receipt_counts = splits.get("receipt_counts", {})
    crop_counts = splits.get("crop_counts", {})
    vocab = payload.get("vocabulary", {})
    transfer = payload.get("transfer", {})
    training = payload.get("training", {})
    zs = payload.get("zero_shot", {})
    ft = payload.get("finetuned", {})
    zs_overall = zs.get("overall", {})
    ft_overall = ft.get("overall", {})
    zs_digits = zs.get("digits_only", {})
    ft_digits = ft.get("digits_only", {})
    zs_latin = zs.get("latin_or_mixed", {})
    ft_latin = ft.get("latin_or_mixed", {})
    meta = payload.get("metadata", {})

    base_oov = vocab.get("base_test_oov", {})
    exp_oov = vocab.get("expanded_test_oov", {})

    lines: list[str] = [
        "# Personal Receipts OCR: Zero-Shot (KORIE) vs. Fine-Tuned Comparison",
        "",
        "## 1. Dataset Split & Vocabulary Expansion",
        "",
        f"- **Receipt-Disjoint Split (overlap = 0: `{splits.get('is_disjoint', True)}`)**: "
        f"train={receipt_counts.get('train', 0)} receipts ({crop_counts.get('train', 0)} crops), "
        f"val={receipt_counts.get('val', 0)} receipts ({crop_counts.get('val', 0)} crops), "
        f"test={receipt_counts.get('test', 0)} receipts ({crop_counts.get('test', 0)} crops).",
        "- **Vocabulary Expansion (from train split only)**: "
        f"{vocab.get('base_vocab_size', 0)} -> {vocab.get('expanded_vocab_size', 0)} tokens "
        f"(+{vocab.get('added_tokens', 0)} new NFC chars; "
        f"copied={transfer.get('copied_vocab_tokens', 0)}, "
        f"new_init={transfer.get('new_vocab_tokens', 0)}).",
        "- **Test Character OOV Rate**: "
        f"{_fmt_pct(base_oov.get('char_oov_rate'))} (Zero-Shot KORIE vocab) -> "
        f"{_fmt_pct(exp_oov.get('char_oov_rate'))} (Expanded personal vocab).",
        f"- **Decoding**: `{meta.get('decode_strategy', 'greedy')}` "
        f"(beam_width={meta.get('beam_width', 5)}), "
        f"**Best Fine-Tuned Epoch**: `{training.get('best_epoch')}` "
        f"(best val CER = {_fmt_pct(training.get('best_val_cer'))}).",
        "",
        "## 2. Test Set Metrics (Zero-Shot vs. Fine-Tuned)",
        "",
        "| Metric / Subset | Samples (n) | Zero-Shot (KORIE) | Fine-Tuned (`best.pt`) | Delta (FT - ZS) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| **Overall CER** | {ft_overall.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_overall.get('cer'))} | {_fmt_pct(ft_overall.get('cer'))} | "
        f"{_fmt_pp_delta(zs_overall.get('cer'), ft_overall.get('cer'))} |",
        f"| **Overall WER** | {ft_overall.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_overall.get('wer'))} | {_fmt_pct(ft_overall.get('wer'))} | "
        f"{_fmt_pp_delta(zs_overall.get('wer'), ft_overall.get('wer'))} |",
        f"| **Overall Exact Match** | {ft_overall.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_overall.get('exact_match'))} | {_fmt_pct(ft_overall.get('exact_match'))} | "
        f"{_fmt_pp_delta(zs_overall.get('exact_match'), ft_overall.get('exact_match'))} |",
        f"| **`digits_only` CER** | {ft_digits.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_digits.get('cer'))} | {_fmt_pct(ft_digits.get('cer'))} | "
        f"{_fmt_pp_delta(zs_digits.get('cer'), ft_digits.get('cer'))} |",
        f"| **`digits_only` Exact Match** | {ft_digits.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_digits.get('exact_match'))} | {_fmt_pct(ft_digits.get('exact_match'))} | "
        f"{_fmt_pp_delta(zs_digits.get('exact_match'), ft_digits.get('exact_match'))} |",
        f"| **`latin_or_mixed` CER** | {ft_latin.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_latin.get('cer'))} | {_fmt_pct(ft_latin.get('cer'))} | "
        f"{_fmt_pp_delta(zs_latin.get('cer'), ft_latin.get('cer'))} |",
        f"| **`latin_or_mixed` Exact Match** | {ft_latin.get('num_samples', 0)} | "
        f"{_fmt_pct(zs_latin.get('exact_match'))} | {_fmt_pct(ft_latin.get('exact_match'))} | "
        f"{_fmt_pp_delta(zs_latin.get('exact_match'), ft_latin.get('exact_match'))} |",
    ]

    examples = payload.get("sample_examples", [])
    if examples:
        lines.extend(
            [
                "",
                "## 3. Sample Test Predictions",
                "",
                "| Receipt | Subset | Ground Truth | Zero-Shot (KORIE) | Fine-Tuned |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for ex in examples:
            lines.append(
                f"| `{_escape_md_cell(str(ex.get('receipt_id', '')))}` | "
                f"`{ex.get('script_type', '')}` | "
                f"`{_escape_md_cell(str(ex.get('reference', '')))}` | "
                f"`{_escape_md_cell(str(ex.get('zero_shot_prediction', '')))}` | "
                f"`{_escape_md_cell(str(ex.get('finetuned_prediction', '')))}` |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Step C personal receipt transfer fine-tuning and evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_by_dotted_key(cfg, "paths.data_dir", str(args.crops_dir))
    set_by_dotted_key(cfg, "project.seed", int(args.seed))
    set_by_dotted_key(cfg, "training.epochs", int(args.epochs))
    set_by_dotted_key(cfg, "data.batch_size", int(args.batch_size))
    set_by_dotted_key(cfg, "evaluation.decode_strategy", str(args.decode_strategy))

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        set_by_dotted_key(cfg, "paths.output_dir", str(out_dir))
        set_by_dotted_key(cfg, "paths.checkpoint_dir", str(out_dir / "checkpoints"))
        set_by_dotted_key(cfg, "paths.log_dir", str(out_dir / "logs"))

    if not TORCH_AVAILABLE:
        print(
            "ERROR: PyTorch is not installed in this environment. "
            "Install torch/torchvision (e.g. on Colab GPU) to run fine-tuning.",
            file=sys.stderr,
        )
        return 1

    proj_cfg = cfg.get("project", {})
    seed = int(proj_cfg.get("seed", args.seed))
    set_seed(seed=seed, deterministic=bool(proj_cfg.get("deterministic", True)))

    paths_cfg = cfg.get("paths", {})
    output_dir = Path(paths_cfg.get("output_dir", "outputs/personal_finetune"))
    checkpoint_dir = Path(paths_cfg.get("checkpoint_dir", output_dir / "checkpoints"))
    log_dir = Path(paths_cfg.get("log_dir", output_dir / "logs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    data_cfg = cfg.get("data", {})
    unicode_norm = data_cfg.get("unicode_normalization", "NFC")

    # 1. Load approved personal receipt crops.
    records, load_stats = load_personal_crop_records(
        args.crops_dir,
        include_pending=bool(args.include_pending),
        unicode_normalization=unicode_norm,
    )

    # 2. Build strict receipt-disjoint splits (default 15/3/6) and persist manifest.
    splits = build_exact_receipt_splits(
        records,
        train_receipts=int(args.train_receipts),
        val_receipts=int(args.val_receipts),
        test_receipts=int(args.test_receipts),
        seed=seed,
    )
    disjoint_info = check_receipt_disjointness(splits)
    if not disjoint_info["is_disjoint"]:
        raise AssertionError(f"Receipt overlap across splits: {disjoint_info['overlaps']}")

    if not splits["train"]:
        raise ValueError("Train split is empty; cannot expand vocabulary or fine-tune.")
    if not splits["test"]:
        raise ValueError("Test split is empty; cannot evaluate Zero-Shot vs. Fine-Tuned.")

    splits_manifest_path = output_dir / "personal_splits.json"
    save_split_manifest(
        splits,
        splits_manifest_path,
        base_dir=args.crops_dir,
        metadata={
            "train_receipts_target": int(args.train_receipts),
            "val_receipts_target": int(args.val_receipts),
            "test_receipts_target": int(args.test_receipts),
            "seed": seed,
            "disjointness": disjoint_info,
        },
    )

    # 3. Load base KORIE vocabulary and checkpoint.
    base_vocab_path = resolve_base_vocab_path(args.base_vocab, args.base_checkpoint)
    base_vocab = CharVocab.load(base_vocab_path)

    base_ckpt_loader = CheckpointManager(args.base_checkpoint.parent)
    base_ckpt = base_ckpt_loader.load_checkpoint(args.base_checkpoint, map_location="cpu")

    ckpt_vocab_size = base_ckpt.get("vocab_size")
    if ckpt_vocab_size is not None and int(ckpt_vocab_size) != len(base_vocab):
        raise ValueError(
            f"Base checkpoint vocab_size ({ckpt_vocab_size}) does not match "
            f"base vocab at {base_vocab_path} (len={len(base_vocab)})."
        )

    # Disable ImageNet weight download since we load weights from --base-checkpoint.
    model_cfg_no_download = copy.deepcopy(cfg)
    set_by_dotted_key(model_cfg_no_download, "model.pretrained", False)

    # 4. Zero-Shot evaluation (base KORIE checkpoint + base KORIE vocab) on test split.
    zero_shot_model = build_model_from_config(model_cfg_no_download, vocab_size=len(base_vocab))
    restore_checkpoint_state(base_ckpt, zero_shot_model, strict=True)

    zero_shot_loaders = create_dataloaders(cfg, {"test": splits["test"]}, base_vocab)
    zero_shot_trainer = Trainer(
        model=zero_shot_model,
        vocab=base_vocab,
        cfg=cfg,
        device=args.device,
    )
    zero_shot_eval = zero_shot_trainer.evaluate(
        zero_shot_loaders["test"],
        decode_strategy=args.decode_strategy,
        beam_width=int(args.beam_width),
        return_predictions=True,
    )
    zero_shot_predictions: list[dict[str, Any]] = zero_shot_eval.pop("predictions", [])
    zero_shot_subsets = _compute_script_subset_metrics(
        zero_shot_predictions,
        unicode_normalization=unicode_norm,
    )
    (output_dir / "zero_shot_predictions.json").write_text(
        json.dumps(zero_shot_predictions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    test_texts = [rec.text for rec in splits["test"]]
    base_test_oov = base_vocab.compute_oov_stats(test_texts)

    del zero_shot_trainer
    del zero_shot_model

    # 5. Expand vocabulary strictly from personal train split and save personal_vocab.json.
    expanded_vocab, _old_to_new_map = expand_vocab_and_build_mapping(
        base_vocab,
        (rec.text for rec in splits["train"]),
        min_freq=1,
    )
    vocab_out_path = output_dir / "personal_vocab.json"
    expanded_vocab.save(vocab_out_path)
    expanded_test_oov = expanded_vocab.compute_oov_stats(test_texts)

    # 6. Build expanded-vocab model and transfer KORIE weights.
    ft_model = build_model_from_config(model_cfg_no_download, vocab_size=len(expanded_vocab))
    transfer_stats = adapt_ocr_model_for_expanded_vocab(
        ft_model,
        base_ckpt,
        base_vocab,
        expanded_vocab,
    )

    # 7. Fine-tune on personal train/val splits, selecting best.pt on val_cer.
    ft_split_map: dict[str, list[SampleRecord]] = {
        "train": splits["train"],
        "test": splits["test"],
    }
    if splits["val"]:
        ft_split_map["val"] = splits["val"]
    ft_loaders = create_dataloaders(cfg, ft_split_map, expanded_vocab)

    train_cfg = cfg.get("training", {})
    ckpt_manager = CheckpointManager(
        checkpoint_dir,
        save_every_n_epochs=int(train_cfg.get("save_every_n_epochs", 5)),
        monitor="val_cer",
        mode="min",
    )

    with ExperimentLogger(log_dir, config=cfg) as logger:
        ft_trainer = Trainer(
            model=ft_model,
            vocab=expanded_vocab,
            cfg=cfg,
            device=args.device,
            logger=logger,
            checkpoint_manager=ckpt_manager,
        )
        train_summary = ft_trainer.fit(
            train_loader=ft_loaders["train"],
            val_loader=ft_loaders.get("val"),
        )

    # 8. Reload best.pt and evaluate on the exact same test split.
    best_ckpt_path = ckpt_manager.best_path if ckpt_manager.has_best() else ckpt_manager.latest_path
    if best_ckpt_path.is_file():
        best_ckpt = ckpt_manager.load_checkpoint(best_ckpt_path, map_location="cpu")
        restore_checkpoint_state(best_ckpt, ft_model, strict=True)

    finetuned_eval = ft_trainer.evaluate(
        ft_loaders["test"],
        decode_strategy=args.decode_strategy,
        beam_width=int(args.beam_width),
        return_predictions=True,
    )
    finetuned_predictions: list[dict[str, Any]] = finetuned_eval.pop("predictions", [])
    finetuned_subsets = _compute_script_subset_metrics(
        finetuned_predictions,
        unicode_normalization=unicode_norm,
    )
    (output_dir / "finetuned_predictions.json").write_text(
        json.dumps(finetuned_predictions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 9. Write personal_comparison.json and personal_comparison.md.
    comparison_payload = build_comparison_payload(
        metadata={
            "crops_dir": str(args.crops_dir),
            "base_checkpoint": str(args.base_checkpoint),
            "base_vocab": str(base_vocab_path),
            "personal_vocab": str(vocab_out_path),
            "personal_splits": str(splits_manifest_path),
            "best_checkpoint": str(best_ckpt_path),
            "config": str(args.config),
            "seed": seed,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "decode_strategy": str(args.decode_strategy),
            "beam_width": int(args.beam_width),
            "include_pending": bool(args.include_pending),
        },
        load_stats=load_stats,
        disjoint_info=disjoint_info,
        base_vocab=base_vocab,
        expanded_vocab=expanded_vocab,
        base_test_oov=base_test_oov,
        expanded_test_oov=expanded_test_oov,
        transfer_stats=transfer_stats,
        train_summary=train_summary,
        zero_shot_result=zero_shot_eval,
        zero_shot_subsets=zero_shot_subsets,
        finetuned_result=finetuned_eval,
        finetuned_subsets=finetuned_subsets,
        zero_shot_predictions=zero_shot_predictions,
        finetuned_predictions=finetuned_predictions,
    )

    comparison_json_path = output_dir / "personal_comparison.json"
    comparison_json_path.write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    comparison_md_path = output_dir / "personal_comparison.md"
    comparison_md_text = format_comparison_markdown(comparison_payload)
    comparison_md_path.write_text(comparison_md_text, encoding="utf-8")

    zs_ov = comparison_payload["zero_shot"]["overall"]
    ft_ov = comparison_payload["finetuned"]["overall"]
    print(
        "Personal Fine-Tuning Complete | "
        f"Zero-Shot CER={zs_ov['cer'] * 100.0:.2f}% -> Fine-Tuned CER={ft_ov['cer'] * 100.0:.2f}% | "
        f"Zero-Shot WER={zs_ov['wer'] * 100.0:.2f}% -> Fine-Tuned WER={ft_ov['wer'] * 100.0:.2f}% | "
        f"Report: {comparison_md_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
