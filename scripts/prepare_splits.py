#!/usr/bin/env python3
"""Prepare official and receipt-disjoint KORIE split manifests and train vocabularies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# Allow running directly as `python3 scripts/prepare_splits.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.splits import (  # noqa: E402
    CANONICAL_SPLITS,
    SampleRecord,
    build_receipt_disjoint_splits,
    check_receipt_disjointness,
    load_official_korie_splits,
    save_split_manifest,
)
from src.data.vocab import CharVocab  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Build and save official and receipt-disjoint KORIE split manifests "
            "and character-level train vocabularies."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/korie"),
        help="Path to the local KORIE dataset root directory (default: data/korie).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("data/korie/manifests"),
        help="Directory to write split manifests and vocab JSON files (default: data/korie/manifests).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Receipt-disjoint train ratio (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Receipt-disjoint val ratio (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Receipt-disjoint test ratio (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for receipt-disjoint splitting (default: 42).",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=1,
        help="Minimum character frequency to include in train vocab (default: 1).",
    )
    return parser


def _summarize_split_mode(
    mode_name: str,
    splits: Mapping[str, Sequence[SampleRecord]],
    vocab: CharVocab,
    manifest_path: Path,
    vocab_path: Path,
) -> tuple[str, dict[str, Any]]:
    """Build a human-readable summary and stats dict for one split mode."""
    disjoint = check_receipt_disjointness(splits)
    val_oov = vocab.compute_oov_stats(rec.text for rec in splits.get("val", []))
    test_oov = vocab.compute_oov_stats(rec.text for rec in splits.get("test", []))

    lines = [
        f"[{mode_name}]",
        f"  Manifest            : {manifest_path}",
        f"  Vocab               : {vocab_path}",
        f"  Total unique receipts: {disjoint['total_unique_receipts']}",
        f"  Total crops          : {disjoint['total_crops']}",
    ]
    for split_name in CANONICAL_SPLITS:
        lines.append(
            f"  - {split_name:<5} | receipts={disjoint['receipt_counts'][split_name]:>4} "
            f"| crops={disjoint['crop_counts'][split_name]:>5}"
        )

    overlap_summary = ", ".join(
        f"{pair}={len(ids)}" for pair, ids in disjoint["overlaps"].items()
    )
    lines.extend(
        [
            f"  Disjointness        : {disjoint['is_disjoint']} ({overlap_summary})",
            f"  Train vocab size    : {len(vocab)} (blank=0, unk=1, chars={len(vocab) - 2})",
            (
                f"  Val OOV rate        : char={val_oov['char_oov_rate']:.4%} "
                f"({val_oov['oov_chars']}/{val_oov['total_chars']}), "
                f"sample={val_oov['sample_oov_rate']:.4%} "
                f"({val_oov['oov_samples']}/{val_oov['total_samples']}), "
                f"unique_oov={val_oov['unique_oov_chars']}"
            ),
            (
                f"  Test OOV rate       : char={test_oov['char_oov_rate']:.4%} "
                f"({test_oov['oov_chars']}/{test_oov['total_chars']}), "
                f"sample={test_oov['sample_oov_rate']:.4%} "
                f"({test_oov['oov_samples']}/{test_oov['total_samples']}), "
                f"unique_oov={test_oov['unique_oov_chars']}"
            ),
        ]
    )

    stats = {
        "disjointness": disjoint,
        "vocab_size": len(vocab),
        "val_oov": val_oov,
        "test_oov": test_oov,
    }
    return "\n".join(lines), stats


def prepare_splits(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_freq: int = 1,
) -> dict[str, Any]:
    """Build and save official & receipt-disjoint manifests and train vocabularies."""
    data_root = Path(data_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    official_splits = load_official_korie_splits(data_root)
    disjoint_splits = build_receipt_disjoint_splits(
        official_splits,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    official_vocab = CharVocab.from_texts(
        (rec.text for rec in official_splits["train"]),
        min_freq=min_freq,
    )
    disjoint_vocab = CharVocab.from_texts(
        (rec.text for rec in disjoint_splits["train"]),
        min_freq=min_freq,
    )

    official_manifest_path = save_split_manifest(
        official_splits,
        out_root / "official_splits.json",
        base_dir=data_root,
        metadata={
            "split_mode": "official",
            "min_freq": min_freq,
        },
    )
    official_vocab_path = official_vocab.save(out_root / "official_vocab.json")

    disjoint_manifest_path = save_split_manifest(
        disjoint_splits,
        out_root / "receipt_disjoint_splits.json",
        base_dir=data_root,
        metadata={
            "split_mode": "receipt_disjoint",
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
            "min_freq": min_freq,
        },
    )
    disjoint_vocab_path = disjoint_vocab.save(out_root / "receipt_disjoint_vocab.json")

    official_text, official_stats = _summarize_split_mode(
        "official",
        official_splits,
        official_vocab,
        official_manifest_path,
        official_vocab_path,
    )
    disjoint_text, disjoint_stats = _summarize_split_mode(
        "receipt_disjoint",
        disjoint_splits,
        disjoint_vocab,
        disjoint_manifest_path,
        disjoint_vocab_path,
    )

    summary = "\n\n".join(
        [
            "KORIE Split & Vocabulary Preparation Summary",
            "============================================",
            official_text,
            disjoint_text,
        ]
    )
    return {
        "summary": summary,
        "official": {
            "manifest_path": official_manifest_path,
            "vocab_path": official_vocab_path,
            "stats": official_stats,
        },
        "receipt_disjoint": {
            "manifest_path": disjoint_manifest_path,
            "vocab_path": disjoint_vocab_path,
            "stats": disjoint_stats,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    result = prepare_splits(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        min_freq=args.min_freq,
    )
    print(result["summary"])

    if not result["receipt_disjoint"]["stats"]["disjointness"]["is_disjoint"]:
        print("ERROR: receipt_disjoint splits are not disjoint!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
