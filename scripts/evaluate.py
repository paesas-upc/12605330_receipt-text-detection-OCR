#!/usr/bin/env python3
"""CLI entrypoint for evaluating a trained FairShare receipt OCR checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python3 scripts/evaluate.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data import (  # noqa: E402
    CharVocab,
    build_receipt_disjoint_splits,
    create_dataloaders,
    load_official_korie_splits,
    load_split_manifest,
)
from src.engine import (  # noqa: E402
    TORCH_AVAILABLE,
    CheckpointManager,
    Trainer,
    load_config,
    restore_checkpoint_state,
    set_by_dotted_key,
    set_seed,
)
from src.evaluation import evaluate_predictions_by_subset  # noqa: E402
from src.models import build_model_from_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained FairShare receipt OCR checkpoint on a KORIE split.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to experiment YAML config (default: configs/base.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained model checkpoint (.pt, e.g. checkpoints/best.pt).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override paths.data_dir (root directory containing KORIE dataset).",
    )
    parser.add_argument(
        "--split-mode",
        type=str,
        choices=("receipt_disjoint", "official"),
        default=None,
        help="Override data.split_mode ('receipt_disjoint' or 'official').",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional path to a saved split manifest JSON (overrides data.split_manifest).",
    )
    parser.add_argument(
        "--vocab-path",
        type=Path,
        default=None,
        help="Optional path to CharVocab JSON (auto-discovered near checkpoint if omitted).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--decode-strategy",
        type=str,
        choices=("greedy", "beam_search"),
        default=None,
        help="CTC decoding strategy ('greedy' or 'beam_search'; default from config).",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=5,
        help="Beam width when --decode-strategy=beam_search (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write evaluation metrics JSON.",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        default=None,
        help="Optional path to save per-sample predictions JSON.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for data.batch_size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to evaluate on ('auto', 'cuda', or 'cpu'; default: auto).",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional dotted config overrides (repeatable).",
    )
    return parser


def _resolve_splits(cfg: dict[str, Any]) -> dict[str, list[Any]]:
    data_cfg = cfg.get("data", {})
    paths_cfg = cfg.get("paths", {})
    proj_cfg = cfg.get("project", {})

    data_dir = Path(paths_cfg["data_dir"])
    manifest_path = data_cfg.get("split_manifest")
    split_mode = str(data_cfg.get("split_mode", "receipt_disjoint"))
    seed = int(proj_cfg.get("seed", 42))

    if manifest_path:
        return load_split_manifest(manifest_path, base_dir=data_dir)

    official = load_official_korie_splits(data_dir)
    if split_mode == "official":
        return official
    if split_mode == "receipt_disjoint":
        return build_receipt_disjoint_splits(official, seed=seed)
    raise ValueError(
        f"Unsupported split_mode {split_mode!r}. Expected 'receipt_disjoint' or 'official'."
    )


def _resolve_vocab(
    vocab_path: Path | None,
    checkpoint_path: Path,
    splits: dict[str, list[Any]],
    cfg: dict[str, Any],
) -> CharVocab:
    if vocab_path is not None:
        return CharVocab.load(vocab_path)

    candidates = [
        checkpoint_path.parent / "vocab.json",
        checkpoint_path.parent.parent / "vocab.json",
    ]
    for cand in candidates:
        if cand.exists():
            return CharVocab.load(cand)

    data_cfg = cfg.get("data", {})
    train_split = str(data_cfg.get("train_split", "train"))
    unicode_norm = data_cfg.get("unicode_normalization", "NFC")
    return CharVocab.from_texts(
        (rec.text for rec in splits[train_split]),
        unicode_normalization=unicode_norm,
    )


def _compute_subset_metrics(
    predictions: list[dict[str, Any]],
    split_records: list[Any],
    *,
    unicode_normalization: str | None = "NFC",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-subset evaluation metrics from prediction records and split metadata."""
    meta_by_path: dict[str, tuple[str, str | None]] = {}
    for rec in split_records:
        img_key = str(getattr(rec, "image_path", ""))
        src_type = str(getattr(rec, "source_type", "single_line") or "single_line")
        fld_type = getattr(rec, "field_type", None)
        if img_key:
            meta_by_path[img_key] = (src_type, str(fld_type) if fld_type else None)

    pred_texts: list[str] = []
    ref_texts: list[str] = []
    image_paths: list[str] = []
    source_types: list[str] = []
    field_types: list[str | None] = []

    positional_fallback = len(predictions) == len(split_records)
    for idx, item in enumerate(predictions):
        pred_texts.append(str(item.get("prediction", "")))
        ref_texts.append(str(item.get("reference", "")))
        img_path = str(item.get("image_path", ""))
        image_paths.append(img_path)

        if img_path in meta_by_path:
            src_type, fld_type = meta_by_path[img_path]
        elif positional_fallback:
            rec = split_records[idx]
            src_type = str(getattr(rec, "source_type", "single_line") or "single_line")
            raw_fld = getattr(rec, "field_type", None)
            fld_type = str(raw_fld) if raw_fld else None
        else:
            src_type, fld_type = "single_line", None

        source_types.append(src_type)
        field_types.append(fld_type)

    return evaluate_predictions_by_subset(
        pred_texts,
        ref_texts,
        source_types=source_types,
        field_types=field_types,
        image_paths=image_paths,
        unicode_normalization=unicode_normalization,
    )


def format_subset_metrics_table(subset_metrics: dict[str, dict[str, dict[str, Any]]]) -> str:
    """Format per-subset CER/WER/ExactMatch metrics into a concise text summary table."""
    lines: list[str] = []
    for dimension in ("source_type", "length_bucket", "script_type", "field_type"):
        groups = subset_metrics.get(dimension)
        if not groups:
            continue
        lines.append(f"  [{dimension}]")
        for label, m in groups.items():
            lines.append(
                f"    {label:<28} n={int(m.get('num_samples', 0)):>5} | "
                f"CER={float(m.get('cer', 0.0)) * 100.0:6.2f}% | "
                f"WER={float(m.get('wer', 0.0)) * 100.0:6.2f}% | "
                f"EM={float(m.get('exact_match', 0.0)) * 100.0:6.2f}%"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override or None)

    if args.data_dir is not None:
        set_by_dotted_key(cfg, "paths.data_dir", str(args.data_dir))
    if args.split_mode is not None:
        set_by_dotted_key(cfg, "data.split_mode", args.split_mode)
    if args.split_manifest is not None:
        set_by_dotted_key(cfg, "data.split_manifest", str(args.split_manifest))
    if args.output_dir is not None:
        set_by_dotted_key(cfg, "paths.output_dir", str(args.output_dir))
    if args.batch_size is not None:
        set_by_dotted_key(cfg, "data.batch_size", int(args.batch_size))
    if args.decode_strategy is not None:
        set_by_dotted_key(cfg, "evaluation.decode_strategy", args.decode_strategy)

    if not TORCH_AVAILABLE:
        print(
            "ERROR: PyTorch is not installed in this environment. "
            "Install torch/torchvision (e.g. on Colab GPU) to run evaluation.",
            file=sys.stderr,
        )
        return 1

    proj_cfg = cfg.get("project", {})
    set_seed(
        seed=int(proj_cfg.get("seed", 42)),
        deterministic=bool(proj_cfg.get("deterministic", True)),
    )

    splits = _resolve_splits(cfg)
    if args.split not in splits:
        print(
            f"ERROR: Split {args.split!r} not found in loaded splits ({sorted(splits.keys())}).",
            file=sys.stderr,
        )
        return 1

    vocab = _resolve_vocab(args.vocab_path, args.checkpoint, splits, cfg)
    loaders = create_dataloaders(cfg, {args.split: splits[args.split]}, vocab)
    eval_loader = loaders[args.split]

    # Disable pretrained weight download during evaluation since we load checkpoint weights.
    eval_model_cfg = load_config(args.config, overrides=args.override or None)
    if "model" in cfg:
        eval_model_cfg["model"] = dict(cfg["model"])
    set_by_dotted_key(eval_model_cfg, "model.pretrained", False)

    model = build_model_from_config(eval_model_cfg, vocab_size=len(vocab))
    ckpt_manager = CheckpointManager(args.checkpoint.parent)
    ckpt = ckpt_manager.load_checkpoint(args.checkpoint, map_location="cpu")
    restore_checkpoint_state(ckpt, model)

    trainer = Trainer(
        model=model,
        vocab=vocab,
        cfg=cfg,
        device=args.device,
    )
    results = trainer.evaluate(
        eval_loader,
        decode_strategy=args.decode_strategy,
        beam_width=args.beam_width,
        return_predictions=True,
    )

    predictions = results.pop("predictions", None)
    data_cfg = cfg.get("data", {})
    unicode_norm = data_cfg.get("unicode_normalization", "NFC")
    subset_metrics = (
        _compute_subset_metrics(
            predictions,
            splits[args.split],
            unicode_normalization=unicode_norm,
        )
        if predictions is not None
        else {}
    )
    summary_payload = {
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        **results,
        "subset_metrics": subset_metrics,
    }

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / f"eval_{args.split}_metrics.json"
        metrics_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.save_predictions is not None and predictions is not None:
        pred_path = Path(args.save_predictions)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path.write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        f"Eval [{args.split}] ({results['decode_strategy']}) | "
        f"samples={results['num_samples']} | "
        f"loss={results['loss']:.4f} | "
        f"CER={results['cer']:.4f} | "
        f"WER={results['wer']:.4f} | "
        f"ExactMatch={results['exact_match']:.4f}"
    )
    subset_table = format_subset_metrics_table(subset_metrics)
    if subset_table:
        print("Per-subset CER summary:")
        print(subset_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
