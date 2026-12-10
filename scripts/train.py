#!/usr/bin/env python3
"""CLI entrypoint for training FairShare receipt OCR models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python3 scripts/train.py` without PYTHONPATH=.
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
    ExperimentLogger,
    Trainer,
    load_config,
    save_config,
    set_by_dotted_key,
    set_seed,
)
from src.models import build_model_from_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for training."""
    parser = argparse.ArgumentParser(
        description="Train a FairShare receipt OCR model (ResNet-18 + BiGRU/CTC) on KORIE.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to experiment YAML config (default: configs/base.yaml).",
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
        help="Optional path to a pre-built CharVocab JSON; if omitted, built from train split.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override paths.output_dir (also defaults checkpoints/ and logs/ inside it).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path to resume from, or 'latest' to auto-resume from checkpoint_dir/latest.pt.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for training.epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for data.batch_size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for project.seed (random seed for reproducibility).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to train on ('auto', 'cuda', or 'cpu'; default: auto).",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable optional TensorBoard SummaryWriter logging.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional dotted config overrides (repeatable, e.g. --override training.learning_rate=1e-4).",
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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=args.override or None)

    cli_overrides: dict[str, Any] = {}
    if args.data_dir is not None:
        cli_overrides["paths.data_dir"] = str(args.data_dir)
    if args.split_mode is not None:
        cli_overrides["data.split_mode"] = args.split_mode
    if args.split_manifest is not None:
        cli_overrides["data.split_manifest"] = str(args.split_manifest)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        cli_overrides["paths.output_dir"] = str(out_dir)
        cli_overrides["paths.checkpoint_dir"] = str(out_dir / "checkpoints")
        cli_overrides["paths.log_dir"] = str(out_dir / "logs")
    if args.epochs is not None:
        cli_overrides["training.epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cli_overrides["data.batch_size"] = int(args.batch_size)
    if args.seed is not None:
        cli_overrides["project.seed"] = int(args.seed)

    for k, v in cli_overrides.items():
        set_by_dotted_key(cfg, k, v)

    if not TORCH_AVAILABLE:
        print(
            "ERROR: PyTorch is not installed in this environment. "
            "Install torch/torchvision (e.g. on Colab GPU) to run training.",
            file=sys.stderr,
        )
        return 1

    proj_cfg = cfg.get("project", {})
    set_seed(
        seed=int(proj_cfg.get("seed", 42)),
        deterministic=bool(proj_cfg.get("deterministic", True)),
    )

    paths_cfg = cfg.get("paths", {})
    output_dir = Path(paths_cfg.get("output_dir", "outputs"))
    checkpoint_dir = Path(paths_cfg.get("checkpoint_dir", output_dir / "checkpoints"))
    log_dir = Path(paths_cfg.get("log_dir", output_dir / "logs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    save_config(cfg, output_dir / "config.yaml")

    splits = _resolve_splits(cfg)
    data_cfg = cfg.get("data", {})
    train_split = str(data_cfg.get("train_split", "train"))
    val_split = str(data_cfg.get("val_split", "val"))
    unicode_norm = data_cfg.get("unicode_normalization", "NFC")

    if args.vocab_path is not None:
        vocab = CharVocab.load(args.vocab_path)
    else:
        vocab = CharVocab.from_texts(
            (rec.text for rec in splits[train_split]),
            unicode_normalization=unicode_norm,
        )
    vocab.save(output_dir / "vocab.json")

    loaders = create_dataloaders(cfg, splits, vocab)
    train_loader = loaders[train_split]
    val_loader = loaders.get(val_split)

    model = build_model_from_config(cfg, vocab_size=len(vocab))
    train_cfg = cfg.get("training", {})

    ckpt_manager = CheckpointManager(
        checkpoint_dir,
        save_every_n_epochs=int(train_cfg.get("save_every_n_epochs", 5)),
        monitor="val_cer",
        mode="min",
    )

    with ExperimentLogger(
        log_dir,
        config=cfg,
        enable_tensorboard=bool(args.tensorboard),
        resume=args.resume is not None,
    ) as logger:
        trainer = Trainer(
            model=model,
            vocab=vocab,
            cfg=cfg,
            device=args.device,
            logger=logger,
            checkpoint_manager=ckpt_manager,
        )
        summary = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            resume_from=args.resume,
        )

    print(
        f"Training complete | best_epoch={summary['best_epoch']} "
        f"| best_val_cer={summary['best_val_cer']} "
        f"| best_val_wer={summary['best_val_wer']} "
        f"| total_time={summary['total_training_time_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
