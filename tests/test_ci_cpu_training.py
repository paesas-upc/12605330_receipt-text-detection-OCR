"""CI workflow validation and Assignment 2 bonus 1-epoch CPU training tests."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from src.data.dataset import create_dataloaders
from src.data.splits import SampleRecord
from src.data.vocab import CharVocab
from src.engine import (
    TORCH_AVAILABLE,
    CheckpointManager,
    ExperimentLogger,
    Trainer,
    load_config,
    save_config,
    set_seed,
)
from src.inference import ReceiptOCRPredictor
from src.models import TORCHVISION_AVAILABLE, build_model_from_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CIRCLECI_CONFIG_PATH = REPO_ROOT / ".circleci" / "config.yml"
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"


def _create_synthetic_crop_image(
    path: Path,
    *,
    width: int = 128,
    height: int = 48,
    stripe_count: int = 6,
) -> Path:
    img = Image.new("RGB", (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(img)
    margin = 8
    step = max(8, (width - 2 * margin) // max(1, stripe_count))
    for idx in range(stripe_count):
        x1 = margin + idx * step
        x2 = min(width - margin, x1 + max(4, step // 2))
        y1 = 10 + (idx % 3) * 2
        y2 = height - 10 - ((idx + 1) % 3) * 2
        draw.rectangle([x1, y1, x2, y2], fill=(25, 25, 25))
    img.save(path, format="PNG")
    return path


def _build_synthetic_receipt_dataset(
    root: Path,
) -> tuple[dict[str, list[SampleRecord]], CharVocab]:
    samples: list[tuple[str, str, str, int]] = [
        ("train", "R001", "합계 4500", 120),
        ("train", "R002", "커피 3000", 112),
        ("train", "R003", "빵 2500", 104),
        ("train", "R004", "우유 1800", 128),
        ("val", "R005", "차 2000", 108),
        ("val", "R006", "총액 9500", 124),
    ]
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[SampleRecord]] = {"train": [], "val": []}
    for idx, (split_name, receipt_id, text, width) in enumerate(samples):
        img_path = _create_synthetic_crop_image(
            img_dir / f"{receipt_id}_line_{idx}.png",
            width=width,
            height=48,
            stripe_count=5 + (idx % 4),
        )
        splits[split_name].append(
            SampleRecord(
                image_path=str(img_path),
                text=text,
                receipt_id=receipt_id,
                split=split_name,
            )
        )

    vocab = CharVocab.from_texts([text for _, _, text, _ in samples])
    return splits, vocab


class TestCIWorkflowConfig(unittest.TestCase):
    def test_ci_workflow_exists_and_is_valid_yaml(self) -> None:
        self.assertTrue(
            CI_WORKFLOW_PATH.is_file(),
            f"Expected CI workflow at {CI_WORKFLOW_PATH}",
        )
        raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        workflow = yaml.safe_load(raw_text)
        self.assertIsInstance(workflow, dict)

        # PyYAML 1.1 parses bare top-level key `on:` as boolean True.
        triggers = workflow.get("on", workflow.get(True))
        self.assertIsInstance(triggers, dict)
        self.assertIn("push", triggers)
        self.assertIn("pull_request", triggers)
        self.assertIn("main", triggers["push"].get("branches", []))
        self.assertIn("main", triggers["pull_request"].get("branches", []))

        jobs = workflow.get("jobs")
        self.assertIsInstance(jobs, dict)
        self.assertGreaterEqual(len(jobs), 1)

        job = next(iter(jobs.values()))
        self.assertEqual(job.get("runs-on"), "ubuntu-latest")

        steps: list[dict[str, Any]] = job.get("steps", [])
        self.assertGreaterEqual(len(steps), 4)

        uses_values = [str(step.get("uses", "")) for step in steps]
        self.assertIn("actions/checkout@v4", uses_values)
        self.assertIn("actions/setup-python@v5", uses_values)

        setup_step = next(
            step for step in steps if step.get("uses") == "actions/setup-python@v5"
        )
        setup_with = setup_step.get("with", {})
        self.assertEqual(str(setup_with.get("python-version")), "3.11")
        self.assertEqual(setup_with.get("cache"), "pip")

        combined_run = "\n".join(str(step.get("run", "")) for step in steps)
        self.assertIn("https://download.pytorch.org/whl/cpu", combined_run)

    def test_circleci_config_exists_and_is_valid_yaml(self) -> None:
        self.assertTrue(
            CIRCLECI_CONFIG_PATH.is_file(),
            f"Expected CircleCI config at {CIRCLECI_CONFIG_PATH}",
        )
        cfg = yaml.safe_load(CIRCLECI_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(cfg, dict)
        self.assertEqual(str(cfg.get("version")), "2.1")
        jobs = cfg.get("jobs", {})
        self.assertIn("lint-and-test", jobs)
        steps = jobs["lint-and-test"].get("steps", [])
        combined_run = "\n".join(
            str(s["run"].get("command", ""))
            for s in steps
            if isinstance(s, dict) and isinstance(s.get("run"), dict)
        )
        self.assertIn("ruff check src scripts tests", combined_run)
        self.assertIn("python -m unittest discover -s tests -v", combined_run)
        self.assertIn("requirements.txt", combined_run)
        self.assertIn("ruff check src scripts tests", combined_run)
        self.assertIn("unittest discover", combined_run)


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for the 1-epoch CPU training test",
)
class TestOneEpochCPUTrainingBonus(unittest.TestCase):
    def _run_one_epoch_pipeline(self, sequence_head: str) -> None:
        set_seed(42, deterministic=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            splits, vocab = _build_synthetic_receipt_dataset(tmp / "dataset")

            overrides: dict[str, Any] = {
                "data.image_height": 48,
                "data.max_image_width": 128,
                "data.batch_size": 2,
                "data.num_workers": 0,
                "data.pin_memory": False,
                "data.augment": False,
                "model.backbone": "resnet18",
                "model.pretrained": False,
                "model.sequence_head": sequence_head,
                "model.hidden_dim": 64,
                "model.num_layers": 1,
                "model.dropout": 0.1,
                "model.transformer": {
                    "d_model": 64,
                    "nhead": 4,
                    "num_layers": 1,
                    "dim_feedforward": 128,
                    "dropout": 0.1,
                    "use_bigru_after": False,
                },
                "training.epochs": 1,
                "training.warmup_epochs": 0,
                "training.amp": False,
                "training.early_stopping_patience": 5,
                "training.save_every_n_epochs": 1,
            }
            cfg = load_config(BASE_CONFIG_PATH, overrides=overrides)

            loaders = create_dataloaders(cfg, splits, vocab, fixed_width=False)
            model = build_model_from_config(cfg, vocab_size=len(vocab))

            run_dir = tmp / f"run_{sequence_head}"
            ckpt_dir = run_dir / "checkpoints"
            log_dir = run_dir / "logs"
            run_dir.mkdir(parents=True, exist_ok=True)
            vocab.save(run_dir / "vocab.json")
            save_config(cfg, run_dir / "config.yaml")

            logger = ExperimentLogger(log_dir, config=cfg, enable_tensorboard=False)
            ckpt_mgr = CheckpointManager(ckpt_dir, save_every_n_epochs=1)
            trainer = Trainer(
                model=model,
                vocab=vocab,
                cfg=cfg,
                device="cpu",
                logger=logger,
                checkpoint_manager=ckpt_mgr,
            )

            try:
                summary = trainer.fit(loaders["train"], loaders["val"], epochs=1)
            finally:
                logger.close()

            self.assertEqual(len(summary["history"]), 1)
            epoch_record = summary["history"][0]
            self.assertTrue(
                math.isfinite(float(epoch_record["train_loss"])),
                f"Expected finite train_loss for {sequence_head}, got {epoch_record['train_loss']}",
            )
            self.assertTrue(
                math.isfinite(float(epoch_record["val_loss"])),
                f"Expected finite val_loss for {sequence_head}, got {epoch_record['val_loss']}",
            )

            best_path = ckpt_dir / "best.pt"
            latest_path = ckpt_dir / "latest.pt"
            metrics_csv_path = log_dir / "metrics.csv"
            run_summary_path = log_dir / "run_summary.json"

            self.assertTrue(best_path.is_file(), f"Missing {best_path}")
            self.assertTrue(latest_path.is_file(), f"Missing {latest_path}")
            self.assertTrue(metrics_csv_path.is_file(), f"Missing {metrics_csv_path}")
            self.assertTrue(run_summary_path.is_file(), f"Missing {run_summary_path}")

            with metrics_csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["epoch"], "1")

            run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(run_summary["epochs_completed"], 1)

            predictor = ReceiptOCRPredictor.from_checkpoint(
                best_path,
                device="cpu",
                batch_size=2,
            )
            val_img_paths = [Path(rec.image_path) for rec in splits["val"]]
            single_pred = predictor.predict_crop(val_img_paths[0], decode_strategy="greedy")
            self.assertIsInstance(single_pred, str)

            with Image.open(val_img_paths[0]) as img0, Image.open(val_img_paths[1]) as img1:
                batch_preds = predictor.predict_crops([img0, img1], decode_strategy="greedy")
            self.assertEqual(len(batch_preds), 2)
            self.assertTrue(all(isinstance(p, str) for p in batch_preds))

    def test_bigru_one_epoch_cpu_training_and_inference(self) -> None:
        self._run_one_epoch_pipeline("bigru")

    def test_transformer_one_epoch_cpu_training_and_inference(self) -> None:
        self._run_one_epoch_pipeline("transformer")


if __name__ == "__main__":
    unittest.main()
