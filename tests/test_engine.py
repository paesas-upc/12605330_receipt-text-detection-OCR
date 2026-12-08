"""Unit tests for src/engine (config, logger, checkpoint, trainer) and CLI scripts."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.vocab import CharVocab
from src.engine import (
    TORCH_AVAILABLE,
    CheckpointManager,
    ExperimentLogger,
    Trainer,
    build_checkpoint_state,
    compute_warmup_cosine_lr_factor,
    load_config,
    restore_checkpoint_state,
    save_config,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"


class TestConfigAndSeed(unittest.TestCase):
    """Tests for load_config, overrides, save_config, and set_seed."""

    def test_load_base_config(self) -> None:
        cfg = load_config(BASE_CONFIG_PATH)
        self.assertEqual(cfg["project"]["name"], "fairshare-ocr")
        self.assertEqual(cfg["data"]["image_height"], 48)
        self.assertEqual(cfg["model"]["backbone"], "resnet18")
        self.assertEqual(cfg["training"]["optimizer"], "adamw")

    def test_load_config_dict_and_dotted_overrides(self) -> None:
        cfg = load_config(
            BASE_CONFIG_PATH,
            overrides={
                "training.epochs": 12,
                "paths.output_dir": "/tmp/custom_out",
                "data": {"batch_size": 16, "split_mode": "official"},
            },
        )
        self.assertEqual(cfg["training"]["epochs"], 12)
        self.assertEqual(cfg["paths"]["output_dir"], "/tmp/custom_out")
        self.assertEqual(cfg["data"]["batch_size"], 16)
        self.assertEqual(cfg["data"]["split_mode"], "official")
        # Non-overridden sibling keys stay intact.
        self.assertEqual(cfg["data"]["image_height"], 48)
        self.assertEqual(cfg["training"]["optimizer"], "adamw")

    def test_load_config_cli_string_overrides(self) -> None:
        cfg = load_config(
            BASE_CONFIG_PATH,
            overrides=[
                "training.epochs=5",
                "training.amp=false",
                "training.learning_rate=1e-4",
                "evaluation.decode_strategy=beam_search",
            ],
        )
        self.assertEqual(cfg["training"]["epochs"], 5)
        self.assertIs(cfg["training"]["amp"], False)
        self.assertAlmostEqual(float(cfg["training"]["learning_rate"]), 1e-4)
        self.assertEqual(cfg["evaluation"]["decode_strategy"], "beam_search")

    def test_save_config_roundtrip_with_path_values(self) -> None:
        cfg = load_config(BASE_CONFIG_PATH)
        cfg["paths"]["output_dir"] = Path("/tmp/fairshare_test_out")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = save_config(cfg, Path(tmpdir) / "nested" / "saved.yaml")
            self.assertTrue(out_path.exists())
            reloaded = load_config(out_path)
            self.assertEqual(reloaded["paths"]["output_dir"], "/tmp/fairshare_test_out")
            self.assertEqual(reloaded["model"]["hidden_dim"], cfg["model"]["hidden_dim"])

    def test_load_config_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_set_seed_reproducibility(self) -> None:
        set_seed(1234, deterministic=True)
        py_a = [random.random() for _ in range(5)]
        np_a = np.random.rand(5).tolist()

        set_seed(1234, deterministic=True)
        py_b = [random.random() for _ in range(5)]
        np_b = np.random.rand(5).tolist()

        self.assertEqual(py_a, py_b)
        self.assertEqual(np_a, np_b)


class TestExperimentLogger(unittest.TestCase):
    """Tests for ExperimentLogger CSV, JSON, and run_summary.json outputs."""

    def test_log_epochs_and_run_summary(self) -> None:
        cfg = load_config(BASE_CONFIG_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            with ExperimentLogger(log_dir, config=cfg, enable_tensorboard=False) as logger:
                logger.log_epoch(1, {"train_loss": 2.45, "val_cer": 0.42, "val_wer": 0.65, "lr": 1e-4})
                logger.log_epoch(2, {"train_loss": 1.30, "val_cer": 0.18, "val_wer": 0.35, "lr": 3e-4})
                logger.log_epoch(3, {"train_loss": 0.95, "val_cer": 0.21, "val_wer": 0.40, "lr": 2e-4})

                summary_path = logger.save_run_summary(
                    model_params={"total": 12_345_678, "trainable": 12_345_678, "frozen": 0},
                    total_training_time_sec=42.5,
                )

            # Verify metrics.json
            metrics_json = json.loads((log_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics_json), 3)
            self.assertEqual(metrics_json[1]["epoch"], 2)
            self.assertAlmostEqual(metrics_json[1]["val_cer"], 0.18)

            # Verify metrics.csv
            with (log_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["epoch"], "1")
            self.assertAlmostEqual(float(rows[1]["val_cer"]), 0.18)
            self.assertIn("timestamp", rows[0])

            # Verify run_summary.json
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["epochs_completed"], 3)
            self.assertEqual(summary["best_epoch"], 2)
            self.assertAlmostEqual(summary["best_val_cer"], 0.18)
            self.assertAlmostEqual(summary["best_val_wer"], 0.35)
            self.assertAlmostEqual(summary["total_training_time_sec"], 42.5)
            self.assertEqual(summary["model_params"]["total"], 12_345_678)
            self.assertEqual(summary["config"]["project"]["name"], "fairshare-ocr")

    def test_resume_reloads_and_updates_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            logger1 = ExperimentLogger(log_dir)
            logger1.log_epoch(1, {"train_loss": 2.0, "val_cer": 0.50})
            logger1.log_epoch(2, {"train_loss": 1.5, "val_cer": 0.30})
            logger1.close()

            logger2 = ExperimentLogger(log_dir, resume=True)
            self.assertEqual(len(logger2.history), 2)
            logger2.log_epoch(3, {"train_loss": 1.0, "val_cer": 0.20})
            logger2.close()

            reloaded = json.loads((log_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual([r["epoch"] for r in reloaded], [1, 2, 3])


class TestCheckpointManager(unittest.TestCase):
    """Tests for CheckpointManager save/load, best/latest/periodic checkpoints."""

    def test_save_and_load_latest_best_and_periodic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "checkpoints"
            mgr = CheckpointManager(ckpt_dir, save_every_n_epochs=2, monitor="val_cer", mode="min")

            self.assertFalse(mgr.has_latest())
            self.assertFalse(mgr.has_best())
            self.assertTrue(mgr.is_better(0.5, None))
            self.assertTrue(mgr.is_better(0.3, 0.5))
            self.assertFalse(mgr.is_better(0.6, 0.5))

            state_e1 = build_checkpoint_state(
                epoch=1,
                model={"weight": [1.0, 2.0]},
                best_metric=0.40,
                best_val_cer=0.40,
                best_val_wer=0.60,
                best_epoch=1,
                metrics={"val_cer": 0.40},
                vocab_size=100,
            )
            saved_1 = mgr.save_checkpoint(state_e1, epoch=1, is_best=True)
            self.assertIn("latest", saved_1)
            self.assertIn("best", saved_1)
            self.assertNotIn("periodic", saved_1)
            self.assertTrue(mgr.has_latest())
            self.assertTrue(mgr.has_best())

            state_e2 = build_checkpoint_state(
                epoch=2,
                model={"weight": [3.0, 4.0]},
                best_metric=0.40,
                best_val_cer=0.40,
                best_val_wer=0.60,
                best_epoch=1,
                epochs_without_improvement=1,
                metrics={"val_cer": 0.45},
                vocab_size=100,
            )
            saved_2 = mgr.save_checkpoint(state_e2, epoch=2, is_best=False)
            self.assertIn("latest", saved_2)
            self.assertNotIn("best", saved_2)
            self.assertIn("periodic", saved_2)
            self.assertEqual(len(mgr.list_epoch_checkpoints()), 1)

            latest = mgr.load_checkpoint()
            best = mgr.load_checkpoint(mgr.best_path)
            periodic = mgr.load_checkpoint(mgr.epoch_path(2))

            self.assertEqual(latest["epoch"], 2)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(periodic["epoch"], 2)
            self.assertEqual(latest["epochs_without_improvement"], 1)

            # Verify restore_checkpoint_state with a simple stateful stub.
            class _StubModule:
                def __init__(self) -> None:
                    self.loaded = None

                def load_state_dict(self, state: dict, strict: bool = True) -> None:
                    self.loaded = state

            stub = _StubModule()
            meta = restore_checkpoint_state(latest, stub)
            self.assertEqual(stub.loaded, {"weight": [3.0, 4.0]})
            self.assertEqual(meta["epoch"], 2)
            self.assertEqual(meta["best_epoch"], 1)

    def test_load_missing_checkpoint_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(Path(tmpdir) / "ckpts")
            with self.assertRaises(FileNotFoundError):
                mgr.load_checkpoint()


class TestLRScheduleHelper(unittest.TestCase):
    """Tests for pure-Python warmup + cosine LR schedule math."""

    def test_warmup_and_cosine_decay(self) -> None:
        # 10 total epochs, 3 warmup epochs
        f0 = compute_warmup_cosine_lr_factor(0, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.01)
        f1 = compute_warmup_cosine_lr_factor(1, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.01)
        f2 = compute_warmup_cosine_lr_factor(2, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.01)
        f3 = compute_warmup_cosine_lr_factor(3, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.01)
        f_end = compute_warmup_cosine_lr_factor(9, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.01)

        self.assertAlmostEqual(f0, 1.0 / 3.0)
        self.assertAlmostEqual(f1, 2.0 / 3.0)
        self.assertAlmostEqual(f2, 1.0)
        self.assertAlmostEqual(f3, 1.0)
        self.assertAlmostEqual(f_end, 0.01)
        self.assertLess(f_end, f3)


class TestCLIHelp(unittest.TestCase):
    """Subprocess tests ensuring train.py and evaluate.py --help work without torch."""

    def test_train_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--config",
            "--data-dir",
            "--split-mode",
            "--split-manifest",
            "--output-dir",
            "--resume",
        ):
            self.assertIn(flag, proc.stdout)

    def test_evaluate_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "evaluate.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--config",
            "--checkpoint",
            "--data-dir",
            "--split-mode",
            "--split-manifest",
            "--split",
            "--decode-strategy",
            "--save-predictions",
        ):
            self.assertIn(flag, proc.stdout)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this environment")
class TestTrainerSmoke(unittest.TestCase):
    """End-to-end Trainer smoke test on synthetic batches when PyTorch is available."""

    def test_trainer_fit_and_resume_smoke(self) -> None:
        import torch
        import torch.nn as nn

        vocab = CharVocab.from_texts(["합계 12,000원", "아메리카노 4,500"])
        cfg = load_config(
            BASE_CONFIG_PATH,
            overrides={
                "training.epochs": 2,
                "training.warmup_epochs": 1,
                "training.amp": False,
                "training.early_stopping_patience": 5,
                "training.save_every_n_epochs": 1,
            },
        )

        class _TinyCTCModel(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=(2, 4), padding=1)
                self.pool = nn.AdaptiveAvgPool2d((1, None))
                self.head = nn.Linear(16, vocab_size)

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                x = self.pool(torch.relu(self.conv(images))).squeeze(2)  # (B, 16, W//4)
                x = x.permute(2, 0, 1)  # (T, B, 16)
                return torch.log_softmax(self.head(x), dim=-1)

        def _make_loader() -> list[dict]:
            texts = ["합계", "4,500"]
            targets_list = [torch.tensor(vocab.encode(t), dtype=torch.long) for t in texts]
            batch = {
                "images": torch.randn(2, 3, 48, 64),
                "image_widths": torch.tensor([64, 48], dtype=torch.long),
                "targets": torch.cat(targets_list, dim=0),
                "target_lengths": torch.tensor([len(t) for t in targets_list], dtype=torch.long),
                "texts": texts,
                "receipt_ids": ["r1", "r2"],
                "image_paths": ["p1.png", "p2.png"],
            }
            return [batch]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model = _TinyCTCModel(len(vocab))
            logger = ExperimentLogger(tmp / "logs", config=cfg)
            ckpt_mgr = CheckpointManager(tmp / "ckpts", save_every_n_epochs=1)
            trainer = Trainer(
                model=model,
                vocab=vocab,
                cfg=cfg,
                device="cpu",
                logger=logger,
                checkpoint_manager=ckpt_mgr,
            )

            loader = _make_loader()
            summary = trainer.fit(loader, loader, epochs=2)
            self.assertEqual(len(summary["history"]), 2)
            self.assertTrue(ckpt_mgr.has_latest())
            self.assertTrue(ckpt_mgr.has_best())
            self.assertTrue((tmp / "logs" / "metrics.csv").exists())
            self.assertTrue((tmp / "logs" / "metrics.json").exists())
            self.assertTrue((tmp / "logs" / "run_summary.json").exists())

            eval_out = trainer.evaluate(loader, return_predictions=True)
            self.assertEqual(eval_out["num_samples"], 2)
            self.assertEqual(len(eval_out["predictions"]), 2)
            logger.close()


if __name__ == "__main__":
    unittest.main()
