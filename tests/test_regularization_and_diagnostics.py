"""Unit tests for Round 2 augmentations, configs, differential LR, and CTC diagnostics."""

from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.data.transforms import (
    ReceiptImageTransform,
    apply_receipt_augmentations,
    build_transforms_from_config,
)
from src.data.vocab import CharVocab
from src.engine import ExperimentLogger, TORCH_AVAILABLE, load_config
from src.engine.trainer import (
    Trainer,
    build_optimizer_param_groups,
    count_ctc_infeasible_samples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
TRANSFORMER_CONFIG_PATH = REPO_ROOT / "configs" / "transformer.yaml"


def _make_receipt_crop(width: int = 160, height: int = 48, mode: str = "RGB") -> Image.Image:
    """Create a synthetic receipt-like image with dark text-like strokes on white paper."""
    bg: Any = (250, 250, 250) if mode == "RGB" else 250
    fg: Any = (25, 25, 25) if mode == "RGB" else 25
    img = Image.new(mode, (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    for x in range(12, width - 12, 16):
        draw.rectangle([x, 10, x + 8, height - 10], fill=fg)
        draw.line([x, height // 2, x + 12, height // 2], fill=fg, width=2)
    return img


def _disabled_aug_kwargs() -> dict[str, Any]:
    """Return kwargs disabling every augmentation so individual ops can be tested in isolation."""
    return dict(
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        blur_prob=0.0,
        width_jitter=0.0,
        width_jitter_prob=0.0,
        rotation_deg=0.0,
        rotation_prob=0.0,
        shear_deg=0.0,
        shear_prob=0.0,
        perspective_strength=0.0,
        perspective_prob=0.0,
        noise_std=0.0,
        noise_prob=0.0,
        jpeg_prob=0.0,
        erasing_prob=0.0,
    )


class TestReceiptAugmentations(unittest.TestCase):
    """Verify all Round 2 Pillow/NumPy receipt augmentations and determinism."""

    def test_rotation_augmentation(self) -> None:
        img = _make_receipt_crop()
        kwargs = _disabled_aug_kwargs()
        kwargs.update(rotation_deg=3.0, rotation_prob=1.0)
        out = apply_receipt_augmentations(img, rng=random.Random(7), **kwargs)
        self.assertEqual(out.size, img.size)
        self.assertEqual(out.mode, img.mode)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_shear_augmentation(self) -> None:
        img = _make_receipt_crop()
        kwargs = _disabled_aug_kwargs()
        kwargs.update(shear_deg=3.0, shear_prob=1.0)
        out = apply_receipt_augmentations(img, rng=random.Random(11), **kwargs)
        self.assertEqual(out.size, img.size)
        self.assertEqual(out.mode, img.mode)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_perspective_warp_augmentation(self) -> None:
        img = _make_receipt_crop()
        kwargs = _disabled_aug_kwargs()
        kwargs.update(perspective_strength=0.04, perspective_prob=1.0)
        out = apply_receipt_augmentations(img, rng=random.Random(13), **kwargs)
        self.assertEqual(out.size, img.size)
        self.assertEqual(out.mode, img.mode)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_width_jitter_and_max_width_cap(self) -> None:
        img = _make_receipt_crop(width=200, height=48)
        kwargs = _disabled_aug_kwargs()
        kwargs.update(width_jitter=0.15, width_jitter_prob=1.0, max_image_width=800)

        widths = {
            apply_receipt_augmentations(img, rng=random.Random(seed), **kwargs).size[0]
            for seed in range(25)
        }
        self.assertGreater(len(widths), 1)
        self.assertTrue(all(170 <= w <= 230 for w in widths))

        # Verify cap at max_image_width=800 even when horizontal scale > 1.0
        wide_img = _make_receipt_crop(width=780, height=48)
        for seed in range(20):
            out = apply_receipt_augmentations(wide_img, rng=random.Random(seed), **kwargs)
            self.assertLessEqual(out.size[0], 800)
            self.assertEqual(out.size[1], 48)

    def test_gaussian_noise_augmentation(self) -> None:
        img = _make_receipt_crop()
        kwargs = _disabled_aug_kwargs()
        kwargs.update(noise_std=6.0, noise_prob=1.0)
        out = apply_receipt_augmentations(img, rng=random.Random(19), **kwargs)
        self.assertEqual(out.size, img.size)
        self.assertEqual(out.mode, img.mode)
        diff = np.abs(np.asarray(out, dtype=np.float32) - np.asarray(img, dtype=np.float32))
        self.assertGreater(float(diff.mean()), 0.5)
        self.assertLess(float(diff.mean()), 15.0)

    def test_jpeg_compression_augmentation_rgb_and_grayscale(self) -> None:
        for mode in ("RGB", "L"):
            img = _make_receipt_crop(mode=mode)
            kwargs = _disabled_aug_kwargs()
            kwargs.update(jpeg_prob=1.0, jpeg_quality_range=(45, 65))
            out = apply_receipt_augmentations(img, rng=random.Random(23), **kwargs)
            self.assertEqual(out.size, img.size)
            self.assertEqual(out.mode, mode)
            self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_random_erasing_small_patch(self) -> None:
        img = _make_receipt_crop(width=160, height=48)
        # Use a solid dark image so any white/mean patch change is easy to measure cleanly.
        dark_img = Image.new("RGB", (160, 48), color=(30, 30, 30))
        kwargs = _disabled_aug_kwargs()
        kwargs.update(erasing_prob=1.0, erasing_area_ratio_range=(0.01, 0.04))

        changed_any = False
        for seed in range(10):
            out = apply_receipt_augmentations(dark_img, rng=random.Random(seed), **kwargs)
            self.assertEqual(out.size, dark_img.size)
            self.assertEqual(out.mode, dark_img.mode)
            changed_frac = float(
                np.mean(np.any(np.asarray(out) != np.asarray(dark_img), axis=-1))
            )
            if changed_frac > 0.0:
                changed_any = True
                # Small patch only so text remains legible.
                self.assertLessEqual(changed_frac, 0.10)
        self.assertTrue(changed_any)

        # Also check on receipt crop with grayscale mode
        gray_out = apply_receipt_augmentations(
            img.convert("L"), rng=random.Random(5), **kwargs
        )
        self.assertEqual(gray_out.size, img.size)
        self.assertEqual(gray_out.mode, "L")

    def test_full_augmentation_pipeline_is_deterministic_when_seeded(self) -> None:
        img = _make_receipt_crop(width=180, height=48)
        aug_a = apply_receipt_augmentations(
            img,
            width_jitter=0.15,
            width_jitter_prob=1.0,
            max_image_width=800,
            rotation_prob=1.0,
            shear_prob=1.0,
            perspective_prob=1.0,
            noise_prob=1.0,
            jpeg_prob=1.0,
            erasing_prob=1.0,
            rng=random.Random(42),
        )
        aug_b = apply_receipt_augmentations(
            img,
            width_jitter=0.15,
            width_jitter_prob=1.0,
            max_image_width=800,
            rotation_prob=1.0,
            shear_prob=1.0,
            perspective_prob=1.0,
            noise_prob=1.0,
            jpeg_prob=1.0,
            erasing_prob=1.0,
            rng=random.Random(42),
        )
        self.assertEqual(aug_a.size, aug_b.size)
        self.assertTrue(np.array_equal(np.asarray(aug_a), np.asarray(aug_b)))

    def test_receipt_image_transform_applies_width_jitter_before_cap_and_pad(self) -> None:
        img = _make_receipt_crop(width=300, height=48)
        tf = ReceiptImageTransform(
            image_height=48,
            max_image_width=800,
            pad_to_max_width=True,
            augment=True,
            width_jitter=0.15,
            width_jitter_prob=1.0,
            return_tensor=False,
            return_width=True,
            seed=42,
        )
        arr, valid_width = tf(img)
        self.assertEqual(arr.shape, (3, 48, 800))
        self.assertGreaterEqual(valid_width, 255)
        self.assertLessEqual(valid_width, 345)
        # Right-padded region must remain clean pad_fill_values (unaffected by noise/erasing).
        for c, fill_v in enumerate(tf.pad_fill_values):
            self.assertTrue(np.allclose(arr[c, :, valid_width:], fill_v, atol=1e-5))


class TestRound2Configs(unittest.TestCase):
    """Verify Round 2 width cap, augmentation, multiline, and regularization config values."""

    def test_base_and_transformer_configs_have_round2_settings(self) -> None:
        for path in (BASE_CONFIG_PATH, TRANSFORMER_CONFIG_PATH):
            with self.subTest(config=path.name):
                with path.open("r", encoding="utf-8") as handle:
                    cfg = yaml.safe_load(handle)
                self.assertEqual(cfg["data"]["max_image_width"], 800)
                self.assertIs(cfg["data"]["augment"], True)
                self.assertIs(cfg["data"]["split_multiline"], True)
                self.assertAlmostEqual(float(cfg["training"]["weight_decay"]), 0.01)
                self.assertAlmostEqual(float(cfg["training"]["backbone_lr_scale"]), 0.1)

    def test_build_transforms_from_config_respects_max_width_and_augment_flag(self) -> None:
        cfg = load_config(BASE_CONFIG_PATH)
        train_tf, eval_tf = build_transforms_from_config(cfg, return_tensor=False)
        self.assertEqual(train_tf.max_image_width, 800)
        self.assertEqual(eval_tf.max_image_width, 800)
        self.assertTrue(train_tf.augment)
        self.assertFalse(eval_tf.augment)

        cfg_no_aug = load_config(BASE_CONFIG_PATH, overrides={"data.augment": False})
        train_no_aug, _ = build_transforms_from_config(cfg_no_aug, return_tensor=False)
        self.assertFalse(train_no_aug.augment)


class _DummyParam:
    """Minimal duck-typed parameter object for torch-free param-group unit tests."""

    def __init__(self, name: str, requires_grad: bool = True) -> None:
        self.name = name
        self.requires_grad = requires_grad


class _DummySubmodule:
    def __init__(self, params: list[_DummyParam]) -> None:
        self._params = params

    def parameters(self) -> list[_DummyParam]:
        return list(self._params)


class TestDifferentialLRParamGroups(unittest.TestCase):
    """Verify build_optimizer_param_groups with and without .backbone."""

    def test_splits_backbone_and_head_with_differential_lr(self) -> None:
        bb_train = _DummyParam("bb.conv1", requires_grad=True)
        bb_frozen = _DummyParam("bb.frozen", requires_grad=False)
        head_p1 = _DummyParam("head.rnn", requires_grad=True)
        head_p2 = _DummyParam("classifier.fc", requires_grad=True)

        class _ModelWithBackbone:
            def __init__(self) -> None:
                self.backbone = _DummySubmodule([bb_train, bb_frozen])
                self._all = [bb_train, bb_frozen, head_p1, head_p2]

            def parameters(self) -> list[_DummyParam]:
                return list(self._all)

        groups = build_optimizer_param_groups(
            _ModelWithBackbone(),
            lr=3e-4,
            weight_decay=1e-2,
            backbone_lr_scale=0.1,
        )
        self.assertEqual(len(groups), 2)
        by_name = {g["name"]: g for g in groups}
        self.assertIn("head", by_name)
        self.assertIn("backbone", by_name)

        self.assertEqual(by_name["head"]["params"], [head_p1, head_p2])
        self.assertAlmostEqual(by_name["head"]["lr"], 3e-4)
        self.assertAlmostEqual(by_name["head"]["weight_decay"], 1e-2)

        self.assertEqual(by_name["backbone"]["params"], [bb_train])
        self.assertAlmostEqual(by_name["backbone"]["lr"], 3e-5)
        self.assertAlmostEqual(by_name["backbone"]["weight_decay"], 1e-2)

    def test_fallback_to_single_group_without_backbone(self) -> None:
        p1 = _DummyParam("conv", requires_grad=True)
        p2 = _DummyParam("fc", requires_grad=True)
        p3 = _DummyParam("frozen", requires_grad=False)

        class _PlainModel:
            def parameters(self) -> list[_DummyParam]:
                return [p1, p2, p3]

        groups = build_optimizer_param_groups(
            _PlainModel(),
            lr=3e-4,
            weight_decay=1e-2,
            backbone_lr_scale=0.1,
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["params"], [p1, p2])
        self.assertAlmostEqual(groups[0]["lr"], 3e-4)
        self.assertAlmostEqual(groups[0]["weight_decay"], 1e-2)

    def test_unwraps_module_attribute_and_validates_args(self) -> None:
        bb_p = _DummyParam("bb")
        head_p = _DummyParam("head")

        class _Inner:
            def __init__(self) -> None:
                self.backbone = _DummySubmodule([bb_p])

            def parameters(self) -> list[_DummyParam]:
                return [bb_p, head_p]

        class _Wrapper:
            def __init__(self) -> None:
                self.module = _Inner()

        groups = build_optimizer_param_groups(_Wrapper(), lr=1e-3, weight_decay=0.01, backbone_lr_scale=0.2)
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(groups[0]["lr"], 1e-3)
        self.assertAlmostEqual(groups[1]["lr"], 2e-4)

        with self.assertRaises(ValueError):
            build_optimizer_param_groups(_Wrapper(), lr=0.0, weight_decay=0.01)
        with self.assertRaises(ValueError):
            build_optimizer_param_groups(_Wrapper(), lr=1e-3, weight_decay=-0.1)
        with self.assertRaises(ValueError):
            build_optimizer_param_groups(_Wrapper(), lr=1e-3, weight_decay=0.01, backbone_lr_scale=-0.1)


class TestCTCInfeasibleDiagnostics(unittest.TestCase):
    """Verify count_ctc_infeasible_samples matches CTC alignment infeasibility rules."""

    def test_length_and_adjacent_repeat_feasibility(self) -> None:
        # [1, 2, 3, 4] needs 4 timesteps -> feasible at T=4, infeasible at T=3
        self.assertEqual(count_ctc_infeasible_samples([4], [[1, 2, 3, 4]]), 0)
        self.assertEqual(count_ctc_infeasible_samples([3], [[1, 2, 3, 4]]), 1)

        # [1, 1, 2] needs 3 + 1 = 4 timesteps (blank required between adjacent 1s)
        self.assertEqual(count_ctc_infeasible_samples([4], [[1, 1, 2]]), 0)
        self.assertEqual(count_ctc_infeasible_samples([3], [[1, 1, 2]]), 1)

        # [7, 7, 7] needs 3 + 2 = 5 timesteps
        self.assertEqual(count_ctc_infeasible_samples([5], [[7, 7, 7]]), 0)
        self.assertEqual(count_ctc_infeasible_samples([4], [[7, 7, 7]]), 1)

    def test_mixed_batch_numpy_and_strings(self) -> None:
        input_lengths = np.array([3, 5, 6, 2], dtype=np.int64)
        targets = [
            np.array([1, 2, 3, 4]),  # min=4 > 3 -> infeasible
            [1, 1, 2, 2],            # min=4+2=6 > 5 -> infeasible
            "12,000",                # len=6 + 2 repeats ('000') = 8 > 6 -> infeasible
            [],                      # min=0 <= 2 -> feasible
        ]
        self.assertEqual(count_ctc_infeasible_samples(input_lengths, targets), 3)

    def test_mismatched_lengths_raises(self) -> None:
        with self.assertRaises(ValueError):
            count_ctc_infeasible_samples([5, 6], [[1, 2]])


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this environment")
class TestTrainerDifferentialLRAndCTCDiagnosticsTorch(unittest.TestCase):
    """End-to-end PyTorch tests for Trainer differential LR and CTC-infeasible logging."""

    def test_trainer_differential_lr_and_ctc_infeasible_logging(self) -> None:
        import torch
        import torch.nn as nn

        vocab = CharVocab.from_texts(["12,000원", "합계", "1000 2000 3000"])
        cfg = load_config(
            BASE_CONFIG_PATH,
            overrides={
                "training.epochs": 1,
                "training.warmup_epochs": 1,
                "training.amp": False,
                "training.learning_rate": 3.0e-4,
                "training.backbone_lr_scale": 0.1,
                "training.weight_decay": 1.0e-2,
            },
        )

        class _BackboneHeadModel(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=3, stride=(2, 4), padding=1),
                    nn.ReLU(),
                )
                self.pool = nn.AdaptiveAvgPool2d((1, None))
                self.head = nn.Linear(16, vocab_size)

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                x = self.pool(self.backbone(images)).squeeze(2)  # (B, 16, W//4)
                x = x.permute(2, 0, 1)  # (T, B, 16)
                return torch.log_softmax(self.head(x), dim=-1)

        # Sample 0: width=64 -> T=16, text="합계" (min=2 <= 16 -> feasible)
        # Sample 1: width=12 -> T=3, text="1000 2000 3000" (min > 3 -> infeasible!)
        texts = ["합계", "1000 2000 3000"]
        targets_list = [torch.tensor(vocab.encode(t), dtype=torch.long) for t in texts]
        loader = [
            {
                "images": torch.randn(2, 3, 48, 64),
                "image_widths": torch.tensor([64, 12], dtype=torch.long),
                "targets": torch.cat(targets_list, dim=0),
                "target_lengths": torch.tensor([len(t) for t in targets_list], dtype=torch.long),
                "texts": texts,
                "receipt_ids": ["r1", "r2"],
                "image_paths": ["p1.jpg", "p2.jpg"],
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir) / "logs"
            model = _BackboneHeadModel(len(vocab))
            logger = ExperimentLogger(log_dir, config=cfg)
            trainer = Trainer(
                model=model,
                vocab=vocab,
                cfg=cfg,
                device="cpu",
                logger=logger,
            )

            # Verify differential LR param groups on AdamW
            self.assertEqual(len(trainer.optimizer.param_groups), 2)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 3.0e-4)
            self.assertAlmostEqual(trainer.optimizer.param_groups[1]["lr"], 3.0e-5)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["weight_decay"], 1.0e-2)
            self.assertAlmostEqual(trainer.optimizer.param_groups[1]["weight_decay"], 1.0e-2)

            summary = trainer.fit(loader, loader, epochs=1)
            logger.close()

            # Verify metrics.json
            metrics_json = json.loads((log_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics_json), 1)
            row = metrics_json[0]
            self.assertEqual(row["train_ctc_infeasible_samples"], 1)
            self.assertAlmostEqual(row["train_ctc_infeasible_ratio"], 0.5)
            self.assertEqual(row["val_ctc_infeasible_samples"], 1)
            self.assertAlmostEqual(row["val_ctc_infeasible_ratio"], 0.5)

            # Verify metrics.csv
            with (log_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(csv_rows[0]["train_ctc_infeasible_samples"], "1")
            self.assertAlmostEqual(float(csv_rows[0]["train_ctc_infeasible_ratio"]), 0.5)
            self.assertEqual(csv_rows[0]["val_ctc_infeasible_samples"], "1")
            self.assertAlmostEqual(float(csv_rows[0]["val_ctc_infeasible_ratio"]), 0.5)
            self.assertEqual(len(summary["history"]), 1)


if __name__ == "__main__":
    unittest.main()
