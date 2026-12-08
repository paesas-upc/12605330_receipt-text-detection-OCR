"""Unit tests for image transforms, KorieOCRDataset, and CTC batch collation."""

from __future__ import annotations

import pathlib
import random
import tempfile
import unittest

import numpy as np
import yaml
from PIL import Image

from src.data import (
    CharVocab,
    IMAGENET_MEAN,
    IMAGENET_STD,
    KorieOCRDataset,
    ReceiptImageTransform,
    SampleRecord,
    TORCH_AVAILABLE,
    apply_receipt_augmentations,
    build_transforms_from_config,
    compute_resized_width,
    create_dataloaders,
    ctc_collate_fn,
    make_ctc_collate_fn,
    normalized_pad_values,
    pil_to_normalized_array,
    resize_and_pad_pil,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestTransformsGeometry(unittest.TestCase):
    """Verify aspect-ratio resize, right-padding, channel conversion, and normalization."""

    def test_resize_and_pad_preserves_aspect_ratio_and_right_pads(self) -> None:
        # 100x50 image scaled to height=48 -> width=96, right-padded to 384 with 255
        img = Image.new("RGB", (100, 50), color=(20, 40, 60))
        padded, valid_width = resize_and_pad_pil(
            img,
            image_height=48,
            max_image_width=384,
            channels=3,
            pad_value=255,
            pad_to_max_width=True,
        )
        self.assertEqual(valid_width, 96)
        self.assertEqual(padded.size, (384, 48))
        self.assertEqual(padded.mode, "RGB")

        arr = np.asarray(padded)
        # Left region contains image pixels; right region is solid pad_value=255
        self.assertTrue(np.all(arr[:, :valid_width, 0] < 100))
        self.assertTrue(np.all(arr[:, valid_width:, :] == 255))

    def test_resize_caps_width_at_max_image_width(self) -> None:
        # 1000x50 image scaled to height=48 -> raw width=960, capped at 384
        img = Image.new("RGB", (1000, 50), color=(10, 20, 30))
        resized, valid_width = resize_and_pad_pil(
            img,
            image_height=48,
            max_image_width=384,
            pad_to_max_width=True,
        )
        self.assertEqual(valid_width, 384)
        self.assertEqual(resized.size, (384, 48))

    def test_very_narrow_image_clamped_to_at_least_one_pixel(self) -> None:
        self.assertEqual(compute_resized_width(1, 500, image_height=48, max_image_width=384), 1)

    def test_unpadded_resize_and_channel_conversions(self) -> None:
        rgba = Image.new("RGBA", (80, 40), color=(100, 150, 200, 255))
        rgb_out, w_rgb = resize_and_pad_pil(
            rgba, image_height=48, max_image_width=384, channels=3, pad_to_max_width=False
        )
        self.assertEqual(rgb_out.mode, "RGB")
        self.assertEqual(rgb_out.size, (96, 48))
        self.assertEqual(w_rgb, 96)

        gray_out, w_gray = resize_and_pad_pil(
            rgba, image_height=48, max_image_width=384, channels=1, pad_to_max_width=False
        )
        self.assertEqual(gray_out.mode, "L")
        self.assertEqual(gray_out.size, (96, 48))
        self.assertEqual(w_gray, 96)

    def test_imagenet_normalization_values(self) -> None:
        white = Image.new("RGB", (16, 8), color=(255, 255, 255))
        arr = pil_to_normalized_array(white, channels=3, normalize=True)
        self.assertEqual(arr.shape, (3, 8, 16))
        self.assertEqual(arr.dtype, np.float32)

        expected = [(1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
        for c in range(3):
            self.assertAlmostEqual(float(arr[c, 0, 0]), expected[c], places=5)

    def test_receipt_augmentations_preserve_shape_and_mode(self) -> None:
        img = Image.new("RGB", (120, 48), color=(180, 180, 180))
        aug = apply_receipt_augmentations(
            img,
            brightness_jitter=0.15,
            contrast_jitter=0.15,
            blur_prob=1.0,
            blur_radius_range=(0.5, 0.8),
            rng=random.Random(42),
        )
        self.assertEqual(aug.size, img.size)
        self.assertEqual(aug.mode, img.mode)

    def test_build_transforms_from_base_config(self) -> None:
        with (REPO_ROOT / "configs/base.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertIn("split_mode", cfg["data"])
        self.assertIn("split_manifest", cfg["data"])

        train_tf, eval_tf = build_transforms_from_config(cfg, return_width=True)
        self.assertTrue(train_tf.augment)
        self.assertFalse(eval_tf.augment)
        self.assertEqual(eval_tf.image_height, cfg["data"]["image_height"])
        self.assertEqual(eval_tf.max_image_width, cfg["data"]["max_image_width"])


class TestKorieOCRDatasetAndCollate(unittest.TestCase):
    """Verify KorieOCRDataset indexing and ctc_collate_fn batching."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmpdir.name)

        # Create 3 synthetic receipt crop images with distinct aspect ratios
        specs = [
            ("IMG00001_Total.png", (60, 48), (10, 10, 10), "12,500원", "IMG00001"),
            ("IMG00001_Store.png", (180, 48), (30, 50, 70), "스타벅스 강남점", "IMG00001"),
            ("IMG00002_Date.png", (120, 48), (80, 90, 100), "2026-01-15", "IMG00002"),
        ]
        self.records: list[SampleRecord] = []
        for filename, size, color, text, receipt_id in specs:
            path = self.root / filename
            Image.new("RGB", size, color=color).save(path)
            self.records.append(
                SampleRecord(
                    image_path=str(path),
                    text=text,
                    receipt_id=receipt_id,
                    split="train",
                )
            )
        self.vocab = CharVocab.from_texts([r.text for r in self.records])

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_dataset_len_and_getitem(self) -> None:
        dataset = KorieOCRDataset(
            records=self.records,
            vocab=self.vocab,
            image_height=48,
            max_image_width=384,
            pad_to_max_width=False,
        )
        self.assertEqual(len(dataset), 3)

        sample = dataset[1]
        expected_keys = {
            "image",
            "image_width",
            "target",
            "target_length",
            "text",
            "receipt_id",
            "image_path",
        }
        self.assertEqual(set(sample.keys()), expected_keys)
        self.assertEqual(sample["image"].shape, (3, 48, 180))
        self.assertEqual(sample["image_width"], 180)
        self.assertEqual(sample["text"], "스타벅스 강남점")
        self.assertEqual(sample["receipt_id"], "IMG00001")
        self.assertEqual(sample["target_length"], len(sample["target"]))
        self.assertEqual(self.vocab.decode(sample["target"].tolist()), "스타벅스 강남점")

    def test_dataset_with_custom_transform_without_return_width(self) -> None:
        tf = ReceiptImageTransform(
            image_height=48,
            max_image_width=384,
            pad_to_max_width=True,
            return_width=False,
        )
        dataset = KorieOCRDataset(records=self.records, vocab=self.vocab, transform=tf)
        sample = dataset[0]
        self.assertEqual(sample["image"].shape, (3, 48, 384))
        # Valid unpadded width is still accurately recovered from original dimensions
        self.assertEqual(sample["image_width"], 60)

    def test_ctc_collate_fn_dynamic_batch_width(self) -> None:
        dataset = KorieOCRDataset(
            records=self.records,
            vocab=self.vocab,
            image_height=48,
            max_image_width=384,
            pad_to_max_width=False,
        )
        batch_items = [dataset[i] for i in range(len(dataset))]
        batch = ctc_collate_fn(batch_items)

        self.assertEqual(
            set(batch.keys()),
            {"images", "image_widths", "targets", "target_lengths", "texts", "receipt_ids", "image_paths"},
        )
        # Dynamic max width in batch is 180
        self.assertEqual(batch["images"].shape, (3, 3, 48, 180))
        self.assertEqual(batch["image_widths"].tolist(), [60, 180, 120])

        expected_lengths = [len(self.vocab.encode(r.text)) for r in self.records]
        self.assertEqual(batch["target_lengths"].tolist(), expected_lengths)
        self.assertEqual(batch["targets"].shape, (sum(expected_lengths),))
        self.assertEqual(batch["texts"], [r.text for r in self.records])
        self.assertEqual(batch["receipt_ids"], ["IMG00001", "IMG00001", "IMG00002"])
        self.assertEqual(batch["image_paths"], [r.image_path for r in self.records])

        # Verify right-padding in sample 0 (width=60 -> cols 60..179 match white normalized fill)
        pad_fill = normalized_pad_values(pad_value=255, channels=3)
        img0 = np.asarray(batch["images"][0])
        for c in range(3):
            self.assertTrue(np.allclose(img0[c, :, 60:], pad_fill[c], atol=1e-5))

        # Verify concatenated CTC targets decode back to each sample's text
        flat_targets = batch["targets"].tolist()
        offset = 0
        for text, length in zip(batch["texts"], expected_lengths):
            seg = flat_targets[offset : offset + length]
            self.assertEqual(self.vocab.decode(seg), text)
            offset += length

    def test_ctc_collate_fn_fixed_max_image_width(self) -> None:
        dataset = KorieOCRDataset(
            records=self.records,
            vocab=self.vocab,
            image_height=48,
            max_image_width=384,
            pad_to_max_width=False,
        )
        collate = make_ctc_collate_fn(max_image_width=384)
        batch = collate([dataset[0], dataset[2]])
        self.assertEqual(batch["images"].shape, (2, 3, 48, 384))
        self.assertEqual(batch["image_widths"].tolist(), [60, 120])

    def test_ctc_collate_fn_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ctc_collate_fn([])

        dataset = KorieOCRDataset(records=self.records, vocab=self.vocab)
        with self.assertRaises(ValueError):
            ctc_collate_fn([dataset[1]], max_image_width=100)

    def test_torch_availability_and_dataloaders(self) -> None:
        with (REPO_ROOT / "configs/base.yaml").open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["data"]["batch_size"] = 2
        cfg["data"]["num_workers"] = 0
        cfg["data"]["pin_memory"] = False
        splits = {"train": self.records[:2], "val": self.records[2:]}

        if not TORCH_AVAILABLE:
            # Verify graceful fallback when torch is absent (e.g. local Python 3.14)
            with self.assertRaises(ImportError):
                create_dataloaders(cfg, splits, self.vocab)
        else:
            import torch

            loaders = create_dataloaders(cfg, splits, self.vocab)
            self.assertEqual(set(loaders.keys()), {"train", "val"})
            batch = next(iter(loaders["val"]))
            self.assertIsInstance(batch["images"], torch.Tensor)
            self.assertEqual(batch["images"].shape, (1, 3, 48, 120))
            self.assertIsInstance(batch["targets"], torch.Tensor)


if __name__ == "__main__":
    unittest.main()
