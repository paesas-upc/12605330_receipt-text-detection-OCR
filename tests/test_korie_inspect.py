"""Unit tests for KORIE dataset inspection, verification, and CLI."""

from __future__ import annotations

import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from PIL import Image

from scripts.inspect_korie import main as cli_main
from src.data.korie_inspect import (
    KORIE_GITHUB_URL,
    compute_vocab_stats,
    format_summary,
    get_download_instructions,
    infer_receipt_id,
    inspect_korie_dataset,
)


def _create_dummy_image(path: Path, size: tuple[int, int] = (32, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(255, 255, 255))
    img.save(path, format="PNG")


class TestKorieInspect(unittest.TestCase):
    """Test suite for src.data.korie_inspect and scripts.inspect_korie."""

    def test_valid_split_dir_layout_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "korie"
            # train: 2 receipts, 3 crops
            _create_dummy_image(root / "train" / "images" / "r001_crop_01.png")
            _create_dummy_image(root / "train" / "images" / "r001_crop_02.png")
            _create_dummy_image(root / "train" / "images" / "r002_crop_01.png")
            (root / "train" / "annotations.json").write_text(
                json.dumps(
                    [
                        {"image_path": "images/r001_crop_01.png", "text": "아메리카노", "receipt_id": "r001"},
                        {"image_path": "images/r001_crop_02.png", "text": "4,500원", "receipt_id": "r001"},
                        {"image_path": "images/r002_crop_01.png", "text": "합계", "receipt_id": "r002"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # val: 1 receipt, 1 crop (delimited gt.txt)
            _create_dummy_image(root / "val" / "images" / "r003_crop_01.png")
            (root / "val" / "gt.txt").write_text(
                "images/r003_crop_01.png\t카페라떼\n",
                encoding="utf-8",
            )

            # test: 1 receipt, 1 crop
            _create_dummy_image(root / "test" / "images" / "r004_crop_01.png")
            (root / "test" / "gt.txt").write_text(
                "images/r004_crop_01.png\t12,000\n",
                encoding="utf-8",
            )

            report = inspect_korie_dataset(root, expected_receipts=4)
            self.assertTrue(report.exists)
            self.assertTrue(report.passed)
            self.assertTrue(report.disjointness.is_disjoint)
            self.assertEqual(report.disjointness.total_unique_receipts, 4)
            self.assertEqual(report.splits["train"].receipt_count, 2)
            self.assertEqual(report.splits["train"].crop_count, 3)
            self.assertEqual(report.splits["val"].receipt_count, 1)
            self.assertEqual(report.splits["test"].receipt_count, 1)
            self.assertEqual(report.errors, [])
            self.assertEqual(report.warnings, [])
            self.assertGreater(report.vocab.vocab_size, 0)

    def test_detects_receipt_leakage_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "korie"
            _create_dummy_image(root / "train" / "images" / "r001_01.png")
            _create_dummy_image(root / "val" / "images" / "r001_02.png")
            _create_dummy_image(root / "test" / "images" / "r002_01.png")

            (root / "train" / "gt.txt").write_text("images/r001_01.png\t우유\n", encoding="utf-8")
            (root / "val" / "gt.txt").write_text("images/r001_02.png\t빵\n", encoding="utf-8")
            (root / "test" / "gt.txt").write_text("images/r002_01.png\t계란\n", encoding="utf-8")

            report = inspect_korie_dataset(root)
            self.assertFalse(report.passed)
            self.assertFalse(report.disjointness.is_disjoint)
            self.assertEqual(report.disjointness.overlaps["train&val"], ["r001"])
            self.assertTrue(any("leakage" in err.lower() for err in report.errors))

    def test_detects_missing_corrupt_images_and_empty_transcriptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "korie"
            _create_dummy_image(root / "train" / "images" / "r001_01.png")
            corrupt_path = root / "train" / "images" / "r001_02.png"
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_bytes(b"not-a-valid-image")

            (root / "train" / "annotations.json").write_text(
                json.dumps(
                    [
                        {"image_path": "images/r001_01.png", "text": "   "},
                        {"image_path": "images/r001_02.png", "text": "정상텍스트"},
                        {"image_path": "images/r001_03_missing.png", "text": "누락이미지"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _create_dummy_image(root / "val" / "images" / "r002_01.png")
            (root / "val" / "gt.txt").write_text("images/r002_01.png\t테스트\n", encoding="utf-8")
            _create_dummy_image(root / "test" / "images" / "r003_01.png")
            (root / "test" / "gt.txt").write_text("images/r003_01.png\t합계\n", encoding="utf-8")

            report = inspect_korie_dataset(root)
            self.assertFalse(report.passed)
            train_stats = report.splits["train"]
            self.assertEqual(train_stats.valid_image_count, 1)
            self.assertEqual(train_stats.unreadable_image_count, 1)
            self.assertEqual(train_stats.missing_image_count, 1)
            self.assertEqual(train_stats.empty_transcription_count, 1)

    def test_nfc_normalization_and_vocab_stats(self) -> None:
        nfc_sample = "영수증 1500원"
        nfd_sample = unicodedata.normalize("NFD", "영수증")
        vocab = compute_vocab_stats([nfc_sample, nfd_sample, "   ", None])

        # Both "영수증 1500원" and NFD("영수증") normalize to NFC Hangul syllables
        self.assertEqual(vocab.nfc_changed_samples, 1)
        self.assertEqual(vocab.min_length, 3)
        self.assertEqual(vocab.max_length, 9)
        self.assertEqual(vocab.total_chars, 12)
        self.assertEqual(vocab.category_counts["hangul"], 7)
        self.assertEqual(vocab.category_counts["digit"], 4)
        self.assertEqual(vocab.category_counts["whitespace"], 1)
        self.assertIn("영", vocab.char_frequencies)
        self.assertEqual(vocab.char_frequencies["영"], 2)

    def test_nested_receipt_json_and_splits_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "korie"
            (root / "splits").mkdir(parents=True)
            _create_dummy_image(root / "crops" / "rec_10" / "c1.png")
            _create_dummy_image(root / "crops" / "rec_20" / "c1.png")
            _create_dummy_image(root / "crops" / "rec_30" / "c1.png")

            (root / "splits" / "train.json").write_text(
                json.dumps(
                    [
                        {
                            "receipt_id": "rec_10",
                            "crops": [{"crop_path": "crops/rec_10/c1.png", "text": "김밥"}],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (root / "splits" / "val.txt").write_text("crops/rec_20/c1.png\t라면\n", encoding="utf-8")
            (root / "splits" / "test.txt").write_text("crops/rec_30/c1.png\t떡볶이\n", encoding="utf-8")

            report = inspect_korie_dataset(root)
            self.assertTrue(report.passed)
            self.assertEqual(report.disjointness.total_unique_receipts, 3)
            self.assertEqual(infer_receipt_id(Path("crops/rec_10/c1.png")), "rec_10")

    def test_missing_directory_and_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "does_not_exist"
            json_out = Path(tmp) / "out" / "report.json"

            # Missing directory with --strict returns 1 and writes JSON
            rc = cli_main(["--data-dir", str(missing_dir), "--json-out", str(json_out), "--strict"])
            self.assertEqual(rc, 1)
            self.assertTrue(json_out.is_file())
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertFalse(payload["exists"])
            self.assertFalse(payload["passed"])

            # --print-download-info returns 0 and includes official GitHub URL
            self.assertEqual(cli_main(["--print-download-info"]), 0)
            self.assertIn(KORIE_GITHUB_URL, get_download_instructions(missing_dir))

            # Summary formatting works on missing report
            summary = format_summary(inspect_korie_dataset(missing_dir))
            self.assertIn("FAIL", summary)

    def test_korie_ocr_colocated_layout_and_receipt_id_prefix(self) -> None:
        self.assertEqual(
            infer_receipt_id(Path("data/korie/ocr/train/IMG00001_MerchantAddress.jpg")),
            "IMG00001",
        )
        self.assertEqual(
            infer_receipt_id(Path("data/korie/ocr/val/IMG00002_Item_Quantity_Item_Weight.png")),
            "IMG00002",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "korie"
            ocr_root = root / "ocr"

            # train: 2 crops from IMG00001
            _create_dummy_image(ocr_root / "train" / "IMG00001_MerchantAddress.jpg")
            (ocr_root / "train" / "IMG00001_MerchantAddress.txt").write_text(
                "서울특별시 강남구\n", encoding="utf-8"
            )
            _create_dummy_image(ocr_root / "train" / "IMG00001_Item_barcode.png")
            (ocr_root / "train" / "IMG00001_Item_barcode.txt").write_text(
                "8801234567890", encoding="utf-8"
            )

            # val: 1 crop from IMG00002
            _create_dummy_image(ocr_root / "val" / "IMG00002_Sub_Total_after_discount.jpg")
            (ocr_root / "val" / "IMG00002_Sub_Total_after_discount.txt").write_text(
                "15,000원", encoding="utf-8"
            )

            # test: 1 crop from IMG00003
            _create_dummy_image(ocr_root / "test" / "IMG00003_TransactionDate.jpg")
            (ocr_root / "test" / "IMG00003_TransactionDate.txt").write_text(
                "2025-01-15", encoding="utf-8"
            )

            # Both <root> (containing ocr/) and <root>/ocr directly should succeed
            for target in (root, ocr_root):
                report = inspect_korie_dataset(target, expected_receipts=3)
                self.assertTrue(report.exists)
                self.assertTrue(report.passed)
                self.assertTrue(report.disjointness.is_disjoint)
                self.assertEqual(report.disjointness.total_unique_receipts, 3)
                self.assertEqual(report.splits["train"].receipt_count, 1)
                self.assertEqual(report.splits["train"].crop_count, 2)
                self.assertEqual(report.splits["val"].receipt_count, 1)
                self.assertEqual(report.splits["val"].crop_count, 1)
                self.assertEqual(report.splits["test"].receipt_count, 1)
                self.assertEqual(report.splits["test"].crop_count, 1)
                self.assertEqual(report.errors, [])
                self.assertEqual(report.warnings, [])
                self.assertIn("split-colocated", report.detected_format)


if __name__ == "__main__":
    unittest.main()
