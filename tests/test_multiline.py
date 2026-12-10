"""Unit tests for Option A multi-line KORIE crop splitting and prepare_splits integration."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.prepare_splits import main as prepare_splits_main
from src.data.multiline import (
    ctc_min_length,
    detect_horizontal_line_bands,
    expand_multiline_records,
    is_multiline_candidate,
    split_multiline_crop,
)
from src.data.splits import (
    SampleRecord,
    check_receipt_disjointness,
    infer_field_type,
    load_split_manifest,
)


def _make_banded_image(
    width: int,
    height: int,
    bands: list[tuple[int, int]],
    *,
    bg: int = 250,
    ink: int = 20,
    gradient: int = 0,
    x_margin: int = 8,
) -> Image.Image:
    """Create a grayscale synthetic receipt crop with horizontal ink bands."""
    arr = np.full((height, width), bg, dtype=np.float32)
    if gradient != 0:
        ramp = np.linspace(0.0, float(gradient), height, dtype=np.float32)[:, None]
        arr = np.clip(arr - ramp, 0.0, 255.0)
    x0 = min(x_margin, width // 4)
    x1 = max(x0 + 1, width - x0)
    for y0, y1 in bands:
        arr[y0:y1, x0:x1] = np.clip(arr[y0:y1, x0:x1] - (bg - ink), 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")


def _make_single_line_image(width: int = 160, height: int = 40) -> Image.Image:
    """Create a landscape single-line synthetic crop."""
    img = Image.new("RGB", (width, height), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, width - 10, height - 10), fill=(30, 30, 30))
    return img


class TestCtcMinLengthAndCandidate(unittest.TestCase):
    """Tests for ctc_min_length and is_multiline_candidate."""

    def test_ctc_min_length(self) -> None:
        self.assertEqual(ctc_min_length(""), 0)
        self.assertEqual(ctc_min_length("a"), 1)
        self.assertEqual(ctc_min_length("abc"), 3)
        self.assertEqual(ctc_min_length("aab"), 4)
        self.assertEqual(ctc_min_length("1000"), 6)
        self.assertEqual(ctc_min_length("가가나"), 4)
        self.assertEqual(ctc_min_length("001 002"), 9)

    def test_is_multiline_candidate_portrait_and_ctc(self) -> None:
        # Landscape single-line crop with plenty of width -> False
        self.assertFalse(is_multiline_candidate(200, 40, "12,500원"))
        # Portrait with 2+ whitespace tokens -> True
        self.assertTrue(is_multiline_candidate(80, 200, "1,000 2,000"))
        # Portrait with single short token that fits CTC -> False
        # scaled_width = round(40 * 48 / 60) = 32 -> seq_len = ceil(32/4) = 8 >= ctc_min_length("12")=2
        self.assertFalse(is_multiline_candidate(40, 60, "12"))
        # Landscape crop that is still CTC-infeasible -> True
        # scaled_width = round(60 * 48 / 48) = 60 -> seq_len = ceil(60/4) = 15 < ctc_min_length("000000000")=17
        self.assertTrue(is_multiline_candidate(60, 48, "000000000"))
        # Degenerate dimensions -> False
        self.assertFalse(is_multiline_candidate(0, 48, "1 2"))
        self.assertFalse(is_multiline_candidate(48, 0, "1 2"))


class TestDetectHorizontalLineBands(unittest.TestCase):
    """Tests for detect_horizontal_line_bands."""

    def test_detects_clean_synthetic_bands(self) -> None:
        img = _make_banded_image(100, 150, [(10, 30), (60, 80), (110, 130)])
        bands = detect_horizontal_line_bands(img, min_line_height=6, min_gap=2, pad=2)
        self.assertEqual(len(bands), 3)
        self.assertEqual(bands[0], (8, 32))
        self.assertEqual(bands[1], (58, 82))
        self.assertEqual(bands[2], (108, 132))

    def test_detects_faint_thermal_receipt_with_gradient(self) -> None:
        # Faint ink (contrast ~22 levels) on a vertical illumination gradient of 35 levels
        img = _make_banded_image(
            90,
            180,
            [(15, 35), (75, 95), (135, 155)],
            bg=245,
            ink=223,
            gradient=35,
        )
        bands = detect_horizontal_line_bands(img, min_line_height=6, min_gap=2, pad=2)
        self.assertEqual(len(bands), 3)

    def test_blank_image_returns_empty(self) -> None:
        blank = Image.new("RGB", (80, 120), color=(245, 245, 245))
        self.assertEqual(detect_horizontal_line_bands(blank), [])

    def test_min_gap_merging_and_min_line_height_filtering(self) -> None:
        # Two bands separated by 1px gap (< min_gap=2) should merge; 3px noise band filtered out
        img = _make_banded_image(80, 100, [(10, 20), (21, 30), (60, 63), (75, 88)])
        bands = detect_horizontal_line_bands(img, min_line_height=6, min_gap=2, pad=1)
        self.assertEqual(len(bands), 2)
        self.assertEqual(bands[0], (9, 31))
        self.assertEqual(bands[1], (74, 89))


class TestSplitMultilineCrop(unittest.TestCase):
    """Tests for split_multiline_crop matched vs mismatched behavior."""

    def test_matched_split_returns_crops_and_tokens(self) -> None:
        img = _make_banded_image(120, 180, [(12, 34), (72, 94), (132, 154)])
        result = split_multiline_crop(img, "1,000 2,500 3,000")
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result), 3)
        self.assertEqual([tok for _, tok in result], ["1,000", "2,500", "3,000"])
        for crop, _ in result:
            self.assertEqual(crop.width, 120)
            self.assertGreaterEqual(crop.height, 22)

    def test_mismatched_band_count_returns_none(self) -> None:
        img = _make_banded_image(120, 180, [(12, 34), (72, 94), (132, 154)])
        # 3 bands vs 2 tokens -> None
        self.assertIsNone(split_multiline_crop(img, "1,000 2,500"))
        # 3 bands vs 4 tokens -> None
        self.assertIsNone(split_multiline_crop(img, "1,000 2,500 3,000 4,000"))
        # Single token -> None
        self.assertIsNone(split_multiline_crop(img, "1,000"))


class TestSampleRecordBackwardCompatibility(unittest.TestCase):
    """Tests for SampleRecord optional field_type & source_type."""

    def test_field_type_auto_inferred_and_source_type_default(self) -> None:
        rec = SampleRecord(
            image_path="ocr/train/IMG00001_Item_Unit_Price.jpg",
            text="3,800",
            receipt_id="IMG00001",
            split="train",
        )
        self.assertEqual(rec.field_type, "Item_Unit_Price")
        self.assertEqual(rec.source_type, "single_line")
        self.assertIsNone(infer_field_type("no_underscore_nope.jpg".replace("_", "")))

    def test_legacy_manifest_without_new_fields_loads_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifest_path = tmp_path / "legacy.json"
            payload = {
                "version": 1,
                "metadata": {},
                "splits": {
                    "train": [
                        {
                            "image_path": "ocr/train/IMG00001_Total_Price.jpg",
                            "text": "12,500",
                            "receipt_id": "IMG00001",
                            "split": "train",
                        }
                    ],
                    "val": [],
                    "test": [],
                },
            }
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_split_manifest(manifest_path, base_dir=tmp_path)
            rec = loaded["train"][0]
            self.assertEqual(rec.field_type, "Total_Price")
            self.assertEqual(rec.source_type, "single_line")


class TestExpandMultilineRecords(unittest.TestCase):
    """Tests for expand_multiline_records."""

    def test_expand_preserves_single_splits_matched_and_handles_unmatched(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            img_dir = tmp_path / "ocr" / "train"
            img_dir.mkdir(parents=True)

            single_path = img_dir / "IMG00001_MerchantName.jpg"
            _make_single_line_image().save(single_path, format="JPEG")

            matched_path = img_dir / "IMG00001_Item_Unit_Price.jpg"
            _make_banded_image(110, 190, [(10, 32), (75, 97), (140, 162)]).save(
                matched_path, format="JPEG"
            )

            unmatched_path = img_dir / "IMG00002_Item_Unit_Price.jpg"
            # 3 visual bands but only 2 tokens -> unmatched
            _make_banded_image(110, 190, [(10, 32), (75, 97), (140, 162)]).save(
                unmatched_path, format="JPEG"
            )

            records = [
                SampleRecord(str(single_path), "스타벅스", "IMG00001", "train"),
                SampleRecord(str(matched_path), "1,000 2,000 3,000", "IMG00001", "train"),
                SampleRecord(str(unmatched_path), "4,000 5,000", "IMG00002", "train"),
            ]

            out_dir = tmp_path / "split_crops"
            expanded, stats = expand_multiline_records(records, out_dir, keep_unmatched=False)

            self.assertEqual(stats["input_records"], 3)
            self.assertEqual(stats["single_line_records"], 1)
            self.assertEqual(stats["multiline_candidates"], 2)
            self.assertEqual(stats["multiline_matched"], 1)
            self.assertEqual(stats["multiline_unmatched"], 1)
            self.assertEqual(stats["recovered_lines"], 3)
            self.assertEqual(stats["skipped_unmatched"], 1)
            self.assertEqual(stats["kept_unmatched"], 0)
            self.assertEqual(stats["output_records"], 4)
            self.assertAlmostEqual(stats["match_rate"], 0.5)

            self.assertEqual(len(expanded), 4)
            self.assertEqual(expanded[0].source_type, "single_line")
            self.assertEqual(expanded[0].field_type, "MerchantName")

            split_recs = expanded[1:]
            self.assertEqual([r.text for r in split_recs], ["1,000", "2,000", "3,000"])
            for r in split_recs:
                self.assertEqual(r.source_type, "split_from_multiline")
                self.assertEqual(r.receipt_id, "IMG00001")
                self.assertEqual(r.field_type, "Item_Unit_Price")
                self.assertTrue(Path(r.image_path).is_file())
                with Image.open(r.image_path) as saved:
                    self.assertEqual(saved.width, 110)

            # Now test keep_unmatched=True
            expanded_keep, stats_keep = expand_multiline_records(
                records, tmp_path / "split_crops_keep", keep_unmatched=True
            )
            self.assertEqual(len(expanded_keep), 5)
            self.assertEqual(stats_keep["kept_unmatched"], 1)
            self.assertEqual(stats_keep["skipped_unmatched"], 0)
            self.assertEqual(expanded_keep[-1].source_type, "multiline_unsplit")
            self.assertEqual(expanded_keep[-1].receipt_id, "IMG00002")


class TestPrepareSplitsCLIMultiline(unittest.TestCase):
    """End-to-end test for scripts/prepare_splits.py --split-multiline."""

    def test_prepare_splits_cli_split_multiline_preserves_disjointness(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_dir = tmp_path / "korie"
            for split in ("train", "val", "test"):
                (data_dir / "ocr" / split).mkdir(parents=True, exist_ok=True)

            # Build 10 synthetic receipts with real JPEG crops:
            # - 1 single-line crop in train
            # - 1 matched 2-line crop in train
            # - 1 unmatched crop (3 bands, 2 tokens) in val
            # - 1 single-line crop in test
            for idx in range(1, 11):
                rid = f"IMG{idx:05d}"

                p1 = data_dir / "ocr" / "train" / f"{rid}_MerchantName.jpg"
                _make_single_line_image().save(p1, format="JPEG")
                p1.with_suffix(".txt").write_text("영수증", encoding="utf-8")

                p2 = data_dir / "ocr" / "train" / f"{rid}_Item_Unit_Price.jpg"
                _make_banded_image(100, 140, [(15, 38), (85, 108)]).save(p2, format="JPEG")
                p2.with_suffix(".txt").write_text(f"{idx}00 {idx}50", encoding="utf-8")

                p3 = data_dir / "ocr" / "val" / f"{rid}_Item_Quantity.jpg"
                _make_banded_image(70, 180, [(10, 30), (75, 95), (140, 160)]).save(
                    p3, format="JPEG"
                )
                p3.with_suffix(".txt").write_text("1 2", encoding="utf-8")

                p4 = data_dir / "ocr" / "test" / f"{rid}_TotalPrice.jpg"
                _make_single_line_image().save(p4, format="JPEG")
                p4.with_suffix(".txt").write_text(f"{idx * 1000:,}", encoding="utf-8")

            out_dir = tmp_path / "manifests"
            custom_crops_dir = tmp_path / "custom_split_crops"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = prepare_splits_main(
                    [
                        "--data-dir",
                        str(data_dir),
                        "--output-dir",
                        str(out_dir),
                        "--seed",
                        "42",
                        "--split-multiline",
                        "--split-crops-dir",
                        str(custom_crops_dir),
                    ]
                )
            output = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("Multiline recovery", output)
            self.assertIn("recovered_lines=20", output)

            disjoint = load_split_manifest(
                out_dir / "receipt_disjoint_splits.json", base_dir=data_dir
            )
            report = check_receipt_disjointness(disjoint)
            self.assertTrue(report["is_disjoint"])
            self.assertEqual(report["total_unique_receipts"], 10)
            # 10 single-line train + 20 split lines + 10 single-line test = 40 (10 unmatched skipped)
            self.assertEqual(report["total_crops"], 40)

            all_disjoint = [r for recs in disjoint.values() for r in recs]
            split_recs = [r for r in all_disjoint if r.source_type == "split_from_multiline"]
            self.assertEqual(len(split_recs), 20)
            for rec in split_recs:
                self.assertEqual(rec.field_type, "Item_Unit_Price")
                self.assertTrue(Path(rec.image_path).is_file())
                self.assertTrue(
                    str(Path(rec.image_path).resolve()).startswith(
                        str(custom_crops_dir.resolve())
                    )
                )

    def test_prepare_splits_relative_data_dir_resolves_images(self) -> None:
        """Regression test: relative --data-dir must not double-prefix image paths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_dir = tmp_path / "data" / "korie"
            for split in ("train", "val", "test"):
                (data_dir / "ocr" / split).mkdir(parents=True, exist_ok=True)

            for idx in range(1, 7):
                rid = f"IMG{idx:05d}"
                p1 = data_dir / "ocr" / "train" / f"{rid}_MerchantName.jpg"
                _make_single_line_image().save(p1, format="JPEG")
                p1.with_suffix(".txt").write_text("영수증", encoding="utf-8")

                p2 = data_dir / "ocr" / "train" / f"{rid}_Item_Unit_Price.jpg"
                _make_banded_image(100, 140, [(15, 38), (85, 108)]).save(p2, format="JPEG")
                p2.with_suffix(".txt").write_text(f"{idx}00 {idx}50", encoding="utf-8")

            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                rel_data_dir = Path("data/korie")
                out_dir = Path("manifests")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = prepare_splits_main(
                        [
                            "--data-dir",
                            str(rel_data_dir),
                            "--output-dir",
                            str(out_dir),
                            "--seed",
                            "42",
                            "--split-multiline",
                        ]
                    )
                self.assertEqual(rc, 0)
                disjoint_payload = json.loads(
                    (out_dir / "receipt_disjoint_splits.json").read_text(encoding="utf-8")
                )
                mstats = disjoint_payload["metadata"]["multiline_stats"]
                self.assertEqual(mstats["unreadable_images"], 0)
                self.assertEqual(mstats["multiline_candidates"], 6)
                self.assertEqual(mstats["multiline_matched"], 6)
                self.assertEqual(mstats["recovered_lines"], 12)
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
