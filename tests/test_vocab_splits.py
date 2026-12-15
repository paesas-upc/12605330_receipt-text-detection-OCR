"""Unit tests for CharVocab, KORIE split utilities, and prepare_splits CLI."""

from __future__ import annotations

import io
import json
import tempfile
import unicodedata
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.prepare_splits import main as prepare_splits_main
from src.data.splits import (
    SampleRecord,
    build_receipt_disjoint_splits,
    check_receipt_disjointness,
    load_official_korie_splits,
    load_split_manifest,
    save_split_manifest,
)
from src.data.vocab import BLANK_ID, BLANK_TOKEN, UNK_ID, UNK_TOKEN, CharVocab


def _create_synthetic_korie_dir(root: Path, num_receipts: int = 10) -> Path:
    sample_texts = [
        "영수증",
        "12,500",
        "충청북도 청주시",
        "2023년 11월 07일",
        "오후12:00",
        "#1003",
    ]
    for split in ("train", "val", "test"):
        (root / "ocr" / split).mkdir(parents=True, exist_ok=True)

    for idx in range(1, num_receipts + 1):
        receipt_id = f"IMG{idx:05d}"
        # Deliberately put each receipt in all 3 splits to mirror official KORIE overlap
        entries = [
            ("train", f"{receipt_id}_MerchantName", sample_texts[idx % len(sample_texts)]),
            ("train", f"{receipt_id}_TotalPrice", f"{idx * 1000:,}"),
            ("val", f"{receipt_id}_TransactionDate", "2023년 11월 07일"),
            ("test", f"{receipt_id}_ReceiptNumber", f"#{idx:04d}"),
        ]
        for split, stem, text in entries:
            split_dir = root / "ocr" / split
            (split_dir / f"{stem}.jpg").write_bytes(b"\xff\xd8\xff\xe0synthetic-jpg")
            (split_dir / f"{stem}.txt").write_text(text, encoding="utf-8")

    return root


class TestCharVocab(unittest.TestCase):
    def test_special_tokens_and_no_jamo_splitting(self) -> None:
        vocab = CharVocab.from_texts(["영수증 12,500원", "합계 12,500원"])
        self.assertEqual(vocab.blank_id, 0)
        self.assertEqual(vocab.unk_id, 1)
        self.assertEqual(vocab.itos[BLANK_ID], BLANK_TOKEN)
        self.assertEqual(vocab.itos[UNK_ID], UNK_TOKEN)
        self.assertEqual(len(vocab), len(vocab.itos))

        encoded = vocab.encode("영수증")
        self.assertEqual(len(encoded), 3)
        self.assertEqual(vocab.decode(encoded), "영수증")

    def test_unicode_nfc_normalization(self) -> None:
        nfd_korean = unicodedata.normalize("NFD", "한글영수증")
        nfc_korean = unicodedata.normalize("NFC", "한글영수증")
        self.assertNotEqual(nfd_korean, nfc_korean)

        vocab = CharVocab.from_texts([nfd_korean])
        self.assertEqual(vocab.encode(nfd_korean), vocab.encode(nfc_korean))
        self.assertEqual(len(vocab.encode(nfd_korean)), 5)
        self.assertEqual(vocab.decode(vocab.encode(nfd_korean)), nfc_korean)
        self.assertIn(nfd_korean[0:3], vocab)  # NFD single syllable matches NFC in vocab

    def test_min_freq_and_unk_encoding(self) -> None:
        vocab = CharVocab.from_texts(["aaa", "ab", "c"], min_freq=2)
        self.assertIn("a", vocab)
        self.assertNotIn("b", vocab)
        self.assertNotIn("c", vocab)

        encoded = vocab.encode("abc")
        self.assertEqual(encoded[0], vocab.stoi["a"])
        self.assertEqual(encoded[1], UNK_ID)
        self.assertEqual(encoded[2], UNK_ID)
        self.assertEqual(vocab.decode(encoded, ignore_unk=True), "a")

    def test_ctc_collapse_decode(self) -> None:
        vocab = CharVocab.from_texts(["가나"])
        id_ga = vocab.stoi["가"]
        id_na = vocab.stoi["나"]

        raw_ids = [BLANK_ID, id_ga, id_ga, BLANK_ID, id_ga, id_na, id_na, BLANK_ID]
        self.assertEqual(vocab.decode(raw_ids, collapse_ctc=True), "가가나")
        self.assertEqual(
            vocab.decode(raw_ids, collapse_ctc=False),
            "<blank>가가<blank>가나나<blank>",
        )

    def test_save_and_load_json_roundtrip(self) -> None:
        vocab = CharVocab.from_texts(["영수증 합계 3,500원", "CARD 2026-12-08"])
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = Path(tmpdir) / "nested" / "vocab.json"
            vocab.save(vocab_path)
            self.assertTrue(vocab_path.is_file())

            loaded = CharVocab.load(vocab_path)
            self.assertEqual(loaded, vocab)
            self.assertEqual(len(loaded), len(vocab))
            self.assertEqual(loaded.encode("영수증 3,500원"), vocab.encode("영수증 3,500원"))

    def test_compute_oov_stats(self) -> None:
        vocab = CharVocab.from_texts(["abc"])
        stats = vocab.compute_oov_stats(["ab", "axz"])
        self.assertEqual(stats["total_samples"], 2)
        self.assertEqual(stats["oov_samples"], 1)
        self.assertAlmostEqual(stats["sample_oov_rate"], 0.5)
        self.assertEqual(stats["total_chars"], 5)
        self.assertEqual(stats["oov_chars"], 2)
        self.assertAlmostEqual(stats["char_oov_rate"], 0.4)
        self.assertEqual(stats["unique_oov_chars"], 2)


class TestSplitsAndManifests(unittest.TestCase):
    def test_load_official_korie_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = _create_synthetic_korie_dir(Path(tmpdir) / "korie", num_receipts=6)
            splits = load_official_korie_splits(data_dir)

            self.assertEqual(len(splits["train"]), 12)
            self.assertEqual(len(splits["val"]), 6)
            self.assertEqual(len(splits["test"]), 6)
            self.assertIsInstance(splits["train"][0], SampleRecord)
            self.assertEqual(splits["train"][0].split, "train")
            self.assertTrue(splits["train"][0].receipt_id.startswith("IMG"))

            disjoint = check_receipt_disjointness(splits)
            self.assertFalse(disjoint["is_disjoint"])
            self.assertEqual(disjoint["total_unique_receipts"], 6)

    def test_build_receipt_disjoint_splits_zero_overlap_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = _create_synthetic_korie_dir(Path(tmpdir) / "korie", num_receipts=20)
            official = load_official_korie_splits(data_dir)

            disjoint_a = build_receipt_disjoint_splits(
                official, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
            )
            disjoint_b = build_receipt_disjoint_splits(
                [rec for recs in official.values() for rec in recs],
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=42,
            )
            self.assertEqual(disjoint_a, disjoint_b)

            report = check_receipt_disjointness(disjoint_a)
            self.assertTrue(report["is_disjoint"])
            self.assertEqual(report["total_unique_receipts"], 20)
            self.assertEqual(report["receipt_counts"], {"train": 14, "val": 3, "test": 3})
            self.assertEqual(report["total_crops"], 80)
            for split_name, recs in disjoint_a.items():
                self.assertTrue(all(r.split == split_name for r in recs))

            disjoint_c = build_receipt_disjoint_splits(
                official, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=99
            )
            train_ids_a = {r.receipt_id for r in disjoint_a["train"]}
            train_ids_c = {r.receipt_id for r in disjoint_c["train"]}
            self.assertNotEqual(train_ids_a, train_ids_c)

    def test_build_receipt_disjoint_invalid_ratios(self) -> None:
        rec = SampleRecord(image_path="a.jpg", text="1", receipt_id="R1", split="train")
        with self.assertRaises(ValueError):
            build_receipt_disjoint_splits([rec], train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)
        with self.assertRaises(ValueError):
            build_receipt_disjoint_splits([rec], train_ratio=-0.1, val_ratio=0.6, test_ratio=0.5)

    def test_save_and_load_manifest_portable_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_dir = _create_synthetic_korie_dir(tmp_path / "local_korie", num_receipts=5)
            splits = load_official_korie_splits(data_dir)

            manifest_path = tmp_path / "manifests" / "official.json"
            save_split_manifest(splits, manifest_path, base_dir=data_dir)

            raw_json = json.loads(manifest_path.read_text(encoding="utf-8"))
            first_stored = raw_json["splits"]["train"][0]["image_path"]
            self.assertFalse(Path(first_stored).is_absolute())
            self.assertTrue(first_stored.startswith("ocr/train/"))

            reloaded_local = load_split_manifest(manifest_path, base_dir=data_dir)
            self.assertEqual(len(reloaded_local["train"]), len(splits["train"]))
            self.assertTrue(Path(reloaded_local["train"][0].image_path).is_file())

            colab_base = Path("/content/drive/MyDrive/fairshare/data/korie")
            reloaded_colab = load_split_manifest(manifest_path, base_dir=colab_base)
            self.assertTrue(
                reloaded_colab["train"][0].image_path.startswith(str(colab_base))
            )

            manifest_no_base = tmp_path / "manifests" / "no_base.json"
            save_split_manifest(splits, manifest_no_base, base_dir=None)
            reloaded_no_base = load_split_manifest(manifest_no_base, base_dir=None)
            self.assertEqual(
                Path(reloaded_no_base["train"][0].image_path).resolve(),
                Path(splits["train"][0].image_path).resolve(),
            )


class TestPrepareSplitsCLI(unittest.TestCase):
    def test_cli_generates_manifests_vocabs_and_prints_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_dir = _create_synthetic_korie_dir(tmp_path / "korie", num_receipts=10)
            out_dir = tmp_path / "out_manifests"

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
                    ]
                )
            output = buf.getvalue()
            self.assertEqual(rc, 0)

            expected_files = [
                out_dir / "official_splits.json",
                out_dir / "official_vocab.json",
                out_dir / "receipt_disjoint_splits.json",
                out_dir / "receipt_disjoint_vocab.json",
            ]
            for fpath in expected_files:
                self.assertTrue(fpath.is_file(), f"Missing output file: {fpath}")

            disjoint_loaded = load_split_manifest(
                out_dir / "receipt_disjoint_splits.json", base_dir=data_dir
            )
            self.assertTrue(check_receipt_disjointness(disjoint_loaded)["is_disjoint"])

            vocab_loaded = CharVocab.load(out_dir / "receipt_disjoint_vocab.json")
            self.assertEqual(vocab_loaded.blank_id, 0)
            self.assertEqual(vocab_loaded.unk_id, 1)
            self.assertGreater(len(vocab_loaded), 2)

            self.assertIn("[official]", output)
            self.assertIn("[receipt_disjoint]", output)
            self.assertIn("Disjointness", output)
            self.assertIn("Train vocab size", output)
            self.assertIn("Val OOV rate", output)
            self.assertIn("Test OOV rate", output)


if __name__ == "__main__":
    unittest.main()
