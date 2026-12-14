"""Unit tests for Step C: vocab expansion, weight transfer, exact splits, config, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.splits import SampleRecord, check_receipt_disjointness
from src.data.vocab import BLANK_ID, UNK_ID, CharVocab
from src.engine import load_config
from src.evaluation import evaluate_predictions, evaluate_predictions_by_subset
from src.models import (
    TORCHVISION_AVAILABLE,
    TORCH_AVAILABLE,
    OCRModel,
    adapt_ocr_model_for_expanded_vocab,
    build_exact_receipt_splits,
    build_model_from_config,
    expand_vocab_and_build_mapping,
    validate_model_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FINETUNE_SCRIPT = REPO_ROOT / "scripts" / "finetune_personal.py"
PERSONAL_CONFIG_PATH = REPO_ROOT / "configs" / "personal_finetune.yaml"
TRANSFORMER_CONFIG_PATH = REPO_ROOT / "configs" / "transformer.yaml"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.finetune_personal as finetune_cli  # noqa: E402


class _NumpyStubOCRModel:
    """Lightweight duck-typed model using NumPy arrays to test transfer logic without PyTorch."""

    def __init__(self, vocab_size: int, hidden_dim: int = 16, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self._state: dict[str, np.ndarray] = {
            "backbone.conv1.weight": rng.standard_normal((8, 3, 3, 3)).astype(np.float32),
            "backbone.bn1.num_batches_tracked": np.array(seed, dtype=np.int64),
            "sequence_head.encoder.layers.0.linear1.weight": rng.standard_normal((32, hidden_dim)).astype(
                np.float32
            ),
            "classifier.weight": rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32),
            "classifier.bias": rng.standard_normal((vocab_size,)).astype(np.float32),
        }

    def state_dict(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._state.items()}

    def load_state_dict(self, state_dict: dict[str, np.ndarray], strict: bool = True) -> None:
        if strict and set(state_dict.keys()) != set(self._state.keys()):
            raise RuntimeError("State dict keys mismatch in strict mode.")
        self._state = {k: v.copy() for k, v in state_dict.items()}


class TestExpandVocabAndBuildMapping(unittest.TestCase):
    """Tests for expand_vocab_and_build_mapping."""

    def test_preserves_base_indices_and_appends_german_latin_nfc_chars(self) -> None:
        base_vocab = CharVocab.from_texts(["합계 12,500", "0123456789.,-:"])
        base_itos_snapshot = list(base_vocab.itos)

        # Include NFD decomposed umlauts ("A\u0308", "a\u0308", "O\u0308", "u\u0308") + ß + € + Latin letters
        new_texts = [
            "REWE Markt GmbH",
            "A\u0308pfel Ka\u0308se Bio 2,49 €",
            "O\u0308l & Mu\u0308sli Straße 12",
            "Summe EUR 15,80",
        ]
        expanded, old_to_new = expand_vocab_and_build_mapping(base_vocab, new_texts, min_freq=1)

        # Original tokens stay at their exact original indices 0..len(base_vocab)-1
        self.assertEqual(expanded.itos[: len(base_vocab)], base_itos_snapshot)
        self.assertEqual(expanded.blank_id, BLANK_ID)
        self.assertEqual(expanded.unk_id, UNK_ID)
        self.assertEqual(old_to_new, {i: i for i in range(len(base_vocab))})

        # Newly appended NFC German/Latin characters are present after base tokens
        for ch in ("R", "E", "W", "a", "Ä", "ä", "Ö", "ü", "ß", "€"):
            self.assertIn(ch, expanded)
            self.assertGreaterEqual(expanded.stoi[ch], len(base_vocab))

        # Verify NFD input was normalized to NFC single codepoints (no combining diaeresis)
        self.assertNotIn("\u0308", expanded.stoi)
        self.assertIn("Ä", expanded.stoi)
        self.assertIn("ä", expanded.stoi)
        self.assertIn("Ö", expanded.stoi)
        self.assertIn("ü", expanded.stoi)

        # Base digits remain at exact base indices
        for digit in "0123456789":
            self.assertEqual(expanded.stoi[digit], base_vocab.stoi[digit])

    def test_min_freq_filtering_and_validation(self) -> None:
        base_vocab = CharVocab(tokens=["0", "1", "2"])
        expanded, mapping = expand_vocab_and_build_mapping(
            base_vocab,
            ["äää ö ßß €€"],
            min_freq=2,
        )
        self.assertIn("ä", expanded)
        self.assertIn("ß", expanded)
        self.assertIn("€", expanded)
        self.assertNotIn("ö", expanded)
        self.assertEqual(mapping, {i: i for i in range(len(base_vocab))})

        with self.assertRaises(ValueError):
            expand_vocab_and_build_mapping(base_vocab, ["abc"], min_freq=0)

    def test_no_new_chars_returns_identical_vocab(self) -> None:
        base_vocab = CharVocab.from_texts(["0123456789., "])
        expanded, mapping = expand_vocab_and_build_mapping(base_vocab, ["12,34 56.78"])
        self.assertEqual(expanded, base_vocab)
        self.assertEqual(len(mapping), len(base_vocab))


class TestBuildExactReceiptSplits(unittest.TestCase):
    """Tests for build_exact_receipt_splits."""

    def _make_records(self, n_receipts: int, crops_per_receipt: int = 3) -> list[SampleRecord]:
        records: list[SampleRecord] = []
        for r in range(n_receipts):
            rid = f"receipt_{r:02d}"
            for c in range(crops_per_receipt):
                records.append(
                    SampleRecord(
                        image_path=f"/tmp/{rid}_{c:03d}.jpg",
                        text=f"Item {r}-{c} 12,50 €",
                        receipt_id=rid,
                        split="all",
                    )
                )
        return records

    def test_exact_15_3_6_split_with_zero_overlap(self) -> None:
        records = self._make_records(n_receipts=24, crops_per_receipt=4)
        splits = build_exact_receipt_splits(
            records,
            train_receipts=15,
            val_receipts=3,
            test_receipts=6,
            seed=42,
        )
        disjoint = check_receipt_disjointness(splits)
        self.assertTrue(disjoint["is_disjoint"])
        self.assertEqual(disjoint["receipt_counts"], {"train": 15, "val": 3, "test": 6})
        self.assertEqual(disjoint["crop_counts"], {"train": 60, "val": 12, "test": 24})
        self.assertEqual(disjoint["overlaps"], {"train&val": [], "train&test": [], "val&test": []})

        # Reproducibility with same seed
        splits_again = build_exact_receipt_splits(
            records, train_receipts=15, val_receipts=3, test_receipts=6, seed=42
        )
        self.assertEqual(
            [r.receipt_id for r in splits["test"]],
            [r.receipt_id for r in splits_again["test"]],
        )

    def test_proportional_fallback_when_receipt_count_differs(self) -> None:
        for n_receipts in (12, 48, 3, 10):
            records = self._make_records(n_receipts=n_receipts, crops_per_receipt=2)
            splits = build_exact_receipt_splits(
                records,
                train_receipts=15,
                val_receipts=3,
                test_receipts=6,
                seed=42,
            )
            disjoint = check_receipt_disjointness(splits)
            self.assertTrue(disjoint["is_disjoint"])
            self.assertEqual(disjoint["total_unique_receipts"], n_receipts)
            self.assertEqual(disjoint["total_crops"], n_receipts * 2)
            # With >= 3 receipts and 3 active splits, every split gets >= 1 receipt
            for split_name in ("train", "val", "test"):
                self.assertGreaterEqual(disjoint["receipt_counts"][split_name], 1)

        # Exact proportional check on 48 receipts -> 30 / 6 / 12
        splits_48 = build_exact_receipt_splits(
            self._make_records(48, 1),
            train_receipts=15,
            val_receipts=3,
            test_receipts=6,
            seed=7,
        )
        info_48 = check_receipt_disjointness(splits_48)
        self.assertEqual(info_48["receipt_counts"], {"train": 30, "val": 6, "test": 12})

    def test_empty_and_invalid_counts(self) -> None:
        empty = build_exact_receipt_splits([], train_receipts=15, val_receipts=3, test_receipts=6)
        self.assertEqual(empty, {"train": [], "val": [], "test": []})

        with self.assertRaises(ValueError):
            build_exact_receipt_splits([], train_receipts=-1, val_receipts=3, test_receipts=6)
        with self.assertRaises(ValueError):
            build_exact_receipt_splits([], train_receipts=0, val_receipts=0, test_receipts=0)


class TestPersonalFinetuneConfig(unittest.TestCase):
    """Tests for configs/personal_finetune.yaml."""

    def test_config_matches_transformer_architecture_and_finetune_hparams(self) -> None:
        personal_cfg = load_config(PERSONAL_CONFIG_PATH)
        tx_cfg = load_config(TRANSFORMER_CONFIG_PATH)

        # Model architecture matches configs/transformer.yaml
        self.assertEqual(personal_cfg["model"]["backbone"], tx_cfg["model"]["backbone"])
        self.assertEqual(personal_cfg["model"]["sequence_head"], "transformer")
        self.assertEqual(personal_cfg["model"]["transformer"], tx_cfg["model"]["transformer"])
        self.assertEqual(personal_cfg["data"]["image_height"], 48)
        self.assertEqual(personal_cfg["data"]["max_image_width"], 800)
        self.assertIs(personal_cfg["data"]["augment"], True)

        # Fine-tuning hyperparameters
        self.assertEqual(personal_cfg["data"]["batch_size"], 16)
        self.assertEqual(personal_cfg["training"]["epochs"], 30)
        self.assertAlmostEqual(personal_cfg["training"]["learning_rate"], 2.0e-4)
        self.assertAlmostEqual(personal_cfg["training"]["backbone_lr_scale"], 0.1)
        self.assertAlmostEqual(personal_cfg["training"]["weight_decay"], 1.0e-2)
        self.assertEqual(personal_cfg["training"]["warmup_epochs"], 3)
        self.assertEqual(personal_cfg["training"]["early_stopping_patience"], 10)

        validated = validate_model_config(personal_cfg, vocab_size=120)
        self.assertEqual(validated["backbone_name"], "resnet18")
        self.assertEqual(validated["sequence_head"], "transformer")
        self.assertEqual(validated["transformer"]["num_layers"], 2)


class TestAdaptOcrModelPurePython(unittest.TestCase):
    """Verify adapt_ocr_model_for_expanded_vocab logic cleanly even when TORCH_AVAILABLE=False."""

    def test_numpy_stub_weight_transfer_preserves_shared_rows_and_random_new_rows(self) -> None:
        old_vocab = CharVocab.from_texts(["0123456789., 합계"])
        new_vocab, _ = expand_vocab_and_build_mapping(old_vocab, ["REWE Äpfel 12,50 € ß"])

        old_model = _NumpyStubOCRModel(vocab_size=len(old_vocab), hidden_dim=16, seed=11)
        new_model = _NumpyStubOCRModel(vocab_size=len(new_vocab), hidden_dim=16, seed=99)

        old_state = old_model.state_dict()
        initial_new_state = new_model.state_dict()

        # Pass wrapped checkpoint dict to test unwrapping too
        stats = adapt_ocr_model_for_expanded_vocab(
            new_model,
            {"model_state_dict": old_state},
            old_vocab,
            new_vocab,
        )
        adapted_state = new_model.state_dict()

        self.assertEqual(stats["copied_vocab_tokens"], len(old_vocab))
        self.assertEqual(stats["new_vocab_tokens"], len(new_vocab) - len(old_vocab))
        self.assertEqual(stats["skipped_param_keys"], [])
        self.assertIn("backbone.conv1.weight", stats["loaded_param_keys"])
        self.assertIn("sequence_head.encoder.layers.0.linear1.weight", stats["loaded_param_keys"])
        self.assertIn("classifier.weight", stats["loaded_param_keys"])
        self.assertIn("classifier.bias", stats["loaded_param_keys"])

        # Backbone and sequence head match old_state exactly
        np.testing.assert_allclose(
            adapted_state["backbone.conv1.weight"], old_state["backbone.conv1.weight"]
        )
        np.testing.assert_allclose(
            adapted_state["sequence_head.encoder.layers.0.linear1.weight"],
            old_state["sequence_head.encoder.layers.0.linear1.weight"],
        )

        # Shared classifier rows (blank=0, unk=1, digits, punctuation, Hangul) match old_state
        for old_idx, tok in enumerate(old_vocab.itos):
            new_idx = new_vocab.stoi[tok]
            np.testing.assert_allclose(
                adapted_state["classifier.weight"][new_idx],
                old_state["classifier.weight"][old_idx],
            )
            self.assertAlmostEqual(
                float(adapted_state["classifier.bias"][new_idx]),
                float(old_state["classifier.bias"][old_idx]),
                places=6,
            )

        # Newly added German/Latin rows retain fresh random init
        for new_idx in range(len(old_vocab), len(new_vocab)):
            np.testing.assert_allclose(
                adapted_state["classifier.weight"][new_idx],
                initial_new_state["classifier.weight"][new_idx],
            )
            self.assertAlmostEqual(
                float(adapted_state["classifier.bias"][new_idx]),
                float(initial_new_state["classifier.bias"][new_idx]),
                places=6,
            )

    def test_mismatched_classifier_vocab_size_raises_value_error(self) -> None:
        old_vocab = CharVocab.from_texts(["0123"])
        wrong_vocab = CharVocab.from_texts(["0123456789"])
        new_vocab = CharVocab.from_texts(["0123abc"])

        old_model = _NumpyStubOCRModel(vocab_size=len(old_vocab), hidden_dim=8, seed=1)
        new_model = _NumpyStubOCRModel(vocab_size=len(new_vocab), hidden_dim=8, seed=2)

        with self.assertRaises(ValueError):
            adapt_ocr_model_for_expanded_vocab(
                new_model,
                old_model.state_dict(),
                wrong_vocab,
                new_vocab,
            )


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "Requires PyTorch and torchvision to instantiate OCRModel.",
)
class TestAdaptOcrModelTorch(unittest.TestCase):
    """PyTorch verification that adapt_ocr_model_for_expanded_vocab transfers OCRModel weights."""

    def test_adapt_transformer_ocr_model_copies_backbone_transformer_and_shared_classifier(
        self,
    ) -> None:
        import torch

        cfg = load_config(PERSONAL_CONFIG_PATH)
        cfg["model"]["pretrained"] = False

        base_vocab = CharVocab.from_texts(["0123456789.,-:/ 합계 총액"])
        expanded_vocab, _ = expand_vocab_and_build_mapping(
            base_vocab,
            ["EDEKA Markt GmbH", "Äpfel Öl Müsli Straße 12,99 €"],
        )

        torch.manual_seed(101)
        old_model = build_model_from_config(cfg, vocab_size=len(base_vocab))
        self.assertIsInstance(old_model, OCRModel)
        old_state = {k: v.detach().clone() for k, v in old_model.state_dict().items()}

        torch.manual_seed(202)
        new_model = build_model_from_config(cfg, vocab_size=len(expanded_vocab))
        init_new_cls_w = new_model.classifier.weight.detach().clone()
        init_new_cls_b = new_model.classifier.bias.detach().clone()

        stats = adapt_ocr_model_for_expanded_vocab(
            new_model,
            old_state,
            base_vocab,
            expanded_vocab,
        )

        self.assertEqual(stats["copied_vocab_tokens"], len(base_vocab))
        self.assertEqual(stats["new_vocab_tokens"], len(expanded_vocab) - len(base_vocab))
        self.assertEqual(stats["skipped_param_keys"], [])
        self.assertIn("classifier.weight", stats["loaded_param_keys"])
        self.assertIn("classifier.bias", stats["loaded_param_keys"])

        new_state = new_model.state_dict()
        for key, old_tensor in old_state.items():
            if key in ("classifier.weight", "classifier.bias"):
                continue
            self.assertTrue(
                torch.equal(new_state[key], old_tensor),
                f"Parameter {key} did not match after weight transfer.",
            )

        # Shared character rows (blank=0, unk=1, digits, punctuation, Hangul) match exactly
        for old_idx, token in enumerate(base_vocab.itos):
            new_idx = expanded_vocab.stoi[token]
            self.assertTrue(
                torch.equal(
                    new_model.classifier.weight[new_idx],
                    old_state["classifier.weight"][old_idx],
                )
            )
            self.assertTrue(
                torch.equal(
                    new_model.classifier.bias[new_idx],
                    old_state["classifier.bias"][old_idx],
                )
            )

        # Newly added character rows preserve their fresh random initialization
        for new_idx in range(len(base_vocab), len(expanded_vocab)):
            self.assertTrue(
                torch.equal(new_model.classifier.weight[new_idx], init_new_cls_w[new_idx])
            )
            self.assertTrue(
                torch.equal(new_model.classifier.bias[new_idx], init_new_cls_b[new_idx])
            )

        # Forward pass produces valid (T, B, len(expanded_vocab)) log-probs
        new_model.eval()
        with torch.no_grad():
            dummy = torch.randn(2, 3, 48, 128)
            log_probs = new_model(dummy, image_widths=torch.tensor([128, 96]))
        self.assertEqual(log_probs.shape[1], 2)
        self.assertEqual(log_probs.shape[2], len(expanded_vocab))
        self.assertTrue(torch.isfinite(log_probs).all().item())


class TestFinetunePersonalCLIAndHelpers(unittest.TestCase):
    """Tests for scripts/finetune_personal.py --help, crop loading, and comparison reports."""

    def test_cli_help_exits_zero_without_torch(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(FINETUNE_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--crops-dir",
            "--base-checkpoint",
            "--base-vocab",
            "--config",
            "--output-dir",
            "--train-receipts",
            "--val-receipts",
            "--test-receipts",
            "--seed",
            "--epochs",
            "--batch-size",
            "--decode-strategy",
            "--beam-width",
            "--device",
            "--include-pending",
        ):
            self.assertIn(flag, proc.stdout)

    def test_load_personal_crops_from_manifest_and_fallback_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fname in ("rec_01_000.jpg", "rec_01_001.jpg", "rec_02_000.jpg"):
                Image.new("RGB", (64, 24), color=(255, 255, 255)).save(root / fname)

            manifest = [
                {
                    "crop_file": "rec_01_000.jpg",
                    "receipt_id": "rec_01",
                    "draft_text": "Apfel",
                    "text": "Äpfel 2,49 €",
                    "confidence": 0.91,
                    "box": [0, 0, 64, 24],
                    "status": "approved",
                },
                {
                    "crop_file": "rec_01_001.jpg",
                    "receipt_id": "rec_01",
                    "draft_text": "junk",
                    "text": "junk",
                    "confidence": 0.25,
                    "box": [0, 0, 64, 24],
                    "status": "skipped",
                },
                {
                    "crop_file": "rec_02_000.jpg",
                    "receipt_id": "rec_02",
                    "draft_text": "12,50 €",
                    "text": "12,50 €",
                    "confidence": 0.85,
                    "box": [0, 0, 64, 24],
                    "status": "pending",
                },
            ]
            (root / "draft_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Default: approved only (excludes skipped & pending)
            recs_approved, stats_approved = finetune_cli.load_personal_crop_records(
                root, include_pending=False
            )
            self.assertEqual(len(recs_approved), 1)
            self.assertEqual(recs_approved[0].text, "Äpfel 2,49 €")
            self.assertEqual(stats_approved["excluded_skipped"], 1)
            self.assertEqual(stats_approved["excluded_pending"], 1)

            # With include_pending=True: approved + pending (still excludes skipped)
            recs_all, stats_all = finetune_cli.load_personal_crop_records(
                root, include_pending=True
            )
            self.assertEqual(len(recs_all), 2)
            self.assertEqual(stats_all["excluded_skipped"], 1)
            self.assertEqual({r.receipt_id for r in recs_all}, {"rec_01", "rec_02"})

            # Fallback without draft_manifest.json: loads .jpg + .txt pairs
            (root / "draft_manifest.json").unlink()
            (root / "rec_01_000.txt").write_text("Straße 42\n", encoding="utf-8")
            (root / "rec_02_000.txt").write_text("9,99 €\n", encoding="utf-8")
            recs_pairs, stats_pairs = finetune_cli.load_personal_crop_records(root)
            self.assertEqual(stats_pairs["source"], "image_txt_pairs")
            self.assertEqual(len(recs_pairs), 2)
            self.assertEqual({r.receipt_id for r in recs_pairs}, {"rec_01", "rec_02"})

    def test_comparison_payload_and_markdown_include_subset_cer(self) -> None:
        base_vocab = CharVocab.from_texts(["0123456789., €"])
        expanded_vocab, _ = expand_vocab_and_build_mapping(base_vocab, ["Äpfel REWE ß"])

        refs = ["12,50 €", "Äpfel Bio", "4,99 €", "REWE Markt"]
        zs_preds_txt = ["12,50", "111 22", "4,99", "8888 1111"]
        ft_preds_txt = ["12,50 €", "Äpfel Bio", "4,99 €", "REWE Mark"]

        zs_eval: dict[str, Any] = {**evaluate_predictions(zs_preds_txt, refs), "loss": 2.4}
        ft_eval: dict[str, Any] = {**evaluate_predictions(ft_preds_txt, refs), "loss": 0.3}
        zs_subsets = evaluate_predictions_by_subset(zs_preds_txt, refs)
        ft_subsets = evaluate_predictions_by_subset(ft_preds_txt, refs)

        zs_pred_rows = [
            {"receipt_id": f"r{i}", "image_path": f"r{i}_000.jpg", "reference": r, "prediction": p}
            for i, (r, p) in enumerate(zip(refs, zs_preds_txt))
        ]
        ft_pred_rows = [
            {"receipt_id": f"r{i}", "image_path": f"r{i}_000.jpg", "reference": r, "prediction": p}
            for i, (r, p) in enumerate(zip(refs, ft_preds_txt))
        ]

        payload = finetune_cli.build_comparison_payload(
            metadata={"decode_strategy": "greedy", "beam_width": 5},
            load_stats={"loaded_records": 4},
            disjoint_info={
                "is_disjoint": True,
                "receipt_counts": {"train": 15, "val": 3, "test": 6},
                "crop_counts": {"train": 150, "val": 30, "test": 60},
            },
            base_vocab=base_vocab,
            expanded_vocab=expanded_vocab,
            base_test_oov=base_vocab.compute_oov_stats(refs),
            expanded_test_oov=expanded_vocab.compute_oov_stats(refs),
            transfer_stats={"copied_vocab_tokens": len(base_vocab), "new_vocab_tokens": 10},
            train_summary={"best_epoch": 12, "best_val_cer": 0.08},
            zero_shot_result=zs_eval,
            zero_shot_subsets=zs_subsets,
            finetuned_result=ft_eval,
            finetuned_subsets=ft_subsets,
            zero_shot_predictions=zs_pred_rows,
            finetuned_predictions=ft_pred_rows,
        )

        self.assertLess(payload["finetuned"]["overall"]["cer"], payload["zero_shot"]["overall"]["cer"])
        self.assertIsNotNone(payload["finetuned"]["digits_only"]["cer"])
        self.assertIsNotNone(payload["finetuned"]["latin_or_mixed"]["cer"])

        md = finetune_cli.format_comparison_markdown(payload)
        self.assertIn("Overall CER", md)
        self.assertIn("Overall WER", md)
        self.assertIn("Overall Exact Match", md)
        self.assertIn("digits_only", md)
        self.assertIn("latin_or_mixed", md)
        self.assertIn("Äpfel Bio", md)


if __name__ == "__main__":
    unittest.main()
