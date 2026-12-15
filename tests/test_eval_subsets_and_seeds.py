"""Tests for subset evaluation diagnostics, train --seed CLI, multi-seed compare_runs, and Round 2 Colab notebooks."""

from __future__ import annotations

import ast
import json
import math
import statistics
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from dataclasses import dataclass
from pathlib import Path

from scripts import compare_runs
from scripts import evaluate as eval_script
from scripts import train as train_script
from src.engine import load_config, set_by_dotted_key
from src.evaluation import (
    classify_length_bucket,
    classify_script_type,
    evaluate_predictions_by_subset,
    infer_field_type_from_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_NOTEBOOK = REPO_ROOT / "notebooks" / "train_colab.ipynb"
EVAL_NOTEBOOK = REPO_ROOT / "notebooks" / "eval_colab.ipynb"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class _DummyRecord:
    image_path: str
    text: str
    receipt_id: str = "r001"
    split: str = "test"
    source_type: str = "single_line"
    field_type: str | None = None


class TestSubsetEvaluationMetrics(unittest.TestCase):
    def test_classify_script_type(self) -> None:
        self.assertEqual(classify_script_type("4,500"), "digits_only")
        self.assertEqual(classify_script_type("123-45-67890"), "digits_only")
        self.assertEqual(classify_script_type("2024/05/01 12:34"), "digits_only")
        self.assertEqual(classify_script_type("１２，３００"), "digits_only")

        self.assertEqual(classify_script_type("아메리카노 4,500원"), "has_hangul")
        self.assertEqual(classify_script_type("합계"), "has_hangul")
        self.assertEqual(classify_script_type(unicodedata.normalize("NFD", "영수증")), "has_hangul")

        self.assertEqual(classify_script_type("VISA 1234"), "latin_or_mixed")
        self.assertEqual(classify_script_type("TOTAL"), "latin_or_mixed")
        self.assertEqual(classify_script_type(""), "latin_or_mixed")

    def test_classify_length_bucket(self) -> None:
        self.assertEqual(classify_length_bucket(""), "1-4")
        self.assertEqual(classify_length_bucket("a"), "1-4")
        self.assertEqual(classify_length_bucket("1234"), "1-4")
        self.assertEqual(classify_length_bucket("12345"), "5-10")
        self.assertEqual(classify_length_bucket("1234567890"), "5-10")
        self.assertEqual(classify_length_bucket("12345678901"), "11-20")
        self.assertEqual(classify_length_bucket("a" * 20), "11-20")
        self.assertEqual(classify_length_bucket("a" * 21), "21+")

    def test_infer_field_type_from_path(self) -> None:
        self.assertEqual(
            infer_field_type_from_path("data/korie/ocr/test/IMG00317_Item_Unit_Price.jpg"),
            "Item_Unit_Price",
        )
        self.assertEqual(
            infer_field_type_from_path("split_crops/IMG00317_Item_Unit_Price_line02.jpg"),
            "Item_Unit_Price",
        )
        self.assertEqual(
            infer_field_type_from_path("IMG00601_MerchantName.jpg"),
            "MerchantName",
        )
        self.assertEqual(infer_field_type_from_path("img1.jpg"), "unknown")
        self.assertEqual(infer_field_type_from_path(""), "unknown")
        self.assertEqual(infer_field_type_from_path(None), "unknown")

    def test_evaluate_predictions_by_subset_breakdowns(self) -> None:
        refs = [
            "4,500",  # digits_only, 5-10, single_line, Item_Unit_Price
            "12,000",  # digits_only, 5-10, split_from_multiline, Item_Total_Price
            "아메리카노",  # has_hangul, 5-10, single_line, MerchantName
            "VISA",  # latin_or_mixed, 1-4, multiline_unsplit, CardType
            "서울특별시 강남구 테헤란로 123456",  # has_hangul, 21+, single_line, MerchantAddress
        ]
        preds = [
            "4,500",  # exact
            "12,500",  # 1 char edit / 6 chars
            "아메리카노",  # exact
            "XXXX",  # 4 char edits / 4 chars
            "서울특별시 강남구 테헤란로 123456",  # exact
        ]
        source_types = [
            "single_line",
            "split_from_multiline",
            "single_line",
            "multiline_unsplit",
            "single_line",
        ]
        image_paths = [
            "IMG001_Item_Unit_Price.jpg",
            "IMG002_Item_Total_Price_line01.jpg",
            "IMG003_MerchantName.jpg",
            "IMG004_CardType.jpg",
            "IMG005_MerchantAddress.jpg",
        ]

        subsets = evaluate_predictions_by_subset(
            preds,
            refs,
            source_types=source_types,
            image_paths=image_paths,
        )

        self.assertEqual(
            set(subsets.keys()), {"source_type", "field_type", "length_bucket", "script_type"}
        )

        self.assertEqual(subsets["source_type"]["single_line"]["num_samples"], 3)
        self.assertAlmostEqual(subsets["source_type"]["single_line"]["cer"], 0.0)
        self.assertAlmostEqual(subsets["source_type"]["single_line"]["exact_match"], 1.0)

        self.assertEqual(subsets["source_type"]["split_from_multiline"]["num_samples"], 1)
        self.assertTrue(math.isclose(subsets["source_type"]["split_from_multiline"]["cer"], 1 / 6))

        self.assertEqual(subsets["source_type"]["multiline_unsplit"]["num_samples"], 1)
        self.assertAlmostEqual(subsets["source_type"]["multiline_unsplit"]["cer"], 1.0)

        self.assertEqual(subsets["script_type"]["digits_only"]["num_samples"], 2)
        self.assertTrue(math.isclose(subsets["script_type"]["digits_only"]["cer"], 1 / (5 + 6)))
        self.assertEqual(subsets["script_type"]["has_hangul"]["num_samples"], 2)
        self.assertAlmostEqual(subsets["script_type"]["has_hangul"]["cer"], 0.0)
        self.assertEqual(subsets["script_type"]["latin_or_mixed"]["num_samples"], 1)
        self.assertAlmostEqual(subsets["script_type"]["latin_or_mixed"]["cer"], 1.0)

        self.assertEqual(subsets["length_bucket"]["1-4"]["num_samples"], 1)
        self.assertEqual(subsets["length_bucket"]["5-10"]["num_samples"], 3)
        self.assertEqual(subsets["length_bucket"]["21+"]["num_samples"], 1)
        self.assertNotIn("11-20", subsets["length_bucket"])

        self.assertIn("Item_Total_Price", subsets["field_type"])
        self.assertIn("Item_Unit_Price", subsets["field_type"])
        self.assertIn("MerchantName", subsets["field_type"])

    def test_evaluate_predictions_by_subset_empty_and_validation(self) -> None:
        empty = evaluate_predictions_by_subset([], [])
        self.assertEqual(
            empty,
            {"source_type": {}, "field_type": {}, "length_bucket": {}, "script_type": {}},
        )
        with self.assertRaises(ValueError):
            evaluate_predictions_by_subset(["a"], ["a", "b"])
        with self.assertRaises(ValueError):
            evaluate_predictions_by_subset(
                ["a"], ["a"], source_types=["single_line", "single_line"]
            )

    def test_evaluate_script_subset_helpers(self) -> None:
        records = [
            _DummyRecord(
                "IMG001_Total.jpg", "10,000", source_type="single_line", field_type="Total"
            ),
            _DummyRecord(
                "IMG002_Item_Unit_Price_line00.jpg",
                "3,500",
                source_type="split_from_multiline",
                field_type=None,
            ),
        ]
        preds = [
            {"image_path": "IMG001_Total.jpg", "reference": "10,000", "prediction": "10,000"},
            {
                "image_path": "IMG002_Item_Unit_Price_line00.jpg",
                "reference": "3,500",
                "prediction": "3,000",
            },
        ]
        subsets = eval_script._compute_subset_metrics(preds, records)
        self.assertEqual(subsets["source_type"]["single_line"]["num_samples"], 1)
        self.assertEqual(subsets["source_type"]["split_from_multiline"]["num_samples"], 1)
        self.assertIn("Item_Unit_Price", subsets["field_type"])

        table = eval_script.format_subset_metrics_table(subsets)
        self.assertIn("[source_type]", table)
        self.assertIn("split_from_multiline", table)
        self.assertIn("Item_Unit_Price", table)


class TestTrainSeedCLI(unittest.TestCase):
    def test_train_cli_help_includes_seed(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--seed", proc.stdout)

    def test_train_parser_seed_override(self) -> None:
        parser = train_script.build_parser()
        args = parser.parse_args(["--config", "configs/base.yaml", "--seed", "777"])
        self.assertEqual(args.seed, 777)

        cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
        set_by_dotted_key(cfg, "project.seed", int(args.seed))
        self.assertEqual(cfg["project"]["seed"], 777)


class TestCompareRunsMultiSeedAndSubsets(unittest.TestCase):
    def _create_seed_run(
        self,
        run_dir: Path,
        *,
        sequence_head: str,
        split_mode: str,
        seed: int,
        val_cer: float,
        val_wer: float,
        test_cer: float,
        test_wer: float,
        test_em: float,
        subset_metrics: dict | None = None,
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = run_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            logs_dir / "run_summary.json",
            {
                "epochs_completed": 10,
                "model_params": {"total": 12_500_000, "trainable": 12_500_000},
                "total_training_time_sec": 600.0,
                "best_epoch": 8,
                "best_val_cer": val_cer,
                "best_val_wer": val_wer,
                "config": {
                    "project": {"seed": seed},
                    "data": {"split_mode": split_mode},
                    "model": {"backbone": "resnet18", "sequence_head": sequence_head},
                },
            },
        )
        eval_payload: dict = {
            "split": "test",
            "decode_strategy": "greedy",
            "cer": test_cer,
            "wer": test_wer,
            "exact_match": test_em,
            "num_samples": 100,
        }
        if subset_metrics is not None:
            eval_payload["subset_metrics"] = subset_metrics
        _write_json(run_dir / "eval_test_metrics.json", eval_payload)

    def test_parse_seed_group(self) -> None:
        self.assertEqual(
            compare_runs.parse_seed_group("baseline_bigru_receipt_disjoint_seed42"),
            ("baseline_bigru_receipt_disjoint", 42),
        )
        self.assertEqual(
            compare_runs.parse_seed_group("proposed_transformer_receipt_disjoint-seed777"),
            ("proposed_transformer_receipt_disjoint", 777),
        )
        self.assertEqual(
            compare_runs.parse_seed_group("baseline_bigru_receipt_disjoint"),
            ("baseline_bigru_receipt_disjoint", None),
        )

    def test_multiseed_mean_std_and_subset_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subset_sample = {
                "source_type": {
                    "single_line": {
                        "cer": 0.10,
                        "wer": 0.20,
                        "exact_match": 0.80,
                        "num_samples": 80,
                    },
                    "split_from_multiline": {
                        "cer": 0.25,
                        "wer": 0.35,
                        "exact_match": 0.60,
                        "num_samples": 20,
                    },
                },
                "script_type": {
                    "digits_only": {
                        "cer": 0.08,
                        "wer": 0.15,
                        "exact_match": 0.85,
                        "num_samples": 40,
                    },
                    "has_hangul": {
                        "cer": 0.15,
                        "wer": 0.28,
                        "exact_match": 0.70,
                        "num_samples": 60,
                    },
                },
            }

            base_specs = [
                (42, 0.16, 0.30, 0.15, 0.28, 0.72),
                (123, 0.18, 0.32, 0.17, 0.30, 0.70),
                (777, 0.17, 0.31, 0.16, 0.29, 0.71),
            ]
            trans_specs = [
                (42, 0.13, 0.25, 0.12, 0.24, 0.78),
                (123, 0.15, 0.27, 0.14, 0.26, 0.76),
                (777, 0.14, 0.26, 0.13, 0.25, 0.77),
            ]

            run_dirs: list[Path] = []
            for seed, vc, vw, tc, tw, em in base_specs:
                rdir = root / f"baseline_bigru_receipt_disjoint_seed{seed}"
                self._create_seed_run(
                    rdir,
                    sequence_head="bigru",
                    split_mode="receipt_disjoint",
                    seed=seed,
                    val_cer=vc,
                    val_wer=vw,
                    test_cer=tc,
                    test_wer=tw,
                    test_em=em,
                    subset_metrics=subset_sample if seed == 42 else None,
                )
                run_dirs.append(rdir)

            for seed, vc, vw, tc, tw, em in trans_specs:
                rdir = root / f"proposed_transformer_receipt_disjoint_seed{seed}"
                self._create_seed_run(
                    rdir,
                    sequence_head="transformer",
                    split_mode="receipt_disjoint",
                    seed=seed,
                    val_cer=vc,
                    val_wer=vw,
                    test_cer=tc,
                    test_wer=tw,
                    test_em=em,
                )
                run_dirs.append(rdir)

            # Single-seed official run (should not form a multi-seed group of size >= 2)
            official_dir = root / "baseline_bigru_official_seed42"
            self._create_seed_run(
                official_dir,
                sequence_head="bigru",
                split_mode="official",
                seed=42,
                val_cer=0.11,
                val_wer=0.22,
                test_cer=0.11,
                test_wer=0.21,
                test_em=0.80,
            )
            run_dirs.append(official_dir)

            payload, md_text = compare_runs.compare_runs(run_dirs, group_seeds=True)
            self.assertIn("seed_groups", payload)
            self.assertEqual(len(payload["seed_groups"]), 2)

            grp_base = next(
                g
                for g in payload["seed_groups"]
                if g["group_name"] == "baseline_bigru_receipt_disjoint"
            )
            self.assertEqual(grp_base["seeds"], [42, 123, 777])
            self.assertEqual(grp_base["num_seeds"], 3)
            self.assertAlmostEqual(
                grp_base["test_cer"]["mean"], statistics.mean([0.15, 0.17, 0.16]), places=6
            )
            self.assertAlmostEqual(
                grp_base["test_cer"]["std"], statistics.stdev([0.15, 0.17, 0.16]), places=6
            )
            self.assertAlmostEqual(
                grp_base["test_exact_match"]["mean"], statistics.mean([0.72, 0.70, 0.71]), places=6
            )

            self.assertIn("## Multi-Seed Summary (Mean ± Std)", md_text)
            self.assertIn("16.00% ± 1.00%", md_text)
            self.assertIn("13.00% ± 1.00%", md_text)

            self.assertIn("## Per-Subset CER Breakdown", md_text)
            self.assertIn("split_from_multiline", md_text)
            self.assertIn("digits_only", md_text)

            payload_no_grp, md_no_grp = compare_runs.compare_runs(run_dirs, group_seeds=False)
            self.assertNotIn("seed_groups", payload_no_grp)
            self.assertNotIn("## Multi-Seed Summary", md_no_grp)


class TestRound2ColabNotebooks(unittest.TestCase):
    @staticmethod
    def _load_and_check_ast(path: Path) -> str:
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        sources: list[str] = []
        for cell in nb["cells"]:
            src = (
                "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            )
            sources.append(src)
            if cell["cell_type"] == "code":
                cleaned = "\n".join(
                    "" if line.lstrip().startswith(("!", "%")) else line
                    for line in src.splitlines()
                )
                ast.parse(cleaned)
        return "\n".join(sources)

    def test_train_colab_multiseed_and_official(self) -> None:
        combined = self._load_and_check_ast(TRAIN_NOTEBOOK)
        self.assertIn("SEEDS = [42, 123, 777]", combined)
        self.assertIn("RUN_OFFICIAL_SPLIT = True", combined)
        self.assertIn("--split-multiline", combined)
        self.assertIn("--seed", combined)
        self.assertIn("scripts/prepare_splits.py", combined)
        self.assertIn("scripts/train.py", combined)

    def test_eval_colab_multiseed_and_official(self) -> None:
        combined = self._load_and_check_ast(EVAL_NOTEBOOK)
        self.assertIn("SEEDS = [42, 123, 777]", combined)
        self.assertIn("RUN_OFFICIAL_SPLIT = True", combined)
        self.assertIn("--group-seeds", combined)
        self.assertIn("scripts/evaluate.py", combined)
        self.assertIn("scripts/compare_runs.py", combined)


if __name__ == "__main__":
    unittest.main()
