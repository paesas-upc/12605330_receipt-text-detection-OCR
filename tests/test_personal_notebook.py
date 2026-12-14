"""Validation tests for notebooks/personal_finetune_colab.ipynb."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

from scripts import auto_label_receipts, finetune_personal, predict_receipt, review_labels

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "personal_finetune_colab.ipynb"
FULL_PIPELINE_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "full_pipeline_analysis_colab.ipynb"


class TestPersonalFinetuneNotebook(unittest.TestCase):
    """Validate nbformat 4 structure, Python AST, references, and CLI flag alignment."""

    def _load_notebook(self) -> dict:
        self.assertTrue(NOTEBOOK_PATH.is_file(), msg=f"Notebook missing: {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(nb, dict)
        return nb

    @staticmethod
    def _cell_source(cell: dict) -> str:
        raw_source = cell.get("source")
        if isinstance(raw_source, list):
            return "".join(raw_source)
        return str(raw_source or "")

    @staticmethod
    def _strip_notebook_magics(source: str) -> str:
        cleaned_lines: list[str] = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("!") or stripped.startswith("%"):
                cleaned_lines.append("")
            else:
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    def test_nbformat4_structure_nonempty_cells_and_clean_ast(self) -> None:
        nb = self._load_notebook()
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("nbformat_minor"), int)
        self.assertIsInstance(nb.get("metadata"), dict)

        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreater(len(cells), 0)

        code_cell_count = 0
        markdown_cell_count = 0
        for idx, cell in enumerate(cells):
            cell_type = cell.get("cell_type")
            self.assertIn(cell_type, ("code", "markdown"), msg=f"Cell #{idx} invalid cell_type: {cell_type}")

            source = self._cell_source(cell)
            self.assertTrue(source.strip(), msg=f"{NOTEBOOK_PATH.name} cell #{idx} has empty source.")

            if cell_type == "markdown":
                markdown_cell_count += 1
            elif cell_type == "code":
                code_cell_count += 1
                py_code = self._strip_notebook_magics(source)
                try:
                    ast.parse(py_code)
                except SyntaxError as exc:
                    self.fail(f"{NOTEBOOK_PATH.name} code cell #{idx} failed ast.parse: {exc}")

        self.assertGreater(code_cell_count, 0)
        self.assertGreater(markdown_cell_count, 0)

    def test_referenced_scripts_and_configs_exist(self) -> None:
        nb = self._load_notebook()
        combined = "\n".join(self._cell_source(cell) for cell in nb["cells"])

        required_refs = (
            "requirements.txt",
            "scripts/auto_label_receipts.py",
            "scripts/review_labels.py",
            "scripts/finetune_personal.py",
            "configs/personal_finetune.yaml",
        )
        for ref in required_refs:
            self.assertIn(ref, combined, msg=f"{NOTEBOOK_PATH.name} missing reference to {ref}")
            self.assertTrue(
                (REPO_ROOT / ref).is_file(),
                msg=f"Referenced repo file does not exist: {ref}",
            )

        # Verify every scripts/*.py and configs/*.yaml mentioned anywhere in the notebook exists.
        discovered_refs = set(
            re.findall(r"(?:scripts/[A-Za-z0-9_]+\.py|configs/[A-Za-z0-9_]+\.yaml)", combined)
        )
        self.assertTrue(discovered_refs, msg="Expected script/config references in notebook.")
        for match in sorted(discovered_refs):
            self.assertTrue(
                (REPO_ROOT / match).is_file(),
                msg=f"{NOTEBOOK_PATH.name} references non-existent file: {match}",
            )

    def test_two_phase_workflow_and_cli_flags_match_scripts(self) -> None:
        nb = self._load_notebook()
        combined = "\n".join(self._cell_source(cell) for cell in nb["cells"])

        # Key notebook workflow sections, Drive paths, and artifacts.
        for expected_snippet in (
            "Phase 1",
            "Phase 2",
            "easyocr",
            "/content/drive/MyDrive/fairshare",
            "personal_raw",
            "personal_crops",
            "personal_crops_draft.zip",
            "draft_manifest.json",
            "personal_comparison.md",
            "digits_only",
            "latin_or_mixed",
        ):
            self.assertIn(
                expected_snippet,
                combined,
                msg=f"{NOTEBOOK_PATH.name} missing expected content: {expected_snippet}",
            )

        # Phase 3 belongs in full_pipeline_analysis_colab.ipynb, not personal_finetune_colab.ipynb.
        self.assertNotIn("Phase 3", combined)
        self.assertNotIn("scripts/predict_receipt.py", combined)

        # Verify CLI flags used in the notebook parse cleanly against each script's argparse parser.
        auto_args = auto_label_receipts.build_parser().parse_args(
            [
                "--input-dir",
                "/content/drive/MyDrive/fairshare/data/personal_raw",
                "--output-dir",
                "/content/drive/MyDrive/fairshare/data/personal_crops",
                "--languages",
                "de",
                "en",
                "--backend",
                "auto",
                "--min-confidence",
                "0.20",
                "--min-height",
                "10",
                "--padding",
                "2",
                "--gpu",
            ]
        )
        self.assertEqual(auto_args.languages, ["de", "en"])
        self.assertTrue(auto_args.gpu)

        review_args = review_labels.build_parser().parse_args(
            [
                "--crops-dir",
                "data/personal_crops",
            ]
        )
        self.assertEqual(review_args.crops_dir, Path("data/personal_crops"))

        ft_args = finetune_personal.build_parser().parse_args(
            [
                "--crops-dir",
                "/content/drive/MyDrive/fairshare/data/personal_crops",
                "--base-checkpoint",
                "/content/drive/MyDrive/fairshare/runs/proposed_transformer/checkpoints/best.pt",
                "--base-vocab",
                "/content/drive/MyDrive/fairshare/data/korie/manifests/receipt_disjoint_vocab.json",
                "--config",
                "configs/personal_finetune.yaml",
                "--output-dir",
                "/content/drive/MyDrive/fairshare/runs/personal_finetune",
                "--train-receipts",
                "15",
                "--val-receipts",
                "3",
                "--test-receipts",
                "6",
                "--seed",
                "42",
                "--epochs",
                "30",
                "--batch-size",
                "16",
                "--decode-strategy",
                "greedy",
                "--beam-width",
                "5",
                "--device",
                "auto",
            ]
        )
        self.assertEqual(ft_args.train_receipts, 15)
        self.assertEqual(ft_args.val_receipts, 3)
        self.assertEqual(ft_args.test_receipts, 6)
        self.assertEqual(ft_args.config, Path("configs/personal_finetune.yaml"))


class TestFullPipelineAnalysisNotebook(unittest.TestCase):
    """Validate notebooks/full_pipeline_analysis_colab.ipynb structure, AST, and script flags."""

    def test_valid_nbformat4_ast_references_and_cli_flags(self) -> None:
        self.assertTrue(
            FULL_PIPELINE_NOTEBOOK_PATH.is_file(),
            msg=f"Notebook missing: {FULL_PIPELINE_NOTEBOOK_PATH}",
        )
        nb = json.loads(FULL_PIPELINE_NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreater(len(cells), 0)

        code_count = 0
        combined_parts: list[str] = []
        for idx, cell in enumerate(cells):
            source = TestPersonalFinetuneNotebook._cell_source(cell)
            self.assertTrue(source.strip(), msg=f"Cell #{idx} is empty.")
            combined_parts.append(source)
            if cell.get("cell_type") == "code":
                code_count += 1
                py_code = TestPersonalFinetuneNotebook._strip_notebook_magics(source)
                ast.parse(py_code)

        self.assertGreater(code_count, 0)
        combined = "\n".join(combined_parts)
        for ref in (
            "requirements.txt",
            "scripts/predict_receipt.py",
            "configs/base.yaml",
            "configs/transformer.yaml",
            "configs/personal_finetune.yaml",
        ):
            self.assertIn(ref, combined)
            self.assertTrue((REPO_ROOT / ref).is_file(), msg=f"Missing {ref}")

        for expected in (
            "korie_baseline_bigru",
            "korie_proposed_transformer",
            "finetuned_personal_transformer",
            "merged_rows",
            "Experiment A",
            "Experiment B",
            "Experiment C",
            "KORIE_RECEIPT",
            "PERSONAL_TEST_RECEIPT",
        ):
            self.assertIn(expected, combined)

        pred_args = predict_receipt.build_parser().parse_args(
            [
                "--image",
                "/tmp/receipt.jpg",
                "--checkpoint",
                "/tmp/best.pt",
                "--config",
                "configs/personal_finetune.yaml",
                "--vocab-path",
                "/tmp/personal_vocab.json",
                "--detector",
                "easyocr",
                "--parser",
                "rule_based",
                "--decode-strategy",
                "greedy",
                "--beam-width",
                "5",
                "--device",
                "auto",
                "--json-out",
                "/tmp/out.json",
            ]
        )
        self.assertEqual(pred_args.detector, "easyocr")
        self.assertEqual(pred_args.parser, "rule_based")


if __name__ == "__main__":
    unittest.main()
