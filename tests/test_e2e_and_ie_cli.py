"""Tests for scripts/predict_receipt.py, scripts/eval_ie.py, and notebooks/ie_and_e2e_colab.ipynb."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from scripts import eval_ie, predict_receipt
from src.inference import ProjectionTextDetector, RecognizedLine, TextDetector
from src.parsing import RuleBasedReceiptParser

REPO_ROOT = Path(__file__).resolve().parent.parent
PREDICT_SCRIPT = REPO_ROOT / "scripts" / "predict_receipt.py"
EVAL_IE_SCRIPT = REPO_ROOT / "scripts" / "eval_ie.py"
IE_E2E_NOTEBOOK = REPO_ROOT / "notebooks" / "ie_and_e2e_colab.ipynb"
KORIE_IE_TEST_FILE_ID = "107ckPQ59gda7172Ls_iiEg5JomWhLtVA"


class _StubOCRPredictor:
    """CPU-only stub mimicking ReceiptOCRPredictor.predict_receipt without torch."""

    def __init__(self, fake_lines: list[str]) -> None:
        self._fake_lines = fake_lines

    def predict_receipt(
        self,
        image: Image.Image,
        detector: TextDetector | None = None,
        decode_strategy: str = "greedy",
        beam_width: int = 5,
        box_padding: int = 2,
    ) -> list[RecognizedLine]:
        boxes = detector.detect(image) if detector is not None else []
        results: list[RecognizedLine] = []
        for idx, text in enumerate(self._fake_lines):
            box = boxes[idx] if idx < len(boxes) else None
            results.append(RecognizedLine(text=text, box=box, confidence=0.95))
        return results


def _make_synthetic_receipt_image(path: Path) -> None:
    img = Image.new("RGB", (320, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in (20, 60, 100, 140):
        draw.rectangle((30, y, 290, y + 18), fill=(20, 20, 20))
    img.save(path)


def _write_synthetic_ie_dataset(ie_dir: Path) -> None:
    ie_dir.mkdir(parents=True, exist_ok=True)
    sample_1 = {
        "id": "korie_ie_001",
        "lines": [
            "스타벅스 강남점",
            "2024-05-12 14:30",
            "아메리카노 2 4,500 9,000",
            "부가세 818원",
            "합계 9,000원",
        ],
        "MerchantName": "스타벅스 강남점",
        "TransactionDate": "2024-05-12",
        "TransactionTime": "14:30",
        "TotalTax": "818",
        "Total": "9000",
        "items": [
            {
                "Item": "아메리카노",
                "Quantity": 2,
                "Price": 4500,
                "TotalPrice": 9000,
            }
        ],
    }
    sample_2 = {
        "id": "korie_ie_002",
        "lines": [
            "CAFE BARCELONA",
            "2024-06-01 09:15",
            "2 x Croissant 2.50 5.00",
            "SUBTOTAL 4.55",
            "IVA 0.45",
            "TOTAL 5.00 EUR",
        ],
        "MerchantName": "CAFE BARCELONA",
        "TransactionDate": "2024-06-01",
        "TransactionTime": "09:15",
        "Subtotal": "4.55",
        "TotalTax": "0.45",
        "Total": "5.00",
        "items": [
            {
                "Description": "Croissant",
                "Quantity": 2,
                "Price": 2.50,
                "TotalPrice": 5.00,
            }
        ],
    }
    (ie_dir / "sample_001.json").write_text(
        json.dumps(sample_1, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ie_dir / "sample_002.json").write_text(
        json.dumps(sample_2, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class TestPredictReceiptCLI(unittest.TestCase):
    """Tests for scripts/predict_receipt.py."""

    def test_cli_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PREDICT_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--image",
            "--checkpoint",
            "--config",
            "--vocab-path",
            "--detector",
            "--parser",
            "--decode-strategy",
            "--beam-width",
            "--device",
            "--json-out",
        ):
            self.assertIn(flag, proc.stdout)

    def test_run_predict_receipt_with_stub_predictor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "receipt.png"
            _make_synthetic_receipt_image(img_path)

            stub_predictor = _StubOCRPredictor(
                [
                    "스타벅스 강남점",
                    "2024-05-12 14:30",
                    "아메리카노 2 4,500 9,000",
                    "합계 9,000원",
                ]
            )
            result = predict_receipt.run_predict_receipt(
                image_path=img_path,
                detector_backend="projection",
                parser_name="rule_based",
                decode_strategy="beam_search",
                beam_width=5,
                detector=ProjectionTextDetector(),
                predictor=stub_predictor,  # type: ignore[arg-type]
                receipt_parser=RuleBasedReceiptParser(),
            )
            self.assertEqual(result["detector"], "ProjectionTextDetector")
            self.assertEqual(result["parser"], "rule_based")
            self.assertEqual(result["decode_strategy"], "beam_search")
            self.assertEqual(result["beam_width"], 5)
            self.assertEqual(result["num_boxes"], 4)
            self.assertEqual(len(result["lines"]), 4)
            self.assertIsNotNone(result["lines"][0]["box"])
            self.assertEqual(result["parsed_receipt"]["merchant_name"], "스타벅스 강남점")
            self.assertAlmostEqual(result["parsed_receipt"]["total"], 9000.0, places=2)


class TestEvalIECLI(unittest.TestCase):
    """Tests for scripts/eval_ie.py."""

    def test_cli_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(EVAL_IE_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--ie-dir",
            "--parser",
            "--model-id",
            "--no-4bit",
            "--max-samples",
            "--json-out",
            "--markdown-out",
        ):
            self.assertIn(flag, proc.stdout)

    def test_rule_based_cli_execution_on_synthetic_ie_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ie_dir = tmp_path / "ie_annotations"
            _write_synthetic_ie_dataset(ie_dir)
            json_out = tmp_path / "out" / "ie_metrics.json"
            md_out = tmp_path / "out" / "ie_metrics.md"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(EVAL_IE_SCRIPT),
                    "--ie-dir",
                    str(ie_dir),
                    "--parser",
                    "rule_based",
                    "--json-out",
                    str(json_out),
                    "--markdown-out",
                    str(md_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["num_samples"], 2)
            self.assertEqual(payload["parser_choice"], "rule_based")
            self.assertEqual(len(payload["results"]), 1)
            row = payload["results"][0]
            self.assertEqual(row["parser_name"], "rule_based")
            self.assertEqual(row["num_samples"], 2)
            self.assertGreater(row["overall_f1"], 0.0)
            self.assertIn("korie_published_baseline", payload)
            self.assertAlmostEqual(
                payload["korie_published_baseline"]["overall_f1"],
                0.25,
                places=4,
            )

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("rule_based", md_text)
            self.assertIn("Qwen2.5-3B-Instruct", md_text)
            self.assertIn("25.0%", md_text)
            self.assertIn("## Per-Field F1 Breakdown", md_text)

    def test_max_samples_caps_evaluated_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ie_dir = Path(tmp) / "ie_annotations"
            _write_synthetic_ie_dataset(ie_dir)
            payload, _ = eval_ie.evaluate_ie(
                ie_dir=ie_dir,
                parser_choice="rule_based",
                max_samples=1,
            )
            self.assertEqual(payload["num_samples"], 1)
            self.assertEqual(payload["results"][0]["num_samples"], 1)


class TestIEAndE2EColabNotebook(unittest.TestCase):
    """Validation tests for notebooks/ie_and_e2e_colab.ipynb."""

    @staticmethod
    def _strip_notebook_magics(source: str) -> str:
        cleaned: list[str] = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("!") or stripped.startswith("%"):
                cleaned.append("")
            else:
                cleaned.append(line)
        return "\n".join(cleaned)

    def test_notebook_valid_nbformat4_ast_and_references(self) -> None:
        self.assertTrue(IE_E2E_NOTEBOOK.is_file(), msg=f"Notebook missing: {IE_E2E_NOTEBOOK}")
        nb = json.loads(IE_E2E_NOTEBOOK.read_text(encoding="utf-8"))
        self.assertIsInstance(nb, dict)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("nbformat_minor"), int)
        self.assertIsInstance(nb.get("metadata"), dict)

        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreater(len(cells), 0)

        all_sources: list[str] = []
        code_cell_count = 0
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), ("code", "markdown"))
            raw_source = cell.get("source")
            source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source or "")
            self.assertTrue(source.strip(), msg=f"Cell #{idx} has empty source.")
            all_sources.append(source)

            if cell["cell_type"] == "code":
                code_cell_count += 1
                py_code = self._strip_notebook_magics(source)
                try:
                    ast.parse(py_code)
                except SyntaxError as exc:
                    self.fail(f"{IE_E2E_NOTEBOOK.name} code cell #{idx} failed ast.parse: {exc}")

        self.assertGreater(code_cell_count, 0)
        combined = "\n".join(all_sources)

        # Required references & exact KORIE IE Test Google Drive file ID.
        self.assertIn(KORIE_IE_TEST_FILE_ID, combined)
        for ref in (
            "requirements.txt",
            "scripts/eval_ie.py",
            "scripts/predict_receipt.py",
            "configs/transformer.yaml",
            "data/korie/Samples/IMG00632.png",
        ):
            self.assertIn(ref, combined, msg=f"Notebook missing reference to {ref}")
            self.assertTrue(
                (REPO_ROOT / ref).exists(),
                msg=f"Referenced repo file does not exist: {ref}",
            )

        # Verify every scripts/*.py and configs/*.yaml mentioned in the notebook exists.
        for match in re.findall(r"(?:scripts/[A-Za-z0-9_]+\.py|configs/[A-Za-z0-9_]+\.yaml)", combined):
            self.assertTrue(
                (REPO_ROOT / match).is_file(),
                msg=f"{IE_E2E_NOTEBOOK.name} references non-existent file: {match}",
            )

        # Verify CLI flags used in the notebook are accepted by build_parser().
        ie_args = eval_ie.build_parser().parse_args(
            [
                "--ie-dir",
                "ie_test",
                "--parser",
                "both",
                "--model-id",
                "Qwen/Qwen2.5-3B-Instruct",
                "--json-out",
                "out.json",
                "--markdown-out",
                "out.md",
            ]
        )
        self.assertEqual(ie_args.parser, "both")

        pred_args = predict_receipt.build_parser().parse_args(
            [
                "--image",
                "data/korie/Samples/IMG00632.png",
                "--checkpoint",
                "best.pt",
                "--config",
                "configs/transformer.yaml",
                "--detector",
                "auto",
                "--parser",
                "qwen",
                "--decode-strategy",
                "beam_search",
                "--beam-width",
                "5",
                "--device",
                "auto",
                "--json-out",
                "pred.json",
            ]
        )
        self.assertEqual(pred_args.decode_strategy, "beam_search")
        self.assertEqual(pred_args.beam_width, 5)


if __name__ == "__main__":
    unittest.main()
