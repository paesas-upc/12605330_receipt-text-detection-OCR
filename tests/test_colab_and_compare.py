"""Tests for scripts/compare_runs.py and Colab notebooks (train_colab.ipynb, eval_colab.ipynb)."""

from __future__ import annotations

import ast
import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import compare_runs

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
TRAIN_NOTEBOOK = NOTEBOOKS_DIR / "train_colab.ipynb"
EVAL_NOTEBOOK = NOTEBOOKS_DIR / "eval_colab.ipynb"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_metrics_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _create_synthetic_run(
    run_dir: Path,
    *,
    sequence_head: str,
    split_mode: str = "receipt_disjoint",
    params_total: int = 12_345_678,
    train_time_sec: float = 365.5,
    best_val_cer: float = 0.1425,
    best_val_wer: float = 0.2850,
    test_cer: float = 0.1510,
    test_wer: float = 0.3020,
    test_exact_match: float = 0.6400,
    predictions: list[dict[str, str]] | None = None,
    include_run_summary: bool = True,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    history = [
        {
            "epoch": 1,
            "train_loss": 2.4,
            "val_loss": 2.1,
            "val_cer": best_val_cer + 0.08,
            "val_wer": best_val_wer + 0.10,
            "epoch_time_sec": 120.0,
        },
        {
            "epoch": 2,
            "train_loss": 1.3,
            "val_loss": 1.2,
            "val_cer": best_val_cer,
            "val_wer": best_val_wer,
            "epoch_time_sec": 125.0,
        },
    ]
    _write_metrics_csv(logs_dir / "metrics.csv", history)
    _write_json(logs_dir / "metrics.json", history)

    if include_run_summary:
        _write_json(
            logs_dir / "run_summary.json",
            {
                "epochs_completed": 2,
                "model_params": {
                    "total": params_total,
                    "trainable": params_total,
                    "frozen": 0,
                },
                "total_training_time_sec": train_time_sec,
                "best_epoch": 2,
                "best_val_cer": best_val_cer,
                "best_val_wer": best_val_wer,
                "config": {
                    "data": {"split_mode": split_mode},
                    "model": {
                        "backbone": "resnet18",
                        "sequence_head": sequence_head,
                    },
                },
            },
        )
    else:
        (run_dir / "config.yaml").write_text(
            f"data:\n  split_mode: {split_mode}\nmodel:\n  backbone: resnet18\n  sequence_head: {sequence_head}\n",
            encoding="utf-8",
        )

    _write_json(
        run_dir / "eval_test_metrics.json",
        {
            "split": "test",
            "decode_strategy": "greedy",
            "cer": test_cer,
            "wer": test_wer,
            "exact_match": test_exact_match,
            "num_samples": 100,
        },
    )

    if predictions is not None:
        _write_json(run_dir / "eval_test_greedy_predictions.json", predictions)


class TestCompareRuns(unittest.TestCase):
    """Tests for scripts/compare_runs.py."""

    def test_cli_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "compare_runs.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--runs",
            "--runs-dir",
            "--eval-file",
            "--include-korie-baselines",
            "--top-errors",
            "--markdown-out",
            "--json-out",
        ):
            self.assertIn(flag, proc.stdout)

    def test_compare_runs_markdown_json_baselines_and_top_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_a = tmp_path / "baseline_bigru_receipt_disjoint"
            run_b = tmp_path / "proposed_transformer_receipt_disjoint"

            preds_a = [
                {
                    "receipt_id": "r001",
                    "image_path": "img1.jpg",
                    "reference": "합계 10,000원",
                    "prediction": "합계 10,000원",  # exact match -> CER 0.0 (excluded)
                },
                {
                    "receipt_id": "r002",
                    "image_path": "img2.jpg",
                    "reference": "아메리카노",
                    "prediction": "아메리카",  # 1/5 = 0.2
                },
                {
                    "receipt_id": "r003",
                    "image_path": "img3.jpg",
                    "reference": "카드결제",
                    "prediction": "XXXX",  # 4/4 = 1.0 (worst)
                },
                {
                    "receipt_id": "r004",
                    "image_path": "img4.jpg",
                    "reference": "영수증번호",
                    "prediction": "영수XX",  # 3/5 = 0.6 (2nd worst)
                },
            ]

            _create_synthetic_run(
                run_a,
                sequence_head="bigru",
                split_mode="receipt_disjoint",
                params_total=13_500_000,
                train_time_sec=754.0,
                best_val_cer=0.1425,
                best_val_wer=0.2850,
                test_cer=0.1510,
                test_wer=0.3020,
                test_exact_match=0.6400,
                predictions=preds_a,
            )
            _create_synthetic_run(
                run_b,
                sequence_head="transformer",
                split_mode="receipt_disjoint",
                params_total=12_800_000,
                train_time_sec=680.0,
                best_val_cer=0.1210,
                best_val_wer=0.2410,
                test_cer=0.1305,
                test_wer=0.2610,
                test_exact_match=0.6950,
                predictions=None,
                include_run_summary=False,  # exercises metrics.csv/json + config.yaml fallback
            )

            md_out = tmp_path / "out" / "comparison.md"
            json_out = tmp_path / "out" / "comparison.json"

            rc = compare_runs.main(
                [
                    "--runs",
                    str(run_a),
                    str(run_b),
                    "--include-korie-baselines",
                    "--top-errors",
                    "2",
                    "--markdown-out",
                    str(md_out),
                    "--json-out",
                    str(json_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(md_out.is_file())
            self.assertTrue(json_out.is_file())

            md_text = md_out.read_text(encoding="utf-8")
            # Table headers & run rows
            self.assertIn("| Run | Model Head | Split Mode | Params | Train Time | Best Val CER | Best Val WER | Test CER | Test WER | Exact Match |", md_text)
            self.assertIn("baseline_bigru_receipt_disjoint", md_text)
            self.assertIn("proposed_transformer_receipt_disjoint", md_text)
            self.assertIn("bigru", md_text)
            self.assertIn("transformer", md_text)
            self.assertIn("13.50M", md_text)
            self.assertIn("15.10%", md_text)
            self.assertIn("64.00%", md_text)

            # KORIE published baselines and comparability footnote
            self.assertIn("PaddleOCR", md_text)
            self.assertIn("15.84%", md_text)
            self.assertIn("26.73%", md_text)
            self.assertIn("Attention-BiGRU", md_text)
            self.assertIn("22.69%", md_text)
            self.assertIn("44.47%", md_text)
            self.assertIn("official crop-level split", md_text)
            self.assertIn("receipt_disjoint", md_text)

            # JSON summary matches eval_colab.ipynb expectations
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertIn("runs", payload)
            self.assertEqual(len(payload["runs"]), 2)
            self.assertIn("korie_baselines", payload)
            self.assertIn("comparability_footnote", payload)

            rec_a, rec_b = payload["runs"]
            self.assertEqual(rec_a["run_name"], "baseline_bigru_receipt_disjoint")
            self.assertEqual(rec_a["model_head"], "bigru")
            self.assertEqual(rec_a["params_total"], 13_500_000)
            self.assertAlmostEqual(rec_a["test_cer"], 0.1510, places=5)

            # Top-K error extraction: top 2 sorted descending by CER, exact match excluded
            top_errs = rec_a["top_errors"]
            self.assertEqual(len(top_errs), 2)
            self.assertEqual(top_errs[0]["receipt_id"], "r003")
            self.assertAlmostEqual(top_errs[0]["cer"], 1.0, places=5)
            self.assertEqual(top_errs[1]["receipt_id"], "r004")
            self.assertAlmostEqual(top_errs[1]["cer"], 0.6, places=5)
            for err in top_errs:
                for key in ("cer", "reference", "prediction", "receipt_id"):
                    self.assertIn(key, err)

            # Fallback run_b inferred best_val_cer/wer and train_time_sec from metrics history
            self.assertEqual(rec_b["model_head"], "transformer")
            self.assertAlmostEqual(rec_b["best_val_cer"], 0.1210, places=5)
            self.assertAlmostEqual(rec_b["train_time_sec"], 245.0, places=4)
            self.assertEqual(rec_b["top_errors"], [])

    def test_runs_dir_discovery_and_top_errors_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            _create_synthetic_run(parent / "run_01", sequence_head="bigru")
            _create_synthetic_run(parent / "run_02", sequence_head="transformer")
            (parent / "not_a_run").mkdir()

            discovered = compare_runs.discover_run_dirs(runs_dir=parent)
            self.assertEqual([p.name for p in discovered], ["run_01", "run_02"])

            payload, md_text = compare_runs.compare_runs(
                discovered,
                include_korie_baselines=False,
                top_errors=0,
            )
            self.assertNotIn("korie_baselines", payload)
            self.assertNotIn("PaddleOCR", md_text)
            for run in payload["runs"]:
                self.assertEqual(run["top_errors"], [])


class TestColabNotebooks(unittest.TestCase):
    """Validation tests for notebooks/train_colab.ipynb and notebooks/eval_colab.ipynb."""

    def _load_notebook(self, path: Path) -> dict:
        self.assertTrue(path.is_file(), msg=f"Notebook missing: {path}")
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(nb, dict)
        return nb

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

    def _validate_notebook_structure_and_ast(self, path: Path) -> tuple[dict, str]:
        nb = self._load_notebook(path)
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
            if isinstance(raw_source, list):
                source = "".join(raw_source)
            else:
                source = str(raw_source or "")
            self.assertTrue(
                source.strip(),
                msg=f"{path.name} cell #{idx} has empty source.",
            )
            all_sources.append(source)

            if cell["cell_type"] == "code":
                code_cell_count += 1
                py_code = self._strip_notebook_magics(source)
                try:
                    ast.parse(py_code)
                except SyntaxError as exc:
                    self.fail(f"{path.name} code cell #{idx} failed ast.parse: {exc}")

        self.assertGreater(code_cell_count, 0)
        return nb, "\n".join(all_sources)

    def test_train_colab_notebook_valid_and_references_exist(self) -> None:
        _, combined = self._validate_notebook_structure_and_ast(TRAIN_NOTEBOOK)

        expected_refs = (
            "requirements.txt",
            "scripts/inspect_korie.py",
            "scripts/prepare_splits.py",
            "scripts/train.py",
            "configs/base.yaml",
            "configs/transformer.yaml",
        )
        for ref in expected_refs:
            self.assertIn(ref, combined, msg=f"{TRAIN_NOTEBOOK.name} missing reference to {ref}")
            self.assertTrue(
                (REPO_ROOT / ref).is_file(),
                msg=f"Referenced repo file does not exist: {ref}",
            )

        # Verify every scripts/*.py and configs/*.yaml mentioned in the notebook exists in repo.
        for match in re.findall(r"(?:scripts/[A-Za-z0-9_]+\.py|configs/[A-Za-z0-9_]+\.yaml)", combined):
            self.assertTrue(
                (REPO_ROOT / match).is_file(),
                msg=f"{TRAIN_NOTEBOOK.name} references non-existent file: {match}",
            )

    def test_eval_colab_notebook_valid_and_references_exist(self) -> None:
        _, combined = self._validate_notebook_structure_and_ast(EVAL_NOTEBOOK)

        expected_refs = (
            "requirements.txt",
            "scripts/evaluate.py",
            "scripts/compare_runs.py",
            "configs/base.yaml",
            "configs/transformer.yaml",
        )
        for ref in expected_refs:
            self.assertIn(ref, combined, msg=f"{EVAL_NOTEBOOK.name} missing reference to {ref}")
            self.assertTrue(
                (REPO_ROOT / ref).is_file(),
                msg=f"Referenced repo file does not exist: {ref}",
            )

        for match in re.findall(r"(?:scripts/[A-Za-z0-9_]+\.py|configs/[A-Za-z0-9_]+\.yaml)", combined):
            self.assertTrue(
                (REPO_ROOT / match).is_file(),
                msg=f"{EVAL_NOTEBOOK.name} references non-existent file: {match}",
            )

        # Verify compare_runs.py flags used in eval_colab.ipynb are accepted by build_parser().
        parser = compare_runs.build_parser()
        parsed = parser.parse_args(
            [
                "--runs",
                "run_a",
                "run_b",
                "--include-korie-baselines",
                "--top-errors",
                "10",
                "--markdown-out",
                "out.md",
                "--json-out",
                "out.json",
            ]
        )
        self.assertTrue(parsed.include_korie_baselines)
        self.assertEqual(parsed.top_errors, 10)


if __name__ == "__main__":
    unittest.main()
