"""Tests for the base FairShare project scaffold."""

from __future__ import annotations

import importlib
import pathlib
import tomllib
import unittest

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestProjectScaffold(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        required_paths = [
            ".gitignore",
            "pyproject.toml",
            "requirements.txt",
            "configs/base.yaml",
            "src/__init__.py",
            "src/models/__init__.py",
            "src/engine/__init__.py",
            "src/evaluation/__init__.py",
            "src/parsing/__init__.py",
            "src/app/__init__.py",
        ]
        for rel_path in required_paths:
            with self.subTest(path=rel_path):
                self.assertTrue(
                    (REPO_ROOT / rel_path).is_file(),
                    f"Missing required scaffold file: {rel_path}",
                )

    def test_pyproject_metadata_and_dependencies(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        with pyproject_path.open("rb") as f:
            data = tomllib.load(f)

        project = data["project"]
        self.assertEqual(project["requires-python"], ">=3.10")

        deps = "\n".join(project["dependencies"]).lower()
        dev_deps = "\n".join(project.get("optional-dependencies", {}).get("dev", [])).lower()
        all_deps = f"{deps}\n{dev_deps}"

        for pkg in [
            "torch",
            "torchvision",
            "pyyaml",
            "pillow",
            "jiwer",
            "editdistance",
            "streamlit",
            "pytest",
        ]:
            with self.subTest(package=pkg):
                self.assertIn(pkg, all_deps)

    def test_requirements_txt_contains_core_packages(self) -> None:
        req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for pkg in [
            "torch",
            "torchvision",
            "pyyaml",
            "pillow",
            "jiwer",
            "editdistance",
            "streamlit",
            "pytest",
        ]:
            with self.subTest(package=pkg):
                self.assertIn(pkg, req_text)

    def test_base_config_valid_and_complete(self) -> None:
        config_path = REPO_ROOT / "configs/base.yaml"
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.assertIsInstance(cfg, dict)
        for section in ["project", "paths", "data", "model", "training", "evaluation"]:
            with self.subTest(section=section):
                self.assertIn(section, cfg)

        self.assertEqual(cfg["model"]["backbone"], "resnet18")
        self.assertIn(cfg["model"]["sequence_head"], {"bigru", "transformer"})
        self.assertEqual(cfg["model"]["ctc_blank_id"], 0)
        self.assertIn("/content/drive", cfg["paths"]["data_dir"])
        self.assertEqual(cfg["data"]["unicode_normalization"], "NFC")
        self.assertIn("cer", cfg["evaluation"]["metrics"])
        self.assertIn("wer", cfg["evaluation"]["metrics"])

    def test_packages_importable(self) -> None:
        packages = [
            "src",
            "src.models",
            "src.engine",
            "src.evaluation",
            "src.parsing",
            "src.app",
        ]
        for pkg in packages:
            with self.subTest(package=pkg):
                mod = importlib.import_module(pkg)
                self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
