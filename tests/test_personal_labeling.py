"""Tests for scripts/auto_label_receipts.py and scripts/review_labels.py."""

from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from scripts import auto_label_receipts, review_labels

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTO_LABEL_SCRIPT = REPO_ROOT / "scripts" / "auto_label_receipts.py"
REVIEW_LABELS_SCRIPT = REPO_ROOT / "scripts" / "review_labels.py"

# EXIF Orientation tag ID (0x0112)
_EXIF_ORIENTATION_TAG = 274


def _make_upright_receipt_image(
    width: int = 300,
    height: int = 440,
    line_ys: tuple[int, ...] = (60, 170, 290),
    line_height: int = 24,
) -> Image.Image:
    """Create a synthetic upright receipt image with crisp horizontal text bars."""
    img = Image.new("RGB", (width, height), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)
    for y in line_ys:
        draw.rectangle((35, y, width - 35, y + line_height), fill=(18, 18, 18))
    return img


def _save_exif_rotated_receipt(path: Path) -> tuple[int, int]:
    """Save a synthetic receipt rotated 90 deg CCW with EXIF Orientation=6 (Rotate 90 CW).

    When loaded without EXIF transposition the image is landscape (440x300) with vertical
    bars; after PIL.ImageOps.exif_transpose it is restored to portrait (300x440) with
    horizontal bars.
    """
    upright = _make_upright_receipt_image(width=300, height=440)
    # Rotate 90 degrees CCW so stored raw pixels need a 90 deg CW turn (EXIF value 6).
    stored_rotated = upright.transpose(Image.Transpose.ROTATE_90)
    exif = stored_rotated.getexif()
    exif[_EXIF_ORIENTATION_TAG] = 6
    stored_rotated.save(path, format="JPEG", quality=95, exif=exif.tobytes())
    return upright.size


class _StubEasyOCRReader:
    """Lightweight stub mimicking easyocr.Reader.readtext without installing easyocr/torch."""

    def __init__(self, fake_detections: list[tuple[list[list[float]], str, float]]) -> None:
        self._fake_detections = fake_detections

    def readtext(
        self,
        image_array: object,
        detail: int = 1,
        paragraph: bool = False,
    ) -> list[tuple[list[list[float]], str, float]]:
        del image_array, detail, paragraph
        return list(self._fake_detections)


class TestPersonalLabelingCLI(unittest.TestCase):
    """CLI smoke tests for auto_label_receipts.py and review_labels.py."""

    def test_auto_label_cli_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(AUTO_LABEL_SCRIPT), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in (
            "--input-dir",
            "--output-dir",
            "--languages",
            "--backend",
            "--min-confidence",
            "--min-height",
            "--padding",
            "--gpu",
            "--no-gpu",
        ):
            self.assertIn(flag, proc.stdout)

    def test_review_labels_cli_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REVIEW_LABELS_SCRIPT), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--crops-dir", "--host", "--port", "--no-browser"):
            self.assertIn(flag, proc.stdout)

    def test_auto_label_cli_projection_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "crops"
            raw_dir.mkdir()
            _make_upright_receipt_image().save(raw_dir / "ticket_01.png")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(AUTO_LABEL_SCRIPT),
                    "--input-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(out_dir),
                    "--backend",
                    "projection",
                    "--min-height",
                    "10",
                    "--padding",
                    "2",
                    "--no-gpu",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            manifest_path = out_dir / "draft_manifest.json"
            self.assertTrue(manifest_path.is_file())
            records = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(records), 3)


class TestAutoLabelReceipts(unittest.TestCase):
    """Functional tests for auto_label_receipts.py."""

    def test_projection_backend_and_exif_rotated_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "crops"
            raw_dir.mkdir()

            upright_path = raw_dir / "rewe_01.png"
            _make_upright_receipt_image().save(upright_path)

            rotated_path = raw_dir / "phone_exif_02.jpg"
            expected_size = _save_exif_rotated_receipt(rotated_path)

            # Verify raw stored file is transposed, while loader fixes EXIF orientation.
            with Image.open(rotated_path) as raw_img:
                self.assertEqual(raw_img.size, (expected_size[1], expected_size[0]))
            oriented = auto_label_receipts.load_oriented_rgb_image(rotated_path)
            self.assertEqual(oriented.size, expected_size)

            summary = auto_label_receipts.auto_label_receipts(
                input_dir=raw_dir,
                output_dir=out_dir,
                backend="projection",
                min_confidence=0.20,
                min_height=10,
                padding=2,
            )

            self.assertEqual(summary["backend"], "projection")
            self.assertEqual(summary["num_receipts"], 2)
            self.assertEqual(summary["num_crops"], 6)

            manifest_path = out_dir / "draft_manifest.json"
            self.assertTrue(manifest_path.is_file())
            records = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertIsInstance(records, list)
            self.assertEqual(len(records), 6)

            required_keys = {
                "crop_file",
                "receipt_id",
                "draft_text",
                "text",
                "confidence",
                "box",
                "status",
            }
            exif_records = [r for r in records if r["receipt_id"] == "phone_exif_02"]
            self.assertEqual(len(exif_records), 3)

            for rec in records:
                self.assertTrue(required_keys.issubset(rec.keys()))
                self.assertEqual(rec["draft_text"], "")
                self.assertEqual(rec["text"], "")
                self.assertEqual(rec["status"], "pending")
                crop_path = out_dir / rec["crop_file"]
                txt_path = out_dir / Path(rec["crop_file"]).with_suffix(".txt").name
                self.assertTrue(crop_path.is_file())
                self.assertTrue(txt_path.is_file())
                self.assertEqual(txt_path.read_text(encoding="utf-8"), "")
                with Image.open(crop_path) as crop_img:
                    # Horizontal line strips must be wider than tall after EXIF fix.
                    self.assertGreater(crop_img.width, crop_img.height)

    def test_auto_backend_falls_back_to_projection_when_easyocr_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "crops"
            raw_dir.mkdir()
            _make_upright_receipt_image().save(raw_dir / "sample.jpg")

            with mock.patch.object(
                auto_label_receipts,
                "is_easyocr_available",
                return_value=False,
            ):
                summary = auto_label_receipts.auto_label_receipts(
                    input_dir=raw_dir,
                    output_dir=out_dir,
                    backend="auto",
                    min_height=10,
                )

            self.assertEqual(summary["backend"], "projection")
            self.assertEqual(summary["num_crops"], 3)

    def test_easyocr_reader_prelabels_utf8_german_and_filters_confidence_and_height(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            out_dir = tmp / "crops"
            raw_dir.mkdir()
            _make_upright_receipt_image().save(raw_dir / "edeka_01.jpg")

            # Intentionally unsorted + includes low-confidence and too-short noise boxes.
            stub_reader = _StubEasyOCRReader(
                [
                    # Bottom row right column
                    ([[180, 285], [270, 285], [270, 315], [180, 315]], "3,50 €", 0.94),
                    # Bottom row left column
                    ([[30, 285], [160, 285], [160, 315], [30, 315]], "Süßgebäck", 0.88),
                    # Top row
                    ([[35, 55], [260, 55], [260, 88], [35, 88]], "Bäckerei Müller Straße", 0.97),
                    # Filtered out: confidence < 0.20
                    ([[35, 165], [200, 165], [200, 195], [35, 195]], "noise", 0.12),
                    # Filtered out: height < 10
                    ([[35, 220], [180, 220], [180, 226], [35, 226]], "tiny", 0.99),
                ]
            )

            summary = auto_label_receipts.auto_label_receipts(
                input_dir=raw_dir,
                output_dir=out_dir,
                languages=("de", "en"),
                backend="easyocr",
                min_confidence=0.20,
                min_height=10,
                padding=2,
                easyocr_reader=stub_reader,
            )

            self.assertEqual(summary["backend"], "easyocr")
            self.assertEqual(summary["num_crops"], 3)
            records = summary["records"]
            self.assertEqual(
                [r["draft_text"] for r in records],
                ["Bäckerei Müller Straße", "Süßgebäck", "3,50 €"],
            )
            self.assertEqual(
                [r["crop_file"] for r in records],
                ["edeka_01_000.jpg", "edeka_01_001.jpg", "edeka_01_002.jpg"],
            )
            self.assertEqual(
                (out_dir / "edeka_01_000.txt").read_text(encoding="utf-8"),
                "Bäckerei Müller Straße",
            )
            self.assertEqual(
                (out_dir / "edeka_01_002.txt").read_text(encoding="utf-8"),
                "3,50 €",
            )


class TestReviewStore(unittest.TestCase):
    """Tests for ReviewStore persistence, UTF-8 German roundtrip, and HTTP API."""

    def _create_sample_crops_dir(self, crops_dir: Path) -> None:
        crops_dir.mkdir(parents=True, exist_ok=True)
        manifest = [
            {
                "crop_file": "lidl_01_000.jpg",
                "receipt_id": "lidl_01",
                "draft_text": "LIDL Markt",
                "text": "LIDL Markt",
                "confidence": 0.91,
                "box": {"x1": 10, "y1": 10, "x2": 180, "y2": 36},
                "status": "pending",
            },
            {
                "crop_file": "lidl_01_001.jpg",
                "receipt_id": "lidl_01",
                "draft_text": "junk_box",
                "text": "junk_box",
                "confidence": 0.25,
                "box": {"x1": 10, "y1": 50, "x2": 60, "y2": 72},
                "status": "pending",
            },
            {
                "crop_file": "lidl_01_002.jpg",
                "receipt_id": "lidl_01",
                "draft_text": "Summe 12.99",
                "text": "Summe 12.99",
                "confidence": 0.87,
                "box": {"x1": 10, "y1": 90, "x2": 190, "y2": 116},
                "status": "pending",
            },
        ]
        for rec in manifest:
            Image.new("RGB", (120, 28), color=(240, 240, 240)).save(
                crops_dir / rec["crop_file"], format="JPEG"
            )
            txt_name = Path(rec["crop_file"]).with_suffix(".txt").name
            (crops_dir / txt_name).write_text(rec["draft_text"], encoding="utf-8")

        (crops_dir / "draft_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def test_approve_skip_edit_and_reload_roundtrip_utf8_german(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            crops_dir = Path(tmpdir) / "crops"
            self._create_sample_crops_dir(crops_dir)

            store = review_labels.ReviewStore(crops_dir)
            loaded = store.load()
            self.assertEqual(len(loaded), 3)
            self.assertEqual(
                store.get_summary(),
                {"total": 3, "reviewed": 0, "pending": 3, "approved": 0, "skipped": 0},
            )
            self.assertEqual(store.get_next_index(), 0)

            # 1) Approve index 0 with German umlauts, ß, and €
            german_text_0 = "Bäckerei Großmütter — Brötchen 3,50 €"
            updated_0 = store.approve(0, german_text_0)
            self.assertEqual(updated_0["status"], "approved")
            self.assertEqual(updated_0["text"], german_text_0)
            self.assertEqual(
                (crops_dir / "lidl_01_000.txt").read_text(encoding="utf-8"),
                german_text_0,
            )
            self.assertEqual(store.get_next_index(start_after=0), 1)

            # 2) Skip junk box at index 1
            skipped_1 = store.skip(1)
            self.assertEqual(skipped_1["status"], "skipped")
            self.assertEqual(
                (crops_dir / "lidl_01_001.txt").read_text(encoding="utf-8"),
                "",
            )
            self.assertEqual(
                store.get_summary(),
                {"total": 3, "reviewed": 2, "pending": 1, "approved": 1, "skipped": 1},
            )
            self.assertEqual(store.get_next_index(start_after=1), 2)

            # 3) Go back and edit index 0 (simulating Prev -> edit -> Enter)
            edited_text_0 = "Äpfel Öl Übersee Straße 4,99 €"
            store.approve(0, edited_text_0)
            self.assertEqual(
                (crops_dir / "lidl_01_000.txt").read_text(encoding="utf-8"),
                edited_text_0,
            )
            # Next pending after index 0 should jump over skipped index 1 to pending index 2.
            self.assertEqual(store.get_next_index(start_after=0), 2)

            # 4) Reload into a fresh ReviewStore instance -> verify full persistence
            reloaded = review_labels.ReviewStore(crops_dir)
            reloaded.load()
            self.assertEqual(
                reloaded.get_summary(),
                {"total": 3, "reviewed": 2, "pending": 1, "approved": 1, "skipped": 1},
            )
            self.assertEqual(reloaded.get_record(0)["status"], "approved")
            self.assertEqual(reloaded.get_record(0)["text"], edited_text_0)
            self.assertEqual(reloaded.get_record(1)["status"], "skipped")
            self.assertEqual(reloaded.get_record(1)["draft_text"], "junk_box")
            self.assertEqual(reloaded.get_record(2)["status"], "pending")
            self.assertEqual(reloaded.get_next_index(), 2)

            # 5) Approve final item -> no pending items left
            reloaded.approve(2, "Gesamtbetrag 12,99 €")
            self.assertIsNone(reloaded.get_next_index())
            self.assertEqual(
                reloaded.get_summary(),
                {"total": 3, "reviewed": 3, "pending": 0, "approved": 2, "skipped": 1},
            )

    def test_bootstrap_without_manifest_and_path_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            crops_dir = Path(tmpdir) / "crops"
            crops_dir.mkdir()
            Image.new("RGB", (100, 24), color=(255, 255, 255)).save(
                crops_dir / "dm_03_000.jpg", format="JPEG"
            )
            (crops_dir / "dm_03_000.txt").write_text("Müsli 2,75 €", encoding="utf-8")

            store = review_labels.ReviewStore(crops_dir)
            records = store.load()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["receipt_id"], "dm_03")
            self.assertEqual(records[0]["draft_text"], "Müsli 2,75 €")
            self.assertEqual(records[0]["status"], "pending")
            self.assertTrue((crops_dir / "draft_manifest.json").is_file())

            # Path traversal outside crops_dir must be rejected.
            secret = Path(tmpdir) / "secret.txt"
            secret.write_text("do not read", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                store.get_image_path("../secret.txt")

    def test_http_api_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            crops_dir = Path(tmpdir) / "crops"
            self._create_sample_crops_dir(crops_dir)

            try:
                server = review_labels.create_review_server(
                    crops_dir,
                    host="127.0.0.1",
                    port=0,
                    quiet=True,
                )
            except OSError as exc:
                self.skipTest(f"Local loopback socket unavailable in this environment: {exc}")

            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = int(server.server_address[1])
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/")
                    resp = conn.getresponse()
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("FairShare Receipt Label Reviewer", html)

                    conn.request("GET", "/api/state")
                    resp = conn.getresponse()
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(state["summary"]["total"], 3)
                    self.assertEqual(state["next_index"], 0)

                    approve_payload = json.dumps(
                        {"index": 0, "text": "Käsebrötchen 1,89 €"},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    conn.request(
                        "POST",
                        "/api/approve",
                        body=approve_payload,
                        headers={"Content-Type": "application/json; charset=utf-8"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(data["record"]["status"], "approved")
                    self.assertEqual(data["record"]["text"], "Käsebrötchen 1,89 €")
                    self.assertEqual(data["next_index"], 1)

                    conn.request(
                        "POST",
                        "/api/skip",
                        body=json.dumps({"index": 1}).encode("utf-8"),
                        headers={"Content-Type": "application/json; charset=utf-8"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(data["record"]["status"], "skipped")
                    self.assertEqual(data["summary"]["skipped"], 1)
                    self.assertEqual(data["next_index"], 2)

                    conn.request("GET", "/images/lidl_01_000.jpg")
                    resp = conn.getresponse()
                    img_bytes = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(img_bytes), 100)
                finally:
                    conn.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
