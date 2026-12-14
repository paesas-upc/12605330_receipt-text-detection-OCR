"""Unit tests for src.inference (text detectors and trained OCR predictor)."""

from __future__ import annotations

import builtins
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from src.data.vocab import CharVocab
from src.engine.checkpoint import CheckpointManager, build_checkpoint_state
from src.engine.config import save_config
from src.inference import (
    TORCH_AVAILABLE,
    DetectedBox,
    EasyOCRTextDetector,
    PaddleOCRTextDetector,
    ProjectionTextDetector,
    ReceiptOCRPredictor,
    RecognizedLine,
    TextDetector,
    create_text_detector,
    merge_recognized_lines_by_row,
    sort_boxes_reading_order,
)
from src.models import TORCHVISION_AVAILABLE, build_model_from_config

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RECEIPT_PATH = REPO_ROOT / "data" / "korie" / "Samples" / "IMG00632.png"


def _make_synthetic_receipt(
    *,
    width: int = 420,
    height: int = 360,
    lines: Sequence[tuple[int, int, int, int]] = (
        (60, 30, 340, 52),
        (40, 90, 280, 112),
        (40, 150, 360, 174),
        (80, 220, 320, 244),
        (50, 290, 370, 314),
    ),
    illumination_gradient: bool = False,
) -> Image.Image:
    """Create a synthetic multi-line receipt image with optional lighting gradient."""
    if illumination_gradient:
        # Vertical + slight horizontal illumination gradient (bright top -> shadowed bottom).
        y_grad = np.linspace(245.0, 115.0, height, dtype=np.float32)[:, None]
        x_grad = np.linspace(0.0, -15.0, width, dtype=np.float32)[None, :]
        bg = np.clip(y_grad + x_grad, 60.0, 255.0).astype(np.uint8)
        arr = np.stack([bg, bg, bg], axis=-1)
        img = Image.fromarray(arr, mode="RGB")
    else:
        img = Image.new("RGB", (width, height), color=(250, 250, 250))

    draw = ImageDraw.Draw(img)
    for x1, y1, x2, y2 in lines:
        # Draw simulated character strokes across the line span so ink is dark relative to paper.
        bg_local = int(img.getpixel((min(width - 1, max(0, x1)), min(height - 1, max(0, y1))))[0])
        ink_val = max(0, bg_local - 95)
        ink_color = (ink_val, ink_val, ink_val)
        step = 14
        for cx in range(x1, x2 - 6, step):
            draw.rectangle([cx, y1, min(x2, cx + 9), y2], fill=ink_color)
            # Horizontal bar connecting strokes like text glyphs.
            mid_y = (y1 + y2) // 2
            draw.rectangle([cx, mid_y - 2, min(x2, cx + 11), mid_y + 2], fill=ink_color)
    return img


class _MockCTCModel:
    """Deterministic NumPy mock CTC model that emits scripted strings per call."""

    def __init__(self, vocab: CharVocab, scripted_texts: Sequence[str]) -> None:
        self.vocab = vocab
        self.scripted_texts = list(scripted_texts)
        self._cursor = 0
        self.eval_called = False
        self.seen_batch_shapes: list[tuple[int, ...]] = []

    def eval(self) -> None:
        self.eval_called = True

    def compute_output_widths(
        self,
        image_widths: Sequence[int],
        *,
        max_output_width: int | None = None,
    ) -> list[int]:
        widths = [max(1, int(w) // 4) for w in image_widths]
        if max_output_width is not None:
            return [min(w, int(max_output_width)) for w in widths]
        return widths

    def __call__(
        self,
        images: Any,
        image_widths: Sequence[int] | None = None,
    ) -> np.ndarray:
        arr = np.asarray(images)
        self.seen_batch_shapes.append(tuple(arr.shape))
        batch_size = int(arr.shape[0])
        width = int(arr.shape[-1])
        time_steps = max(24, width // 4)
        vocab_size = len(self.vocab)

        # Initialize strongly toward blank token.
        logits = np.full((time_steps, batch_size, vocab_size), -10.0, dtype=np.float32)
        logits[:, :, self.vocab.blank_id] = 0.0

        for b_idx in range(batch_size):
            text = self.scripted_texts[self._cursor % len(self.scripted_texts)]
            self._cursor += 1
            token_ids = self.vocab.encode(text)
            t = 0
            for tok in token_ids:
                if t >= time_steps:
                    break
                logits[t, b_idx, :] = -10.0
                logits[t, b_idx, tok] = 0.0
                t += 2  # Leave blank timestep between characters for clean CTC decoding.

        # Convert logits to valid log-probabilities along class axis.
        max_l = logits.max(axis=-1, keepdims=True)
        shifted = logits - max_l
        log_sum_exp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        return shifted - log_sum_exp


class TestDetectedBoxAndOrdering(unittest.TestCase):
    def test_detected_box_properties_crop_and_to_dict(self) -> None:
        box = DetectedBox(x1=10, y1=20, x2=110, y2=60, confidence=0.85)
        self.assertEqual(box.width, 100)
        self.assertEqual(box.height, 40)
        self.assertAlmostEqual(box.center_x, 60.0)
        self.assertAlmostEqual(box.center_y, 40.0)
        self.assertEqual(box.area, 4000)

        as_dict = box.to_dict()
        self.assertEqual(
            as_dict,
            {"x1": 10, "y1": 20, "x2": 110, "y2": 60, "confidence": 0.85},
        )

        img = Image.new("RGB", (120, 80), color=(255, 255, 255))
        crop = box.crop(img)
        self.assertEqual(crop.size, (100, 40))

        padded_crop = box.crop(img, padding=15)
        # x1=10-15 -> clamped to 0; x2=110+15 -> clamped to 120; y1=5; y2=75
        self.assertEqual(padded_crop.size, (120, 70))

    def test_sort_boxes_reading_order(self) -> None:
        boxes = [
            DetectedBox(x1=200, y1=102, x2=300, y2=126),  # Row 2, right
            DetectedBox(x1=20, y1=10, x2=150, y2=34),     # Row 1, left
            DetectedBox(x1=20, y1=100, x2=140, y2=124),   # Row 2, left
            DetectedBox(x1=210, y1=12, x2=310, y2=36),    # Row 1, right
        ]
        ordered = sort_boxes_reading_order(boxes)
        self.assertEqual(
            [(b.x1, b.y1) for b in ordered],
            [(20, 10), (210, 12), (20, 100), (200, 102)],
        )


class TestProjectionTextDetector(unittest.TestCase):
    def test_blank_image_returns_empty(self) -> None:
        detector = ProjectionTextDetector()
        blank = Image.new("RGB", (300, 400), color=(255, 255, 255))
        self.assertEqual(detector.detect(blank), [])

    def test_synthetic_multiline_receipt(self) -> None:
        expected_lines = [
            (60, 30, 340, 52),
            (40, 90, 280, 112),
            (40, 150, 360, 174),
            (80, 220, 320, 244),
            (50, 290, 370, 314),
        ]
        img = _make_synthetic_receipt(lines=expected_lines, illumination_gradient=False)
        detector = ProjectionTextDetector()
        boxes = detector.detect(img)

        self.assertEqual(len(boxes), len(expected_lines))
        # Verify top-to-bottom ordering and reasonable overlap with ground-truth lines.
        y1s = [b.y1 for b in boxes]
        self.assertEqual(y1s, sorted(y1s))
        for box, (gx1, gy1, gx2, gy2) in zip(boxes, expected_lines):
            self.assertLessEqual(abs(box.y1 - gy1), 10)
            self.assertLessEqual(abs(box.y2 - gy2), 10)
            self.assertLessEqual(abs(box.x1 - gx1), 15)
            self.assertLessEqual(abs(box.x2 - gx2), 20)
            self.assertGreater(box.confidence, 0.0)
            self.assertLessEqual(box.confidence, 1.0)

    def test_synthetic_receipt_with_illumination_gradient(self) -> None:
        expected_lines = [
            (50, 35, 350, 57),
            (50, 110, 310, 132),
            (50, 185, 360, 207),
            (50, 265, 340, 287),
        ]
        img = _make_synthetic_receipt(lines=expected_lines, illumination_gradient=True)
        detector = ProjectionTextDetector()
        boxes = detector.detect(img)

        self.assertEqual(len(boxes), len(expected_lines))
        self.assertEqual([b.y1 for b in boxes], sorted(b.y1 for b in boxes))

    @unittest.skipUnless(SAMPLE_RECEIPT_PATH.exists(), "Sample KORIE receipt image not present")
    def test_smoke_on_korie_sample_receipt(self) -> None:
        with Image.open(SAMPLE_RECEIPT_PATH) as img:
            img_w, img_h = img.size
            detector = ProjectionTextDetector()
            boxes = detector.detect(img)

        self.assertGreaterEqual(len(boxes), 5)
        for box in boxes:
            self.assertGreaterEqual(box.x1, 0)
            self.assertGreaterEqual(box.y1, 0)
            self.assertLessEqual(box.x2, img_w)
            self.assertLessEqual(box.y2, img_h)
            self.assertGreater(box.width, 0)
            self.assertGreater(box.height, 0)
        self.assertEqual([b.y1 for b in boxes], sorted(b.y1 for b in boxes))


class TestDetectorFactoryAndOptionalWrappers(unittest.TestCase):
    def test_create_projection_detector(self) -> None:
        det = create_text_detector("projection")
        self.assertIsInstance(det, ProjectionTextDetector)
        self.assertIsInstance(det, TextDetector)

    def test_create_auto_falls_back_to_projection_when_optional_deps_missing(self) -> None:
        real_import = builtins.__import__

        def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name in ("easyocr", "paddleocr"):
                raise ImportError(f"Simulated missing {name}")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_blocked_import):
            det = create_text_detector("auto")
            self.assertIsInstance(det, ProjectionTextDetector)

            with self.assertRaises(ImportError) as easy_ctx:
                EasyOCRTextDetector()
            self.assertIn("pip install easyocr", str(easy_ctx.exception))

            with self.assertRaises(ImportError) as paddle_ctx:
                PaddleOCRTextDetector()
            self.assertIn("pip install paddleocr", str(paddle_ctx.exception))

    def test_create_invalid_backend_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            create_text_detector("nonexistent_backend")


class TestReceiptOCRPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = CharVocab.from_texts(["아메리카노", "4,500", "합계", "카페라떼", "12,000"])
        self.cfg = {
            "data": {
                "image_height": 48,
                "max_image_width": 384,
                "channels": 3,
                "pad_value": 255,
                "keep_aspect_ratio": True,
            },
            "model": {
                "backbone": "resnet18",
                "pretrained": False,
                "sequence_head": "bigru",
                "hidden_dim": 32,
                "num_layers": 1,
                "dropout": 0.0,
                "bidirectional": True,
            },
        }

    def test_recognized_line_to_dict(self) -> None:
        box = DetectedBox(1, 2, 30, 20, confidence=0.9)
        line_with_box = RecognizedLine(text="합계", box=box, confidence=0.9)
        self.assertEqual(
            line_with_box.to_dict(),
            {
                "text": "합계",
                "box": {"x1": 1, "y1": 2, "x2": 30, "y2": 20, "confidence": 0.9},
                "confidence": 0.9,
            },
        )
        line_no_box = RecognizedLine(text="4,500")
        self.assertEqual(
            line_no_box.to_dict(),
            {"text": "4,500", "box": None, "confidence": 1.0},
        )

    def test_merge_recognized_lines_by_row(self) -> None:
        # Empty input returns empty list.
        self.assertEqual(merge_recognized_lines_by_row([]), [])

        # Same horizontal row boxes supplied out of left-to-right order get merged left-to-right.
        row1_right = RecognizedLine(text="2.98", box=DetectedBox(250, 100, 320, 120))
        row1_left = RecognizedLine(text="Mari", box=DetectedBox(20, 102, 110, 122))
        row1_mid = RecognizedLine(text="2 x 1.49", box=DetectedBox(120, 101, 210, 121))
        row2_left = RecognizedLine(text="Summe", box=DetectedBox(20, 150, 110, 170))
        row2_right = RecognizedLine(text="11.13", box=DetectedBox(250, 151, 320, 171))

        merged = merge_recognized_lines_by_row(
            [row1_right, row2_right, row1_left, row2_left, row1_mid]
        )
        self.assertEqual(merged, ["Mari 2 x 1.49 2.98", "Summe 11.13"])

        # Unboxed lines preserve their text in order without crashing.
        mixed = merge_recognized_lines_by_row(
            [
                RecognizedLine(text="HEADER", box=None),
                row1_right,
                row1_left,
                RecognizedLine(text="FOOTER", box=None),
            ]
        )
        self.assertEqual(mixed, ["HEADER", "Mari 2.98", "FOOTER"])

    def test_torch_available_flag_exposed(self) -> None:
        self.assertIsInstance(TORCH_AVAILABLE, bool)

    def test_mocked_predictor_crops_and_receipt(self) -> None:
        scripted = ["아메리카노", "4,500", "합계"]
        mock_model = _MockCTCModel(self.vocab, scripted)
        predictor = ReceiptOCRPredictor(
            model=mock_model,
            vocab=self.vocab,
            config=self.cfg,
            batch_size=2,
        )
        self.assertTrue(mock_model.eval_called)

        crop = Image.new("RGB", (180, 48), color=(255, 255, 255))
        pred_single = predictor.predict_crop(crop, decode_strategy="greedy")
        self.assertEqual(pred_single, "아메리카노")

        # Test beam_search decoding as well.
        pred_beam = predictor.predict_crop(crop, decode_strategy="beam_search", beam_width=3)
        self.assertEqual(pred_beam, "4,500")

        # Test empty crops list.
        self.assertEqual(predictor.predict_crops([]), [])

        # Test multi-batch crops (3 crops with batch_size=2 -> 2 batches).
        mock_model._cursor = 0
        mock_model.seen_batch_shapes.clear()
        crops = [
            Image.new("RGB", (120, 48), color=(255, 255, 255)),
            Image.new("RGB", (200, 48), color=(255, 255, 255)),
            Image.new("RGB", (160, 48), color=(255, 255, 255)),
        ]
        preds = predictor.predict_crops(crops, decode_strategy="greedy")
        self.assertEqual(preds, scripted)
        self.assertEqual(len(mock_model.seen_batch_shapes), 2)
        self.assertEqual(mock_model.seen_batch_shapes[0][0], 2)
        self.assertEqual(mock_model.seen_batch_shapes[1][0], 1)

        # Test full receipt prediction with ProjectionTextDetector on a 3-line synthetic receipt.
        mock_model._cursor = 0
        receipt_img = _make_synthetic_receipt(
            lines=(
                (50, 40, 340, 62),
                (50, 120, 300, 142),
                (50, 210, 350, 232),
            ),
        )
        lines = predictor.predict_receipt(
            receipt_img,
            detector=ProjectionTextDetector(),
            decode_strategy="greedy",
        )
        self.assertEqual(len(lines), 3)
        self.assertEqual([line.text for line in lines], scripted)
        for line in lines:
            self.assertIsInstance(line, RecognizedLine)
            self.assertIsNotNone(line.box)
            self.assertIn("text", line.to_dict())

    def test_invalid_decode_strategy_raises(self) -> None:
        mock_model = _MockCTCModel(self.vocab, ["합계"])
        predictor = ReceiptOCRPredictor(model=mock_model, vocab=self.vocab, config=self.cfg)
        crop = Image.new("RGB", (100, 48), color=(255, 255, 255))
        with self.assertRaises(ValueError):
            predictor.predict_crop(crop, decode_strategy="invalid")

    def test_checkpoint_load_without_torch_raises_import_error(self) -> None:
        if TORCH_AVAILABLE:
            self.skipTest("PyTorch is installed; skipping no-torch ImportError check.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_ckpt = Path(tmp_dir) / "best.pt"
            fake_ckpt.write_bytes(b"placeholder")
            with self.assertRaises(ImportError):
                ReceiptOCRPredictor.from_checkpoint(fake_ckpt)

    @unittest.skipUnless(
        TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
        "PyTorch and torchvision are required for real checkpoint inference test",
    )
    def test_real_torch_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir)
            ckpt_dir = run_dir / "checkpoints"
            vocab_path = run_dir / "vocab.json"
            cfg_path = run_dir / "config.yaml"

            self.vocab.save(vocab_path)
            save_config(self.cfg, cfg_path)

            model = build_model_from_config(self.cfg, vocab_size=len(self.vocab))
            state = build_checkpoint_state(
                epoch=1,
                model=model,
                config=self.cfg,
                vocab_size=len(self.vocab),
            )
            manager = CheckpointManager(ckpt_dir)
            saved = manager.save_checkpoint(state, epoch=1, is_best=True)

            predictor = ReceiptOCRPredictor.from_checkpoint(
                saved["best"],
                device="cpu",
                batch_size=2,
            )
            crop = Image.new("RGB", (160, 48), color=(255, 255, 255))
            single = predictor.predict_crop(crop, decode_strategy="greedy")
            self.assertIsInstance(single, str)

            batch_preds = predictor.predict_crops(
                [crop, Image.new("RGB", (220, 48), color=(255, 255, 255))],
                decode_strategy="beam_search",
                beam_width=3,
            )
            self.assertEqual(len(batch_preds), 2)
            self.assertTrue(all(isinstance(p, str) for p in batch_preds))

            receipt_img = _make_synthetic_receipt(
                lines=((50, 40, 320, 62), (50, 140, 340, 162)),
            )
            recognized = predictor.predict_receipt(
                receipt_img,
                detector=ProjectionTextDetector(),
            )
            self.assertEqual(len(recognized), 2)
            self.assertTrue(all(isinstance(r, RecognizedLine) for r in recognized))


if __name__ == "__main__":
    unittest.main()
