"""Trained FairShare receipt OCR inference wrapper.

Loads a saved ``best.pt`` checkpoint, :class:`~src.data.vocab.CharVocab`, and
experiment configuration, and exposes single-crop, batched-crop, and full-receipt
inference (combining a :class:`~src.inference.detector.TextDetector` with the
trained CTC recognizer).

Imports cleanly even when PyTorch is not installed (exposing ``TORCH_AVAILABLE``).
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from src.data.transforms import ReceiptImageTransform, build_transforms_from_config
from src.data.vocab import CharVocab
from src.engine.checkpoint import CheckpointManager, restore_checkpoint_state
from src.engine.config import load_config
from src.engine.trainer import forward_model
from src.evaluation.decoder import ctc_beam_search_decode, ctc_greedy_decode
from src.inference.detector import DetectedBox, TextDetector, create_text_detector
from src.models import build_model_from_config, compute_backbone_output_widths

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

SUPPORTED_DECODE_STRATEGIES = ("greedy", "beam_search")


@dataclass(frozen=True)
class RecognizedLine:
    """Single recognized text line paired with its optional detected bounding box."""

    text: str
    box: DetectedBox | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the recognized line to a JSON-friendly dictionary."""
        return {
            "text": str(self.text),
            "box": self.box.to_dict() if self.box is not None else None,
            "confidence": float(self.confidence),
        }


def _resolve_device(device: str) -> str:
    """Resolve ``'auto'`` to ``'cuda'`` when available, otherwise ``'cpu'``."""
    requested = str(device).strip().lower()
    if requested == "auto":
        if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return requested


def _open_pil_image(image: Image.Image | str | Path) -> Image.Image:
    """Return a PIL image from either an existing :class:`PIL.Image.Image` or a file path."""
    if isinstance(image, Image.Image):
        return image
    img_path = Path(image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    with Image.open(img_path) as loaded:
        loaded.load()
        return loaded.copy()


def _disable_pretrained_in_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``cfg`` with ``pretrained=False`` to avoid downloads during loading."""
    copied = copy.deepcopy(dict(cfg))
    if isinstance(copied.get("model"), dict):
        copied["model"]["pretrained"] = False
    elif "backbone" in copied or "sequence_head" in copied or "pretrained" in copied:
        copied["pretrained"] = False
    else:
        copied.setdefault("model", {})["pretrained"] = False
    return copied


def _resolve_config(
    config: Mapping[str, Any] | str | Path | None,
    config_path: str | Path | None,
    checkpoint: Mapping[str, Any] | None,
    checkpoint_path: Path | None,
) -> dict[str, Any]:
    """Resolve experiment configuration from explicit argument, file path, or checkpoint."""
    if config is not None:
        if isinstance(config, Mapping):
            return copy.deepcopy(dict(config))
        return load_config(config)

    if config_path is not None:
        return load_config(config_path)

    if checkpoint is not None and isinstance(checkpoint.get("config"), Mapping):
        return copy.deepcopy(dict(checkpoint["config"]))

    if checkpoint_path is not None:
        for candidate in (
            checkpoint_path.parent / "config.yaml",
            checkpoint_path.parent.parent / "config.yaml",
        ):
            if candidate.exists():
                return load_config(candidate)

    return {}


def _resolve_vocab(
    vocab: CharVocab | str | Path | None,
    vocab_path: str | Path | None,
    checkpoint: Mapping[str, Any] | None,
    checkpoint_path: Path | None,
) -> CharVocab:
    """Resolve :class:`CharVocab` from instance, file path, checkpoint dir, or checkpoint payload."""
    if isinstance(vocab, CharVocab):
        return vocab
    if vocab is not None:
        return CharVocab.load(vocab)
    if vocab_path is not None:
        return CharVocab.load(vocab_path)

    if checkpoint_path is not None:
        for candidate in (
            checkpoint_path.parent / "vocab.json",
            checkpoint_path.parent.parent / "vocab.json",
        ):
            if candidate.exists():
                return CharVocab.load(candidate)

    if checkpoint is not None:
        extra = checkpoint.get("extra")
        if isinstance(extra, Mapping) and "vocab_tokens" in extra:
            tokens = extra["vocab_tokens"]
            if isinstance(tokens, Sequence) and len(tokens) >= 2:
                return CharVocab(tokens=tokens[2:])

    raise FileNotFoundError(
        "Could not resolve CharVocab. Pass 'vocab' or 'vocab_path', or place "
        "'vocab.json' alongside the checkpoint."
    )


class ReceiptOCRPredictor:
    """End-to-end OCR predictor wrapping a trained FairShare CTC checkpoint.

    Supports loading from a saved ``best.pt`` checkpoint (when PyTorch is
    installed) or wrapping a pre-built ``model`` object (useful for unit tests
    and environments without PyTorch).
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        vocab: CharVocab | str | Path | None = None,
        vocab_path: str | Path | None = None,
        config: Mapping[str, Any] | str | Path | None = None,
        config_path: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 32,
        model: Any | None = None,
        transform: ReceiptImageTransform | None = None,
        strict: bool = True,
    ) -> None:
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.checkpoint_path: Path | None = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.device: str = _resolve_device(device)
        self.batch_size: int = int(batch_size)

        checkpoint: dict[str, Any] | None = None
        if model is None:
            if self.checkpoint_path is None:
                raise ValueError(
                    "Either 'checkpoint_path' or 'model' must be provided to ReceiptOCRPredictor."
                )
            if not TORCH_AVAILABLE or torch is None:
                raise ImportError(
                    "ReceiptOCRPredictor requires PyTorch to load and run a saved checkpoint. "
                    "Install torch and torchvision (e.g. pip install torch torchvision), "
                    "or pass a pre-built mock 'model' for testing."
                )
            ckpt_manager = CheckpointManager(self.checkpoint_path.parent)
            checkpoint = ckpt_manager.load_checkpoint(
                self.checkpoint_path,
                map_location="cpu",
            )

        self.config: dict[str, Any] = _resolve_config(
            config=config,
            config_path=config_path,
            checkpoint=checkpoint,
            checkpoint_path=self.checkpoint_path,
        )
        self.vocab: CharVocab = _resolve_vocab(
            vocab=vocab,
            vocab_path=vocab_path,
            checkpoint=checkpoint,
            checkpoint_path=self.checkpoint_path,
        )

        if model is None:
            assert checkpoint is not None
            model_cfg = _disable_pretrained_in_config(self.config)
            built_model = build_model_from_config(model_cfg, vocab_size=len(self.vocab))
            restore_checkpoint_state(checkpoint, built_model, strict=strict)
            built_model.to(self.device)
            built_model.eval()
            self.model: Any = built_model
        else:
            self.model = model
            if hasattr(self.model, "eval") and callable(self.model.eval):
                self.model.eval()

        self._use_torch_tensors: bool = bool(
            TORCH_AVAILABLE
            and torch is not None
            and isinstance(self.model, torch.nn.Module)
        )

        if transform is not None:
            self.transform: ReceiptImageTransform = transform
        else:
            _, eval_tf = build_transforms_from_config(
                self.config,
                pad_to_max_width=False,
                return_tensor=self._use_torch_tensors,
                return_width=True,
            )
            self.transform = eval_tf

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        vocab_path: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 32,
        strict: bool = True,
    ) -> ReceiptOCRPredictor:
        """Load a :class:`ReceiptOCRPredictor` from a saved ``best.pt`` checkpoint."""
        return cls(
            checkpoint_path=checkpoint_path,
            vocab_path=vocab_path,
            config_path=config_path,
            device=device,
            batch_size=batch_size,
            strict=strict,
        )

    def _collate_crops(
        self,
        crops: Sequence[Image.Image],
    ) -> tuple[Any, list[int]]:
        """Transform and right-pad a batch of PIL crops into ``(B, C, H, max_W)``."""
        items: list[Any] = []
        widths: list[int] = []
        for crop in crops:
            out = self.transform(crop)
            if isinstance(out, tuple) and len(out) == 2:
                arr_or_tensor, valid_w = out
                items.append(arr_or_tensor)
                widths.append(int(valid_w))
            else:
                items.append(out)
                widths.append(int(out.shape[-1]))

        channels, height, _ = items[0].shape
        max_w = max(int(item.shape[-1]) for item in items)
        pad_values = self.transform.pad_fill_values

        if self._use_torch_tensors and TORCH_AVAILABLE and torch is not None:
            batch = torch.empty((len(items), channels, height, max_w), dtype=torch.float32)
            for c_idx, fill_val in enumerate(pad_values):
                batch[:, c_idx, :, :] = float(fill_val)
            for b_idx, item in enumerate(items):
                w_i = int(item.shape[-1])
                batch[b_idx, :, :, :w_i] = item
            return batch.to(self.device), widths

        batch_np = np.empty((len(items), channels, height, max_w), dtype=np.float32)
        for c_idx, fill_val in enumerate(pad_values):
            batch_np[:, c_idx, :, :] = float(fill_val)
        for b_idx, item in enumerate(items):
            arr = item.detach().cpu().numpy() if hasattr(item, "detach") else np.asarray(item, dtype=np.float32)
            w_i = int(arr.shape[-1])
            batch_np[b_idx, :, :, :w_i] = arr
        return batch_np, widths

    def _decode_log_probs(
        self,
        log_probs: Any,
        widths: Sequence[int],
        *,
        decode_strategy: str,
        beam_width: int,
    ) -> list[str]:
        """Decode time-major ``(T, B, C)`` CTC log-probabilities."""
        max_t = int(log_probs.shape[0])
        if hasattr(self.model, "compute_output_widths") and callable(
            self.model.compute_output_widths
        ):
            input_lengths = self.model.compute_output_widths(widths, max_output_width=max_t)
        else:
            input_lengths = compute_backbone_output_widths(widths, max_output_width=max_t)

        if decode_strategy == "greedy":
            return ctc_greedy_decode(
                log_probs,
                self.vocab,
                input_lengths=input_lengths,
                time_major=True,
            )
        if decode_strategy == "beam_search":
            return ctc_beam_search_decode(
                log_probs,
                self.vocab,
                input_lengths=input_lengths,
                beam_width=beam_width,
                time_major=True,
            )
        raise ValueError(
            f"Unsupported decode_strategy {decode_strategy!r}. "
            f"Expected one of {SUPPORTED_DECODE_STRATEGIES}."
        )

    def predict_crops(
        self,
        images: Sequence[Image.Image | str | Path],
        decode_strategy: str = "greedy",
        beam_width: int = 5,
        batch_size: int | None = None,
    ) -> list[str]:
        """Recognize text in a sequence of line crop images."""
        strategy = str(decode_strategy).strip().lower()
        if strategy not in SUPPORTED_DECODE_STRATEGIES:
            raise ValueError(
                f"Unsupported decode_strategy {decode_strategy!r}. "
                f"Expected one of {SUPPORTED_DECODE_STRATEGIES}."
            )
        if not images:
            return []

        chunk_size = self.batch_size if batch_size is None else int(batch_size)
        if chunk_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {chunk_size}.")

        pil_images = [_open_pil_image(img) for img in images]
        predictions: list[str] = []

        no_grad_ctx = (
            torch.no_grad()
            if (TORCH_AVAILABLE and torch is not None)
            else contextlib.nullcontext()
        )
        with no_grad_ctx:
            for start in range(0, len(pil_images), chunk_size):
                chunk = pil_images[start : start + chunk_size]
                batch_inputs, widths = self._collate_crops(chunk)
                log_probs = forward_model(self.model, batch_inputs, image_widths=widths)
                decoded = self._decode_log_probs(
                    log_probs,
                    widths,
                    decode_strategy=strategy,
                    beam_width=beam_width,
                )
                predictions.extend(decoded)

        return predictions

    def predict_crop(
        self,
        image: Image.Image | str | Path,
        decode_strategy: str = "greedy",
        beam_width: int = 5,
    ) -> str:
        """Recognize text in a single line crop image."""
        return self.predict_crops(
            [image],
            decode_strategy=decode_strategy,
            beam_width=beam_width,
            batch_size=1,
        )[0]

    def predict_receipt(
        self,
        image: Image.Image | str | Path,
        detector: TextDetector | None = None,
        decode_strategy: str = "greedy",
        beam_width: int = 5,
        box_padding: int = 2,
    ) -> list[RecognizedLine]:
        """Detect text lines in a full receipt image and recognize each line."""
        pil_image = _open_pil_image(image)
        active_detector = detector if detector is not None else create_text_detector("auto")
        boxes = active_detector.detect(pil_image)
        if not boxes:
            return []

        crops = [box.crop(pil_image, padding=box_padding) for box in boxes]
        texts = self.predict_crops(
            crops,
            decode_strategy=decode_strategy,
            beam_width=beam_width,
        )
        return [
            RecognizedLine(text=text, box=box, confidence=float(box.confidence))
            for box, text in zip(boxes, texts)
        ]


def _boxes_share_row(box_a: DetectedBox, box_b: DetectedBox, y_overlap_ratio: float) -> bool:
    """Return True if two boxes lie on the same horizontal receipt row."""
    min_h = min(box_a.height, box_b.height)
    if min_h <= 0:
        return False
    overlap = min(box_a.y2, box_b.y2) - max(box_a.y1, box_b.y1)
    if overlap >= y_overlap_ratio * min_h:
        return True
    return abs(box_a.center_y - box_b.center_y) <= 0.5 * min_h


def merge_recognized_lines_by_row(
    recognized_lines: Sequence[RecognizedLine],
    y_overlap_ratio: float = 0.45,
) -> list[str]:
    """Group horizontally aligned boxes into single receipt rows ordered left-to-right."""
    if not recognized_lines:
        return []

    # Separate boxed lines vs. unboxed lines while preserving sequence order.
    boxed = [line for line in recognized_lines if line.box is not None and line.text.strip()]
    if not boxed:
        return [line.text.strip() for line in recognized_lines if line.text.strip()]

    # If mixed (both boxed and unboxed), preserve exact order by flushing boxed rows around unboxed lines.
    has_unboxed = any(line.box is None and line.text.strip() for line in recognized_lines)
    if has_unboxed:
        merged_mixed: list[str] = []
        pending_boxed: list[RecognizedLine] = []
        for line in recognized_lines:
            if not line.text.strip():
                continue
            if line.box is None:
                if pending_boxed:
                    merged_mixed.extend(merge_recognized_lines_by_row(pending_boxed, y_overlap_ratio))
                    pending_boxed.clear()
                merged_mixed.append(line.text.strip())
            else:
                pending_boxed.append(line)
        if pending_boxed:
            merged_mixed.extend(merge_recognized_lines_by_row(pending_boxed, y_overlap_ratio))
        return merged_mixed

    ordered = sorted(boxed, key=lambda ln: (ln.box.center_y, ln.box.x1))  # type: ignore[union-attr]
    row_groups: list[list[RecognizedLine]] = []

    for line in ordered:
        assert line.box is not None
        placed = False
        for group in reversed(row_groups):
            # Compare against the representative vertical span of the row group.
            rep_y1 = sum(item.box.y1 for item in group if item.box is not None) / len(group)
            rep_y2 = sum(item.box.y2 for item in group if item.box is not None) / len(group)
            rep_box = DetectedBox(0, int(round(rep_y1)), 1, int(round(rep_y2)))
            if _boxes_share_row(rep_box, line.box, y_overlap_ratio):
                group.append(line)
                placed = True
                break
        if not placed:
            row_groups.append([line])

    merged_rows: list[str] = []
    for group in row_groups:
        group.sort(key=lambda ln: ln.box.x1 if ln.box is not None else 0)
        joined = " ".join(ln.text.strip() for ln in group if ln.text.strip())
        if joined:
            merged_rows.append(joined)
    return merged_rows


__all__ = [
    "ReceiptOCRPredictor",
    "RecognizedLine",
    "SUPPORTED_DECODE_STRATEGIES",
    "TORCH_AVAILABLE",
    "merge_recognized_lines_by_row",
]
