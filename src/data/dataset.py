"""PyTorch-compatible Dataset, CTC collate function, and DataLoader factory for KORIE."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from src.data.splits import SampleRecord
from src.data.transforms import (
    ReceiptImageTransform,
    TORCH_AVAILABLE,
    build_eval_transform,
    build_train_transform,
    build_transforms_from_config,
    compute_resized_width,
    normalized_pad_values,
)
from src.data.vocab import CharVocab

if TORCH_AVAILABLE:
    import torch
    from torch.utils.data import DataLoader, Dataset as _DatasetBase
else:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    _DatasetBase = object  # type: ignore[assignment]


class KorieOCRDataset(_DatasetBase):
    """Dataset of cropped KORIE receipt text-line images and CTC character targets.

    Inherits from ``torch.utils.data.Dataset`` when PyTorch is installed, and
    falls back to ``object`` with ``__len__`` / ``__getitem__`` otherwise.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        vocab: CharVocab,
        transform: Callable[[Image.Image], Any] | None = None,
        *,
        image_height: int = 48,
        max_image_width: int = 384,
        channels: int = 3,
        pad_value: int = 255,
        keep_aspect_ratio: bool = True,
        pad_to_max_width: bool = False,
        augment: bool = False,
        return_tensor: bool | None = None,
        seed: int | None = None,
    ) -> None:
        self.records: list[SampleRecord] = list(records)
        self.vocab = vocab
        self.return_tensor = TORCH_AVAILABLE if return_tensor is None else return_tensor

        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = build_train_transform(
                image_height=image_height,
                max_image_width=max_image_width,
                channels=channels,
                pad_value=pad_value,
                keep_aspect_ratio=keep_aspect_ratio,
                pad_to_max_width=pad_to_max_width,
                return_tensor=self.return_tensor,
                return_width=True,
                seed=seed,
            )
        else:
            self.transform = build_eval_transform(
                image_height=image_height,
                max_image_width=max_image_width,
                channels=channels,
                pad_value=pad_value,
                keep_aspect_ratio=keep_aspect_ratio,
                pad_to_max_width=pad_to_max_width,
                return_tensor=self.return_tensor,
                return_width=True,
            )

        self.image_height = image_height
        self.max_image_width = max_image_width
        self.channels = channels
        self.pad_value = pad_value
        self.keep_aspect_ratio = keep_aspect_ratio

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        image_path = Path(record.image_path)

        with Image.open(image_path) as img:
            img.load()
            orig_width, orig_height = img.size
            transformed = self.transform(img)

        if isinstance(transformed, tuple) and len(transformed) == 2:
            image, valid_width = transformed
            image_width = int(valid_width)
        else:
            image = transformed
            if isinstance(self.transform, ReceiptImageTransform):
                image_width = compute_resized_width(
                    orig_width=orig_width,
                    orig_height=orig_height,
                    image_height=self.transform.image_height,
                    max_image_width=self.transform.max_image_width,
                    keep_aspect_ratio=self.transform.keep_aspect_ratio,
                )
            elif hasattr(image, "shape"):
                image_width = int(image.shape[-1])
            elif isinstance(image, Image.Image):
                image_width = int(image.size[0])
            else:
                raise TypeError(
                    f"Cannot determine image width from transform output of type {type(image)!r}."
                )

        normalized_text = self.vocab.normalize(record.text)
        target_ids = self.vocab.encode(normalized_text)
        use_torch = TORCH_AVAILABLE and isinstance(image, torch.Tensor)
        if use_torch:
            target: Any = torch.tensor(target_ids, dtype=torch.long)
        else:
            target = np.asarray(target_ids, dtype=np.int64)

        return {
            "image": image,
            "image_width": image_width,
            "target": target,
            "target_length": len(target_ids),
            "text": normalized_text,
            "receipt_id": record.receipt_id,
            "image_path": str(record.image_path),
        }


def ctc_collate_fn(
    batch: Sequence[Mapping[str, Any]],
    *,
    max_image_width: int | None = None,
    pad_fill_values: Sequence[float] | float | None = None,
) -> dict[str, Any]:
    """Collate variable-width OCR samples into a right-padded CTC batch.

    Args:
        batch: Non-empty sequence of sample dicts from ``KorieOCRDataset``.
        max_image_width: If set, right-pad all images to this fixed width
            (must be >= every image width in the batch). If ``None``, right-pad
            to the maximum image width present in the batch.
        pad_fill_values: Scalar or per-channel float values used to fill padded
            columns. Defaults to the ImageNet/grayscale normalized value of
            white (``pad_value=255``).

    Returns:
        Dict with keys ``images`` (B, C, H, W), ``image_widths`` (B,),
        ``targets`` (sum(target_lengths),), ``target_lengths`` (B,),
        ``texts`` (list[str]), ``receipt_ids`` (list[str]), and
        ``image_paths`` (list[str]).
    """
    if not batch:
        raise ValueError("ctc_collate_fn received an empty batch.")

    raw_images = [item["image"] for item in batch]
    use_torch = TORCH_AVAILABLE and isinstance(raw_images[0], torch.Tensor)

    first_shape = raw_images[0].shape
    if len(first_shape) != 3:
        raise ValueError(f"Expected CHW image tensors/arrays, got shape {first_shape}.")
    channels, height, _ = first_shape

    widths_in_batch = [int(img.shape[2]) for img in raw_images]
    for img in raw_images:
        if img.shape[0] != channels or img.shape[1] != height:
            raise ValueError(
                f"Inconsistent image (C, H) in batch: expected ({channels}, {height}), "
                f"got ({img.shape[0]}, {img.shape[1]})."
            )

    batch_max_w = max(widths_in_batch)
    if max_image_width is not None:
        if batch_max_w > max_image_width:
            raise ValueError(
                f"Batch contains image of width {batch_max_w} > max_image_width={max_image_width}."
            )
        target_width = int(max_image_width)
    else:
        target_width = batch_max_w

    if pad_fill_values is None:
        fill_per_channel = normalized_pad_values(pad_value=255, channels=channels)
    elif isinstance(pad_fill_values, (int, float)):
        fill_per_channel = tuple(float(pad_fill_values) for _ in range(channels))
    else:
        fill_per_channel = tuple(float(v) for v in pad_fill_values)
        if len(fill_per_channel) != channels:
            raise ValueError(
                f"pad_fill_values length ({len(fill_per_channel)}) must match channels ({channels})."
            )

    batch_size = len(batch)
    image_widths_list = [int(item["image_width"]) for item in batch]
    target_lengths_list = [int(item["target_length"]) for item in batch]
    texts = [str(item["text"]) for item in batch]
    receipt_ids = [str(item["receipt_id"]) for item in batch]
    image_paths = [str(item["image_path"]) for item in batch]

    if use_torch:
        padded_images = torch.empty(
            (batch_size, channels, height, target_width),
            dtype=raw_images[0].dtype,
        )
        for c, fill_val in enumerate(fill_per_channel):
            padded_images[:, c, :, :] = fill_val
        for i, img in enumerate(raw_images):
            w = img.shape[2]
            padded_images[i, :, :, :w] = img

        image_widths: Any = torch.tensor(image_widths_list, dtype=torch.long)
        target_lengths: Any = torch.tensor(target_lengths_list, dtype=torch.long)
        target_tensors = [
            item["target"].to(dtype=torch.long)
            if isinstance(item["target"], torch.Tensor)
            else torch.tensor(item["target"], dtype=torch.long)
            for item in batch
        ]
        targets: Any = (
            torch.cat(target_tensors, dim=0)
            if any(t.numel() > 0 for t in target_tensors)
            else torch.empty((0,), dtype=torch.long)
        )
    else:
        padded_images = np.empty(
            (batch_size, channels, height, target_width),
            dtype=np.float32,
        )
        for c, fill_val in enumerate(fill_per_channel):
            padded_images[:, c, :, :] = fill_val
        for i, img in enumerate(raw_images):
            arr = np.asarray(img, dtype=np.float32)
            w = arr.shape[2]
            padded_images[i, :, :, :w] = arr

        image_widths = np.asarray(image_widths_list, dtype=np.int64)
        target_lengths = np.asarray(target_lengths_list, dtype=np.int64)
        target_arrays = [np.asarray(item["target"], dtype=np.int64).reshape(-1) for item in batch]
        targets = (
            np.concatenate(target_arrays, axis=0)
            if any(a.size > 0 for a in target_arrays)
            else np.empty((0,), dtype=np.int64)
        )

    return {
        "images": padded_images,
        "image_widths": image_widths,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": texts,
        "receipt_ids": receipt_ids,
        "image_paths": image_paths,
    }


def make_ctc_collate_fn(
    *,
    max_image_width: int | None = None,
    pad_fill_values: Sequence[float] | float | None = None,
) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]]:
    """Return a picklable CTC collate callable configured with width/padding options."""
    return partial(
        ctc_collate_fn,
        max_image_width=max_image_width,
        pad_fill_values=pad_fill_values,
    )


def create_dataloaders(
    cfg: Mapping[str, Any],
    splits: Mapping[str, Sequence[SampleRecord]],
    vocab: CharVocab,
    *,
    fixed_width: bool = False,
    train_transform: Callable[[Image.Image], Any] | None = None,
    eval_transform: Callable[[Image.Image], Any] | None = None,
) -> dict[str, Any]:
    """Build PyTorch DataLoaders for each split present in ``splits``.

    Args:
        cfg: Parsed configuration dictionary (e.g. from ``configs/base.yaml``).
        splits: Mapping of split name (``train``, ``val``, ``test``) to ``SampleRecord`` list.
        vocab: Character vocabulary used for encoding targets.
        fixed_width: If True, pad every batch to ``data.max_image_width``;
            otherwise pad dynamically to the max width in each batch.
        train_transform: Optional custom transform override for the train split.
        eval_transform: Optional custom transform override for non-train splits.

    Returns:
        Dictionary mapping each split name in ``splits`` to a ``torch.utils.data.DataLoader``.

    Raises:
        ImportError: If PyTorch is not installed in the current environment.
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for create_dataloaders; install torch or use "
            "KorieOCRDataset and ctc_collate_fn directly."
        )

    data_cfg = cfg.get("data", {})
    train_split_name = str(data_cfg.get("train_split", "train"))
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True))
    max_image_width = int(data_cfg.get("max_image_width", 384))
    channels = int(data_cfg.get("channels", 3))
    pad_value = int(data_cfg.get("pad_value", 255))

    default_train_tf, default_eval_tf = build_transforms_from_config(
        dict(cfg),
        pad_to_max_width=fixed_width,
        return_tensor=True,
        return_width=True,
    )
    resolved_train_tf = train_transform if train_transform is not None else default_train_tf
    resolved_eval_tf = eval_transform if eval_transform is not None else default_eval_tf

    pad_fill = (
        resolved_eval_tf.pad_fill_values
        if isinstance(resolved_eval_tf, ReceiptImageTransform)
        else normalized_pad_values(pad_value=pad_value, channels=channels)
    )
    collate = make_ctc_collate_fn(
        max_image_width=max_image_width if fixed_width else None,
        pad_fill_values=pad_fill,
    )

    loaders: dict[str, Any] = {}
    for split_name, records in splits.items():
        is_train = split_name == train_split_name
        dataset = KorieOCRDataset(
            records=records,
            vocab=vocab,
            transform=resolved_train_tf if is_train else resolved_eval_tf,
            return_tensor=True,
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate,
        )
    return loaders
