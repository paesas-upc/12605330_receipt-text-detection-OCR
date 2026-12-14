"""Vocabulary expansion, weight-preserving transfer learning, and exact receipt-disjoint splits."""

from __future__ import annotations

import contextlib
import random
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.data.splits import (
    SampleRecord,
    _allocate_split_counts,
    check_receipt_disjointness,
)
from src.data.vocab import CharVocab, normalize_text
from src.models.backbone import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch
else:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]

_CLASSIFIER_WEIGHT_KEY = "classifier.weight"
_CLASSIFIER_BIAS_KEY = "classifier.bias"


def _is_torch_tensor(value: Any) -> bool:
    return bool(TORCH_AVAILABLE and torch is not None and isinstance(value, torch.Tensor))


def _clone_like(tensor: Any) -> Any:
    if _is_torch_tensor(tensor):
        return tensor.detach().clone()
    if isinstance(tensor, np.ndarray):
        return tensor.copy()
    raise TypeError(f"Unsupported tensor type for transfer learning: {type(tensor)!r}.")


def _copy_tensor_to_target(src: Any, dst: Any) -> Any:
    if _is_torch_tensor(dst):
        if _is_torch_tensor(src):
            return src.detach().clone().to(device=dst.device, dtype=dst.dtype)
        return torch.as_tensor(src, device=dst.device, dtype=dst.dtype).clone()
    if isinstance(dst, np.ndarray):
        src_arr = src.detach().cpu().numpy() if _is_torch_tensor(src) else np.asarray(src)
        return np.array(src_arr, dtype=dst.dtype, copy=True)
    raise TypeError(f"Unsupported target tensor type: {type(dst)!r}.")


def _shape_tuple(tensor: Any) -> tuple[int, ...]:
    if hasattr(tensor, "shape"):
        return tuple(int(dim) for dim in tensor.shape)
    raise TypeError(f"Expected tensor/array with .shape attribute, got {type(tensor)!r}.")


def expand_vocab_and_build_mapping(
    base_vocab: CharVocab,
    new_texts: Iterable[str],
    *,
    min_freq: int = 1,
) -> tuple[CharVocab, dict[int, int]]:
    """Expand ``base_vocab`` with new NFC characters from ``new_texts``.

    All tokens from ``base_vocab`` are preserved at their exact original indices
    (``0..len(base_vocab)-1``). Newly observed Unicode NFC characters (e.g.
    Latin letters ``a-z``/``A-Z``, German umlauts ``ä``, ``ö``, ``ü``, ``ß``,
    and ``€``) meeting ``min_freq`` are deterministically sorted and appended.

    Args:
        base_vocab: Pre-trained base character vocabulary (e.g. KORIE vocab).
        new_texts: Iterable of target training transcriptions.
        min_freq: Minimum character occurrence count in ``new_texts`` required
            to append a new character (default: 1).

    Returns:
        Tuple ``(expanded_vocab, old_to_new_id_map)`` where ``old_to_new_id_map``
        maps every token ID in ``base_vocab`` to its index in ``expanded_vocab``.
    """
    if not isinstance(base_vocab, CharVocab):
        raise TypeError(f"base_vocab must be a CharVocab instance, got {type(base_vocab)!r}.")
    if int(min_freq) < 1:
        raise ValueError(f"min_freq must be >= 1, got {min_freq}.")

    min_freq_int = int(min_freq)
    norm_form = (
        base_vocab.unicode_normalization
        if base_vocab.unicode_normalization is not None
        else "NFC"
    )

    counter: Counter[str] = Counter()
    for text in new_texts:
        if not text:
            continue
        normalized = normalize_text(str(text), norm_form)
        counter.update(normalized)

    existing_tokens = set(base_vocab.itos)
    reserved = {base_vocab.blank_token, base_vocab.unk_token}
    new_chars = sorted(
        ch
        for ch, freq in counter.items()
        if freq >= min_freq_int and ch not in existing_tokens and ch not in reserved
    )

    expanded_vocab = CharVocab(
        tokens=list(base_vocab.itos[2:]) + new_chars,
        blank_token=base_vocab.blank_token,
        unk_token=base_vocab.unk_token,
        unicode_normalization=base_vocab.unicode_normalization,
    )

    if expanded_vocab.itos[: len(base_vocab)] != base_vocab.itos:
        raise RuntimeError(
            "Vocab expansion failed invariant: base_vocab token indices were not preserved."
        )

    old_to_new_id_map: dict[int, int] = {
        old_idx: expanded_vocab.stoi[token]
        for old_idx, token in enumerate(base_vocab.itos)
    }
    return expanded_vocab, old_to_new_id_map


def adapt_ocr_model_for_expanded_vocab(
    model: Any,
    old_state_dict: Mapping[str, Any],
    old_vocab: CharVocab,
    new_vocab: CharVocab,
) -> dict[str, Any]:
    """Transfer weights from a base checkpoint into a model with an expanded vocabulary.

    Loads all shape-compatible ``backbone`` and ``sequence_head`` parameters from
    ``old_state_dict``, and copies every shared character row of ``classifier.weight``
    and ``classifier.bias`` matched by token string between ``old_vocab`` and
    ``new_vocab`` (preserving ``<blank>``=0, ``<unk>``=1, digits ``0-9``, punctuation,
    and any shared letters). Newly added character rows keep their fresh random
    initialization in ``model``.

    Args:
        model: Target OCR model initialized with ``vocab_size=len(new_vocab)``.
        old_state_dict: Source model ``state_dict`` (or full checkpoint dict
            containing ``"model_state_dict"``).
        old_vocab: Vocabulary corresponding to ``old_state_dict``.
        new_vocab: Target (expanded) vocabulary corresponding to ``model``.

    Returns:
        Stats dictionary with keys ``copied_vocab_tokens``, ``new_vocab_tokens``,
        ``loaded_param_keys``, ``skipped_param_keys``, ``old_vocab_size``, and
        ``new_vocab_size``.
    """
    if not hasattr(model, "state_dict") or not callable(model.state_dict):
        raise TypeError(f"model must provide a callable .state_dict(), got {type(model)!r}.")
    if not hasattr(model, "load_state_dict") or not callable(model.load_state_dict):
        raise TypeError(f"model must provide a callable .load_state_dict(), got {type(model)!r}.")
    if not isinstance(old_state_dict, Mapping):
        raise TypeError(f"old_state_dict must be a Mapping, got {type(old_state_dict)!r}.")
    if not isinstance(old_vocab, CharVocab):
        raise TypeError(f"old_vocab must be a CharVocab, got {type(old_vocab)!r}.")
    if not isinstance(new_vocab, CharVocab):
        raise TypeError(f"new_vocab must be a CharVocab, got {type(new_vocab)!r}.")

    raw_src: Mapping[str, Any] = (
        old_state_dict["model_state_dict"]
        if "model_state_dict" in old_state_dict
        and isinstance(old_state_dict["model_state_dict"], Mapping)
        else old_state_dict
    )

    target_state: dict[str, Any] = dict(model.state_dict())

    # Normalize optional DistributedDataParallel / DataParallel 'module.' prefixes.
    src_state: dict[str, Any] = {}
    for key, value in raw_src.items():
        if key in target_state:
            src_state[key] = value
        elif key.startswith("module.") and key[len("module.") :] in target_state:
            src_state[key[len("module.") :]] = value
        else:
            src_state[key] = value

    shared_token_pairs: list[tuple[int, int]] = []
    for old_idx, token in enumerate(old_vocab.itos):
        new_idx = new_vocab.stoi.get(token)
        if new_idx is not None:
            shared_token_pairs.append((old_idx, new_idx))

    copied_vocab_tokens = len(shared_token_pairs)
    new_vocab_tokens = len(new_vocab) - copied_vocab_tokens

    loaded_param_keys: list[str] = []
    skipped_param_keys: list[str] = []
    updated_state: dict[str, Any] = {}

    no_grad_ctx = (
        torch.no_grad()
        if (TORCH_AVAILABLE and torch is not None)
        else contextlib.nullcontext()
    )

    with no_grad_ctx:
        for key, dst_tensor in target_state.items():
            if key not in src_state:
                updated_state[key] = _clone_like(dst_tensor)
                skipped_param_keys.append(key)
                continue

            src_tensor = src_state[key]
            src_shape = _shape_tuple(src_tensor)
            dst_shape = _shape_tuple(dst_tensor)

            if key == _CLASSIFIER_WEIGHT_KEY:
                if len(src_shape) != 2 or len(dst_shape) != 2:
                    updated_state[key] = _clone_like(dst_tensor)
                    skipped_param_keys.append(key)
                    continue
                if src_shape[0] != len(old_vocab):
                    raise ValueError(
                        f"old_state_dict[{key!r}] row count ({src_shape[0]}) does not match "
                        f"len(old_vocab) ({len(old_vocab)})."
                    )
                if dst_shape[0] != len(new_vocab):
                    raise ValueError(
                        f"model[{key!r}] row count ({dst_shape[0]}) does not match "
                        f"len(new_vocab) ({len(new_vocab)})."
                    )
                if src_shape[1] != dst_shape[1]:
                    updated_state[key] = _clone_like(dst_tensor)
                    skipped_param_keys.append(key)
                    continue

                adapted_weight = _clone_like(dst_tensor)
                src_converted = _copy_tensor_to_target(src_tensor, dst_tensor)
                for old_idx, new_idx in shared_token_pairs:
                    adapted_weight[new_idx] = src_converted[old_idx]
                updated_state[key] = adapted_weight
                loaded_param_keys.append(key)
                continue

            if key == _CLASSIFIER_BIAS_KEY:
                if len(src_shape) != 1 or len(dst_shape) != 1:
                    updated_state[key] = _clone_like(dst_tensor)
                    skipped_param_keys.append(key)
                    continue
                if src_shape[0] != len(old_vocab):
                    raise ValueError(
                        f"old_state_dict[{key!r}] length ({src_shape[0]}) does not match "
                        f"len(old_vocab) ({len(old_vocab)})."
                    )
                if dst_shape[0] != len(new_vocab):
                    raise ValueError(
                        f"model[{key!r}] length ({dst_shape[0]}) does not match "
                        f"len(new_vocab) ({len(new_vocab)})."
                    )

                adapted_bias = _clone_like(dst_tensor)
                src_converted = _copy_tensor_to_target(src_tensor, dst_tensor)
                for old_idx, new_idx in shared_token_pairs:
                    adapted_bias[new_idx] = src_converted[old_idx]
                updated_state[key] = adapted_bias
                loaded_param_keys.append(key)
                continue

            if src_shape == dst_shape:
                updated_state[key] = _copy_tensor_to_target(src_tensor, dst_tensor)
                loaded_param_keys.append(key)
            else:
                updated_state[key] = _clone_like(dst_tensor)
                skipped_param_keys.append(key)

        for key in src_state:
            if key not in target_state and key not in skipped_param_keys:
                skipped_param_keys.append(key)

        model.load_state_dict(updated_state, strict=True)

    return {
        "copied_vocab_tokens": copied_vocab_tokens,
        "new_vocab_tokens": new_vocab_tokens,
        "old_vocab_size": len(old_vocab),
        "new_vocab_size": len(new_vocab),
        "loaded_param_keys": loaded_param_keys,
        "skipped_param_keys": skipped_param_keys,
    }


def build_exact_receipt_splits(
    records: Iterable[SampleRecord] | Mapping[str, Sequence[SampleRecord]],
    *,
    train_receipts: int = 15,
    val_receipts: int = 3,
    test_receipts: int = 6,
    seed: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Build strict receipt-disjoint ``train``/``val``/``test`` splits with exact receipt counts.

    When the number of unique receipts in ``records`` equals
    ``train_receipts + val_receipts + test_receipts``, assigns exact receipt
    counts ``(train_receipts, val_receipts, test_receipts)``. Otherwise, falls
    back to proportional allocation using the ratio of those counts. Asserts
    zero receipt overlap across all three splits.
    """
    n_train_target = int(train_receipts)
    n_val_target = int(val_receipts)
    n_test_target = int(test_receipts)

    if n_train_target < 0 or n_val_target < 0 or n_test_target < 0:
        raise ValueError(
            "Receipt split counts must be non-negative, got "
            f"({n_train_target}, {n_val_target}, {n_test_target})."
        )
    target_total = n_train_target + n_val_target + n_test_target
    if target_total <= 0:
        raise ValueError("Sum of train_receipts + val_receipts + test_receipts must be > 0.")

    if isinstance(records, Mapping):
        flat_records: list[SampleRecord] = [
            rec for split_records in records.values() for rec in split_records
        ]
    else:
        flat_records = list(records)

    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in flat_records:
        grouped[rec.receipt_id].append(rec)

    receipt_ids = sorted(grouped.keys())
    n_receipts = len(receipt_ids)

    rng = random.Random(int(seed))
    rng.shuffle(receipt_ids)

    if n_receipts == 0:
        n_train, n_val, n_test = 0, 0, 0
    elif n_receipts == target_total:
        n_train, n_val, n_test = n_train_target, n_val_target, n_test_target
    else:
        n_train, n_val, n_test = _allocate_split_counts(
            n_receipts,
            n_train_target / target_total,
            n_val_target / target_total,
            n_test_target / target_total,
        )

    split_receipt_ids = {
        "train": receipt_ids[:n_train],
        "val": receipt_ids[n_train : n_train + n_val],
        "test": receipt_ids[n_train + n_val : n_train + n_val + n_test],
    }

    result: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    for split_name in ("train", "val", "test"):
        for receipt_id in split_receipt_ids[split_name]:
            for rec in grouped[receipt_id]:
                result[split_name].append(
                    SampleRecord(
                        image_path=rec.image_path,
                        text=rec.text,
                        receipt_id=rec.receipt_id,
                        split=split_name,
                        field_type=rec.field_type,
                        source_type=rec.source_type,
                    )
                )
        result[split_name].sort(key=lambda rec: (rec.receipt_id, rec.image_path))

    disjoint_info = check_receipt_disjointness(result)
    if not disjoint_info["is_disjoint"]:
        raise AssertionError(
            f"Receipt overlap detected across splits: {disjoint_info['overlaps']}"
        )

    return result


__all__ = [
    "TORCH_AVAILABLE",
    "adapt_ocr_model_for_expanded_vocab",
    "build_exact_receipt_splits",
    "expand_vocab_and_build_mapping",
]
