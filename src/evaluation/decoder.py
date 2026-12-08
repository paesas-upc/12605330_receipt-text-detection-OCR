"""CTC decoding utilities (greedy and prefix beam search) for receipt OCR."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _to_numpy(array_like: Any) -> np.ndarray:
    """Convert a NumPy array, PyTorch tensor, or array-like object to a NumPy array."""
    if hasattr(array_like, "detach"):
        array_like = array_like.detach()
    if hasattr(array_like, "cpu"):
        array_like = array_like.cpu()
    if hasattr(array_like, "numpy"):
        return np.asarray(array_like.numpy())
    return np.asarray(array_like)


def _prepare_batch_array(
    array_like: Any,
    input_lengths: Sequence[int] | Any | None,
    time_major: bool,
) -> tuple[np.ndarray, list[int]]:
    """Normalize input array to shape ``(B, T, C)`` and resolve per-sample lengths."""
    arr = _to_numpy(array_like)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3D array of shape (T, B, C) or (B, T, C), got shape {arr.shape}."
        )

    if time_major:
        # (T, B, C) -> (B, T, C)
        arr = np.transpose(arr, (1, 0, 2))

    batch_size, max_time, _ = arr.shape

    if input_lengths is None:
        lengths = [max_time] * batch_size
    else:
        raw_lengths = _to_numpy(input_lengths).reshape(-1).tolist()
        if len(raw_lengths) != batch_size:
            raise ValueError(
                f"input_lengths has {len(raw_lengths)} entries, expected batch size {batch_size}."
            )
        lengths = []
        for idx, length in enumerate(raw_lengths):
            int_len = int(length)
            if int_len < 0:
                raise ValueError(f"input_lengths[{idx}] must be >= 0, got {int_len}.")
            lengths.append(min(int_len, max_time))

    return arr, lengths


def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def ctc_greedy_decode(
    logits_or_probs: Any,
    vocab: Any,
    input_lengths: Sequence[int] | Any | None = None,
    time_major: bool = True,
) -> list[str]:
    """Decode CTC logits or probabilities using greedy argmax decoding.

    Args:
        logits_or_probs: NumPy array or PyTorch tensor of shape ``(T, B, C)`` when
            ``time_major=True``, or ``(B, T, C)`` when ``time_major=False``.
        vocab: Character vocabulary (e.g. ``CharVocab``) implementing ``decode``
            and ``blank_id``.
        input_lengths: Optional sequence/array/tensor of valid timestep counts
            per batch item.
        time_major: Whether the input has time on axis 0 (``(T, B, C)``).

    Returns:
        List of decoded strings of length ``B``.
    """
    arr, lengths = _prepare_batch_array(logits_or_probs, input_lengths, time_major=time_major)
    batch_size, max_time, num_classes = arr.shape
    if batch_size == 0:
        return []
    if max_time == 0 or num_classes == 0:
        return ["" for _ in range(batch_size)]

    best_ids = np.argmax(arr, axis=-1)  # (B, T)
    results: list[str] = []
    for sample_idx, length in enumerate(lengths):
        if length == 0:
            results.append("")
            continue
        seq = best_ids[sample_idx, :length].tolist()
        results.append(vocab.decode(seq, collapse_ctc=True))
    return results


def ctc_beam_search_decode(
    log_probs: Any,
    vocab: Any,
    input_lengths: Sequence[int] | Any | None = None,
    beam_width: int = 5,
    time_major: bool = True,
) -> list[str]:
    """Decode CTC log-probabilities using pure-Python prefix beam search.

    Args:
        log_probs: NumPy array or PyTorch tensor of log-probabilities with shape
            ``(T, B, C)`` when ``time_major=True``, or ``(B, T, C)`` when
            ``time_major=False``.
        vocab: Character vocabulary (e.g. ``CharVocab``) implementing ``decode``
            and ``blank_id``.
        input_lengths: Optional sequence/array/tensor of valid timestep counts
            per batch item.
        beam_width: Number of active prefix beams to keep at each timestep (>= 1).
        time_major: Whether the input has time on axis 0 (``(T, B, C)``).

    Returns:
        List of decoded strings of length ``B``.
    """
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}.")

    arr, lengths = _prepare_batch_array(log_probs, input_lengths, time_major=time_major)
    batch_size, max_time, num_classes = arr.shape
    if batch_size == 0:
        return []
    if max_time == 0 or num_classes == 0:
        return ["" for _ in range(batch_size)]

    blank_id = int(getattr(vocab, "blank_id", 0))
    if not (0 <= blank_id < num_classes):
        raise ValueError(
            f"blank_id={blank_id} is out of bounds for num_classes={num_classes}."
        )

    # Cap per-step candidate expansion for large vocabularies while staying exact for small ones.
    top_k = min(num_classes, max(beam_width * 3, 32))
    neg_inf = -math.inf

    results: list[str] = []
    for sample_idx, length in enumerate(lengths):
        if length == 0:
            results.append("")
            continue

        sample = arr[sample_idx, :length]  # (L, C)
        # Map prefix tuple -> (log_p_blank, log_p_non_blank)
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

        for t in range(length):
            step = sample[t]
            log_p_blank = float(step[blank_id])

            if num_classes <= top_k:
                candidate_tokens: set[int] = set(range(num_classes))
            else:
                top_indices = np.argpartition(step, -top_k)[-top_k:]
                candidate_tokens = {int(c) for c in top_indices.tolist()}
                for prefix in beams:
                    if prefix:
                        candidate_tokens.add(prefix[-1])
            candidate_tokens.discard(blank_id)

            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

            for prefix, (p_b, p_nb) in beams.items():
                p_total = _log_add(p_b, p_nb)

                # 1. Extend with blank: stays on the same prefix.
                cur_b, cur_nb = next_beams.get(prefix, (neg_inf, neg_inf))
                cur_b = _log_add(cur_b, p_total + log_p_blank)
                next_beams[prefix] = (cur_b, cur_nb)

                # 2. Extend with each candidate non-blank token.
                end_token = prefix[-1] if prefix else None
                for token_id in candidate_tokens:
                    lp = float(step[token_id])
                    if token_id == end_token:
                        # Repeating token without an intervening blank stays on prefix.
                        same_b, same_nb = next_beams.get(prefix, (neg_inf, neg_inf))
                        same_nb = _log_add(same_nb, p_nb + lp)
                        next_beams[prefix] = (same_b, same_nb)

                        # Repeating token after a blank extends prefix.
                        if p_b > neg_inf:
                            new_prefix = prefix + (token_id,)
                            ext_b, ext_nb = next_beams.get(new_prefix, (neg_inf, neg_inf))
                            ext_nb = _log_add(ext_nb, p_b + lp)
                            next_beams[new_prefix] = (ext_b, ext_nb)
                    else:
                        new_prefix = prefix + (token_id,)
                        ext_b, ext_nb = next_beams.get(new_prefix, (neg_inf, neg_inf))
                        ext_nb = _log_add(ext_nb, p_total + lp)
                        next_beams[new_prefix] = (ext_b, ext_nb)

            # Prune to top beam_width prefixes by total log-probability.
            ranked = sorted(
                next_beams.items(),
                key=lambda item: (_log_add(item[1][0], item[1][1]), item[0]),
                reverse=True,
            )
            beams = dict(ranked[:beam_width])

        best_prefix = max(
            beams.items(),
            key=lambda item: _log_add(item[1][0], item[1][1]),
        )[0]
        results.append(vocab.decode(best_prefix, collapse_ctc=False, skip_blank=True))

    return results
