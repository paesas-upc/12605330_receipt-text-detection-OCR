"""Evaluation metrics (CER, WER, exact match) and text normalization for OCR."""

from __future__ import annotations

import unicodedata
from typing import Any, Sequence

try:
    import editdistance as _editdistance
except ImportError:  # pragma: no cover - exercised when editdistance is absent
    _editdistance = None

_FULLWIDTH_EXTRA_MAP: dict[int, str] = {
    0x3000: " ",       # Ideographic (fullwidth) space -> ASCII space
    0xFFE0: "\u00a2",  # Fullwidth cent sign -> ¢
    0xFFE1: "\u00a3",  # Fullwidth pound sign -> £
    0xFFE5: "\u00a5",  # Fullwidth yen sign -> ¥
    0xFFE6: "\u20a9",  # Fullwidth won sign -> ₩
}


def _fullwidth_to_halfwidth(text: str) -> str:
    """Convert fullwidth ASCII, fullwidth space, and common currency signs to halfwidth."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        elif code in _FULLWIDTH_EXTRA_MAP:
            out.append(_FULLWIDTH_EXTRA_MAP[code])
        else:
            out.append(ch)
    return "".join(out)


def normalize_eval_text(
    text: str,
    unicode_normalization: str | None = "NFC",
    fullwidth_to_halfwidth: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """Normalize prediction or reference text prior to CER/WER evaluation.

    Args:
        text: Input string to normalize.
        unicode_normalization: Unicode normalization form (e.g. ``'NFC'``) or
            ``None`` to skip Unicode normalization.
        fullwidth_to_halfwidth: If ``True``, convert fullwidth ASCII characters,
            fullwidth space, and fullwidth currency symbols (e.g. ``￦``) to
            their halfwidth equivalents without decomposing Hangul syllables.
        collapse_whitespace: If ``True``, collapse consecutive whitespace runs
            to a single ASCII space and strip leading/trailing whitespace.

    Returns:
        Normalized string.
    """
    result = text
    if unicode_normalization:
        result = unicodedata.normalize(unicode_normalization, result)
    if fullwidth_to_halfwidth:
        result = _fullwidth_to_halfwidth(result)
    if collapse_whitespace:
        result = " ".join(result.split())
    return result


def _levenshtein_dp(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Pure-Python O(min(m, n))-space Levenshtein edit distance."""
    if seq_a == seq_b:
        return 0
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = curr
    return prev[len_b]


def edit_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute Levenshtein edit distance between two sequences (strings or token lists).

    Uses the ``editdistance`` C extension if installed, otherwise falls back to
    a pure-Python dynamic programming implementation.
    """
    if _editdistance is not None:
        return int(_editdistance.eval(seq_a, seq_b))
    return _levenshtein_dp(seq_a, seq_b)


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
    **norm_kwargs: Any,
) -> dict[str, Any]:
    """Evaluate OCR predictions against references and return aggregate metrics.

    Args:
        predictions: Predicted strings.
        references: Ground-truth reference strings.
        **norm_kwargs: Keyword arguments forwarded to :func:`normalize_eval_text`.

    Returns:
        Dictionary with keys: ``cer``, ``wer``, ``exact_match``, ``num_samples``,
        ``char_edits``, ``total_chars``, ``word_edits``, ``total_words``.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references must have the same length, "
            f"got {len(predictions)} and {len(references)}."
        )

    num_samples = len(references)
    if num_samples == 0:
        return {
            "cer": 0.0,
            "wer": 0.0,
            "exact_match": 0.0,
            "num_samples": 0,
            "char_edits": 0,
            "total_chars": 0,
            "word_edits": 0,
            "total_words": 0,
        }

    char_edits = 0
    total_chars = 0
    word_edits = 0
    total_words = 0
    exact_matches = 0

    for pred, ref in zip(predictions, references):
        norm_pred = normalize_eval_text(pred, **norm_kwargs)
        norm_ref = normalize_eval_text(ref, **norm_kwargs)

        if norm_pred == norm_ref:
            exact_matches += 1

        char_edits += edit_distance(norm_pred, norm_ref)
        total_chars += len(norm_ref)

        pred_words = norm_pred.split()
        ref_words = norm_ref.split()
        word_edits += edit_distance(pred_words, ref_words)
        total_words += len(ref_words)

    if total_chars > 0:
        cer = char_edits / total_chars
    else:
        cer = 0.0 if char_edits == 0 else 1.0

    if total_words > 0:
        wer = word_edits / total_words
    else:
        wer = 0.0 if word_edits == 0 else 1.0

    exact_match = exact_matches / num_samples

    return {
        "cer": cer,
        "wer": wer,
        "exact_match": exact_match,
        "num_samples": num_samples,
        "char_edits": char_edits,
        "total_chars": total_chars,
        "word_edits": word_edits,
        "total_words": total_words,
    }


def compute_cer(
    predictions: Sequence[str],
    references: Sequence[str],
    **norm_kwargs: Any,
) -> float:
    """Compute corpus-level Character Error Rate (CER)."""
    return float(evaluate_predictions(predictions, references, **norm_kwargs)["cer"])


def compute_wer(
    predictions: Sequence[str],
    references: Sequence[str],
    **norm_kwargs: Any,
) -> float:
    """Compute corpus-level Word Error Rate (WER)."""
    return float(evaluate_predictions(predictions, references, **norm_kwargs)["wer"])
