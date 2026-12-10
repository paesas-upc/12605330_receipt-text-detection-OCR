"""Evaluation metrics (CER, WER, exact match) and text normalization for OCR."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path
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


_LINE_SUFFIX_RE = re.compile(r"_line\d+$", flags=re.IGNORECASE)

_CANONICAL_SOURCE_TYPES: tuple[str, ...] = (
    "single_line",
    "split_from_multiline",
    "multiline_unsplit",
)
_CANONICAL_LENGTH_BUCKETS: tuple[str, ...] = ("1-4", "5-10", "11-20", "21+")
_CANONICAL_SCRIPT_TYPES: tuple[str, ...] = ("digits_only", "has_hangul", "latin_or_mixed")


def _is_hangul_char(ch: str) -> bool:
    """Return True if ``ch`` is a Hangul syllable or Jamo character."""
    code = ord(ch)
    return (
        (0xAC00 <= code <= 0xD7A3)  # Hangul Syllables
        or (0x1100 <= code <= 0x11FF)  # Hangul Jamo
        or (0x3130 <= code <= 0x318F)  # Hangul Compatibility Jamo
        or (0xA960 <= code <= 0xA97F)  # Hangul Jamo Extended-A
        or (0xD7B0 <= code <= 0xD7FF)  # Hangul Jamo Extended-B
    )


def classify_script_type(text: str) -> str:
    """Classify text script into ``'digits_only'``, ``'has_hangul'``, or ``'latin_or_mixed'``.

    - ``'has_hangul'``: contains at least one Hangul syllable or Jamo character.
    - ``'digits_only'``: contains at least one digit, no Hangul, and no alphabetic characters
      (punctuation/currency/separators like ``,``, ``.``, ``-``, ``:``, ``/``, ``₩`` are allowed).
    - ``'latin_or_mixed'``: all other strings (Latin text, alphanumeric without Hangul, empty/symbols).
    """
    normalized = normalize_eval_text(text)
    if any(_is_hangul_char(ch) for ch in normalized):
        return "has_hangul"
    has_digit = any(ch.isdigit() for ch in normalized)
    has_alpha = any(ch.isalpha() for ch in normalized)
    if has_digit and not has_alpha:
        return "digits_only"
    return "latin_or_mixed"


def classify_length_bucket(text: str) -> str:
    """Bucket text length into ``'1-4'``, ``'5-10'``, ``'11-20'``, or ``'21+'``."""
    length = len(text)
    if length <= 4:
        return "1-4"
    if length <= 10:
        return "5-10"
    if length <= 20:
        return "11-20"
    return "21+"


def infer_field_type_from_path(image_path: str | Path | None) -> str:
    """Infer KORIE field type from an image filename stem after the first underscore.

    Examples:
        ``data/korie/ocr/test/IMG00317_Item_Unit_Price.jpg`` -> ``'Item_Unit_Price'``
        ``split_crops/IMG00317_Item_Unit_Price_line01.jpg`` -> ``'Item_Unit_Price'``
        ``img1.jpg`` -> ``'unknown'``
    """
    if image_path is None:
        return "unknown"
    raw = str(image_path).strip()
    if not raw:
        return "unknown"
    stem = Path(raw).stem
    if "_" not in stem:
        return "unknown"
    field = stem.split("_", 1)[1].strip()
    field = _LINE_SUFFIX_RE.sub("", field).strip("_")
    return field if field else "unknown"


def _evaluate_grouped_indices(
    groups: dict[str, list[int]],
    predictions: Sequence[str],
    references: Sequence[str],
    canonical_order: tuple[str, ...] = (),
    **norm_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    ordered_keys: list[str] = [k for k in canonical_order if k in groups]
    remaining = sorted(k for k in groups if k not in canonical_order)
    ordered_keys.extend(remaining)

    out: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        idxs = groups[key]
        sub_preds = [predictions[i] for i in idxs]
        sub_refs = [references[i] for i in idxs]
        out[key] = evaluate_predictions(sub_preds, sub_refs, **norm_kwargs)
    return out


def evaluate_predictions_by_subset(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    source_types: Sequence[str] | None = None,
    field_types: Sequence[str | None] | None = None,
    image_paths: Sequence[str | Path] | None = None,
    **norm_kwargs: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate OCR predictions broken down by source_type, field_type, length_bucket, and script_type.

    Args:
        predictions: Predicted strings.
        references: Ground-truth reference strings.
        source_types: Optional per-sample source types (e.g. ``'single_line'``,
            ``'split_from_multiline'``, ``'multiline_unsplit'``). Defaults to ``'single_line'``.
        field_types: Optional per-sample field types. Missing entries fall back to
            :func:`infer_field_type_from_path` when ``image_paths`` is provided, else ``'unknown'``.
        image_paths: Optional per-sample image paths used to infer ``field_type`` when absent.
        **norm_kwargs: Keyword arguments forwarded to :func:`normalize_eval_text`.

    Returns:
        Dictionary with keys ``'source_type'``, ``'field_type'``, ``'length_bucket'``,
        and ``'script_type'``, each mapping subset labels to :func:`evaluate_predictions`
        metric dicts (containing ``cer``, ``wer``, ``exact_match``, ``num_samples``, etc.).
    """
    n = len(predictions)
    if n != len(references):
        raise ValueError(
            f"predictions and references must have the same length, "
            f"got {n} and {len(references)}."
        )
    if source_types is not None and len(source_types) != n:
        raise ValueError(
            f"source_types must match predictions length ({n}), got {len(source_types)}."
        )
    if field_types is not None and len(field_types) != n:
        raise ValueError(
            f"field_types must match predictions length ({n}), got {len(field_types)}."
        )
    if image_paths is not None and len(image_paths) != n:
        raise ValueError(
            f"image_paths must match predictions length ({n}), got {len(image_paths)}."
        )

    if n == 0:
        return {
            "source_type": {},
            "field_type": {},
            "length_bucket": {},
            "script_type": {},
        }

    by_source: dict[str, list[int]] = defaultdict(list)
    by_field: dict[str, list[int]] = defaultdict(list)
    by_length: dict[str, list[int]] = defaultdict(list)
    by_script: dict[str, list[int]] = defaultdict(list)

    for idx, ref in enumerate(references):
        norm_ref = normalize_eval_text(ref, **norm_kwargs)

        src = str(source_types[idx]).strip() if source_types is not None and source_types[idx] else "single_line"
        by_source[src].append(idx)

        fld: str | None = None
        if field_types is not None and field_types[idx]:
            fld = str(field_types[idx]).strip()
        if not fld and image_paths is not None:
            fld = infer_field_type_from_path(image_paths[idx])
        by_field[fld or "unknown"].append(idx)

        by_length[classify_length_bucket(norm_ref)].append(idx)
        by_script[classify_script_type(norm_ref)].append(idx)

    return {
        "source_type": _evaluate_grouped_indices(
            by_source, predictions, references, canonical_order=_CANONICAL_SOURCE_TYPES, **norm_kwargs
        ),
        "field_type": _evaluate_grouped_indices(
            by_field, predictions, references, **norm_kwargs
        ),
        "length_bucket": _evaluate_grouped_indices(
            by_length, predictions, references, canonical_order=_CANONICAL_LENGTH_BUCKETS, **norm_kwargs
        ),
        "script_type": _evaluate_grouped_indices(
            by_script, predictions, references, canonical_order=_CANONICAL_SCRIPT_TYPES, **norm_kwargs
        ),
    }
