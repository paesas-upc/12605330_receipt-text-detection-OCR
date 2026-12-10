"""Evaluation metrics (CER, WER) and CTC decoding utilities."""

from src.evaluation.decoder import ctc_beam_search_decode, ctc_greedy_decode
from src.evaluation.metrics import (
    classify_length_bucket,
    classify_script_type,
    compute_cer,
    compute_wer,
    edit_distance,
    evaluate_predictions,
    evaluate_predictions_by_subset,
    infer_field_type_from_path,
    normalize_eval_text,
)

__all__ = [
    "ctc_greedy_decode",
    "ctc_beam_search_decode",
    "normalize_eval_text",
    "edit_distance",
    "compute_cer",
    "compute_wer",
    "evaluate_predictions",
    "classify_script_type",
    "classify_length_bucket",
    "infer_field_type_from_path",
    "evaluate_predictions_by_subset",
]
