"""Unit tests for CTC decoding and OCR evaluation metrics."""

from __future__ import annotations

import math
import unicodedata
import unittest

import numpy as np

from src.data.vocab import CharVocab
from src.evaluation import (
    compute_cer,
    compute_wer,
    ctc_beam_search_decode,
    ctc_greedy_decode,
    edit_distance,
    evaluate_predictions,
    normalize_eval_text,
)
from src.evaluation.metrics import _levenshtein_dp


class _FakeTensor:
    """Minimal PyTorch-like tensor stub to test tensor conversion without torch."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


def _make_log_probs_from_id_seqs(
    id_seqs: list[list[int]],
    vocab_size: int,
    *,
    peak_prob: float = 0.96,
    time_major: bool = True,
) -> np.ndarray:
    """Build synthetic CTC log-probabilities peaked at the given token ID sequences."""
    batch_size = len(id_seqs)
    max_t = max((len(seq) for seq in id_seqs), default=0)
    other_prob = (1.0 - peak_prob) / max(vocab_size - 1, 1)
    probs = np.full((batch_size, max_t, vocab_size), other_prob, dtype=np.float64)

    for b, seq in enumerate(id_seqs):
        for t, tok_id in enumerate(seq):
            probs[b, t, :] = other_prob
            probs[b, t, tok_id] = peak_prob
        # Pad remaining timesteps with blank (id=0)
        for t in range(len(seq), max_t):
            probs[b, t, :] = other_prob
            probs[b, t, 0] = peak_prob

    log_probs = np.log(probs)
    if time_major:
        return np.transpose(log_probs, (1, 0, 2))
    return log_probs


class TestCTCGreedyDecode(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = [
            "아메리카노 4,500원",
            "합계 12,000원",
            "사업자번호 123-45-67890",
            "카페라떼 5,500원",
        ]
        self.vocab = CharVocab.from_texts(self.samples)

    def test_korean_and_numeric_receipt_greedy_decode(self) -> None:
        # Construct CTC alignments with repeats, blanks, and repeated digits ("00" in 4,500원).
        enc_0 = self.vocab.encode("아메리카노 4,500원")
        enc_1 = self.vocab.encode("합계 12,000원")

        # Insert blanks between identical adjacent chars and add repeated frames
        def build_alignment(ids: list[int]) -> list[int]:
            out = [0]
            for idx in ids:
                if out and out[-1] == idx:
                    out.append(0)
                out.extend([idx, idx])
            out.append(0)
            return out

        seq_0 = build_alignment(enc_0)
        seq_1 = build_alignment(enc_1)
        log_probs = _make_log_probs_from_id_seqs([seq_0, seq_1], len(self.vocab), time_major=True)

        decoded = ctc_greedy_decode(log_probs, self.vocab, time_major=True)
        self.assertEqual(decoded, ["아메리카노 4,500원", "합계 12,000원"])

    def test_batch_first_and_input_lengths_masking(self) -> None:
        enc = self.vocab.encode("합계 12,000원")
        # Append trailing garbage tokens after valid length that must be ignored.
        garbage = self.vocab.encode("아메리카노")
        full_seq = []
        for idx in enc:
            if full_seq and full_seq[-1] == idx:
                full_seq.append(0)
            full_seq.append(idx)
        valid_len = len(full_seq)
        padded_seq = full_seq + [0] + garbage

        log_probs_btc = _make_log_probs_from_id_seqs(
            [padded_seq], len(self.vocab), time_major=False
        )
        decoded = ctc_greedy_decode(
            log_probs_btc,
            self.vocab,
            input_lengths=[valid_len],
            time_major=False,
        )
        self.assertEqual(decoded, ["합계 12,000원"])

    def test_tensor_like_input_and_edge_cases(self) -> None:
        enc = self.vocab.encode("카페라떼 5,500원")
        seq = []
        for idx in enc:
            if seq and seq[-1] == idx:
                seq.append(0)
            seq.append(idx)

        all_blanks = [0, 0, 0, 0]
        log_probs = _make_log_probs_from_id_seqs([seq, all_blanks], len(self.vocab), time_major=True)
        tensor_like = _FakeTensor(log_probs)
        lengths_tensor = _FakeTensor(np.array([len(seq), 0], dtype=np.int64))

        decoded = ctc_greedy_decode(tensor_like, self.vocab, input_lengths=lengths_tensor)
        self.assertEqual(decoded, ["카페라떼 5,500원", ""])

        # Empty batch
        empty_batch = np.zeros((5, 0, len(self.vocab)), dtype=np.float32)
        self.assertEqual(ctc_greedy_decode(empty_batch, self.vocab), [])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ctc_greedy_decode(np.zeros((4, len(self.vocab))), self.vocab)

        arr = np.zeros((4, 2, len(self.vocab)))
        with self.assertRaises(ValueError):
            ctc_greedy_decode(arr, self.vocab, input_lengths=[4])
        with self.assertRaises(ValueError):
            ctc_greedy_decode(arr, self.vocab, input_lengths=[4, -1])


class TestCTCBeamSearchDecode(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = [
            "아메리카노 4,500원",
            "합계 12,000원",
            "가나",
        ]
        self.vocab = CharVocab.from_texts(self.samples)

    def test_beam_search_matches_peaked_korean_receipt_strings(self) -> None:
        target = "아메리카노 4,500원"
        enc = self.vocab.encode(target)
        seq: list[int] = [0]
        for idx in enc:
            if seq[-1] == idx:
                seq.append(0)
            seq.extend([idx, idx])
        seq.append(0)

        log_probs = _make_log_probs_from_id_seqs([seq], len(self.vocab), time_major=True)
        decoded = ctc_beam_search_decode(log_probs, self.vocab, beam_width=5, time_major=True)
        self.assertEqual(decoded, [target])

    def test_beam_search_merges_equivalent_paths_beating_greedy(self) -> None:
        # Vocab with only blank=0, unk=1, '가'=2, '나'=3
        small_vocab = CharVocab(tokens=["가", "나"])
        ga_id = small_vocab.stoi["가"]
        na_id = small_vocab.stoi["나"]

        # Two timesteps, batch=1, classes=4.
        # Greedy picks argmax at each step: (나, blank) -> "나" with prob 0.45 * 0.45 = 0.2025.
        # Prefix "가" merges 3 alignments:
        #   (가, blank): 0.40 * 0.45 = 0.18
        #   (가, 가):    0.40 * 0.40 = 0.16
        #   (blank, 가): 0.14 * 0.40 = 0.056
        # Total P("가") = 0.396 > P("나") = 0.45*0.45 + 0.45*0.14 + 0.14*0.14 = 0.2851.
        probs = np.array(
            [
                [[0.14, 0.01, 0.40, 0.45]],  # t=0: argmax is '나' (0.45)
                [[0.45, 0.01, 0.40, 0.14]],  # t=1: argmax is blank (0.45)
            ],
            dtype=np.float64,
        )
        self.assertEqual(int(np.argmax(probs[0, 0])), na_id)
        self.assertEqual(int(np.argmax(probs[1, 0])), 0)

        log_probs = np.log(probs)
        greedy_out = ctc_greedy_decode(log_probs, small_vocab, time_major=True)
        beam_out = ctc_beam_search_decode(log_probs, small_vocab, beam_width=5, time_major=True)

        self.assertEqual(greedy_out, ["나"])
        self.assertEqual(beam_out, ["가"])
        self.assertEqual(ga_id, 2)

    def test_beam_search_batch_first_lengths_and_validation(self) -> None:
        enc = self.vocab.encode("합계 12,000원")
        seq: list[int] = []
        for idx in enc:
            if seq and seq[-1] == idx:
                seq.append(0)
            seq.append(idx)
        valid_len = len(seq)
        padded = seq + [0] + self.vocab.encode("가나")

        log_probs_btc = _make_log_probs_from_id_seqs(
            [padded, [0, 0, 0]], len(self.vocab), time_major=False
        )
        decoded = ctc_beam_search_decode(
            _FakeTensor(log_probs_btc),
            self.vocab,
            input_lengths=[valid_len, 0],
            beam_width=3,
            time_major=False,
        )
        self.assertEqual(decoded, ["합계 12,000원", ""])

        with self.assertRaises(ValueError):
            ctc_beam_search_decode(log_probs_btc, self.vocab, beam_width=0, time_major=False)


class TestNormalizationAndMetrics(unittest.TestCase):
    def test_normalize_eval_text(self) -> None:
        nfd_korean = unicodedata.normalize("NFD", "영수증  합계")
        self.assertNotEqual(nfd_korean, "영수증  합계")
        self.assertEqual(normalize_eval_text(nfd_korean), "영수증 합계")

        fullwidth = "  ＡＢＣ\u3000１２，３００￦\t\n"
        self.assertEqual(normalize_eval_text(fullwidth), "ABC 12,300₩")

        # Disable individual flags
        self.assertEqual(
            normalize_eval_text(
                fullwidth,
                unicode_normalization=None,
                fullwidth_to_halfwidth=False,
                collapse_whitespace=False,
            ),
            fullwidth,
        )
        self.assertEqual(
            normalize_eval_text("가   나", collapse_whitespace=False),
            "가   나",
        )

    def test_edit_distance_and_pure_python_dp(self) -> None:
        cases = [
            ("", "", 0),
            ("abc", "", 3),
            ("", "영수증", 3),
            ("아메리카노", "아메리카노", 0),
            ("4,500원", "4,000원", 1),
            ("kitten", "sitting", 3),
            (["합계", "12,000원"], ["합계", "12,500원"], 1),
            (["a", "b", "c"], ["a", "c"], 1),
        ]
        for a, b, expected in cases:
            self.assertEqual(edit_distance(a, b), expected)
            self.assertEqual(_levenshtein_dp(a, b), expected)

    def test_cer_wer_and_evaluate_predictions_korean_receipts(self) -> None:
        refs = [
            "아메리카노 4,500원",
            "합계 12,000원",
        ]
        preds = [
            "아메리카노 4,000원",  # 1 char edit ('5'->'0'), 1 word edit
            "합계 12,000원",      # exact match
        ]
        metrics = evaluate_predictions(preds, refs)

        expected_total_chars = len(refs[0]) + len(refs[1])
        expected_total_words = 4
        self.assertEqual(metrics["num_samples"], 2)
        self.assertEqual(metrics["char_edits"], 1)
        self.assertEqual(metrics["total_chars"], expected_total_chars)
        self.assertEqual(metrics["word_edits"], 1)
        self.assertEqual(metrics["total_words"], expected_total_words)
        self.assertTrue(math.isclose(metrics["cer"], 1 / expected_total_chars))
        self.assertTrue(math.isclose(metrics["wer"], 1 / expected_total_words))
        self.assertTrue(math.isclose(metrics["exact_match"], 0.5))

        self.assertTrue(math.isclose(compute_cer(preds, refs), metrics["cer"]))
        self.assertTrue(math.isclose(compute_wer(preds, refs), metrics["wer"]))

    def test_normalization_kwargs_forwarded_to_metrics(self) -> None:
        ref = ["영수증 12,300원"]
        pred = [unicodedata.normalize("NFD", "영수증") + "   １２，３００원"]

        # With default normalization, prediction matches reference exactly.
        self.assertEqual(compute_cer(pred, ref), 0.0)
        self.assertEqual(compute_wer(pred, ref), 0.0)
        self.assertEqual(evaluate_predictions(pred, ref)["exact_match"], 1.0)

        # Without normalization, errors are non-zero.
        self.assertGreater(
            compute_cer(
                pred,
                ref,
                unicode_normalization=None,
                fullwidth_to_halfwidth=False,
                collapse_whitespace=False,
            ),
            0.0,
        )

    def test_edge_cases_empty_lists_and_empty_strings(self) -> None:
        # Empty lists
        empty_metrics = evaluate_predictions([], [])
        self.assertEqual(
            empty_metrics,
            {
                "cer": 0.0,
                "wer": 0.0,
                "exact_match": 0.0,
                "num_samples": 0,
                "char_edits": 0,
                "total_chars": 0,
                "word_edits": 0,
                "total_words": 0,
            },
        )
        self.assertEqual(compute_cer([], []), 0.0)
        self.assertEqual(compute_wer([], []), 0.0)

        # Empty refs and empty preds
        both_empty = evaluate_predictions(["", "   "], ["", ""])
        self.assertEqual(both_empty["cer"], 0.0)
        self.assertEqual(both_empty["wer"], 0.0)
        self.assertEqual(both_empty["exact_match"], 1.0)

        # Empty refs with non-empty pred
        empty_ref_nonempty_pred = evaluate_predictions(["합계"], [""])
        self.assertEqual(empty_ref_nonempty_pred["cer"], 1.0)
        self.assertEqual(empty_ref_nonempty_pred["wer"], 1.0)
        self.assertEqual(empty_ref_nonempty_pred["exact_match"], 0.0)
        self.assertEqual(empty_ref_nonempty_pred["char_edits"], 2)
        self.assertEqual(empty_ref_nonempty_pred["total_chars"], 0)

        # Non-empty ref with empty pred
        nonempty_ref_empty_pred = evaluate_predictions([""], ["합계 1,000원"])
        self.assertEqual(nonempty_ref_empty_pred["cer"], 1.0)
        self.assertEqual(nonempty_ref_empty_pred["wer"], 1.0)
        self.assertEqual(nonempty_ref_empty_pred["exact_match"], 0.0)

        # Mismatched lengths
        with self.assertRaises(ValueError):
            evaluate_predictions(["a"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
