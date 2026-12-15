# `scripts/` CLI Reference

Command-line entry points for data inspection, split preparation, training, evaluation, end-to-end inference, and personal receipt fine-tuning. All scripts can be run directly from the repository root with `python scripts/<name>.py --help`.

## KORIE Data Preparation

| Script | Purpose |
|---|---|
| [`inspect_korie.py`](inspect_korie.py) | Verifies a local KORIE directory (file counts, unreadable images, receipt overlap across splits, NFC vocabulary stats) and optionally exports a JSON report. |
| [`prepare_splits.py`](prepare_splits.py) | Generates portable `official` and `receipt_disjoint` split manifests and training vocabularies; supports `--split-multiline` to slice vertical multi-line crops via projection profiles. |

## OCR Training, Evaluation & Comparison

| Script | Purpose |
|---|---|
| [`train.py`](train.py) | Trains a `ResNet-18 + BiGRU/Transformer + CTC` model from a YAML config with cosine warmup, AMP, differential backbone LR, resumable checkpoints, and `--override KEY=VALUE` support. |
| [`evaluate.py`](evaluate.py) | Evaluates a trained checkpoint on `train`, `val`, or `test` splits using `greedy` or `beam_search` CTC decoding, saving overall and per-subset CER/WER/Exact Match metrics and predictions. |
| [`compare_runs.py`](compare_runs.py) | Aggregates multiple run directories into Markdown/JSON comparison tables, multi-seed `mean ± std` summaries, per-subset CER breakdowns, and top-K worst-CER error tables. |

## Structured Extraction & End-to-End Receipt Inference

| Script | Purpose |
|---|---|
| [`eval_ie.py`](eval_ie.py) | Benchmarks `RuleBasedReceiptParser` and/or 4-bit `Qwen2.5-3B-Instruct` on the KORIE IE test split (auto-detecting CSV or JSON) and reports per-field and overall F1. |
| [`predict_receipt.py`](predict_receipt.py) | Runs the full photo-to-JSON pipeline on a single receipt image: EXIF orientation fix, text detection (`easyocr`, `paddleocr`, or `projection`), OCR recognition, horizontal row merging, and structured parsing. |

## Personal European Receipts (Transfer Learning)

| Script | Purpose |
|---|---|
| [`auto_label_receipts.py`](auto_label_receipts.py) | Runs `EasyOCR(["de", "en"])` over raw phone receipt photos to crop text lines and create a draft manifest for manual review. |
| [`review_labels.py`](review_labels.py) | Local zero-dependency browser UI (`http.server`) to inspect each cropped line, fix OCR typos, and approve or skip samples before fine-tuning. |
| [`finetune_personal.py`](finetune_personal.py) | Builds exact receipt-disjoint splits (`13/3/5`), expands the KORIE vocabulary while preserving shared classifier weights, fine-tunes the Transformer, and outputs a zero-shot vs. fine-tuned comparison report. |
