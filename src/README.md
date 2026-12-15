# `src/` Technical Documentation & Design Notes

This directory contains the core library for FairShare's receipt OCR, training, evaluation, end-to-end detection/recognition, and structured item extraction pipeline. Rather than packing long explanations into code comments, this guide documents *why* the pipeline and each subpackage were built the way they are.

---

## Data & Control Flow

```mermaid
flowchart LR
    D["src/data/\nSplits, Multi-Line Split,\nNFC Vocab, Transforms"] --> M["src/models/\nResNet-18 + BiGRU/Transformer\n+ Vocab Transfer"]
    M --> E["src/engine/\nTrainer, Differential LR,\nAtomic Checkpoints"]
    E --> V["src/evaluation/\nGreedy & Beam CTC Decode,\nNormalized CER/WER"]
    M --> I["src/inference/\nFixed Text Detector +\nRow-Merged Predictor"]
    I --> P["src/parsing/\nRule-Based & 4-bit Qwen2.5-3B\n+ IE F1 Eval"]
```

---

## 1. [`src/data/`](data/) — Dataset Integrity, Splits, Multi-Line Splitting & Preprocessing

| File | Responsibility |
|---|---|
| [`korie_inspect.py`](data/korie_inspect.py) | Verifies dataset directory layout, unreadable images, receipt overlap, and NFC character statistics. |
| [`vocab.py`](data/vocab.py) | Character-level CTC vocabulary (`CharVocab`) with Unicode NFC normalization and CTC collapse decoding. |
| [`splits.py`](data/splits.py) | Loads KORIE's official split and generates strict `receipt_disjoint` splits with zero receipt-ID overlap. |
| [`multiline.py`](data/multiline.py) | Horizontal projection-profile splitter that slices multi-line column crops into individual line boxes. |
| [`transforms.py`](data/transforms.py) | Aspect-ratio-preserving height scaling (`H=48`), white right-padding, and receipt-specific augmentations. |
| [`dataset.py`](data/dataset.py) | PyTorch `Dataset` and dynamic-width `ctc_collate_fn` returning valid pixel widths for masking and CTC lengths. |

**Key design choices ("why"):**

- **Why `BLANK_ID = 0` and composed Unicode NFC Hangul (`vocab.py`):** PyTorch's `nn.CTCLoss` defaults to `blank=0`, so fixing `<blank>` at index `0` (`<unk>` at `1`) avoids configuration mismatches across training and decoding. Keeping Hangul syllables in composed NFC form rather than decomposing them into Jamo avoids tripling target string length `L`, which would cause narrow price and word crops to violate the CTC feasibility bound (`T >= L + adjacent_repeats`).
- **Why `receipt_disjoint` splits (`splits.py`):** Inspecting KORIE's downloadable OCR archives showed that `638/674` receipts appear in both train and test in the official crop-level split. Grouping all splits by receipt ID ensures test metrics measure true unseen-receipt generalization rather than memorizing store layouts or receipt fonts.
- **Why horizontal projection-profile splitting (`multiline.py`):** Roughly `10.8%` (`962/8,927`) of KORIE crops are vertical columns stacking multiple prices, quantities, or barcodes in one box. A 1D CTC model reads strictly left-to-right and cannot align stacked lines (`zero_infinity=True` silently drops their gradient). Estimating local thermal-paper brightness per row and splitting on horizontal ink valleys recovers single-line crops while discarding unmatchable leftovers.
- **Why aspect-ratio resize with white right-padding (`transforms.py`):** Receipt crops vary wildly from narrow 2-character quantities (`1`) to wide merchant addresses. Warping everything to a fixed width would severely squash long lines or stretch short digits; scaling to fixed height `48` with width capped at `800` and padding with white (`255`, matching thermal receipt paper) preserves glyph proportions and batch efficiency.

---

## 2. [`src/models/`](models/) — Visual Backbone, Sequence Heads & Transfer Learning

| File | Responsibility |
|---|---|
| [`backbone.py`](models/backbone.py) | `ResNet18OCRBackbone` and exact sequence-length calculation (`compute_backbone_output_width`). |
| [`crnn.py`](models/crnn.py) | `BiGRUSequenceHead` (`13.69M` total params) and unified `OCRModel` wrapper with CTC log-softmax output. |
| [`transformer.py`](models/transformer.py) | `SinusoidalPositionalEncoding`, Pre-LN `TransformerSequenceHead` (`12.44M` total params), and padding masks. |
| [`transfer.py`](models/transfer.py) | Vocabulary expansion (`expand_vocab_and_build_mapping`) and weight-preserving adaptation (`adapt_ocr_model_for_expanded_vocab`). |

**Key design choices ("why"):**

- **Why asymmetric `(2, 1)` strides in ResNet-18 (`backbone.py`):** Standard ResNet-18 downsamples both height and width by `32x`. On a `300 px` wide receipt line with 25 characters, `32x` downsampling yields only `T = 10` time steps—impossible for CTC (`T < L`). Modifying `layer2`, `layer3`, and `layer4` to stride `(2, 1)` collapses height `48 -> 1` while preserving horizontal resolution at `W // 4` (`T = 75`), and leaves every pretrained ImageNet `3x3` and `1x1` kernel weight untouched.
- **Why `compute_backbone_output_width` mirrors exact Conv stem arithmetic (`backbone.py`):** Computing exact output lengths `T` from valid pixel widths `W_i` (prior to right-padding) ensures CTC loss and padding masks ignore right-padded white space.
- **Why Pre-LN Transformer + `src_key_padding_mask` (`transformer.py`):** Using `norm_first=True` (Pre-LN) stabilizes CTC optimization on small datasets without delicate warmup tuning; `enable_nested_tensor=False` is set explicitly because PyTorch disables nested-tensor fast paths under Pre-LN. Passing `src_key_padding_mask` derived from valid sequence lengths prevents self-attention from attending to right-padded white columns. `use_bigru_after=False` by default tests pure self-attention against the recurrent baseline.
- **Why append-only vocabulary expansion and token-matched weight transfer (`transfer.py`):** When adapting the Korean KORIE Transformer (`284` tokens) to European receipts (`307` tokens), new Latin/German glyphs (`ä`, `ö`, `ü`, `ß`, lowercase letters, punctuation) are appended to the end instead of re-sorting. Copying classifier rows by NFC token string preserves all KORIE-trained digit, symbol, and uppercase weights while randomly initializing only the `23` unseen glyphs.

---

## 3. [`src/engine/`](engine/) — Configs, Logging, Checkpointing & Training Loop

| File | Responsibility |
|---|---|
| [`config.py`](engine/config.py) | Hierarchical YAML config loader, dotted-key CLI overrides, and deterministic seed setup. |
| [`logger.py`](engine/logger.py) | Epoch CSV/JSONL metrics logger and run-summary tracker (resumable across interrupted Colab sessions). |
| [`checkpoint.py`](engine/checkpoint.py) | `CheckpointManager` saving `latest.pt`, `best.pt`, and periodic epoch snapshots. |
| [`trainer.py`](engine/trainer.py) | `Trainer` implementing cosine warmup, AMP, differential backbone LR, and CTC diagnostics. |

**Key design choices ("why"):**

- **Why differential learning rates (`backbone_lr_scale = 0.1`, `trainer.py`):** Scaling the pretrained ResNet-18 learning rate to `0.1x` of the head LR lets the randomly initialized BiGRU/Transformer sequence head converge quickly without overwriting useful low-level edge and stroke filters in the CNN backbone.
- **Why `zero_infinity=True` paired with infeasible-sample logging (`trainer.py`):** A single noisy crop where target length exceeds backbone frames (`T < L`) produces infinite CTC loss and `NaN` gradients. Enabling `zero_infinity=True` keeps training stable while `count_ctc_infeasible_samples` explicitly tracks and logs how many samples were skipped so silent data bugs never go unnoticed.
- **Why atomic temporary-file checkpoint writes (`checkpoint.py`):** Free Google Colab runtimes frequently disconnect mid-sync on Google Drive. Writing checkpoints to a temporary file and atomically replacing `latest.pt` / `best.pt` prevents half-written files from corrupting a 30-minute run.

---

## 4. [`src/evaluation/`](evaluation/) — CTC Decoding & Subset Metrics

| File | Responsibility |
|---|---|
| [`decoder.py`](evaluation/decoder.py) | Greedy argmax (`ctc_greedy_decode`) and pure-Python CTC prefix beam search (`ctc_beam_search_decode`). |
| [`metrics.py`](evaluation/metrics.py) | Unicode/width normalization, CER, WER, Exact Match, and stratified subset breakdowns. |

**Key design choices ("why"):**

- **Why CTC prefix beam search tracks blank vs. non-blank probabilities (`decoder.py`):** In CTC, `"11"` requires `"1"`, `<blank>`, `"1"`, whereas stretched `"1"` `"1"` without a blank collapses to `"1"`. Maintaining separate log-probabilities `(p_b, p_nb)` per prefix allows paths ending in a blank and non-blank to merge properly without colliding double digits (common in prices and barcodes). `top_k` candidate pruning keeps decoding fast over multi-hundred-character vocabularies.
- **Why fullwidth/halfwidth normalization & subset breakdowns (`metrics.py`):** Korean receipts mix fullwidth and halfwidth punctuation (`:` vs `：`). Evaluating normalized CER/WER alongside unnormalized metrics separates formatting quirks from recognition errors, while stratifying by `script_type`, `length_bucket`, `source_type`, and `field_type` pins down where errors occur (e.g., long Hangul merchant names vs. numeric `Total` fields).

---

## 5. [`src/inference/`](inference/) — Detection Wrappers & End-to-End Receipt Prediction

| File | Responsibility |
|---|---|
| [`detector.py`](inference/detector.py) | `DetectedBox` abstraction with wrappers for EasyOCR, PaddleOCR, and an offline projection fallback. |
| [`recognizer.py`](inference/recognizer.py) | Batched crop recognition (`ReceiptOCRPredictor`) and horizontal row merging (`merge_recognized_lines_by_row`). |

**Key design choices ("why"):**

- **Why fix the detector and merge horizontal boxes into rows (`detector.py`, `recognizer.py`):** Fixing an off-the-shelf detector (`EasyOCRTextDetector`) isolates OCR recognizer quality as the experimental variable. Because EasyOCR often fragments a single receipt line into separate word and price bounding boxes, `merge_recognized_lines_by_row` clusters vertically overlapping boxes (`y_overlap_ratio=0.45`) left-to-right into complete rows before passing text to the parser.
- **Why EXIF transposition at photo load (`scripts/predict_receipt.py`):** Smartphone receipt photos often store portrait orientation in EXIF metadata rather than rotated pixel arrays; `ImageOps.exif_transpose` guarantees images are upright before detection.

---

## 6. [`src/parsing/`](parsing/) — Structured Extraction & KORIE IE Evaluation

| File | Responsibility |
|---|---|
| [`schema.py`](parsing/schema.py) | Canonical 10-field schema (`ParsedReceipt` + `ReceiptItem`) shared by all parsers. |
| [`rule_based.py`](parsing/rule_based.py) | Deterministic parser supporting Korean (`원`, comma-separated KORIE rows) and European/Austrian receipt layouts. |
| [`llm_parser.py`](parsing/llm_parser.py) | Local 4-bit NF4 `Qwen2.5-3B-Instruct` JSON parser with prompt instructions and schema validation. |
| [`ie_eval.py`](parsing/ie_eval.py) | Evaluates parsers on KORIE IE Test (auto-detecting CSV vs. JSON) with precision, recall, and F1. |

**Key design choices ("why"):**

- **Why stop parsing items after `Summe`/`Total` and strip VAT suffixes (`rule_based.py`):** European retail receipts print credit-card terminal slips, IBANs, and VAT summary tables (`B 10,00% 19,91 21,90`) *below* the total line, and append tax-class letters directly to prices (`21,90B`). Stopping item extraction at the first total line and stripping trailing `[A-D]` VAT codes eliminates false-positive items without hurting Korean receipts.
- **Why 4-bit NF4 quantization (`llm_parser.py`) & CSV auto-detection (`ie_eval.py`):** 4-bit quantization fits `Qwen2.5-3B-Instruct` inside a free 15 GB Colab T4 GPU for fair local comparison against the rule-based parser. Auto-detecting CSV vs. JSON in `ie_eval.py` handles the fact that KORIE's official `korie_ie_test.json` archive is actually formatted as UTF-8 CSV.
