# `src/` Module Reference

This directory contains the core library for FairShare: data preparation, OCR backbones and sequence heads, training, CTC decoding/evaluation, full-photo inference, and structured receipt parsing.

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

## 1. [`src/data/`](data/): Dataset Inspection, Splits, Multi-Line Splitting & Preprocessing

| File | Responsibility |
|---|---|
| [`korie_inspect.py`](data/korie_inspect.py) | Verifies dataset directory layout, unreadable images, receipt overlap, and NFC character statistics. |
| [`vocab.py`](data/vocab.py) | Character-level CTC vocabulary (`CharVocab`) with Unicode NFC normalization and CTC collapse decoding. |
| [`splits.py`](data/splits.py) | Loads KORIE's official split and generates strict `receipt_disjoint` splits with zero receipt-ID overlap. |
| [`multiline.py`](data/multiline.py) | Horizontal projection-profile splitter that slices multi-line column crops into individual line boxes. |
| [`transforms.py`](data/transforms.py) | Aspect-ratio-preserving height scaling (`H=48`), white right-padding, and receipt-specific augmentations. |
| [`dataset.py`](data/dataset.py) | PyTorch `Dataset` and dynamic-width `ctc_collate_fn` returning valid pixel widths for masking and CTC lengths. |

**Implementation notes:**

- **Blank index and Unicode NFC Hangul (`vocab.py`):** PyTorch's `nn.CTCLoss` expects `blank=0` by default, so `<blank>` is fixed at index `0` and `<unk>` at index `1`. Hangul syllables are kept in composed NFC form instead of decomposing into Jamo; Jamo splitting roughly triples the target length `L`, causing narrow price and word crops to violate the CTC feasibility bound (`T >= L + adjacent_repeats`).
- **Receipt-disjoint splitting (`splits.py`):** Inspecting KORIE's downloadable OCR archives showed that `638/674` receipts appear in both train and test in the official crop-level split. Grouping splits by receipt ID makes sure test metrics measure generalization to unseen receipts rather than memorized layouts or fonts.
- **Horizontal projection-profile splitting (`multiline.py`):** Roughly `10.8%` (`962/8,927`) of KORIE crops stack multiple lines vertically in one box. A 1D CTC recognizer reads strictly left-to-right and cannot align stacked lines (`zero_infinity=True` drops their loss). Estimating local thermal-paper brightness per row and splitting on ink valleys recovers single-line crops and discards unmatchable leftovers.
- **Aspect-ratio resize and white right-padding (`transforms.py`):** Receipt crops range from 2-character quantities (`1`) to wide merchant headers. Images are scaled to fixed height `48` (width capped at `800`) and right-padded with white (`255`, matching thermal receipt paper) rather than warped horizontally, which preserves character proportions.

---

## 2. [`src/models/`](models/): Visual Backbone, Sequence Heads & Transfer Learning

| File | Responsibility |
|---|---|
| [`backbone.py`](models/backbone.py) | `ResNet18OCRBackbone` and exact sequence-length calculation (`compute_backbone_output_width`). |
| [`crnn.py`](models/crnn.py) | `BiGRUSequenceHead` (`13.69M` total params) and unified `OCRModel` wrapper with CTC log-softmax output. |
| [`transformer.py`](models/transformer.py) | `SinusoidalPositionalEncoding`, Pre-LN `TransformerSequenceHead` (`12.44M` total params), and padding masks. |
| [`transfer.py`](models/transfer.py) | Vocabulary expansion (`expand_vocab_and_build_mapping`) and weight-preserving adaptation (`adapt_ocr_model_for_expanded_vocab`). |

**Implementation notes:**

- **Asymmetric `(2, 1)` strides in ResNet-18 (`backbone.py`):** Standard ResNet-18 downsamples both height and width by `32x`. On a `300 px` wide receipt line with 25 characters, `32x` downsampling leaves only `T = 10` frames, which is too short for CTC (`T < L`). Setting `layer2`, `layer3`, and `layer4` strides to `(2, 1)` collapses height `48 -> 1` while keeping horizontal resolution at `W // 4` (`T = 75`) and preserving all pretrained ImageNet `3x3` and `1x1` weights.
- **Exact sequence length tracking (`backbone.py`):** `compute_backbone_output_width` mirrors the exact stem convolution and pooling arithmetic on each sample's valid pixel width (before right-padding) so CTC loss and attention masks ignore padded background columns.
- **Pre-LN Transformer and padding masks (`transformer.py`):** `norm_first=True` (Pre-LN) stabilizes Transformer training under CTC on small datasets without needing a long warmup schedule; `enable_nested_tensor=False` is passed because PyTorch disables nested-tensor fast paths under Pre-LN. `src_key_padding_mask` masks out right-padded white columns in self-attention. `use_bigru_after=False` keeps the comparison purely between BiGRU and self-attention.
- **Append-only vocabulary expansion (`transfer.py`):** When transferring the Korean KORIE Transformer (`284` tokens) to European receipts (`307` tokens), characters missing from the KORIE vocabulary (e.g., German umlauts and `ß`) are appended to the end instead of re-sorting. Copying classifier rows by NFC token string reuses KORIE weights for digits, punctuation, and Latin letters while randomly initializing only the `23` new tokens.

---

## 3. [`src/engine/`](engine/): Configs, Logging, Checkpointing & Training Loop

| File | Responsibility |
|---|---|
| [`config.py`](engine/config.py) | Hierarchical YAML config loader, dotted-key CLI overrides, and deterministic seed setup. |
| [`logger.py`](engine/logger.py) | Epoch CSV/JSONL metrics logger and run-summary tracker (resumable across interrupted Colab sessions). |
| [`checkpoint.py`](engine/checkpoint.py) | `CheckpointManager` saving `latest.pt`, `best.pt`, and periodic epoch snapshots. |
| [`trainer.py`](engine/trainer.py) | `Trainer` implementing cosine warmup, AMP, differential backbone LR, and CTC diagnostics. |

**Implementation notes:**

- **Differential backbone learning rate (`trainer.py`):** Scaling the pretrained ResNet-18 learning rate to `0.1x` of the head LR allows the randomly initialized BiGRU or Transformer head to adapt quickly without overwriting pretrained low-level stroke features.
- **CTC feasibility logging (`trainer.py`):** Enabling `zero_infinity=True` prevents occasional infeasible crops (`T < L`) from producing `NaN` gradients, while `count_ctc_infeasible_samples` counts and logs skipped samples per epoch so data problems stay visible.
- **Atomic checkpoint writes (`checkpoint.py`):** Checkpoints are written to a temporary file and moved atomically over `latest.pt` / `best.pt` so interrupted Colab/Google Drive syncs do not corrupt saved weights.

---

## 4. [`src/evaluation/`](evaluation/): CTC Decoding & Subset Metrics

| File | Responsibility |
|---|---|
| [`decoder.py`](evaluation/decoder.py) | Greedy argmax (`ctc_greedy_decode`) and pure-Python CTC prefix beam search (`ctc_beam_search_decode`). |
| [`metrics.py`](evaluation/metrics.py) | Unicode/width normalization, CER, WER, Exact Match, and stratified subset breakdowns. |

**Implementation notes:**

- **Separate blank vs. non-blank prefix tracking (`decoder.py`):** In CTC, `"11"` requires `"1"`, `<blank>`, `"1"`, whereas consecutive `"1"` predictions without a blank collapse to `"1"`. Tracking separate `(p_b, p_nb)` log-probabilities per prefix distinguishes repeated digits in prices and barcodes while `top_k` candidate pruning keeps decoding fast on larger vocabularies.
- **Normalization and stratified subsets (`metrics.py`):** Normalizing Unicode NFC and fullwidth/halfwidth punctuation separates formatting differences from character recognition errors, and subset breakdowns (`script_type`, `length_bucket`, `source_type`, `field_type`) isolate where remaining errors happen.

---

## 5. [`src/inference/`](inference/): Detection Wrappers & End-to-End Receipt Prediction

| File | Responsibility |
|---|---|
| [`detector.py`](inference/detector.py) | `DetectedBox` abstraction with wrappers for EasyOCR, PaddleOCR, and an offline projection fallback. |
| [`recognizer.py`](inference/recognizer.py) | Batched crop recognition (`ReceiptOCRPredictor`) and horizontal row merging (`merge_recognized_lines_by_row`). |

**Implementation notes:**

- **Fixed detector and horizontal row merging (`detector.py`, `recognizer.py`):** Keeping `EasyOCRTextDetector` fixed isolates OCR recognizer quality when testing on raw photos. Because EasyOCR splits single receipt lines into separate word and price boxes, `merge_recognized_lines_by_row` groups vertically overlapping boxes (`y_overlap_ratio=0.45`) left-to-right into complete rows for the parser.
- **EXIF orientation (`scripts/predict_receipt.py`):** Smartphone receipt photos store portrait rotation in EXIF metadata rather than rotated pixels, so `ImageOps.exif_transpose` is applied before detection.

---

## 6. [`src/parsing/`](parsing/): Structured Extraction & KORIE IE Evaluation

| File | Responsibility |
|---|---|
| [`schema.py`](parsing/schema.py) | Canonical 10-field schema (`ParsedReceipt` + `ReceiptItem`) shared by all parsers. |
| [`rule_based.py`](parsing/rule_based.py) | Deterministic parser supporting Korean (`원`, comma-separated KORIE rows) and European/Austrian receipt layouts. |
| [`llm_parser.py`](parsing/llm_parser.py) | Local 4-bit NF4 `Qwen2.5-3B-Instruct` JSON parser with prompt instructions and schema validation. |
| [`ie_eval.py`](parsing/ie_eval.py) | Evaluates parsers on KORIE IE Test (auto-detecting CSV vs. JSON) with precision, recall, and F1. |

**Implementation notes:**

- **Post-total cutoff and VAT suffix stripping (`rule_based.py`):** European retail receipts print credit-card terminal slips, IBANs, and VAT summary tables below `Summe`/`Total` and attach tax-class letters directly to prices (`21,90B`). Stopping item collection after the total line and stripping trailing `[A-D]` VAT codes prevents footer numbers from matching as items.
- **4-bit quantization and CSV detection (`llm_parser.py`, `ie_eval.py`):** 4-bit NF4 quantization fits `Qwen2.5-3B-Instruct` inside a free 15 GB Colab T4 GPU. `ie_eval.py` auto-detects CSV vs. JSON because KORIE's official `korie_ie_test.json` archive is formatted as UTF-8 CSV.
