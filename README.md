# FairShare: Splitting Trip Costs from Receipt Photos

[![CircleCI](https://dl.circleci.com/status-badge/img/gh/paesas-upc/12605330_receipt-text-detection-OCR/tree/main.svg?style=svg)](https://dl.circleci.com/status-badge/redirect/gh/paesas-upc/12605330_receipt-text-detection-OCR/tree/main)

> **Applied Deep Learning: Assignment 1 (Initiate) & Assignment 2 (Hacking)**  
> **Student:** Pau Escobar Asensio  
> **Matrikelnummer:** 12605330  
> **Main project type:** Bring your own method  
> **Topic:** Computer vision: receipt text detection and OCR

---

## Overview: What FairShare Is & What I Built

When traveling in a group, apps like Tricount divide a receipt total equally, even though people rarely share every item. FairShare is a receipt-reading prototype designed to recognize line items, quantities, and prices from a shopping receipt photo so costs can later be split item by item in a small web app (Assignment 3).

For **Assignment 2**, I built, debugged, and evaluated the full machine learning and inference backend across three parts:

1. **Core OCR Recognizer on KORIE:** I implemented a reproducible CNN-BiGRU-CTC baseline and a proposed CNN-Transformer-CTC recognizer sharing the same modified ResNet-18 visual backbone. After diagnosing receipt-level split leakage, multi-line column crops (`10.8%`), horizontal squashing, and overfitting in Round 1, I added leak-free `receipt_disjoint` splits, horizontal projection-profile line splitting, wider `max_image_width=800` preprocessing, and stronger regularization, cutting Test CER from `19.90%` to **`5.55% ± 0.12%`**.
2. **End-to-End Receipt Pipeline & Structured Extraction:** To run on raw full-page receipt photos rather than pre-cut crops, I integrated a fixed EasyOCR text detector wrapper, row-based box merging, and two post-OCR parsers (a deterministic rule-based parser and a 4-bit quantized `Qwen2.5-3B-Instruct` parser), evaluating both quantitatively on the 359-receipt KORIE IE test split and qualitatively end to end.
3. **Cross-Script Transfer Learning on Personal European Receipts:** Because KORIE consists of Korean retail receipts while my target trips are in Europe, I collected 21 Austrian, German, and English receipts, pre-labeled and manually reviewed `1,537` line crops (`scripts/review_labels.py`), and fine-tuned the KORIE Transformer using weight-preserving vocabulary expansion (`284 -> 307` tokens), reducing unseen-receipt CER from `54.51%` (zero-shot) to **`13.05%`**.

Because large binary files are excluded from Git, the datasets (`data/korie/`, `data/personal_crops_reviewed.zip`), trained checkpoints (`runs/`), logs, and full-pipeline outputs are stored in this [shared Google Drive folder](https://drive.google.com/drive/folders/1UGaYw2pw7l_-3CqpwiGBaQK9C1VEdt_i).

---

## Architecture & Key Design Decisions

### End-to-End Pipeline

```mermaid
flowchart LR
    A["Receipt Photo (JPG/PNG)"] --> B["Text Detector (EasyOCR / KORIE Crops)"]
    B --> C["Multi-Line Splitter (Horizontal Projection Profile)"]
    C --> D["Preprocessing (Resize H=48, max W=800 + Augment)"]
    D --> E["CNN Backbone (ResNet-18 Feature Sequence)"]
    E --> F1["Baseline: 2-Layer BiGRU (13.69M)"]
    E --> F2["Proposed: Transformer Encoder (12.44M)"]
    F1 --> G["CTC Head (Greedy / Beam Decode)"]
    F2 --> G
    G --> H["Structured Parser (Rule-Based or 4-bit Qwen2.5-3B)"]
    H --> I["Structured Receipt JSON (Items, Qty, Prices, Total)"]
```

### Recognizer & Vocabulary-Expansion Transfer Architecture

```mermaid
flowchart LR
    X["Input Line Crop (B, 3, 48, W)"] --> R["ResNet-18 Backbone (layer2-4 stride 2,1 -> W/4)"]
    R --> S["Visual Sequence (T=W/4, B, 512)"]
    S --> H1["Baseline Head: 2-Layer BiGRU (13.69M total)"]
    S --> H2["Proposed Head: Linear 512->256 + Sinusoidal PE + 2-Layer Pre-LN Transformer (12.44M total)"]
    H1 --> C["CTC Linear Head (284 KORIE NFC tokens)"]
    H2 --> C
    C --> T["Weight-Preserving Vocab Expansion (284 -> 307 European NFC tokens)"]
```

### Main Implementation Decisions

More module-level details are documented in [`src/README.md`](src/README.md). Below is a summary of the main engineering choices:

- **Asymmetric `(2, 1)` ResNet-18 strides:** Standard ResNet-18 downsamples width by `32x`, which makes the visual sequence shorter than the target character count (`T < L`) on wide receipt lines and causes CTC alignment failure. Changing `layer2–layer4` horizontal strides to `1` keeps width resolution at `W // 4` while collapsing height `48 -> 1` and preserving all ImageNet `3x3`/`1x1` weights.
- **Composed Unicode NFC Hangul without Jamo splitting:** Splitting Hangul into Jamo triples target length `L`, triggering CTC-infeasible crops on narrow price/word boxes. Keeping composed NFC syllables keeps `L <= T` and matches human character evaluation.
- **Strict `receipt_disjoint` splitting & multi-line splitting:** KORIE's official split shares `638/674` receipts across train and test, and `10.8%` of crops stack multiple vertical lines that 1D CTC cannot align. Grouping splits by receipt ID and splitting vertical column crops via horizontal ink projection fixes both issues cleanly.
- **Pre-LN Transformer with padding masks & `0.1x` backbone LR:** Using `norm_first=True` with explicit `src_key_padding_mask` prevents white right-padding columns from polluting self-attention and stabilizes small-dataset CTC training, while scaling the pretrained ResNet-18 LR by `0.1x` prevents catastrophic forgetting.
- **Weight-preserving vocabulary expansion:** Appending new European characters after KORIE's `284` base tokens and copying classifier weights by token string transfers digit, punctuation, and Latin representations directly to German/English receipts.

---

## Repository Structure

| Path | Purpose |
|---|---|
| [`src/`](src/README.md) | Core library (module notes and data flow in [`src/README.md`](src/README.md)). |
| `src/data/` | Dataset inspection (`korie_inspect.py`), NFC CTC vocabulary (`vocab.py`), official & `receipt_disjoint` splits (`splits.py`), projection-profile multi-line splitter (`multiline.py`), aspect-ratio resize & receipt augmentations (`transforms.py`), and DataLoader/CTC collation (`dataset.py`). |
| `src/models/` | Modified `ResNet18OCRBackbone` (`backbone.py`), `BiGRUSequenceHead` / `OCRModel` (`crnn.py`), Pre-LN `TransformerSequenceHead` (`transformer.py`), and vocabulary-expansion weight transfer (`transfer.py`). |
| `src/engine/` | YAML config loading (`config.py`), JSON/CSV logging (`logger.py`), Drive-safe atomic checkpoints (`checkpoint.py`), and `Trainer` with cosine warmup, AMP, differential backbone LR, and CTC feasibility tracking (`trainer.py`). |
| `src/evaluation/` | Greedy and CTC prefix beam search decoders (`decoder.py`), plus normalized CER/WER/Exact Match and per-subset breakdowns (`metrics.py`). |
| `src/inference/` | Off-the-shelf text detector wrappers (`EasyOCR`, `PaddleOCR`, projection fallback in `detector.py`) and batched E2E receipt predictor with horizontal row merging (`recognizer.py`). |
| `src/parsing/` | Canonical receipt schema (`schema.py`), `RuleBasedReceiptParser` with Korean and European/Austrian rules (`rule_based.py`), 4-bit `Qwen2.5-3B-Instruct` parser (`llm_parser.py`), and KORIE IE F1 evaluator (`ie_eval.py`). |
| `scripts/` | CLI entry points for inspection, split prep, training, evaluation, multi-run comparison, E2E prediction, IE evaluation, personal auto-labeling, browser label review, and transfer fine-tuning. |
| `configs/` | Experiment configs: `base.yaml` (BiGRU), `transformer.yaml` (Transformer), and `personal_finetune.yaml` (European transfer learning). |
| `notebooks/` | End-to-end Google Colab workflows for training, evaluation, IE/E2E inference, personal fine-tuning, and full-pipeline comparison. |
| `tests/` | Automated unit test suite (`209` tests total, including CI workflow checks and 1-epoch CPU training smoke tests for both architectures). |
| `docs/images/` | Compressed training curves and E2E detection box visualizations embedded in this README. |

---

## Assignment 2: Objectives, Iterative Improvements & Results

### Objectives and outcomes

| Rubric Item | Details |
|---|---|
| **Error metric specified** | Primary: Character Error Rate (CER, lower is better). Secondary: Word Error Rate (WER), Exact Match (EM), parameter count, and training time. Optional IE extension: Precision, Recall, and Overall F1. |
| **Target value** | `< 10%` Test CER on a strict, leak-free `receipt_disjoint` split, while improving on KORIE's `22.69%` Attention-BiGRU baseline. |
| **Actually achieved (Core OCR)** | Round 2 (`--split-multiline`, `w=800`, 3 seeds `42, 123, 777` on `receipt_disjoint`):<br>• Baseline CNN-BiGRU (`13.69M` params): **`5.61% ± 0.15%` Test CER**, `16.50% ± 1.23%` WER, `87.19% ± 0.83%` EM.<br>• Proposed CNN-Transformer (`12.44M` params, `-9.1%`): **`5.55% ± 0.12%` Test CER**, `16.28% ± 0.44%` WER, `87.80% ± 0.43%` EM.<br>Cleaned `official` split (seed 42): BiGRU `5.69%` (`16.16%` WER, `87.53%` EM) / Transformer **`5.64%` Test CER** (`15.16%` WER, `87.53%` EM). |
| **Actually achieved (Optional IE & E2E)** | KORIE IE Test (359 receipts, evaluated on ground-truth item text over the 4 item fields, since the CSV contains no header labels): `RuleBasedReceiptParser` **`94.01%` F1** (`0.14 s`) vs. 4-bit `Qwen2.5-3B-Instruct` **`47.27%` F1** (`5,227.7 s`), compared to KORIE's published `25.0%` zero-shot F1 across all 17 entity types.<br>Full-photo E2E check (`IMG00632.png`): 61 text boxes detected with EasyOCR, recognized by the Transformer OCR model, and parsed into structured JSON with Qwen. |

### Iterative improvements (Round 1 to Round 2)

In Round 1, I trained both models on the raw unsplit KORIE crops with `max_image_width=384` (seed 42, `receipt_disjoint`). The Baseline BiGRU reached `19.89%` Test CER (`36.38%` WER, `74.13%` EM) and the Proposed Transformer reached `19.90%` Test CER (`36.29%` WER, `74.36%` EM).

Inspecting the dataset and error cases showed four issues that I fixed before Round 2:

1. **Receipt overlap in the official split:** `638/674` receipts appeared in both KORIE's official train and test splits. I used a strict `receipt_disjoint` split as my primary evaluation protocol.
2. **Multi-line crops (`10.8%`, `962/8,927` samples):** Tall vertical crops contained multiple stacked lines, which 1D CTC cannot align. I added horizontal projection-profile splitting (`--split-multiline`), matching `602/1,064` multi-line crops and recovering `1,831` single-line crops.
3. **Horizontal squashing (`10.6%` of crops):** Wide receipt lines lost detail when resized to `max_image_width=384`. Increasing `max_image_width` to `800` preserved character readability.
4. **Overfitting:** I added stronger receipt-specific augmentations, `weight_decay=1e-2`, and a `0.1x` backbone learning rate.

With these changes, I ran Round 2 across 3 random seeds on `receipt_disjoint` and also evaluated seed 42 on the cleaned `official` split:

| Experiment / Split | Model | Params | Test CER ↓ | Test WER ↓ | Exact Match ↑ |
|---|---|---:|---:|---:|---:|
| Round 1 (`receipt_disjoint`, raw, `w=384`, seed 42) | Baseline CNN-BiGRU | 13.69M | 19.89% | 36.38% | 74.13% |
| Round 1 (`receipt_disjoint`, raw, `w=384`, seed 42) | Proposed CNN-Transformer | 12.44M | 19.90% | 36.29% | 74.36% |
| **Round 2 (`receipt_disjoint`, split, `w=800`, 3 seeds)** | **Baseline CNN-BiGRU** | **13.69M** | **5.61% ± 0.15%** | **16.50% ± 1.23%** | **87.19% ± 0.83%** |
| **Round 2 (`receipt_disjoint`, split, `w=800`, 3 seeds)** | **Proposed CNN-Transformer** | **12.44M (-9.1%)** | **5.55% ± 0.12%** | **16.28% ± 0.44%** | **87.80% ± 0.43%** |
| Cleaned `official` split (split, `w=800`, seed 42) | Baseline CNN-BiGRU | 13.69M | 5.69% | 16.16% | 87.53% |
| Cleaned `official` split (split, `w=800`, seed 42) | Proposed CNN-Transformer | 12.44M | **5.64%** | 15.16% | 87.53% |
| *KORIE Published (raw crop-level official split)*\* | *PaddleOCR / Attention-BiGRU* | — | *15.84% / 22.69%* | *26.73% / 44.47%* | — |

*\*Comparability note: KORIE's published OCR baselines (PaddleOCR `15.84%` CER, Attention-BiGRU `22.69%` CER) were evaluated on the raw, unsplit crop-level official split, which contains receipt overlap and unsplit multi-line crops. My cleaned `official` split applies multi-line splitting and drops unmatched multi-line boxes, so the numbers are not directly identical in preprocessing.*

On `receipt_disjoint` in Round 2, per-field CER was lowest on numeric and structured fields: `Total` (`0.75%–1.13%`), `Subtotal` (`0.00%–0.97%`), `Item_Quantity` (`1.38%–2.76%`), `Item_Unit_Price` (`3.17%–3.92%`), and `split_from_multiline` (`1.57%–2.46%`).

![Round 1 training curves (raw crops, max width 384)](docs/images/training_curves_round1.png)

![Round 2 multi-seed training curves (split multi-line crops, max width 800)](docs/images/training_curves_round2.png)

### Optional structured extraction and end-to-end verification

I evaluated two post-OCR parsers on the 359 receipts in the KORIE IE test split: a deterministic rule-based parser and a 4-bit quantized `Qwen2.5-3B-Instruct` model. Because that IE test CSV provides ground-truth item strings without receipt header annotations, these local F1 scores measure parsing from ground-truth item text over the 4 item fields (`item_name`, `item_quantity`, `item_unit_price`, `item_total_price`), whereas KORIE's published `25.00%` baseline spans all 17 entity types.

| Method (359 KORIE IE Test Receipts) | Overall F1 ↑ | Runtime | Notes |
|---|---:|---:|---|
| `RuleBasedReceiptParser` (deterministic) | **94.01%** | `0.14 s` | Fast CPU baseline over 4 item fields (ground-truth item text; no header labels in CSV) |
| `Qwen2.5-3B-Instruct` (4-bit NF4, zero-shot) | **47.27%** | `5,227.7 s` | Local 4-bit LLM structured JSON parser over 4 item fields (ground-truth item text) |
| *KORIE Published (`Qwen2.5-3B-Instruct`, zero-shot)* | *25.00%* | — | *Reported across all 17 KORIE entity types* |

I also ran the full end-to-end pipeline on raw receipt photos (both KORIE `IMG00632.png` with `61` detected boxes and a personal European receipt `IMG20261214184004`), connecting EasyOCR text detection, the CNN-Transformer recognizer, and the structured parsers to produce structured receipt JSON.

| KORIE receipt (`IMG00632`) | Personal European receipt (`IMG20261214184004`) |
|---|---|
| ![EasyOCR detection boxes on KORIE receipt IMG00632](docs/images/IMG00632_boxes.jpg) | ![EasyOCR detection boxes on personal European receipt IMG20261214184004](docs/images/IMG20261214184004_boxes.jpg) |

### Optional personal European receipts (transfer learning)

To check how well the Korean OCR model transfers to European receipts, I collected 21 Austrian, German, and English retail receipts. I pre-labeled them with `EasyOCR(["de", "en"])`, manually reviewed the crops with `scripts/review_labels.py` (`1,537` approved line crops), and split them strictly by receipt (`13` train / `3` val / `5` test, `0` overlap). Expanding the KORIE Transformer vocabulary (`284 -> 307` tokens) while keeping the shared digit and symbol classifier weights lowered the test OOV rate from `2.91%` to `0.04%`.

| Subset (`n=343` test crops, 5 unseen receipts) | Zero-Shot (KORIE) CER ↓ | Fine-Tuned (`best.pt`) CER ↓ | Exact Match (ZS → FT) ↑ |
|---|---:|---:|---:|
| **Overall** (`343`) | 54.51% | **13.05%** (`-41.46 pp`) | 17.49% → **57.73%** |
| **`digits_only`** (`101`) | 19.85% | **9.38%** (`-10.46 pp`) | 53.47% → **75.25%** |
| **`latin_or_mixed`** (`242`) | 65.60% | **14.22%** (`-51.38 pp`) | 2.48% → **50.41%** |

WER also dropped from `91.45%` to `42.49%`, and the fine-tuned model learned to read German and Austrian receipt lines such as `"VOLLER LEBEN"`, `"1150 WIEN"`, `"ATU 15255907"`, and `"Zeit: 09:06"` from 13 training receipts.

![Personal European receipts fine-tuning curves](docs/images/personal_finetune_curves.png)

### End-to-end pipeline analysis (strengths and limitations)

The notebook [`notebooks/full_pipeline_analysis_colab.ipynb`](notebooks/full_pipeline_analysis_colab.ipynb) is kept in the repository with all executed outputs and detection visualizations saved, so the full-photo comparisons (in-domain Korean receipt `IMG00632`, zero-shot KORIE models on unseen Austrian receipt `IMG20261214184004`, and the fine-tuned European Transformer on `IMG20261214184004`) can be inspected directly on GitHub without running Colab.

For example, running the fine-tuned European Transformer plus `RuleBasedReceiptParser` on the held-out Austrian receipt `IMG20261214184004` produces:

```json
{
  "merchant_name": "BTtzlnger embH",
  "transaction_date": "2026-11-13",
  "transaction_time": null,
  "subtotal": null,
  "total_tax": null,
  "total": 21.9,
  "items": [
    {
      "name": "HD Kasekralner",
      "quantity": 3.0,
      "unit": null,
      "unit_price": 7.3,
      "total_price": 21.9
    }
  ]
}
```

- **What works well:**
  - Exact numeric extraction and item-to-total reconciliation (`3 x 7.30 = 21.90`, total `21.90`, difference `0.00`) on an unseen European receipt where zero-shot KORIE models hallucinate Hangul characters and miss the structure.
  - Post-`Summe` footer cutoff and trailing VAT suffix stripping (`21,90B` -> `21.90`) prevent card-terminal slips and tax breakdown rows from being parsed as purchased items.
- **Current limitations:**
  - Minor glyph confusions remain on unseen proper nouns and thin thermal fonts (`"BTtzlnger embH"` instead of `"Bitzinger GmbH"`, `"HD Kasekralner"` instead of `"HD Käsekrainer"`) because the fine-tuning split only contains 13 European training receipts.
  - Fields such as `transaction_time`, `subtotal`, and `total_tax` remain `null` when OCR misreads timestamp colons (`1950.40` instead of `19:50:40`) or when net/VAT columns appear after the `Summe` line.
  - EasyOCR box fragmentation on dense Korean receipts (`IMG00632.png`) can still add noise to long item names, so the Assignment 3 Streamlit interface will include a quick user review step before splitting costs.

---

## Quickstart

### 1. Setup & automated tests

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

CircleCI automatically runs `ruff check src scripts tests` and the full 209-test suite on CPU (including the bonus 1-epoch CPU training tests for both CNN-BiGRU and CNN-Transformer in `tests/test_ci_cpu_training.py`) on every push. Large binary files (`data/korie/`, `data/personal_crops_reviewed.zip`, trained checkpoints in `runs/`, logs, and full-pipeline outputs) are excluded from Git and available in the [shared Google Drive folder](https://drive.google.com/drive/folders/1UGaYw2pw7l_-3CqpwiGBaQK9C1VEdt_i); alternatively, KORIE can be downloaded from the [KORIE repository](https://github.com/MahmoudSalah/KORIE) into `data/korie/`.

### 2. Data inspection and split preparation

```bash
python scripts/inspect_korie.py --data-dir data/korie

python scripts/prepare_splits.py \
  --data-dir data/korie \
  --output-dir data/splits \
  --split-multiline
```

### 3. Training and evaluation

```bash
# Baseline CNN-BiGRU
python scripts/train.py \
  --config configs/base.yaml \
  --data-dir data/korie \
  --split-mode receipt_disjoint \
  --split-manifest data/splits/receipt_disjoint_splits.json \
  --vocab-path data/splits/receipt_disjoint_vocab.json \
  --seed 42 \
  --output-dir runs/bigru_seed42

# Proposed CNN-Transformer
python scripts/train.py \
  --config configs/transformer.yaml \
  --data-dir data/korie \
  --split-mode receipt_disjoint \
  --split-manifest data/splits/receipt_disjoint_splits.json \
  --vocab-path data/splits/receipt_disjoint_vocab.json \
  --seed 42 \
  --output-dir runs/transformer_seed42

# Evaluation (greedy or beam_search)
python scripts/evaluate.py \
  --config configs/transformer.yaml \
  --checkpoint runs/transformer_seed42/checkpoints/best.pt \
  --data-dir data/korie \
  --split-mode receipt_disjoint \
  --split-manifest data/splits/receipt_disjoint_splits.json \
  --split test \
  --decode-strategy greedy
```

### 4. Structured extraction and end-to-end inference

Running EasyOCR detection and the local 4-bit Qwen parser requires the optional inference packages:

```bash
pip install easyocr transformers accelerate bitsandbytes
```

```bash
python scripts/eval_ie.py --ie-dir data/korie/ie_test --parser rule_based
python scripts/eval_ie.py --ie-dir data/korie/ie_test --parser qwen

python scripts/predict_receipt.py \
  --image path/to/receipt.png \
  --config configs/transformer.yaml \
  --checkpoint runs/transformer_seed42/checkpoints/best.pt \
  --vocab-path data/splits/receipt_disjoint_vocab.json \
  --detector easyocr \
  --parser rule_based \
  --json-out prediction.json
```

### 5. Colab notebooks

- Training: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
- Evaluation and error analysis: [`notebooks/eval_colab.ipynb`](notebooks/eval_colab.ipynb)
- Structured IE and end-to-end inference: [`notebooks/ie_and_e2e_colab.ipynb`](notebooks/ie_and_e2e_colab.ipynb)
- Personal receipts auto-labeling and fine-tuning: [`notebooks/personal_finetune_colab.ipynb`](notebooks/personal_finetune_colab.ipynb)
- Full-pipeline comparison (KORIE baselines vs. fine-tuned, committed with saved outputs): [`notebooks/full_pipeline_analysis_colab.ipynb`](notebooks/full_pipeline_analysis_colab.ipynb)

---

## Work breakdown and time estimates

| Work package | Planned tasks | Estimate | Actual |
|---|---|---:|---:|
| **Literature review and experiment design** | Read the dataset and OCR method papers; settle the model comparisons, metrics, and evaluation protocol. | 4 h | 3 h |
| **Dataset collection and preparation** | Download and inspect KORIE; verify image-label links and receipt-level splits; prepare OCR crops and transcriptions (including multi-line splitting). | 4 h | 2 h |
| **Network design and implementation** | Implement a compact OCR baseline (CNN-BiGRU) and the modified recognizer (CNN-Transformer); prepare training, evaluation, and test code. | 12 h | 8 h |
| **Training and fine-tuning** | Train the baseline and proposed model across rounds and 3 seeds, tune using validation data, compare results, and analyze test-set errors. | 16 h | 36 h |
| **Optional structured extraction** | Organize OCR output into structured item fields (rule-based + 4-bit Qwen2.5-3B-Instruct) and evaluate on KORIE IE + full-photo E2E. | +4 h | 4 h |
| **Optional personal test set** | With contributors' permission, collect and redact 20-30 receipt photos and prepare a separate exploratory test set. | +5 h | 8 h |
| **Application to present the results** | Build a Streamlit demo for receipt upload, OCR review, optional item extraction, item assignment, and cost splitting. | 7 h | Pending (Assignment 3) |
| **Final report** | Describe related work, the dataset, method, evaluation, results, limitations, and compute use. | 8 h | Pending (Assignment 3) |
| **Presentation** | Prepare slides, select examples, explain the results and limitations, and rehearse. | 4 h | Pending (Assignment 3) |
| **Total (core + optional)** | Core tasks (`49 h` actual) plus optional structured extraction and personal test set (`12 h` actual). | **55 h (+9 h)** | **61 h** |

---

## Project Proposal Context (Assignment 1)

### Motivation and scope

As an Erasmus student traveling around Europe with people from my student residence, splitting shared shopping receipts equally in Tricount is often unfair when group members buy very different items. FairShare addresses this by reading item names, quantities, and prices from receipt photos so users can review rows and assign items per person in the Assignment 3 Streamlit interface.

- **Topic:** Computer vision and deep learning for text detection and OCR on receipts.
- **Main project type:** Bring your own method (CNN-BiGRU vs. CNN-Transformer CTC OCR on KORIE).
- **Secondary objective:** Beat KORIE's published `22.69%` Attention-BiGRU baseline under a documented, leak-free split protocol.
- **Optional extensions:** Rule-based and 4-bit `Qwen2.5-3B-Instruct` structured extraction, plus transfer learning on a personal set of 21 European receipts.

### Dataset and published baselines

I use [KORIE](https://github.com/MahmoudSalah/KORIE) (Kasem et al., 2026), a public Korean retail receipt dataset (`8,927` OCR crops across `674` unique receipts in the downloadable OCR archives, alongside IE annotations). [CORU / ReceiptSense](https://huggingface.co/datasets/abdoelsayed/CORU) was planned as a fallback if KORIE had not been accessible and was not needed.

| Task | Reported baseline | Result |
|---|---|---:|
| Text detection | YOLOv11 | mAP@0.50: 0.888; mAP@0.50:0.95: 0.762 |
| OCR recognition | PaddleOCR | CER: 15.84%; WER: 26.73% |
| OCR recognition | Attention-based BiGRU | CER: 22.69%; WER: 44.47% |
| Information extraction | Qwen2.5-3B-Instruct, zero-shot | Overall F1: 25% |

### Feasibility and risks

- **Free GPU availability:** Managed via compact models (`12.44M`–`13.69M` params), `40`-epoch cosine schedules, AMP, and atomic checkpoints on Google Drive.
- **Language mismatch:** Addressed as an exploratory cross-script transfer experiment on 21 personal Austrian/German/English receipts.
- **User item assignment:** Receipts do not record who consumed each product, so final item-to-person assignment remains an interactive user step for Assignment 3.

---

## Scientific references

1. Kasem, M. S., Mahmoud, M., Senussi, M. F., Abdalla, M., & Kang, H. S. (2026). **KORIE: A Multi-Task Benchmark for Detection, OCR, and Information Extraction on Korean Retail Receipts.** *Mathematics, 14*(1), 187. [Paper](https://www.mdpi.com/2227-7390/14/1/187). The primary dataset, annotations, splits, and reported baselines.
2. Shi, B., Bai, X., & Yao, C. (2016). **An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition.** *IEEE Transactions on Pattern Analysis and Machine Intelligence, 39*(11), 2298-2304. [Paper](https://arxiv.org/abs/1507.05717). A foundational CNN-RNN-CTC approach for image text recognition that informs the OCR baseline.
3. Wang, Y., Zhan, L., Huang, Z., Luo, T., Jiang, Y., Dong, W., Gan, L., & Chen, J. (2026). **From Recognition to Reasoning: Benchmarking and Enhancing MLLMs on Real-World Receipt Document Understanding.** In *Proceedings of ACL 2026*. [Paper](https://aclanthology.org/2026.acl-long.2135/). ReceiptBench and metric-aware GRPO, which inform the optional structured-extraction extension.
4. Abdallah, A., et al. (2024). **CORU: Comprehensive Post-OCR Parsing and Receipt Understanding Dataset.** [Paper](https://arxiv.org/abs/2406.04493). A receipt dataset considered as a fallback if its image and item-label links support the task.
