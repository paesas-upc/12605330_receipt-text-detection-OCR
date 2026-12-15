# FairShare: Splitting Trip Costs from Receipt Photos

[![CircleCI](https://dl.circleci.com/status-badge/img/gh/paesas-upc/12605330_receipt-text-detection-OCR/tree/main.svg?style=svg)](https://dl.circleci.com/status-badge/redirect/gh/paesas-upc/12605330_receipt-text-detection-OCR/tree/main)

> **Applied Deep Learning: Assignment 1 (Initiate) & Assignment 2 (Hacking)**  
> **Student:** Pau Escobar Asensio  
> **Matrikelnummer:** 12605330  
> **Main project type:** Bring your own method  
> **Topic:** Computer vision: receipt text detection and OCR

---

## Assignment 2: Implementation and results

Because large binary files are excluded from Git, the datasets (`data/korie/`, `data/personal_crops_reviewed.zip`), trained checkpoints (`runs/`), logs, and full-pipeline outputs are available in this [shared Google Drive folder](https://drive.google.com/drive/folders/1UGaYw2pw7l_-3CqpwiGBaQK9C1VEdt_i).

### Objectives and outcomes

| Rubric Item | Details |
|---|---|
| **Error metric specified** | Primary: Character Error Rate (CER, lower is better). Secondary: Word Error Rate (WER), Exact Match (EM), parameter count, and training time. Optional IE extension: Precision, Recall, and Overall F1. |
| **Target value** | `< 10%` Test CER on a strict, leak-free `receipt_disjoint` split, while improving on KORIE's `22.69%` Attention-BiGRU baseline. |
| **Actually achieved (Core OCR)** | Round 2 (`--split-multiline`, `w=800`, 3 seeds `42, 123, 777` on `receipt_disjoint`):<br>• Baseline CNN-BiGRU (`13.69M` params): **`5.61% ± 0.15%` Test CER**, `16.50% ± 1.23%` WER, `87.19% ± 0.83%` EM.<br>• Proposed CNN-Transformer (`12.44M` params, `-9.1%`): **`5.55% ± 0.12%` Test CER**, `16.28% ± 0.44%` WER, `87.80% ± 0.43%` EM.<br>Cleaned `official` split (seed 42): BiGRU `5.69%` / Transformer **`5.64%` Test CER** (`15.16%` WER). |
| **Actually achieved (Optional IE & E2E)** | KORIE IE Test (359 receipts): `RuleBasedReceiptParser` **`94.01%` F1** (`0.14 s`) vs. 4-bit `Qwen2.5-3B-Instruct` **`47.27%` F1** (`5,227.7 s`), compared to KORIE's published `25.0%` zero-shot F1 on 17 entities.<br>Full-photo E2E check (`IMG00632.png`): 61 text boxes detected with EasyOCR, recognized by the Transformer OCR model, and parsed into structured JSON with Qwen. |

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

I evaluated two post-OCR parsers on the 359 receipts in the KORIE IE test split: a deterministic rule-based parser and a 4-bit quantized `Qwen2.5-3B-Instruct` model.

| Method (359 KORIE IE Test Receipts) | Overall F1 ↑ | Runtime | Notes |
|---|---:|---:|---|
| `RuleBasedReceiptParser` (deterministic) | **94.01%** | `0.14 s` | Fast CPU baseline over receipt fields |
| `Qwen2.5-3B-Instruct` (4-bit NF4, zero-shot) | **47.27%** | `5,227.7 s` | Local 4-bit LLM structured JSON parser |
| *KORIE Published (`Qwen2.5-3B-Instruct`, zero-shot)* | *25.00%* | — | *Reported across all 17 KORIE entity types* |

I also ran the full end-to-end pipeline on raw receipt photos (both KORIE `IMG00632.png` with `61` detected boxes and a personal European receipt `IMG20261214184004`), connecting EasyOCR text detection, the CNN-Transformer recognizer, and `Qwen2.5-3B-Instruct` to produce structured receipt JSON.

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

---

## Architecture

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

---

## Quickstart

### 1. Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The unit tests run on CPU without needing the KORIE dataset. Large binary files (`data/korie/`, `data/personal_crops_reviewed.zip`, trained checkpoints in `runs/`, logs, and full-pipeline outputs) are excluded from Git and available in the [shared Google Drive folder](https://drive.google.com/drive/folders/1UGaYw2pw7l_-3CqpwiGBaQK9C1VEdt_i); alternatively, KORIE can be downloaded from the [KORIE repository](https://github.com/MahmoudSalah/KORIE) into `data/korie/`.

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
  --seed 42 \
  --output-dir runs/bigru_seed42

# Proposed CNN-Transformer
python scripts/train.py \
  --config configs/transformer.yaml \
  --data-dir data/korie \
  --split-mode receipt_disjoint \
  --seed 42 \
  --output-dir runs/transformer_seed42

# Evaluation (greedy or beam_search)
python scripts/evaluate.py \
  --config configs/transformer.yaml \
  --checkpoint runs/transformer_seed42/checkpoints/best.pt \
  --data-dir data/korie \
  --split-mode receipt_disjoint \
  --split test \
  --decode-strategy greedy
```

### 4. Structured extraction and end-to-end inference

```bash
python scripts/eval_ie.py --ie-dir data/korie/IE --parser rule_based
python scripts/eval_ie.py --ie-dir data/korie/IE --parser qwen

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
- Full-pipeline comparison (KORIE baselines vs. fine-tuned): [`notebooks/full_pipeline_analysis_colab.ipynb`](notebooks/full_pipeline_analysis_colab.ipynb)

---

## Project Proposal Context (Assignment 1)

### Project summary

I am an Erasmus student, and I often travel around Europe on weekends with people from my student residence. We use Tricount to keep track of shared costs. At the moment, we can enter the total price and split it among everyone, but this doesn't account for who bought or used each item. Someone who bought only a few things can end up paying the same as someone who bought much more.

For this project, I want to build a receipt-reading prototype that can recognize the text on a shopping receipt, especially the item names, quantities, units, and prices. The computer vision component will be the main contribution: I will implement and adapt a deep learning OCR method, then evaluate its performance on a public receipt dataset. If the OCR output is reliable enough, a later stage can organize the recognized text into item rows. Users will review the rows and assign items, or parts of items, to people in the group. The app will calculate each person's share from those assignments instead of dividing the receipt total equally. The model cannot know who consumed a product, so participants will make those assignments themselves.

My main goal is to develop and evaluate a computer vision method for OCR on receipt images. As a secondary extension, if time and computing resources allow, I will use a small language model to turn the recognized text into structured item information. I will also try to improve a recently published OCR result on KORIE, but beating it is an experiment rather than a guaranteed outcome. If time allows, I would like to test the finished system on a small set of my own receipt photos.

### Topic and project type

- **Topic:** Computer vision and deep learning for text detection and OCR on receipts.
- **Main project type:** Bring your own method. I will implement and adapt an OCR neural network for receipt text, and evaluate it on an existing public dataset.
- **Secondary objective:** Try to improve a recently published OCR baseline on the same dataset, using a comparable test split and evaluation protocol.
- **Optional extension:** Convert recognized text into structured item rows with a small language model, then connect the result to a cost-splitting demo.
- **Optional test set:** Test the pipeline on a small, separately collected set of receipt photos.

The main research work is the OCR method and its evaluation. Structured extraction, language-model fine-tuning, and the application are extensions that make the project more complete if time permits.

### Dataset

#### Primary dataset: KORIE

I use [KORIE](https://github.com/MahmoudSalah/KORIE), a public Korean retail receipt dataset introduced in 2026. It contains receipt images, OCR text crops and transcriptions, and structured annotations for receipt fields and item lines. The paper describes receipt-level training, validation, and test splits, which helps keep different crops or lines from the same receipt out of more than one split.

The dataset is relatively small: the paper reports 748 receipts, while the repository README reports 774. The data are provided via external download links, so I first confirmed I can access the required files and that they match the paper's annotation format. KORIE receipts are Korean, not European, and the dataset is limited in size. It is suitable for developing and evaluating receipt OCR, but results on it will not prove that the model works equally well on other European receipts.

The authors report the following baselines:

| Task | Reported baseline | Result |
|---|---|---:|
| Text detection | YOLOv11 | mAP@0.50: 0.888; mAP@0.50:0.95: 0.762 |
| OCR recognition | PaddleOCR | CER: 15.84%; WER: 26.73% |
| OCR recognition | Attention-based BiGRU | CER: 22.69%; WER: 44.47% |
| Information extraction | Qwen2.5-3B-Instruct, zero-shot | Overall F1: 25% |

OCR scores can depend on whether the recognizer receives ground-truth text crops or crops predicted by a detector. I report comparisons only when the crop source and test protocol are documented and sufficiently comparable. The main benchmark is OCR recognition, measured with character error rate (CER) and word error rate (WER). Text detection results provide context, but detector improvement is not the primary method contribution. The information-extraction score is included for context only; it is not the main target of this project.

#### Fallback dataset: CORU / ReceiptSense

If KORIE's image and label files had not been accessible, [CORU, also described as ReceiptSense](https://huggingface.co/datasets/abdoelsayed/CORU) was planned as a fallback. Since KORIE was verified and prepared successfully, CORU was not needed.

#### Optional personal receipt photos

If time allows, I will collect receipt photos from purchases made by me or friends who agree to contribute them. This small set would be used only as an exploratory check of how the model handles European receipts.

### Proposed method and experiments

The main experiment focuses on recognizing text from receipt image crops. I first establish a reproducible baseline using a compact OCR recognizer (CNN-BiGRU trained with CTC loss). I then implement a modified recognizer that replaces the recurrent head with a lightweight Transformer encoder over the CNN feature sequence before CTC decoding. This tests whether self-attention helps the model use context across a line of receipt text while keeping the network compact enough for free Colab or Kaggle GPU sessions.

I use the OCR crops and transcriptions supplied with KORIE for the core recognizer comparison. For full receipt images, a fixed text detector (EasyOCR) locates text regions and passes crops to the recognizer. Keeping the detector fixed ensures the main comparison isolates the OCR method itself.

As a secondary post-processing extension, a deterministic rule-based parser and a 4-bit quantized small language model (`Qwen2.5-3B-Instruct`) organize recognized text into structured item rows (names, quantities, prices, and totals). Fine-tuning the language model or metric-aware GRPO remains a stretch goal given compute constraints.

#### Baselines and evaluation

- **Primary baseline:** A computer-vision OCR recognizer (CNN-BiGRU-CTC) implemented for this project.
- **Proposed method:** The same CNN backbone with a lightweight Transformer encoder over its visual feature sequence.
- **Published comparison:** KORIE's reported OCR baselines, including PaddleOCR and its attention-based BiGRU, with explicit documentation of crop source and split preprocessing differences.
- **Primary metric:** Character error rate (CER), where lower is better.
- **Secondary metrics:** Word error rate (WER), exact match (EM), training time, and model parameter count.
- **Evaluation protocol:** Keep the receipt-disjoint test set strictly separate from training and tuning. Select settings on train/val splits, and report final test results across 3 random seeds once the method is fixed.
- **Optional extraction evaluation:** Evaluate structured fields separately via Precision, Recall, and F1 on KORIE IE without replacing the core OCR evaluation.

### Application to present the results

For Assignment 3, I plan to build a small Streamlit application. A user will upload a receipt photo, review and correct the OCR text and item rows, and assign each item or quantity to one or more participants. The application will then calculate each person's share based on those assignments and display the receipt total so the group can verify that the split adds up.

### Feasibility and risks

- **Free GPU availability:** Colab and Kaggle GPU access and session lengths can vary. Compact OCR models, moderate image sizes, small batches, and saved checkpoints keep training manageable.
- **KORIE access and version details:** Verified in Assignment 2, including diagnosis of official split receipt leakage and multi-line column crops.
- **Language mismatch:** KORIE receipts are Korean, while my intended use is European trips. An optional personal receipt set may give an initial indication of this gap, though it will be too small for broad generalization claims.
- **Fair OCR comparison:** OCR scores depend on crop quality and preprocessing, so all results record exact split, crop source, and preprocessing settings.
- **Optional language-model compute:** Handled via 4-bit NF4 quantization for inference; full SFT/GRPO fine-tuning remains out of scope for free GPU tiers.
- **Correct item assignment is a separate user decision:** A receipt does not reveal who consumed an item, so the application asks users to assign items interactively.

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

## Scientific references

1. Kasem, M. S., Mahmoud, M., Senussi, M. F., Abdalla, M., & Kang, H. S. (2026). **KORIE: A Multi-Task Benchmark for Detection, OCR, and Information Extraction on Korean Retail Receipts.** *Mathematics, 14*(1), 187. [Paper](https://www.mdpi.com/2227-7390/14/1/187). The primary dataset, annotations, splits, and reported baselines.
2. Shi, B., Bai, X., & Yao, C. (2016). **An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition.** *IEEE Transactions on Pattern Analysis and Machine Intelligence, 39*(11), 2298-2304. [Paper](https://arxiv.org/abs/1507.05717). A foundational CNN-RNN-CTC approach for image text recognition that informs the OCR baseline.
3. Wang, Y., Zhan, L., Huang, Z., Luo, T., Jiang, Y., Dong, W., Gan, L., & Chen, J. (2026). **From Recognition to Reasoning: Benchmarking and Enhancing MLLMs on Real-World Receipt Document Understanding.** In *Proceedings of ACL 2026*. [Paper](https://aclanthology.org/2026.acl-long.2135/). ReceiptBench and metric-aware GRPO, which inform the optional structured-extraction extension.
4. Abdallah, A., et al. (2024). **CORU: Comprehensive Post-OCR Parsing and Receipt Understanding Dataset.** [Paper](https://arxiv.org/abs/2406.04493). A receipt dataset considered as a fallback if its image and item-label links support the task.
