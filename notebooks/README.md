# `notebooks/` Google Colab Workflows

Colab notebooks used to run GPU training, multi-seed evaluation, structured extraction, transfer learning, and full-pipeline inspection. All notebooks mount Google Drive under `/content/drive/MyDrive/fairshare` so datasets, checkpoints, and outputs persist across Colab disconnects.

| Notebook | Purpose |
|---|---|
| [`train_colab.ipynb`](train_colab.ipynb) | Downloads KORIE OCR archives to Drive, generates `receipt_disjoint` and `official` split manifests (`--split-multiline`), trains both CNN-BiGRU and CNN-Transformer across 3 seeds (`42, 123, 777`) plus official seed `42`, and plots training curves. |
| [`eval_colab.ipynb`](eval_colab.ipynb) | Runs test-set evaluation (`greedy` and `beam_search`) across trained runs, builds multi-seed `mean ± std` and per-subset CER tables via `scripts/compare_runs.py`, and inspects worst-CER errors. |
| [`ie_and_e2e_colab.ipynb`](ie_and_e2e_colab.ipynb) | Downloads the KORIE IE test split, evaluates `RuleBasedReceiptParser` and 4-bit `Qwen2.5-3B-Instruct`, and runs end-to-end detection + OCR + parsing on `IMG00632.png` with bounding-box visualization. |
| [`personal_finetune_colab.ipynb`](personal_finetune_colab.ipynb) | Auto-labels personal European receipt photos with EasyOCR (Phase 1), ingests the manually reviewed crop archive, fine-tunes the KORIE Transformer with expanded vocabulary (Phase 2), and plots zero-shot vs. fine-tuned metrics. |
| [`full_pipeline_analysis_colab.ipynb`](full_pipeline_analysis_colab.ipynb) | Committed with all executed outputs and bounding-box visualizations saved. Compares KORIE BiGRU/Transformer in-domain (`IMG00632.png`), zero-shot on an unseen Austrian receipt (`IMG20261214184004.jpg`), and the fine-tuned European Transformer on the same unseen receipt. |
