# `tests/` Automated Test Suite

Unit and integration tests runnable on CPU without needing the KORIE dataset:

```bash
python -m unittest discover -s tests -v
```

There are **209 tests** in total. On CircleCI ([`.circleci/config.yml`](../.circleci/config.yml)), CPU PyTorch is installed so all 209 tests run on every push alongside `ruff check src scripts tests`. On a local Python environment without PyTorch, 195 pure-Python tests run and the 14 PyTorch-specific tests are skipped cleanly.

## Test Modules

| Group | Files | Coverage |
|---|---|---|
| **Data, Splits & Multi-Line** | [`test_korie_inspect.py`](test_korie_inspect.py), [`test_vocab_splits.py`](test_vocab_splits.py), [`test_multiline.py`](test_multiline.py), [`test_dataset.py`](test_dataset.py) | Dataset format detection, Unicode NFC `CharVocab`, zero-overlap `receipt_disjoint` splitting, horizontal projection-profile splitting, aspect-ratio resize/padding, and CTC batch collation. |
| **Models & Transfer Learning** | [`test_models.py`](test_models.py), [`test_transformer_config.py`](test_transformer_config.py), [`test_personal_finetune.py`](test_personal_finetune.py) | ResNet-18 `(2, 1)` output-width math, BiGRU and Pre-LN Transformer forward/backward passes, padding masks, config validation, and vocabulary-expansion weight transfer. |
| **Training Engine & CI Smoke** | [`test_engine.py`](test_engine.py), [`test_regularization_and_diagnostics.py`](test_regularization_and_diagnostics.py), [`test_ci_cpu_training.py`](test_ci_cpu_training.py) | YAML config overrides, atomic checkpointing/resume, differential backbone LR, receipt augmentations, CTC-infeasible sample counting, CircleCI YAML validation, and 1-epoch CPU training + inference smoke tests for both BiGRU and Transformer. |
| **Evaluation & Comparison** | [`test_evaluation.py`](test_evaluation.py), [`test_eval_subsets_and_seeds.py`](test_eval_subsets_and_seeds.py), [`test_colab_and_compare.py`](test_colab_and_compare.py) | Greedy and prefix beam-search CTC decoding, normalized CER/WER, per-subset breakdowns, multi-seed `mean ± std` aggregation, and `compare_runs.py` / Colab notebook validation. |
| **Inference, Parsing & Personal Tools** | [`test_inference.py`](test_inference.py), [`test_parsing.py`](test_parsing.py), [`test_e2e_and_ie_cli.py`](test_e2e_and_ie_cli.py), [`test_personal_labeling.py`](test_personal_labeling.py), [`test_personal_notebook.py`](test_personal_notebook.py), [`test_scaffold.py`](test_scaffold.py) | Detector wrappers, row-based box merging, Korean and European/Austrian `RuleBasedReceiptParser` rules, Qwen adapter, KORIE IE CSV/JSON evaluation, personal auto-labeler/reviewer, and repo scaffold checks. |
