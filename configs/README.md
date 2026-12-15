# `configs/` Experiment Configurations

YAML configuration files controlling data preprocessing, model architecture, optimization, and evaluation. Any key can be overridden from the CLI using `--override section.key=value` (for example, `--override training.learning_rate=1e-4`).

| File | Model | Dataset / Split | Key Settings |
|---|---|---|---|
| [`base.yaml`](base.yaml) | Baseline CNN-BiGRU (`13.69M` params) | KORIE (`receipt_disjoint`, `split_multiline: true`) | `image_height: 48`, `max_image_width: 800`, `batch_size: 32`, `epochs: 40`, `lr: 3e-4`, `backbone_lr_scale: 0.1`, `weight_decay: 1e-2`, `warmup_epochs: 3`, `early_stopping_patience: 8`. |
| [`transformer.yaml`](transformer.yaml) | Proposed CNN-Transformer (`12.44M` params) | KORIE (`receipt_disjoint`, `split_multiline: true`) | Matches `base.yaml` on data and regularization for controlled comparison; replaces BiGRU with a 2-layer Pre-LN Transformer (`d_model: 256`, `nhead: 4`, `dim_feedforward: 512`, `dropout: 0.1`, `warmup_epochs: 5`). |
| [`personal_finetune.yaml`](personal_finetune.yaml) | Fine-tuned European CNN-Transformer | Personal Austrian/German/English receipts (`receipt_disjoint`, `split_multiline: false`) | Smaller batch size (`16`), lower base LR (`2e-4`), `epochs: 30`, `warmup_epochs: 3`, and `early_stopping_patience: 10` for transfer learning from the KORIE checkpoint. |

## Notes

- Default `paths:` entries point to `/content/drive/MyDrive/fairshare/...` for Google Colab execution; local CLI runs override them via `--data-dir` and `--output-dir`.
- `data.split_manifest` defaults to `null` and should be passed via `--split-manifest` when training on the multi-line-split manifests produced by `scripts/prepare_splits.py`.
