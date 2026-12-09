"""Unit tests for configs/transformer.yaml and Trainer forward image_widths dispatch."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

from src.engine import TORCH_AVAILABLE, load_config
from src.engine.trainer import Trainer, forward_model, model_accepts_image_widths
from src.models import OCRModel, validate_model_config, validate_transformer_config

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"
TRANSFORMER_CONFIG_PATH = REPO_ROOT / "configs" / "transformer.yaml"


class TestTransformerConfig(unittest.TestCase):
    """Verify configs/transformer.yaml loads cleanly and matches base.yaml for ablation."""

    def setUp(self) -> None:
        self.base_cfg = load_config(BASE_CONFIG_PATH)
        self.tx_cfg = load_config(TRANSFORMER_CONFIG_PATH)

    def test_transformer_config_loads_and_sets_expected_fields(self) -> None:
        self.assertEqual(self.tx_cfg["model"]["sequence_head"], "transformer")
        self.assertEqual(self.tx_cfg["training"]["warmup_epochs"], 5)

        tx = self.tx_cfg["model"]["transformer"]
        self.assertEqual(tx["d_model"], 256)
        self.assertEqual(tx["nhead"], 4)
        self.assertEqual(tx["num_layers"], 2)
        self.assertEqual(tx["dim_feedforward"], 512)
        self.assertAlmostEqual(tx["dropout"], 0.1)
        self.assertIs(tx["use_bigru_after"], False)

    def test_transformer_config_matches_base_on_ablation_invariants(self) -> None:
        # Data, evaluation, project, paths, backbone, and CTC settings must match base.yaml.
        self.assertEqual(self.tx_cfg["project"], self.base_cfg["project"])
        self.assertEqual(self.tx_cfg["paths"], self.base_cfg["paths"])
        self.assertEqual(self.tx_cfg["data"], self.base_cfg["data"])
        self.assertEqual(self.tx_cfg["evaluation"], self.base_cfg["evaluation"])

        self.assertEqual(self.tx_cfg["model"]["backbone"], self.base_cfg["model"]["backbone"])
        self.assertEqual(self.tx_cfg["model"]["pretrained"], self.base_cfg["model"]["pretrained"])
        self.assertEqual(
            self.tx_cfg["model"]["ctc_blank_id"],
            self.base_cfg["model"]["ctc_blank_id"],
        )

        # Training hyperparameters match except warmup_epochs (3 -> 5).
        tx_train = dict(self.tx_cfg["training"])
        base_train = dict(self.base_cfg["training"])
        self.assertEqual(tx_train.pop("warmup_epochs"), 5)
        self.assertEqual(base_train.pop("warmup_epochs"), 3)
        self.assertEqual(tx_train, base_train)

    def test_transformer_config_passes_model_and_transformer_validators(self) -> None:
        validated_model = validate_model_config(self.tx_cfg, vocab_size=128)
        self.assertEqual(validated_model["sequence_head"], "transformer")
        self.assertEqual(validated_model["backbone_name"], "resnet18")
        self.assertEqual(validated_model["ctc_blank_id"], 0)
        self.assertIn("transformer", validated_model)
        self.assertEqual(validated_model["transformer"]["d_model"], 256)
        self.assertEqual(validated_model["transformer"]["nhead"], 4)
        self.assertEqual(validated_model["transformer"]["num_layers"], 2)
        self.assertEqual(validated_model["transformer"]["dim_feedforward"], 512)
        self.assertAlmostEqual(validated_model["transformer"]["dropout"], 0.1)
        self.assertIs(validated_model["transformer"]["use_bigru_after"], False)

        # validate_transformer_config accepts both full config and nested transformer section.
        validated_from_full = validate_transformer_config(self.tx_cfg)
        validated_from_sub = validate_transformer_config(self.tx_cfg["model"]["transformer"])
        self.assertEqual(validated_from_full, validated_from_sub)
        self.assertEqual(validated_from_full["d_model"] % validated_from_full["nhead"], 0)


class TestTrainerForwardHelper(unittest.TestCase):
    """Verify Trainer forward dispatch handles both (images) and (images, image_widths) models."""

    def test_simple_images_only_model(self) -> None:
        class _ImagesOnlyModel:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            def forward(self, images: Any) -> str:
                self.calls.append(images)
                return f"only:{images}"

            def __call__(self, *args: Any, **kwargs: Any) -> str:
                return self.forward(*args, **kwargs)

        model = _ImagesOnlyModel()
        self.assertFalse(model_accepts_image_widths(model))
        out = forward_model(model, "img_batch", image_widths=[64, 48])
        self.assertEqual(out, "only:img_batch")
        self.assertEqual(model.calls, ["img_batch"])

        # Also verify Trainer._forward_model directly without requiring torch.
        trainer_stub = Trainer.__new__(Trainer)
        trainer_stub.model = model
        trainer_stub._model_accepts_image_widths = model_accepts_image_widths(model)
        self.assertEqual(
            trainer_stub._forward_model("img_batch_2", image_widths=[32]),
            "only:img_batch_2",
        )

    def test_images_and_widths_model(self) -> None:
        class _WidthsAwareModel:
            def __init__(self) -> None:
                self.calls: list[tuple[Any, Any]] = []

            def forward(self, images: Any, image_widths: Any = None) -> tuple[Any, Any]:
                self.calls.append((images, image_widths))
                return (images, image_widths)

            def __call__(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
                return self.forward(*args, **kwargs)

        model = _WidthsAwareModel()
        self.assertTrue(model_accepts_image_widths(model))
        out = forward_model(model, "img_batch", image_widths=[64, 48])
        self.assertEqual(out, ("img_batch", [64, 48]))
        self.assertEqual(model.calls, [("img_batch", [64, 48])])

        trainer_stub = Trainer.__new__(Trainer)
        trainer_stub.model = model
        trainer_stub._model_accepts_image_widths = model_accepts_image_widths(model)
        self.assertEqual(
            trainer_stub._forward_model("img_batch_2", image_widths=[96, 32]),
            ("img_batch_2", [96, 32]),
        )

    def test_kwargs_and_wrapped_module_models(self) -> None:
        class _KwargsModel:
            def forward(self, images: Any, **kwargs: Any) -> dict[str, Any]:
                return {"images": images, "kwargs": kwargs}

            def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                return self.forward(*args, **kwargs)

        class _Wrapper:
            def __init__(self, inner: Any) -> None:
                self.module = inner

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.module(*args, **kwargs)

        kw_model = _KwargsModel()
        self.assertTrue(model_accepts_image_widths(kw_model))
        res = forward_model(kw_model, "x", image_widths=[10, 20])
        self.assertEqual(res, {"images": "x", "kwargs": {"image_widths": [10, 20]}})

        wrapped = _Wrapper(kw_model)
        self.assertTrue(model_accepts_image_widths(wrapped))
        self.assertEqual(
            forward_model(wrapped, "y", image_widths=[12]),
            {"images": "y", "kwargs": {"image_widths": [12]}},
        )

    def test_ocr_model_signature_accepts_image_widths(self) -> None:
        self.assertTrue(model_accepts_image_widths(OCRModel))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this environment")
class TestTrainerPassesImageWidthsTorch(unittest.TestCase):
    """End-to-end check that Trainer.train_one_epoch and evaluate pass image_widths when accepted."""

    def test_trainer_passes_image_widths_in_train_and_eval(self) -> None:
        import torch
        import torch.nn as nn

        from src.data.vocab import CharVocab

        vocab = CharVocab.from_texts(["합계 12,000원", "아메리카노 4,500"])
        cfg = load_config(
            TRANSFORMER_CONFIG_PATH,
            overrides={
                "training.epochs": 1,
                "training.warmup_epochs": 1,
                "training.amp": False,
            },
        )

        class _TinyWidthsModel(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=(2, 4), padding=1)
                self.pool = nn.AdaptiveAvgPool2d((1, None))
                self.head = nn.Linear(16, vocab_size)
                self.seen_widths: list[list[int]] = []

            def forward(self, images: torch.Tensor, image_widths: Any = None) -> torch.Tensor:
                if image_widths is not None:
                    self.seen_widths.append([int(w) for w in image_widths])
                x = self.pool(torch.relu(self.conv(images))).squeeze(2)
                x = x.permute(2, 0, 1)
                return torch.log_softmax(self.head(x), dim=-1)

        texts = ["합계", "4,500"]
        targets_list = [torch.tensor(vocab.encode(t), dtype=torch.long) for t in texts]
        loader = [
            {
                "images": torch.randn(2, 3, 48, 64),
                "image_widths": torch.tensor([64, 48], dtype=torch.long),
                "targets": torch.cat(targets_list, dim=0),
                "target_lengths": torch.tensor([len(t) for t in targets_list], dtype=torch.long),
                "texts": texts,
            }
        ]

        model = _TinyWidthsModel(len(vocab))
        trainer = Trainer(model=model, vocab=vocab, cfg=cfg, device="cpu")
        trainer.train_one_epoch(loader, epoch=1)
        trainer.evaluate(loader)
        self.assertEqual(model.seen_widths, [[64, 48], [64, 48]])


if __name__ == "__main__":
    unittest.main()
