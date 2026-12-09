"""Unit tests for ResNet-18 OCR backbone, BiGRU/Transformer OCR models, and width/mask math."""

from __future__ import annotations

import copy
import pathlib
import unittest

import numpy as np
import yaml

from src.models import (
    BACKBONE_OUT_CHANNELS,
    BACKBONE_WIDTH_DOWNSAMPLE,
    BiGRUSequenceHead,
    OCRModel,
    ResNet18OCRBackbone,
    SinusoidalPositionalEncoding,
    TORCHVISION_AVAILABLE,
    TORCH_AVAILABLE,
    TransformerSequenceHead,
    build_model_from_config,
    compute_backbone_output_width,
    compute_backbone_output_widths,
    count_parameters,
    make_padding_mask_from_lengths,
    validate_model_config,
    validate_transformer_config,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _StubParam:
    """Minimal parameter stub for pure-Python count_parameters testing."""

    def __init__(self, size: int, requires_grad: bool = True) -> None:
        self._size = size
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self._size


class _StubModel:
    """Minimal model stub exposing .parameters()."""

    def __init__(self, params: list[_StubParam]) -> None:
        self._params = params

    def parameters(self) -> list[_StubParam]:
        return list(self._params)


class TestBackboneWidthMath(unittest.TestCase):
    """Verify pure-Python backbone width math for CTC input_lengths."""

    def test_multiples_of_four_preserve_w_over_4(self) -> None:
        cases = {4: 1, 8: 2, 16: 4, 96: 24, 128: 32, 256: 64, 384: 96}
        for width, expected in cases.items():
            self.assertEqual(compute_backbone_output_width(width), expected)

    def test_non_multiples_of_four_match_exact_conv1_maxpool_formula(self) -> None:
        for width in range(1, 100):
            w_after_conv1 = (width + 6 - 7) // 2 + 1
            w_after_maxpool = (w_after_conv1 + 2 - 3) // 2 + 1
            self.assertEqual(compute_backbone_output_width(width), w_after_maxpool)
            self.assertEqual(compute_backbone_output_width(width), (width + 3) // 4)

    def test_max_output_width_clamping(self) -> None:
        self.assertEqual(compute_backbone_output_width(384, max_output_width=64), 64)
        self.assertEqual(compute_backbone_output_width(100, max_output_width=96), 25)

    def test_invalid_width_or_args_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_backbone_output_width(0)
        with self.assertRaises(ValueError):
            compute_backbone_output_width(-12)
        with self.assertRaises(ValueError):
            compute_backbone_output_width(64, downsample_factor=0)
        with self.assertRaises(ValueError):
            compute_backbone_output_width(64, max_output_width=0)

    def test_batch_helper_preserves_list_and_numpy_types(self) -> None:
        widths_list = [4, 5, 96, 384]
        out_list = compute_backbone_output_widths(widths_list)
        self.assertIsInstance(out_list, list)
        self.assertEqual(out_list, [1, 2, 24, 96])

        widths_tuple = (1, 12, 383)
        out_from_tuple = compute_backbone_output_widths(widths_tuple)
        self.assertIsInstance(out_from_tuple, list)
        self.assertEqual(out_from_tuple, [1, 3, 96])

        widths_np = np.asarray([32, 100, 384], dtype=np.int64)
        out_np = compute_backbone_output_widths(widths_np, max_output_width=50)
        self.assertIsInstance(out_np, np.ndarray)
        self.assertEqual(out_np.dtype, np.int64)
        self.assertEqual(out_np.tolist(), [8, 25, 50])


class TestModelConfigAndUtils(unittest.TestCase):
    """Verify config validation, transformer head validation, and parameter counting."""

    def setUp(self) -> None:
        with (REPO_ROOT / "configs" / "base.yaml").open("r", encoding="utf-8") as fh:
            self.base_cfg = yaml.safe_load(fh)

    def test_constants_match_resnet18_ocr_spec(self) -> None:
        self.assertEqual(BACKBONE_OUT_CHANNELS, 512)
        self.assertEqual(BACKBONE_WIDTH_DOWNSAMPLE, 4)

    def test_validate_base_yaml_config(self) -> None:
        params = validate_model_config(self.base_cfg, vocab_size=120)
        self.assertEqual(params["vocab_size"], 120)
        self.assertEqual(params["backbone_name"], "resnet18")
        self.assertTrue(params["pretrained"])
        self.assertEqual(params["in_channels"], 3)
        self.assertEqual(params["sequence_head"], "bigru")
        self.assertEqual(params["hidden_dim"], 256)
        self.assertEqual(params["num_layers"], 2)
        self.assertAlmostEqual(params["dropout"], 0.2)
        self.assertTrue(params["bidirectional"])
        self.assertEqual(params["ctc_blank_id"], 0)

    def test_validate_flat_model_dict(self) -> None:
        flat_cfg = {
            "backbone": "ResNet18",
            "pretrained": False,
            "in_channels": 1,
            "sequence_head": "BiGRU",
            "hidden_dim": 128,
            "num_layers": 1,
            "dropout": 0.0,
            "bidirectional": False,
            "ctc_blank_id": 0,
        }
        params = validate_model_config(flat_cfg, vocab_size=50)
        self.assertEqual(params["backbone_name"], "resnet18")
        self.assertEqual(params["sequence_head"], "bigru")
        self.assertEqual(params["in_channels"], 1)
        self.assertFalse(params["bidirectional"])

    def test_validate_transformer_model_config(self) -> None:
        cfg = copy.deepcopy(self.base_cfg)
        cfg["model"]["sequence_head"] = "transformer"
        cfg["model"]["transformer"]["d_model"] = 256
        cfg["model"]["transformer"]["use_bigru_after"] = False

        params = validate_model_config(cfg, vocab_size=100)
        self.assertEqual(params["sequence_head"], "transformer")
        self.assertIn("transformer", params)
        self.assertEqual(
            params["transformer"],
            {
                "d_model": 256,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 512,
                "dropout": 0.1,
                "use_bigru_after": False,
                "bigru_hidden_dim": 256,
                "bigru_layers": 1,
            },
        )

        # Flat model dict with transformer fields (no nested "transformer" key)
        flat_t_cfg = {
            "backbone": "resnet18",
            "sequence_head": "Transformer",
            "d_model": 128,
            "nhead": 4,
            "num_layers": 3,
            "dim_feedforward": 256,
            "dropout": 0.15,
            "use_bigru_after": True,
            "bigru_hidden_dim": 128,
            "bigru_layers": 2,
        }
        flat_params = validate_model_config(flat_t_cfg, vocab_size=64)
        self.assertEqual(flat_params["sequence_head"], "transformer")
        self.assertEqual(flat_params["transformer"]["d_model"], 128)
        self.assertEqual(flat_params["transformer"]["num_layers"], 3)
        self.assertTrue(flat_params["transformer"]["use_bigru_after"])
        self.assertEqual(flat_params["transformer"]["bigru_hidden_dim"], 128)
        self.assertEqual(flat_params["transformer"]["bigru_layers"], 2)

        # Invalid transformer config inside model config raises ValueError
        bad_t_cfg = copy.deepcopy(cfg)
        bad_t_cfg["model"]["transformer"]["d_model"] = 250  # not divisible by nhead=4
        with self.assertRaises(ValueError):
            validate_model_config(bad_t_cfg, vocab_size=100)

    def test_invalid_configs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_model_config(self.base_cfg, vocab_size=1)

        bad_backbone = copy.deepcopy(self.base_cfg)
        bad_backbone["model"]["backbone"] = "vgg16"
        with self.assertRaises(ValueError):
            validate_model_config(bad_backbone, vocab_size=50)

        bad_head = copy.deepcopy(self.base_cfg)
        bad_head["model"]["sequence_head"] = "lstm"
        with self.assertRaises(ValueError):
            validate_model_config(bad_head, vocab_size=50)

        bad_dropout = copy.deepcopy(self.base_cfg)
        bad_dropout["model"]["dropout"] = 1.0
        with self.assertRaises(ValueError):
            validate_model_config(bad_dropout, vocab_size=50)

        bad_hidden = copy.deepcopy(self.base_cfg)
        bad_hidden["model"]["hidden_dim"] = 0
        with self.assertRaises(ValueError):
            validate_model_config(bad_hidden, vocab_size=50)

        bad_blank = copy.deepcopy(self.base_cfg)
        bad_blank["model"]["ctc_blank_id"] = 50
        with self.assertRaises(ValueError):
            validate_model_config(bad_blank, vocab_size=50)

    def test_count_parameters_counts_trainable_and_frozen(self) -> None:
        stub = _StubModel(
            [
                _StubParam(100, requires_grad=True),
                _StubParam(250, requires_grad=True),
                _StubParam(50, requires_grad=False),
            ]
        )
        counts = count_parameters(stub)
        self.assertEqual(counts, {"total": 400, "trainable": 350, "frozen": 50})

        with self.assertRaises(TypeError):
            count_parameters(object())

    @unittest.skipIf(
        TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
        "Only runs when PyTorch/torchvision is unavailable",
    )
    def test_graceful_import_error_without_torch(self) -> None:
        with self.assertRaises(ImportError):
            ResNet18OCRBackbone(pretrained=False)
        with self.assertRaises(ImportError):
            BiGRUSequenceHead(input_dim=512)
        with self.assertRaises(ImportError):
            SinusoidalPositionalEncoding(d_model=256)
        with self.assertRaises(ImportError):
            TransformerSequenceHead(input_dim=512)
        with self.assertRaises(ImportError):
            OCRModel(vocab_size=32, pretrained=False)
        with self.assertRaises(ImportError):
            OCRModel(vocab_size=32, pretrained=False, sequence_head="transformer")
        with self.assertRaises(ImportError):
            build_model_from_config(self.base_cfg, vocab_size=32)

        t_cfg = copy.deepcopy(self.base_cfg)
        t_cfg["model"]["sequence_head"] = "transformer"
        with self.assertRaises(ImportError):
            build_model_from_config(t_cfg, vocab_size=32)


class TestTransformerConfigAndMasks(unittest.TestCase):
    """Pure-Python tests for Transformer config validation and padding masks."""

    def test_validate_transformer_config_defaults_and_unwrapping(self) -> None:
        defaults = validate_transformer_config(None)
        self.assertEqual(
            defaults,
            {
                "d_model": 256,
                "nhead": 4,
                "num_layers": 2,
                "dim_feedforward": 512,
                "dropout": 0.1,
                "use_bigru_after": False,
                "bigru_hidden_dim": 256,
                "bigru_layers": 1,
            },
        )
        self.assertEqual(validate_transformer_config({}), defaults)

        nested_model = {"transformer": {"d_model": 128, "nhead": 8, "num_layers": 3}}
        parsed = validate_transformer_config(nested_model)
        self.assertEqual(parsed["d_model"], 128)
        self.assertEqual(parsed["nhead"], 8)
        self.assertEqual(parsed["num_layers"], 3)

        full_cfg = {
            "model": {
                "sequence_head": "transformer",
                "transformer": {
                    "d_model": 192,
                    "nhead": 6,
                    "num_layers": 4,
                    "dim_feedforward": 768,
                    "dropout": 0.2,
                    "use_bigru_after": True,
                    "bigru_hidden_dim": 128,
                    "bigru_layers": 2,
                },
            }
        }
        parsed_full = validate_transformer_config(full_cfg)
        self.assertEqual(parsed_full["d_model"], 192)
        self.assertEqual(parsed_full["nhead"], 6)
        self.assertEqual(parsed_full["num_layers"], 4)
        self.assertEqual(parsed_full["dim_feedforward"], 768)
        self.assertAlmostEqual(parsed_full["dropout"], 0.2)
        self.assertTrue(parsed_full["use_bigru_after"])
        self.assertEqual(parsed_full["bigru_hidden_dim"], 128)
        self.assertEqual(parsed_full["bigru_layers"], 2)

    def test_validate_transformer_config_rejects_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            validate_transformer_config(["not", "a", "mapping"])  # type: ignore[arg-type]

        invalid_cases = [
            {"d_model": 0, "nhead": 4},
            {"d_model": 256, "nhead": 0},
            {"d_model": 256, "nhead": 3},  # not divisible
            {"d_model": 256, "nhead": 4, "num_layers": 0},
            {"d_model": 256, "nhead": 4, "dim_feedforward": 0},
            {"d_model": 256, "nhead": 4, "dropout": -0.01},
            {"d_model": 256, "nhead": 4, "dropout": 1.0},
            {"d_model": 256, "nhead": 4, "bigru_hidden_dim": 0},
            {"d_model": 256, "nhead": 4, "bigru_layers": 0},
        ]
        for bad_cfg in invalid_cases:
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    validate_transformer_config(bad_cfg)

    def test_make_padding_mask_from_lengths_list_tuple_and_numpy(self) -> None:
        mask_list = make_padding_mask_from_lengths([2, 4, 1], max_len=4)
        self.assertIsInstance(mask_list, np.ndarray)
        self.assertEqual(mask_list.dtype, np.bool_)
        self.assertEqual(mask_list.shape, (3, 4))
        self.assertEqual(
            mask_list.tolist(),
            [
                [False, False, True, True],
                [False, False, False, False],
                [False, True, True, True],
            ],
        )

        mask_tuple = make_padding_mask_from_lengths((0, 6), max_len=4)
        self.assertEqual(
            mask_tuple.tolist(),
            [
                [True, True, True, True],
                [False, False, False, False],
            ],
        )

        lengths_np = np.asarray([3, 1], dtype=np.int64)
        mask_np = make_padding_mask_from_lengths(lengths_np, max_len=5)
        self.assertIsInstance(mask_np, np.ndarray)
        self.assertEqual(mask_np.dtype, np.bool_)
        self.assertEqual(
            mask_np.tolist(),
            [
                [False, False, False, True, True],
                [False, True, True, True, True],
            ],
        )

    def test_make_padding_mask_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make_padding_mask_from_lengths([2, 3], max_len=0)
        with self.assertRaises(ValueError):
            make_padding_mask_from_lengths([-1, 3], max_len=4)
        with self.assertRaises(ValueError):
            make_padding_mask_from_lengths(np.asarray([2, -2]), max_len=4)


@unittest.skipUnless(
    TORCH_AVAILABLE and TORCHVISION_AVAILABLE,
    "PyTorch and torchvision are required for forward/backward model tests",
)
class TestOCRModelTorch(unittest.TestCase):
    """Full PyTorch forward/backward shape, stride, and gradient tests."""

    def test_resnet18_backbone_strides_and_shapes(self) -> None:
        import torch

        backbone = ResNet18OCRBackbone(pretrained=False, in_channels=3)
        self.assertEqual(backbone.layer2[0].conv1.stride, (2, 1))
        self.assertEqual(backbone.layer3[0].conv1.stride, (2, 1))
        self.assertEqual(backbone.layer4[0].conv1.stride, (2, 1))

        x = torch.randn(2, 3, 48, 384)
        out = backbone(x)
        self.assertEqual(tuple(out.shape), (2, 512, 96))

        widths = torch.tensor([128, 384], dtype=torch.long)
        out_widths = backbone.output_widths(widths, max_output_width=out.shape[-1])
        self.assertIsInstance(out_widths, torch.Tensor)
        self.assertEqual(out_widths.dtype, torch.long)
        self.assertEqual(out_widths.tolist(), [32, 96])

        gray_backbone = ResNet18OCRBackbone(pretrained=False, in_channels=1)
        gray_out = gray_backbone(torch.randn(2, 1, 48, 128))
        self.assertEqual(tuple(gray_out.shape), (2, 512, 32))

    def test_bigru_head_shape(self) -> None:
        import torch

        head = BiGRUSequenceHead(
            input_dim=512,
            hidden_dim=64,
            num_layers=2,
            dropout=0.2,
            bidirectional=True,
        )
        seq = torch.randn(48, 2, 512)
        out = head(seq)
        self.assertEqual(tuple(out.shape), (48, 2, 128))

    def test_ocr_model_forward_backward_ctc_and_param_counts(self) -> None:
        import torch
        import torch.nn as nn

        with (REPO_ROOT / "configs" / "base.yaml").open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        cfg["model"]["pretrained"] = False
        cfg["model"]["hidden_dim"] = 64

        vocab_size = 40
        model = build_model_from_config(cfg, vocab_size=vocab_size)

        images = torch.randn(2, 3, 48, 192)
        image_widths = torch.tensor([120, 192], dtype=torch.long)
        log_probs = model(images)

        expected_t = compute_backbone_output_width(192)
        self.assertEqual(tuple(log_probs.shape), (expected_t, 2, vocab_size))

        # Verify valid log-probabilities along class dimension
        probs_sum = log_probs.exp().sum(dim=-1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-5))

        # Compute CTC loss and verify gradients flow end-to-end
        input_lengths = model.compute_output_widths(
            image_widths,
            max_output_width=log_probs.shape[0],
        )
        targets = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        target_lengths = torch.tensor([3, 4], dtype=torch.long)

        criterion = nn.CTCLoss(blank=model.ctc_blank_id, zero_infinity=True)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()
        self.assertIsNotNone(model.backbone.conv1.weight.grad)
        self.assertIsNotNone(model.sequence_head.gru.weight_ih_l0.grad)
        self.assertIsNotNone(model.classifier.weight.grad)

        counts = count_parameters(model)
        self.assertGreater(counts["total"], 0)
        self.assertEqual(counts["total"], counts["trainable"])
        self.assertEqual(counts["frozen"], 0)

        for param in model.backbone.parameters():
            param.requires_grad = False
        frozen_counts = count_parameters(model)
        self.assertGreater(frozen_counts["frozen"], 0)
        self.assertEqual(
            frozen_counts["total"],
            frozen_counts["trainable"] + frozen_counts["frozen"],
        )

    def test_make_padding_mask_torch_tensor(self) -> None:
        import torch

        lengths = torch.tensor([2, 5, 3], dtype=torch.long)
        mask = make_padding_mask_from_lengths(lengths, max_len=5)
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(tuple(mask.shape), (3, 5))
        self.assertEqual(
            mask.tolist(),
            [
                [False, False, True, True, True],
                [False, False, False, False, False],
                [False, False, False, True, True],
            ],
        )

    def test_sinusoidal_positional_encoding_dynamic_extension(self) -> None:
        import torch

        pe = SinusoidalPositionalEncoding(d_model=32, dropout=0.0, max_len=16)
        x_short = torch.zeros(10, 2, 32)
        y_short = pe(x_short)
        self.assertEqual(tuple(y_short.shape), (10, 2, 32))

        x_long = torch.zeros(40, 2, 32)
        y_long = pe(x_long)
        self.assertEqual(tuple(y_long.shape), (40, 2, 32))
        self.assertGreaterEqual(pe.pe.size(0), 40)
        self.assertTrue(torch.allclose(y_short, y_long[:10], atol=1e-6))

    def test_transformer_sequence_head_forward_backward_and_bigru_option(self) -> None:
        import torch

        head = TransformerSequenceHead(
            input_dim=512,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            use_bigru_after=False,
        )
        seq = torch.randn(32, 2, 512, requires_grad=True)
        lengths = torch.tensor([20, 32], dtype=torch.long)
        out = head(seq, input_lengths=lengths)
        self.assertEqual(tuple(out.shape), (32, 2, 64))
        out.sum().backward()
        self.assertIsNotNone(seq.grad)
        self.assertIsNotNone(head.input_proj.weight.grad)

        hybrid_head = TransformerSequenceHead(
            input_dim=512,
            d_model=64,
            nhead=4,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.1,
            use_bigru_after=True,
            bigru_hidden_dim=48,
            bigru_layers=1,
        )
        out_hybrid = hybrid_head(torch.randn(24, 2, 512), input_lengths=[12, 24])
        self.assertEqual(tuple(out_hybrid.shape), (24, 2, 96))

    def test_ocr_model_transformer_forward_backward_and_param_comparison(self) -> None:
        import torch
        import torch.nn as nn

        with (REPO_ROOT / "configs" / "base.yaml").open("r", encoding="utf-8") as fh:
            bigru_cfg = yaml.safe_load(fh)
        bigru_cfg["model"]["pretrained"] = False

        transformer_cfg = copy.deepcopy(bigru_cfg)
        transformer_cfg["model"]["sequence_head"] = "transformer"
        transformer_cfg["model"]["transformer"] = {
            "d_model": 256,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 512,
            "dropout": 0.1,
            "use_bigru_after": False,
        }

        vocab_size = 40
        bigru_model = build_model_from_config(bigru_cfg, vocab_size=vocab_size)
        transformer_model = build_model_from_config(transformer_cfg, vocab_size=vocab_size)

        images = torch.randn(2, 3, 48, 192)
        image_widths = torch.tensor([120, 192], dtype=torch.long)

        # Both model(images) and model(images, image_widths=...) must work
        log_probs_unmasked = transformer_model(images)
        log_probs = transformer_model(images, image_widths=image_widths)
        expected_t = compute_backbone_output_width(192)
        self.assertEqual(tuple(log_probs_unmasked.shape), (expected_t, 2, vocab_size))
        self.assertEqual(tuple(log_probs.shape), (expected_t, 2, vocab_size))

        probs_sum = log_probs.exp().sum(dim=-1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-5))

        input_lengths = transformer_model.compute_output_widths(
            image_widths,
            max_output_width=log_probs.shape[0],
        )
        targets = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        target_lengths = torch.tensor([3, 4], dtype=torch.long)

        criterion = nn.CTCLoss(blank=transformer_model.ctc_blank_id, zero_infinity=True)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        self.assertTrue(torch.isfinite(loss))

        loss.backward()
        self.assertIsNotNone(transformer_model.backbone.conv1.weight.grad)
        self.assertIsNotNone(transformer_model.sequence_head.input_proj.weight.grad)
        self.assertIsNotNone(transformer_model.classifier.weight.grad)

        bigru_counts = count_parameters(bigru_model)
        transformer_counts = count_parameters(transformer_model)
        self.assertGreater(bigru_counts["total"], 0)
        self.assertGreater(transformer_counts["total"], 0)
        self.assertEqual(transformer_counts["total"], transformer_counts["trainable"])
        self.assertNotEqual(bigru_counts["total"], transformer_counts["total"])


if __name__ == "__main__":
    unittest.main()
