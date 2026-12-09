"""CRNN / CNN-Transformer OCR model: ResNet-18 backbone + BiGRU/Transformer head + CTC."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.models.backbone import (
    ResNet18OCRBackbone,
    TORCHVISION_AVAILABLE,
    TORCH_AVAILABLE,
    compute_backbone_output_widths,
)
from src.models.transformer import (
    TransformerSequenceHead,
    validate_transformer_config,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
else:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_ModuleBase = nn.Module if TORCH_AVAILABLE else object

SUPPORTED_BACKBONES = ("resnet18",)
SUPPORTED_SEQUENCE_HEADS = ("bigru", "transformer")


class BiGRUSequenceHead(_ModuleBase):
    """Multi-layer (default 2-layer) bidirectional GRU sequence head with dropout.

    Expects time-major features of shape ``(T, B, input_dim)`` and returns
    contextualized features of shape ``(T, B, output_dim)`` where
    ``output_dim = hidden_dim * (2 if bidirectional else 1)``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("BiGRUSequenceHead requires PyTorch to be installed.")
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}.")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.output_dim = self.hidden_dim * (2 if self.bidirectional else 1)

        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
            batch_first=False,
        )
        self.dropout = nn.Dropout(p=self.dropout_p)

    def forward(self, features: Any) -> Any:
        """Run BiGRU over time-major sequence ``(T, B, input_dim)``."""
        output, _ = self.gru(features)
        return self.dropout(output)


class OCRModel(_ModuleBase):
    """End-to-end CTC OCR recognizer: ResNet-18 backbone + sequence head + linear CTC head.

    ``forward(images)`` accepts ``(B, C, H, W)`` tensors and returns CTC
    log-probabilities of shape ``(T, B, vocab_size)`` via ``log_softmax``.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        in_channels: int = 3,
        sequence_head: str = "bigru",
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float | None = None,
        bidirectional: bool = True,
        transformer: Mapping[str, Any] | None = None,
        d_model: int | None = None,
        nhead: int | None = None,
        dim_feedforward: int | None = None,
        use_bigru_after: bool | None = None,
        bigru_hidden_dim: int | None = None,
        bigru_layers: int | None = None,
        ctc_blank_id: int = 0,
    ) -> None:
        normalized_backbone = str(backbone_name).strip().lower()
        normalized_head = str(sequence_head).strip().lower()

        if int(vocab_size) < 2:
            raise ValueError(f"vocab_size must be >= 2 (blank + >=1 char), got {vocab_size}.")
        if normalized_backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone {backbone_name!r}. Supported: {SUPPORTED_BACKBONES}."
            )
        if normalized_head not in SUPPORTED_SEQUENCE_HEADS:
            raise ValueError(
                f"Unsupported sequence_head {sequence_head!r}. "
                f"Supported: {SUPPORTED_SEQUENCE_HEADS}."
            )
        if not (0 <= int(ctc_blank_id) < int(vocab_size)):
            raise ValueError(
                f"ctc_blank_id ({ctc_blank_id}) must be in [0, {vocab_size})."
            )

        effective_bigru_dropout = 0.2 if dropout is None else float(dropout)
        validated_transformer: dict[str, Any] | None = None
        if normalized_head == "transformer":
            if transformer is not None and not isinstance(transformer, Mapping):
                raise TypeError(
                    f"transformer must be a mapping or None, got {type(transformer)!r}."
                )
            raw_t_cfg: dict[str, Any] = dict(transformer) if transformer is not None else {}
            if transformer is None:
                raw_t_cfg.setdefault("num_layers", num_layers)
                if dropout is not None:
                    raw_t_cfg.setdefault("dropout", dropout)
            if d_model is not None:
                raw_t_cfg["d_model"] = d_model
            if nhead is not None:
                raw_t_cfg["nhead"] = nhead
            if dim_feedforward is not None:
                raw_t_cfg["dim_feedforward"] = dim_feedforward
            if use_bigru_after is not None:
                raw_t_cfg["use_bigru_after"] = use_bigru_after
            if bigru_hidden_dim is not None:
                raw_t_cfg["bigru_hidden_dim"] = bigru_hidden_dim
            if bigru_layers is not None:
                raw_t_cfg["bigru_layers"] = bigru_layers
            validated_transformer = validate_transformer_config(raw_t_cfg)

        if not TORCH_AVAILABLE or not TORCHVISION_AVAILABLE:
            raise ImportError(
                "OCRModel requires both PyTorch and torchvision to be installed."
            )

        super().__init__()
        self.vocab_size = int(vocab_size)
        self.backbone_name = normalized_backbone
        self.sequence_head_type = normalized_head
        self.ctc_blank_id = int(ctc_blank_id)

        self.backbone = ResNet18OCRBackbone(
            pretrained=pretrained,
            in_channels=in_channels,
        )
        if self.sequence_head_type == "bigru":
            self.sequence_head: Any = BiGRUSequenceHead(
                input_dim=self.backbone.out_channels,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=effective_bigru_dropout,
                bidirectional=bidirectional,
            )
        else:
            assert validated_transformer is not None
            self.sequence_head = TransformerSequenceHead(
                input_dim=self.backbone.out_channels,
                d_model=validated_transformer["d_model"],
                nhead=validated_transformer["nhead"],
                num_layers=validated_transformer["num_layers"],
                dim_feedforward=validated_transformer["dim_feedforward"],
                dropout=validated_transformer["dropout"],
                use_bigru_after=validated_transformer["use_bigru_after"],
                bigru_hidden_dim=validated_transformer["bigru_hidden_dim"],
                bigru_layers=validated_transformer["bigru_layers"],
            )
        self.classifier = nn.Linear(self.sequence_head.output_dim, self.vocab_size)

    def compute_output_widths(
        self,
        image_widths: Sequence[int] | np.ndarray | Any,
        *,
        max_output_width: int | None = None,
    ) -> list[int] | np.ndarray | Any:
        """Compute CTC ``input_lengths`` corresponding to input ``image_widths``."""
        return self.backbone.output_widths(
            image_widths,
            max_output_width=max_output_width,
        )

    def forward(
        self,
        images: Any,
        image_widths: Sequence[int] | np.ndarray | Any | None = None,
    ) -> Any:
        """Forward pass returning time-major CTC log-probabilities ``(T, B, vocab_size)``.

        Args:
            images: Input image batch of shape ``(B, C, H, W)``.
            image_widths: Optional 1D valid (unpadded) image widths in pixels.
                When ``sequence_head == 'transformer'``, these are converted via
                :meth:`compute_output_widths` to mask padded right columns in
                self-attention. Ignored when ``sequence_head == 'bigru'``.
        """
        visual_features = self.backbone(images)  # (B, 512, T)
        seq_input = visual_features.permute(2, 0, 1).contiguous()  # (T, B, 512)
        if self.sequence_head_type == "transformer" and image_widths is not None:
            input_lengths = self.compute_output_widths(
                image_widths,
                max_output_width=int(seq_input.shape[0]),
            )
            seq_output = self.sequence_head(seq_input, input_lengths=input_lengths)
        else:
            seq_output = self.sequence_head(seq_input)
        logits = self.classifier(seq_output)  # (T, B, vocab_size)
        return F.log_softmax(logits, dim=-1)


def count_parameters(model: Any) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts for a PyTorch model."""
    if not hasattr(model, "parameters") or not callable(model.parameters):
        raise TypeError(
            f"Expected a model with a callable .parameters() method, got {type(model)!r}."
        )

    total = 0
    trainable = 0
    for param in model.parameters():
        num = int(param.numel())
        total += num
        if bool(getattr(param, "requires_grad", False)):
            trainable += num
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def validate_model_config(
    cfg: Mapping[str, Any],
    vocab_size: int,
) -> dict[str, Any]:
    """Validate and normalize model hyperparameters from a config mapping.

    Accepts either a full experiment config (with a ``"model"`` section and
    optional ``"data"`` section, as in ``configs/base.yaml``) or a flat model
    config dictionary. Runs in pure Python without requiring PyTorch.

    Raises:
        TypeError: If ``cfg`` or a nested config section is not a mapping.
        ValueError: If any hyperparameter or ``vocab_size`` is invalid.
    """
    if not isinstance(cfg, Mapping):
        raise TypeError(f"cfg must be a mapping, got {type(cfg)!r}.")

    model_cfg = cfg.get("model", cfg)
    if not isinstance(model_cfg, Mapping):
        raise TypeError(f"cfg['model'] must be a mapping, got {type(model_cfg)!r}.")
    data_cfg = cfg.get("data", {})
    if not isinstance(data_cfg, Mapping):
        data_cfg = {}

    vocab_size_int = int(vocab_size)
    if vocab_size_int < 2:
        raise ValueError(
            f"vocab_size must be >= 2 (blank + at least 1 character), got {vocab_size_int}."
        )

    backbone_name = str(model_cfg.get("backbone", "resnet18")).strip().lower()
    if backbone_name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone {backbone_name!r}. Supported: {SUPPORTED_BACKBONES}."
        )

    sequence_head = str(model_cfg.get("sequence_head", "bigru")).strip().lower()
    if sequence_head not in SUPPORTED_SEQUENCE_HEADS:
        raise ValueError(
            f"Unsupported sequence_head {sequence_head!r}. "
            f"Supported: {SUPPORTED_SEQUENCE_HEADS}."
        )

    in_channels = int(model_cfg.get("in_channels", data_cfg.get("channels", 3)))
    if in_channels < 1:
        raise ValueError(f"in_channels must be >= 1, got {in_channels}.")

    hidden_dim = int(model_cfg.get("hidden_dim", 256))
    if hidden_dim < 1:
        raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")

    num_layers = int(model_cfg.get("num_layers", 2))
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

    dropout = float(model_cfg.get("dropout", 0.2))
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

    pretrained = bool(model_cfg.get("pretrained", True))
    bidirectional = bool(model_cfg.get("bidirectional", True))

    ctc_blank_id = int(model_cfg.get("ctc_blank_id", 0))
    if not (0 <= ctc_blank_id < vocab_size_int):
        raise ValueError(
            f"ctc_blank_id ({ctc_blank_id}) must be in [0, {vocab_size_int})."
        )

    params: dict[str, Any] = {
        "vocab_size": vocab_size_int,
        "backbone_name": backbone_name,
        "pretrained": pretrained,
        "in_channels": in_channels,
        "sequence_head": sequence_head,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "bidirectional": bidirectional,
        "ctc_blank_id": ctc_blank_id,
    }

    if sequence_head == "transformer":
        raw_transformer = model_cfg.get("transformer")
        if raw_transformer is None:
            raw_t_dict: dict[str, Any] = {}
            for key in (
                "d_model",
                "nhead",
                "num_layers",
                "dim_feedforward",
                "dropout",
                "use_bigru_after",
                "bigru_hidden_dim",
                "bigru_layers",
            ):
                if key in model_cfg:
                    raw_t_dict[key] = model_cfg[key]
        elif isinstance(raw_transformer, Mapping):
            raw_t_dict = dict(raw_transformer)
            for key in (
                "d_model",
                "nhead",
                "dim_feedforward",
                "use_bigru_after",
                "bigru_hidden_dim",
                "bigru_layers",
            ):
                if key not in raw_t_dict and key in model_cfg:
                    raw_t_dict[key] = model_cfg[key]
        else:
            raise TypeError(
                f"model['transformer'] must be a mapping or None, got {type(raw_transformer)!r}."
            )
        params["transformer"] = validate_transformer_config(raw_t_dict)

    return params


def build_model_from_config(
    cfg: Mapping[str, Any],
    vocab_size: int,
) -> OCRModel:
    """Validate ``cfg`` and instantiate an :class:`OCRModel`.

    Args:
        cfg: Full YAML config dict (containing ``model`` and optionally ``data``)
            or flat model section dict.
        vocab_size: Total CTC vocabulary size including the blank token.

    Returns:
        Configured :class:`OCRModel` instance.
    """
    params = validate_model_config(cfg, vocab_size)
    return OCRModel(**params)


__all__ = [
    "BiGRUSequenceHead",
    "OCRModel",
    "SUPPORTED_BACKBONES",
    "SUPPORTED_SEQUENCE_HEADS",
    "TORCHVISION_AVAILABLE",
    "TORCH_AVAILABLE",
    "build_model_from_config",
    "compute_backbone_output_widths",
    "count_parameters",
    "validate_model_config",
]
