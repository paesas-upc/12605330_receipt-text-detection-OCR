"""Transformer encoder sequence head, sinusoidal positional encoding, and mask helpers."""

from __future__ import annotations

import inspect
import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.models.backbone import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
else:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_ModuleBase = nn.Module if TORCH_AVAILABLE else object

DEFAULT_TRANSFORMER_CONFIG: dict[str, Any] = {
    "d_model": 256,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "use_bigru_after": False,
    "bigru_hidden_dim": 256,
    "bigru_layers": 1,
}


def validate_transformer_config(
    transformer_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize Transformer sequence-head hyperparameters."""
    if transformer_cfg is None:
        raw_cfg: Mapping[str, Any] = {}
    elif not isinstance(transformer_cfg, Mapping):
        raise TypeError(
            f"transformer_cfg must be a mapping or None, got {type(transformer_cfg)!r}."
        )
    else:
        raw_cfg = transformer_cfg
        if "model" in raw_cfg:
            model_section = raw_cfg["model"]
            if not isinstance(model_section, Mapping):
                raise TypeError(
                    f"transformer_cfg['model'] must be a mapping, got {type(model_section)!r}."
                )
            raw_cfg = model_section
        if "transformer" in raw_cfg:
            nested = raw_cfg["transformer"]
            if nested is None:
                raw_cfg = {}
            elif not isinstance(nested, Mapping):
                raise TypeError(
                    f"transformer config section must be a mapping, got {type(nested)!r}."
                )
            else:
                raw_cfg = nested

    d_model = int(raw_cfg.get("d_model", DEFAULT_TRANSFORMER_CONFIG["d_model"]))
    if d_model < 1:
        raise ValueError(f"d_model must be >= 1, got {d_model}.")

    nhead = int(raw_cfg.get("nhead", DEFAULT_TRANSFORMER_CONFIG["nhead"]))
    if nhead < 1:
        raise ValueError(f"nhead must be >= 1, got {nhead}.")

    if d_model % nhead != 0:
        raise ValueError(
            f"d_model ({d_model}) must be divisible by nhead ({nhead})."
        )

    num_layers = int(raw_cfg.get("num_layers", DEFAULT_TRANSFORMER_CONFIG["num_layers"]))
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

    dim_feedforward = int(
        raw_cfg.get("dim_feedforward", DEFAULT_TRANSFORMER_CONFIG["dim_feedforward"])
    )
    if dim_feedforward < 1:
        raise ValueError(f"dim_feedforward must be >= 1, got {dim_feedforward}.")

    dropout = float(raw_cfg.get("dropout", DEFAULT_TRANSFORMER_CONFIG["dropout"]))
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

    use_bigru_after = bool(
        raw_cfg.get("use_bigru_after", DEFAULT_TRANSFORMER_CONFIG["use_bigru_after"])
    )

    bigru_hidden_dim = int(
        raw_cfg.get("bigru_hidden_dim", DEFAULT_TRANSFORMER_CONFIG["bigru_hidden_dim"])
    )
    if bigru_hidden_dim < 1:
        raise ValueError(f"bigru_hidden_dim must be >= 1, got {bigru_hidden_dim}.")

    bigru_layers = int(
        raw_cfg.get("bigru_layers", DEFAULT_TRANSFORMER_CONFIG["bigru_layers"])
    )
    if bigru_layers < 1:
        raise ValueError(f"bigru_layers must be >= 1, got {bigru_layers}.")

    return {
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        "dropout": dropout,
        "use_bigru_after": use_bigru_after,
        "bigru_hidden_dim": bigru_hidden_dim,
        "bigru_layers": bigru_layers,
    }


def make_padding_mask_from_lengths(
    lengths: Sequence[int] | np.ndarray | Any,
    max_len: int,
) -> np.ndarray | Any:
    """Build a (B, max_len) boolean padding mask where True marks padded positions."""
    max_len_int = int(max_len)
    if max_len_int < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len_int}.")

    is_torch_tensor = TORCH_AVAILABLE and isinstance(lengths, torch.Tensor)
    if is_torch_tensor:
        flat_lengths = lengths.reshape(-1)
        if flat_lengths.numel() > 0 and bool((flat_lengths < 0).any().item()):
            raise ValueError("All sequence lengths must be >= 0.")
        positions = torch.arange(max_len_int, device=lengths.device).unsqueeze(0)
        return positions >= flat_lengths.to(dtype=torch.long).unsqueeze(1)

    if isinstance(lengths, np.ndarray):
        arr = np.asarray(lengths, dtype=np.int64).reshape(-1)
    else:
        arr = np.asarray([int(v) for v in lengths], dtype=np.int64).reshape(-1)

    if arr.size > 0 and bool(np.any(arr < 0)):
        raise ValueError("All sequence lengths must be >= 0.")

    positions_np = np.arange(max_len_int, dtype=np.int64)[None, :]
    return positions_np >= arr[:, None]


class SinusoidalPositionalEncoding(_ModuleBase):
    """Sinusoidal positional encoding for (T, B, D) sequences, auto-extending if T > max_len."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "SinusoidalPositionalEncoding requires PyTorch to be installed."
            )
        if int(d_model) < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}.")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        if int(max_len) < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}.")

        super().__init__()
        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        self.max_len = int(max_len)
        self.dropout = nn.Dropout(p=self.dropout_p)

        pe = self._build_pe(self.max_len, self.d_model)
        self.register_buffer("pe", pe, persistent=False)

    @staticmethod
    def _build_pe(
        length: int,
        d_model: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> Any:
        target_dtype = dtype if dtype is not None else torch.float32
        pe = torch.zeros(length, 1, d_model, device=device, dtype=torch.float32)
        position = torch.arange(0, length, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 0, 1::2] = torch.cos(position * div_term[: d_model // 2])
        return pe.to(dtype=target_dtype)

    def forward(self, x: Any) -> Any:
        seq_len = int(x.size(0))
        if seq_len > int(self.pe.size(0)):
            self.pe = self._build_pe(
                seq_len,
                self.d_model,
                device=x.device,
                dtype=x.dtype,
            )
            self.max_len = seq_len
        pe_slice = self.pe[:seq_len].to(device=x.device, dtype=x.dtype)
        return self.dropout(x + pe_slice)


class TransformerSequenceHead(_ModuleBase):
    """Pre-LN Transformer encoder sequence head with optional trailing BiGRU."""

    def __init__(
        self,
        input_dim: int = 512,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_bigru_after: bool = False,
        bigru_hidden_dim: int = 256,
        bigru_layers: int = 1,
        max_len: int = 512,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "TransformerSequenceHead requires PyTorch to be installed."
            )
        if int(input_dim) < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}.")

        validated = validate_transformer_config(
            {
                "d_model": d_model,
                "nhead": nhead,
                "num_layers": num_layers,
                "dim_feedforward": dim_feedforward,
                "dropout": dropout,
                "use_bigru_after": use_bigru_after,
                "bigru_hidden_dim": bigru_hidden_dim,
                "bigru_layers": bigru_layers,
            }
        )

        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = validated["d_model"]
        self.nhead = validated["nhead"]
        self.num_layers = validated["num_layers"]
        self.dim_feedforward = validated["dim_feedforward"]
        self.dropout_p = validated["dropout"]
        self.use_bigru_after = validated["use_bigru_after"]
        self.bigru_hidden_dim = validated["bigru_hidden_dim"]
        self.bigru_layers = validated["bigru_layers"]

        self.input_proj = nn.Linear(self.input_dim, self.d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            dropout=self.dropout_p,
            max_len=max_len,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout_p,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        encoder_kwargs: dict[str, Any] = {
            "num_layers": self.num_layers,
            "norm": nn.LayerNorm(self.d_model),
        }
        if "enable_nested_tensor" in inspect.signature(nn.TransformerEncoder.__init__).parameters:
            encoder_kwargs["enable_nested_tensor"] = False
        self.encoder = nn.TransformerEncoder(encoder_layer, **encoder_kwargs)

        if self.use_bigru_after:
            self.bigru = nn.GRU(
                input_size=self.d_model,
                hidden_size=self.bigru_hidden_dim,
                num_layers=self.bigru_layers,
                dropout=self.dropout_p if self.bigru_layers > 1 else 0.0,
                bidirectional=True,
                batch_first=False,
            )
            self.bigru_dropout = nn.Dropout(p=self.dropout_p)
            self.output_dim = self.bigru_hidden_dim * 2
        else:
            self.bigru = None
            self.bigru_dropout = None
            self.output_dim = self.d_model

    def forward(
        self,
        features: Any,
        input_lengths: Sequence[int] | np.ndarray | Any | None = None,
        src_key_padding_mask: Any | None = None,
    ) -> Any:
        if src_key_padding_mask is None and input_lengths is not None:
            if isinstance(input_lengths, torch.Tensor):
                lengths_tensor = input_lengths.to(device=features.device, dtype=torch.long)
            else:
                lengths_tensor = torch.as_tensor(
                    input_lengths,
                    dtype=torch.long,
                    device=features.device,
                )
            src_key_padding_mask = make_padding_mask_from_lengths(
                lengths_tensor,
                max_len=int(features.size(0)),
            )

        x = self.input_proj(features)
        x = self.pos_encoder(x)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        if self.bigru is not None:
            x, _ = self.bigru(x)
            x = self.bigru_dropout(x)
        return x


__all__ = [
    "DEFAULT_TRANSFORMER_CONFIG",
    "SinusoidalPositionalEncoding",
    "TORCH_AVAILABLE",
    "TransformerSequenceHead",
    "make_padding_mask_from_lengths",
    "validate_transformer_config",
]
