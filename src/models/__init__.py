"""OCR model architectures (ResNet-18 backbone, BiGRU/Transformer heads, CTC)."""

from src.models.backbone import (
    BACKBONE_OUT_CHANNELS,
    BACKBONE_WIDTH_DOWNSAMPLE,
    ResNet18OCRBackbone,
    TORCHVISION_AVAILABLE,
    TORCH_AVAILABLE,
    compute_backbone_output_width,
    compute_backbone_output_widths,
)
from src.models.crnn import (
    BiGRUSequenceHead,
    OCRModel,
    SUPPORTED_BACKBONES,
    SUPPORTED_SEQUENCE_HEADS,
    build_model_from_config,
    count_parameters,
    validate_model_config,
)
from src.models.transfer import (
    adapt_ocr_model_for_expanded_vocab,
    build_exact_receipt_splits,
    expand_vocab_and_build_mapping,
)
from src.models.transformer import (
    SinusoidalPositionalEncoding,
    TransformerSequenceHead,
    make_padding_mask_from_lengths,
    validate_transformer_config,
)

__all__ = [
    "BACKBONE_OUT_CHANNELS",
    "BACKBONE_WIDTH_DOWNSAMPLE",
    "BiGRUSequenceHead",
    "OCRModel",
    "ResNet18OCRBackbone",
    "SUPPORTED_BACKBONES",
    "SUPPORTED_SEQUENCE_HEADS",
    "SinusoidalPositionalEncoding",
    "TORCHVISION_AVAILABLE",
    "TORCH_AVAILABLE",
    "TransformerSequenceHead",
    "adapt_ocr_model_for_expanded_vocab",
    "build_exact_receipt_splits",
    "build_model_from_config",
    "compute_backbone_output_width",
    "compute_backbone_output_widths",
    "count_parameters",
    "expand_vocab_and_build_mapping",
    "make_padding_mask_from_lengths",
    "validate_model_config",
    "validate_transformer_config",
]
