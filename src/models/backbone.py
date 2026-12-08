"""ResNet-18 OCR visual backbone and pure-Python output-width math.

The backbone adapts torchvision's ResNet-18 for horizontal text strips of height 48:
- ``conv1`` (stride 2x2) and ``maxpool`` (stride 2x2) downsample both height and
  width by a factor of 4 (e.g. ``48 x 384 -> 12 x 96``).
- ``layer2``, ``layer3``, and ``layer4`` have their first block strides adjusted
  from ``(2, 2)`` to ``(2, 1)``, compressing height (``12 -> 6 -> 3 -> 2``) while
  preserving the horizontal sequence resolution (``W // 4``).
- An ``AdaptiveAvgPool2d((1, None))`` collapses the remaining vertical dimension
  to ``1``, yielding a ``(B, 512, W_out)`` feature sequence.

Pure-Python width helpers and ``TORCH_AVAILABLE`` are always importable even in
lightweight environments without PyTorch/torchvision installed.
"""

from __future__ import annotations

from typing import Any, Sequence, overload

import numpy as np

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import torchvision.models as tv_models

    TORCHVISION_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    tv_models = None  # type: ignore[assignment]
    TORCHVISION_AVAILABLE = False

_ModuleBase = nn.Module if TORCH_AVAILABLE else object

BACKBONE_OUT_CHANNELS = 512
BACKBONE_WIDTH_DOWNSAMPLE = 4


def _conv2d_out_dim(size: int, kernel_size: int, stride: int, padding: int) -> int:
    """Exact PyTorch Conv2d / MaxPool2d output spatial dimension formula."""
    return (size + 2 * padding - kernel_size) // stride + 1


def compute_backbone_output_width(
    image_width: int,
    *,
    downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE,
    max_output_width: int | None = None,
) -> int:
    """Compute the ResNet-18 OCR backbone sequence length ``T`` for a single width.

    Mirrors ``conv1`` (k=7, s=2, p=3) followed by ``maxpool`` (k=3, s=2, p=1) when
    ``downsample_factor == 4`` (equivalent to ``(image_width + 3) // 4``).

    Args:
        image_width: Valid (unpadded) input image width in pixels (must be >= 1).
        downsample_factor: Total horizontal downsampling factor (default: 4).
        max_output_width: Optional upper bound (e.g. actual tensor width ``T``)
            to clamp the result into ``[1, max_output_width]``.

    Returns:
        Positive integer sequence length ``T``.
    """
    width = int(image_width)
    if width < 1:
        raise ValueError(f"image_width must be >= 1, got {width}.")
    if downsample_factor < 1:
        raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor}.")

    if downsample_factor == 4:
        # Exact ResNet-18 stem: conv1 (k=7, s=2, p=3) -> maxpool (k=3, s=2, p=1).
        # layer1..layer4 all have horizontal stride 1 with padding preserving width.
        w1 = _conv2d_out_dim(width, kernel_size=7, stride=2, padding=3)
        out = _conv2d_out_dim(w1, kernel_size=3, stride=2, padding=1)
    else:
        out = (width + downsample_factor - 1) // downsample_factor

    out = max(1, out)
    if max_output_width is not None:
        if max_output_width < 1:
            raise ValueError(f"max_output_width must be >= 1, got {max_output_width}.")
        out = min(out, int(max_output_width))
    return out


@overload
def compute_backbone_output_widths(
    image_widths: Sequence[int],
    *,
    downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE,
    max_output_width: int | None = None,
) -> list[int]: ...


@overload
def compute_backbone_output_widths(
    image_widths: np.ndarray,
    *,
    downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE,
    max_output_width: int | None = None,
) -> np.ndarray: ...


@overload
def compute_backbone_output_widths(
    image_widths: Any,
    *,
    downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE,
    max_output_width: int | None = None,
) -> Any: ...


def compute_backbone_output_widths(
    image_widths: Sequence[int] | np.ndarray | Any,
    *,
    downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE,
    max_output_width: int | None = None,
) -> list[int] | np.ndarray | Any:
    """Map per-sample input image widths to CTC backbone sequence lengths.

    Preserves the container type of ``image_widths``:
    - ``torch.Tensor`` -> ``torch.Tensor`` (``dtype=torch.long``, same device)
    - ``np.ndarray`` -> ``np.ndarray`` (``dtype=np.int64``)
    - Python sequence (``list``, ``tuple``, ...) -> ``list[int]``

    Args:
        image_widths: 1D collection of valid image widths (pixels).
        downsample_factor: Horizontal downsampling factor (default: 4).
        max_output_width: Optional upper bound (e.g. ``log_probs.shape[0]``) so
            returned CTC ``input_lengths`` never exceed ``T``.

    Returns:
        Sequence lengths of the same length and container type as ``image_widths``.
    """
    is_torch_tensor = TORCH_AVAILABLE and isinstance(image_widths, torch.Tensor)
    is_numpy = isinstance(image_widths, np.ndarray)

    if is_torch_tensor:
        raw_values = [int(v) for v in image_widths.detach().cpu().reshape(-1).tolist()]
    elif is_numpy:
        raw_values = [int(v) for v in image_widths.reshape(-1).tolist()]
    else:
        raw_values = [int(v) for v in image_widths]

    computed = [
        compute_backbone_output_width(
            w,
            downsample_factor=downsample_factor,
            max_output_width=max_output_width,
        )
        for w in raw_values
    ]

    if is_torch_tensor:
        return torch.tensor(
            computed,
            dtype=torch.long,
            device=image_widths.device,
        ).reshape(image_widths.shape)
    if is_numpy:
        return np.asarray(computed, dtype=np.int64).reshape(image_widths.shape)
    return computed


class ResNet18OCRBackbone(_ModuleBase):
    """Pretrained ResNet-18 visual backbone with OCR-adjusted horizontal strides.

    Expects input tensors of shape ``(B, in_channels, H, W)`` (typically ``H=48``)
    and returns feature maps of shape ``(B, 512, W_out)`` where ``W_out`` matches
    :func:`compute_backbone_output_width` (``(W + 3) // 4``, i.e. ``W // 4`` for
    widths divisible by 4).
    """

    out_channels: int = BACKBONE_OUT_CHANNELS
    width_downsample_factor: int = BACKBONE_WIDTH_DOWNSAMPLE

    def __init__(
        self,
        *,
        pretrained: bool = True,
        in_channels: int = 3,
    ) -> None:
        if not TORCH_AVAILABLE or not TORCHVISION_AVAILABLE:
            raise ImportError(
                "ResNet18OCRBackbone requires both PyTorch and torchvision to be installed."
            )
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")

        super().__init__()
        self.pretrained = bool(pretrained)
        self.in_channels = int(in_channels)

        if hasattr(tv_models, "ResNet18_Weights"):
            weights = tv_models.ResNet18_Weights.DEFAULT if self.pretrained else None
            resnet = tv_models.resnet18(weights=weights)
        else:  # pragma: no cover - legacy torchvision fallback
            resnet = tv_models.resnet18(pretrained=self.pretrained)

        if self.in_channels != 3:
            old_conv = resnet.conv1
            new_conv = nn.Conv2d(
                self.in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            if self.pretrained:
                with torch.no_grad():
                    if self.in_channels == 1:
                        new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
                    else:
                        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                        new_conv.weight.copy_(mean_w.repeat(1, self.in_channels, 1, 1))
            resnet.conv1 = new_conv

        # Preserve W // 4 horizontal resolution while collapsing height 48 -> 2 -> 1.
        # layer2, layer3, and layer4 each start with a stride-(2, 2) BasicBlock;
        # changing those strides to (2, 1) keeps pretrained 3x3/1x1 weights intact.
        for layer in (resnet.layer2, resnet.layer3, resnet.layer4):
            first_block = layer[0]
            first_block.conv1.stride = (2, 1)
            if first_block.downsample is not None and len(first_block.downsample) > 0:
                first_block.downsample[0].stride = (2, 1)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))

    def output_widths(
        self,
        image_widths: Sequence[int] | np.ndarray | Any,
        *,
        max_output_width: int | None = None,
    ) -> list[int] | np.ndarray | Any:
        """Compute CTC sequence lengths matching this backbone's horizontal stride."""
        return compute_backbone_output_widths(
            image_widths,
            downsample_factor=self.width_downsample_factor,
            max_output_width=max_output_width,
        )

    def forward(self, x: Any) -> Any:
        """Extract horizontal visual feature sequence of shape ``(B, 512, W_out)``."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.height_pool(x)  # (B, 512, 1, W_out)
        return x.squeeze(2)  # (B, 512, W_out)


__all__ = [
    "BACKBONE_OUT_CHANNELS",
    "BACKBONE_WIDTH_DOWNSAMPLE",
    "ResNet18OCRBackbone",
    "TORCHVISION_AVAILABLE",
    "TORCH_AVAILABLE",
    "compute_backbone_output_width",
    "compute_backbone_output_widths",
]
