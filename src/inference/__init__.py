"""Receipt text detection plug-ins and trained OCR inference wrappers."""

from src.inference.detector import (
    DetectedBox,
    EasyOCRTextDetector,
    PaddleOCRTextDetector,
    ProjectionTextDetector,
    TextDetector,
    create_text_detector,
    sort_boxes_reading_order,
)
from src.inference.recognizer import (
    ReceiptOCRPredictor,
    RecognizedLine,
    SUPPORTED_DECODE_STRATEGIES,
    TORCH_AVAILABLE,
)

__all__ = [
    "DetectedBox",
    "EasyOCRTextDetector",
    "PaddleOCRTextDetector",
    "ProjectionTextDetector",
    "ReceiptOCRPredictor",
    "RecognizedLine",
    "SUPPORTED_DECODE_STRATEGIES",
    "TORCH_AVAILABLE",
    "TextDetector",
    "create_text_detector",
    "sort_boxes_reading_order",
]
