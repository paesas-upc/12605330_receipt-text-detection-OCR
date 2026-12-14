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
    merge_recognized_lines_by_row,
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
    "merge_recognized_lines_by_row",
    "sort_boxes_reading_order",
]
