"""Stored-image object detection for the Stage 1 pipeline."""

from .types import Detection, DetectionBatch
from .detector import DEFAULT_MODEL_PATH, DEFAULT_PROMPTS, YOLOEVisionDetector

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DEFAULT_PROMPTS",
    "Detection",
    "DetectionBatch",
    "YOLOEVisionDetector",
]
