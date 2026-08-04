"""Stored-image object detection for the Stage 1 pipeline."""

from agent.schemas import Detection, DetectionBatch

from .detector import DEFAULT_MODEL_PATH, DEFAULT_PROMPTS, YOLOEVisionDetector
from .types import Detection as VisionDetection
from .types import DetectionBatch as VisionDetectionBatch

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DEFAULT_PROMPTS",
    "Detection",
    "DetectionBatch",
    "VisionDetection",
    "VisionDetectionBatch",
    "YOLOEVisionDetector",
]
