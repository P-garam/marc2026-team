"""Stored-image and CCTV-frame object detection for the Stage 1 pipeline."""

from agent.schemas import Detection, DetectionBatch

from .detector import (
    DEFAULT_LIGHTWEIGHT_PRESET,
    DEFAULT_MODEL_PATH,
    DEFAULT_PRECISE_PRESET,
    DEFAULT_PROMPTS,
    InferencePreset,
    VisionInferenceTiming,
    YOLOEVisionDetector,
)
from .image_adapter import RGBFrame, ROSImageAdapter
from .rescue import (
    MUG_RESCUE_PRESET,
    MUG_RESCUE_PRESET_R01,
    ROIRescuePreset,
    SUNBLOCK_ROI_RESCUE_PRESET,
    landmark_rescue_preset,
    target_rescue_preset,
    target_roi_rescue_preset,
)
from .scene_attributes import (
    MOBILECLIP2_S0_SHA256,
    OpenClipSceneEncoder,
    SceneAttributeProducer,
    SceneAttributeResult,
    merge_scene_attributes,
    scene_attributes_enabled,
    usable_region_hint,
)
from .tiling import RegionSearchConfig, TiledInferenceConfig
from .evaluation import (
    CameraLatencySummary,
    DetectionEvaluationReport,
    DetectionMetrics,
    GroundTruthBatch,
    GroundTruthDetection,
    LatencyInput,
    LatencyReport,
    bbox_iou,
    evaluate_detections,
    measure_latency,
)
from .types import Detection as VisionDetection
from .types import DetectionBatch as VisionDetectionBatch

__all__ = [
    "DEFAULT_LIGHTWEIGHT_PRESET",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_PRECISE_PRESET",
    "DEFAULT_PROMPTS",
    "CameraLatencySummary",
    "Detection",
    "DetectionBatch",
    "DetectionEvaluationReport",
    "DetectionMetrics",
    "GroundTruthBatch",
    "GroundTruthDetection",
    "InferencePreset",
    "VisionInferenceTiming",
    "LatencyInput",
    "LatencyReport",
    "MUG_RESCUE_PRESET",
    "MUG_RESCUE_PRESET_R01",
    "ROIRescuePreset",
    "SUNBLOCK_ROI_RESCUE_PRESET",
    "landmark_rescue_preset",
    "target_rescue_preset",
    "target_roi_rescue_preset",
    "RGBFrame",
    "ROSImageAdapter",
    "MOBILECLIP2_S0_SHA256",
    "OpenClipSceneEncoder",
    "RegionSearchConfig",
    "SceneAttributeProducer",
    "SceneAttributeResult",
    "TiledInferenceConfig",
    "VisionDetection",
    "VisionDetectionBatch",
    "YOLOEVisionDetector",
    "bbox_iou",
    "evaluate_detections",
    "measure_latency",
    "merge_scene_attributes",
    "scene_attributes_enabled",
    "usable_region_hint",
]
