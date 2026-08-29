"""Generic grid-tiled I3B specialist rescue (default OFF).

Uses the runtime's existing ``YOLOEVisionDetector`` specialist instance via
``detect_local_with_preset`` — no second model load and no changes to the
closed-set checkpoint head.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from agent.schemas import Detection, DetectionBatch, normalize_label
from agent.vision_detector.detector import InferencePreset
from agent.vision_detector.evaluation import bbox_iou
from agent.vision_detector.image_adapter import RGBFrame
from agent.vision_detector.tiling import deduplicate_detections, offset_detection
from agent.vision_detector.types import Detection as VisionDetection

if TYPE_CHECKING:
    from agent.vision_detector.detector import YOLOEVisionDetector

LOGGER = logging.getLogger(__name__)

_FLAG_ENV = "MARC_TILED_RESCUE_R01"
_COLS_ENV = "MARC_TILED_RESCUE_COLS"
_ROWS_ENV = "MARC_TILED_RESCUE_ROWS"
_OVERLAP_ENV = "MARC_TILED_RESCUE_OVERLAP"
_IMAGE_SIZE_ENV = "MARC_TILED_RESCUE_IMAGE_SIZE"
_CANDIDATE_MIN_CONF_ENV = "MARC_TILED_RESCUE_CANDIDATE_MIN_CONF"
_STRONG_TILE_CONF_ENV = "MARC_TILED_RESCUE_STRONG_TILE_CONF"
_FULL_SUPPORT_CONF_ENV = "MARC_TILED_RESCUE_FULL_SUPPORT_CONF"
_CROSS_SCALE_IOU_ENV = "MARC_TILED_RESCUE_CROSS_SCALE_IOU"
_NMS_IOU_ENV = "MARC_TILED_RESCUE_NMS_IOU"
_MAX_CALLS_ENV = "MARC_TILED_RESCUE_MAX_CALLS"


def tiled_rescue_enabled(raw: Optional[str] = None) -> bool:
    if raw is None:
        raw = os.environ.get(_FLAG_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(raw: Optional[str], default: float, env_name: str) -> float:
    if raw is None:
        raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        LOGGER.warning("%s=%r invalid; falling back to %s", env_name, raw, default)
        return default


def _parse_int(raw: Optional[str], default: int, env_name: str) -> int:
    if raw is None:
        raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        LOGGER.warning("%s=%r invalid; falling back to %d", env_name, raw, default)
        return default
    if value <= 0:
        LOGGER.warning("%s=%r <=0; falling back to %d", env_name, raw, default)
        return default
    return value


@dataclass(frozen=True)
class TiledRescueConfig:
    cols: int = 3
    rows: int = 2
    overlap_ratio: float = 0.20
    image_size: int = 1280
    candidate_min_conf: float = 0.001
    strong_tile_conf: float = 0.15
    full_support_conf: float = 0.05
    cross_scale_iou: float = 0.50
    nms_iou: float = 0.50
    max_calls: int = 1

    @classmethod
    def from_env(cls) -> "TiledRescueConfig":
        return cls(
            cols=_parse_int(None, 3, _COLS_ENV),
            rows=_parse_int(None, 2, _ROWS_ENV),
            overlap_ratio=_parse_float(None, 0.20, _OVERLAP_ENV),
            image_size=_parse_int(None, 1280, _IMAGE_SIZE_ENV),
            candidate_min_conf=_parse_float(None, 0.001, _CANDIDATE_MIN_CONF_ENV),
            strong_tile_conf=_parse_float(None, 0.15, _STRONG_TILE_CONF_ENV),
            full_support_conf=_parse_float(None, 0.05, _FULL_SUPPORT_CONF_ENV),
            cross_scale_iou=_parse_float(None, 0.50, _CROSS_SCALE_IOU_ENV),
            nms_iou=_parse_float(None, 0.50, _NMS_IOU_ENV),
            max_calls=_parse_int(None, 1, _MAX_CALLS_ENV),
        )


def _linspace_int(start: int, stop: int, count: int) -> tuple[int, ...]:
    """Integer tile origins equivalent to ``numpy.linspace`` with rounding."""

    if count <= 0:
        raise ValueError("count must be positive")
    if count == 1:
        return (int(round(start)),)
    return tuple(
        int(round(start + index * (stop - start) / (count - 1)))
        for index in range(count)
    )


def generate_grid_tile_bounds(
    width: int,
    height: int,
    cols: int,
    rows: int,
    overlap_ratio: float,
) -> tuple[tuple[int, int, int, int], ...]:
    """Split one frame into a cols x rows grid matching diagnostic geometry."""

    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if cols <= 0 or rows <= 0:
        raise ValueError("cols and rows must be positive")
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError("overlap_ratio must satisfy 0 <= value < 1")

    base_w = math.ceil(width / cols)
    base_h = math.ceil(height / rows)
    tile_w = min(width, math.ceil(base_w * (1 + overlap_ratio)))
    tile_h = min(height, math.ceil(base_h * (1 + overlap_ratio)))
    xs = _linspace_int(0, width - tile_w, cols)
    ys = _linspace_int(0, height - tile_h, rows)
    return tuple(
        (x, y, x + tile_w, y + tile_h)
        for y in ys
        for x in xs
    )


def make_tiled_rescue_preset(
    detector: "YOLOEVisionDetector",
    config: TiledRescueConfig,
) -> InferencePreset:
    """Low-confidence preset derived from the specialist detector's base preset."""

    base = detector.precise_preset
    return InferencePreset(
        name="tiled_rescue_low_conf",
        prompts=base.prompts,
        confidence=config.candidate_min_conf,
        image_size=config.image_size,
        label_aliases=base.label_aliases,
    )


def _empty_batch(frame: RGBFrame) -> DetectionBatch:
    return DetectionBatch(
        camera_id=frame.camera_id,
        image_width=frame.width,
        image_height=frame.height,
        detections=(),
    )


def _canonical_label(preset: InferencePreset, label: str) -> str:
    return normalize_label(preset.canonical_label(label))


def _full_support_detections(
    batch: DetectionBatch,
    desired: str,
    preset: InferencePreset,
) -> list[Detection]:
    return [
        det
        for det in batch.detections
        if _canonical_label(preset, det.label) == desired
    ]


def admit_tile_candidate(
    detection: Detection,
    full_support_batch: DetectionBatch,
    desired: str,
    config: TiledRescueConfig,
    *,
    preset: InferencePreset,
) -> bool:
    """Vision-level preliminary gate before relation/selector evaluation."""

    if _canonical_label(preset, detection.label) != desired:
        return False
    if detection.confidence >= config.strong_tile_conf:
        return True
    for support in _full_support_detections(full_support_batch, desired, preset):
        if support.confidence < config.full_support_conf:
            continue
        if bbox_iou(detection.bbox, support.bbox) >= config.cross_scale_iou:
            return True
    return False


def _run_full_support_inference(
    detector: "YOLOEVisionDetector",
    frame: RGBFrame,
    preset: InferencePreset,
) -> DetectionBatch:
    """Low-confidence full-frame I3B pass used for cross-scale weak admission."""

    try:
        return detector.detect_local_with_preset(frame, preset).to_common()
    except Exception as exc:
        LOGGER.warning(
            "tiled rescue full-frame I3B support failed camera_id=%s reason=%s",
            frame.camera_id,
            exc,
        )
        return _empty_batch(frame)


def run_tiled_rescue(
    detector: "YOLOEVisionDetector",
    frame: RGBFrame,
    target: str,
    config: TiledRescueConfig,
) -> DetectionBatch:
    """Run bounded grid-tiled inference and return admitted target detections."""

    desired = normalize_label(target)
    if not desired:
        return _empty_batch(frame)

    preset = make_tiled_rescue_preset(detector, config)
    full_support_batch = _run_full_support_inference(detector, frame, preset)

    tile_bounds = generate_grid_tile_bounds(
        frame.width,
        frame.height,
        config.cols,
        config.rows,
        config.overlap_ratio,
    )
    rgb = frame.to_ndarray()
    merged: list[Detection] = []
    try:
        for x1, y1, x2, y2 in tile_bounds:
            tile_rgb = rgb[y1:y2, x1:x2, :].copy()
            tile_frame = RGBFrame(
                camera_id=frame.camera_id,
                width=x2 - x1,
                height=y2 - y1,
                data=tile_rgb.tobytes(),
                timestamp_sec=frame.timestamp_sec,
            )
            tile_local = detector.detect_local_with_preset(tile_frame, preset)
            for vision_det in tile_local.detections:
                if _canonical_label(preset, vision_det.label) != desired:
                    continue
                offset_det = offset_detection(vision_det, x1, y1)
                offset_bbox = offset_det.bbox
                cross_iou = max(
                    (
                        bbox_iou(offset_bbox, support.bbox)
                        for support in _full_support_detections(
                            full_support_batch, desired, preset
                        )
                    ),
                    default=0.0,
                )
                support_conf = max(
                    (
                        support.confidence
                        for support in _full_support_detections(
                            full_support_batch, desired, preset
                        )
                        if bbox_iou(offset_bbox, support.bbox) >= config.cross_scale_iou
                    ),
                    default=0.0,
                )
                candidate = offset_det.to_common(frame.camera_id)
                candidate = Detection(
                    label=candidate.label,
                    confidence=candidate.confidence,
                    bbox=candidate.bbox,
                    camera_id=candidate.camera_id,
                    representative_pixel=candidate.representative_pixel,
                    near_landmark=candidate.near_landmark,
                    situation=candidate.situation,
                    attributes={
                        **dict(candidate.attributes),
                        "rescue_source": "tiled_rescue",
                        "tile_bounds": (x1, y1, x2, y2),
                        "cross_scale_iou": cross_iou,
                        "supporting_full_conf": support_conf,
                    },
                )
                if admit_tile_candidate(
                    candidate,
                    full_support_batch,
                    desired,
                    config,
                    preset=preset,
                ):
                    merged.append(candidate)
    except Exception as exc:
        LOGGER.warning(
            "tiled rescue tile inference failed camera_id=%s target=%s reason=%s",
            frame.camera_id,
            desired,
            exc,
        )
        return _empty_batch(frame)

    vision_dets = tuple(
        VisionDetection(
            label=det.label,
            confidence=det.confidence,
            bbox=det.bbox,
            representative_pixel=det.representative_pixel,
        )
        for det in merged
    )
    deduped = deduplicate_detections(vision_dets, config.nms_iou)
    attrs_by_bbox = {tuple(det.bbox): dict(det.attributes) for det in merged}
    return DetectionBatch(
        camera_id=frame.camera_id,
        image_width=frame.width,
        image_height=frame.height,
        detections=tuple(
            Detection(
                label=det.label,
                confidence=det.confidence,
                bbox=det.bbox,
                camera_id=frame.camera_id,
                representative_pixel=det.representative_pixel,
                attributes=attrs_by_bbox.get(
                    tuple(det.bbox),
                    {"rescue_source": "tiled_rescue"},
                ),
            )
            for det in deduped
        ),
    )


__all__ = [
    "TiledRescueConfig",
    "admit_tile_candidate",
    "generate_grid_tile_bounds",
    "make_tiled_rescue_preset",
    "run_tiled_rescue",
    "tiled_rescue_enabled",
]
