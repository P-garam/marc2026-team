"""Vision-local result types and common-schema conversion helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping, Optional, Tuple

from agent.schemas import Detection as CommonDetection
from agent.schemas import DetectionBatch as CommonDetectionBatch


BBox = Tuple[float, float, float, float]
Pixel = Tuple[float, float]


def _finite_tuple(values: Iterable[float], length: int, field_name: str) -> tuple:
    converted = tuple(float(value) for value in values)
    if len(converted) != length:
        raise ValueError(f"{field_name} must contain {length} values")
    if not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{field_name} must contain only finite values")
    return converted


@dataclass(frozen=True)
class Detection:
    """One object detection in image pixel coordinates."""

    label: str
    confidence: float
    bbox: BBox
    representative_pixel: Optional[Pixel] = None
    prompt: Optional[str] = None
    mask_rle: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        label = self.label.strip()
        if not label:
            raise ValueError("label must not be empty")

        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a finite value from 0 to 1")

        bbox = _finite_tuple(self.bbox, 4, "bbox")
        x1, y1, x2, y2 = bbox
        if x2 < x1 or y2 < y1:
            raise ValueError("bbox must satisfy x1 <= x2 and y1 <= y2")

        representative = self.representative_pixel
        if representative is not None:
            representative = _finite_tuple(
                representative, 2, "representative_pixel"
            )

        object.__setattr__(self, "label", label)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "bbox", bbox)
        object.__setattr__(self, "representative_pixel", representative)

    @property
    def score(self) -> float:
        """Compatibility alias used by the earlier benchmark output."""

        return self.confidence

    @property
    def bbox_xyxy(self) -> BBox:
        """Compatibility alias used by the earlier benchmark output."""

        return self.bbox

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "representative_pixel": (
                None
                if self.representative_pixel is None
                else list(self.representative_pixel)
            ),
        }
        if self.prompt is not None:
            payload["prompt"] = self.prompt
        if self.mask_rle is not None:
            payload["mask_rle"] = dict(self.mask_rle)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Detection":
        return cls(
            label=payload["label"],
            confidence=payload.get("confidence", payload.get("score")),
            bbox=payload.get("bbox", payload.get("bbox_xyxy")),
            representative_pixel=payload.get("representative_pixel"),
            prompt=payload.get("prompt"),
            mask_rle=payload.get("mask_rle"),
        )

    def to_common(self, camera_id: str) -> CommonDetection:
        """Convert to the v0.1 pipeline contract.

        Optional per-detection details are preserved in common ``attributes``.
        """

        attributes: dict[str, Any] = {}
        if self.prompt is not None:
            attributes["prompt"] = self.prompt
        if self.mask_rle is not None:
            attributes["mask_rle"] = dict(self.mask_rle)

        return CommonDetection(
            label=self.label,
            confidence=self.confidence,
            bbox=self.bbox,
            representative_pixel=self.representative_pixel,
            camera_id=camera_id,
            near_landmark=None,
            situation=None,
            attributes=attributes,
        )


@dataclass(frozen=True)
class DetectionBatch:
    """Detections and image metadata returned by one inference call."""

    source_id: str
    image_width: int
    image_height: int
    detections: Tuple[Detection, ...] = field(default_factory=tuple)
    model_name: Optional[str] = None
    inference_ms: Optional[float] = None
    timestamp_sec: Optional[float] = None

    def __post_init__(self) -> None:
        source_id = self.source_id.strip()
        if not source_id:
            raise ValueError("source_id must not be empty")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")

        detections = tuple(self.detections)
        if not all(isinstance(item, Detection) for item in detections):
            raise TypeError("detections must contain Detection instances")

        if self.inference_ms is not None:
            inference_ms = float(self.inference_ms)
            if not math.isfinite(inference_ms) or inference_ms < 0:
                raise ValueError("inference_ms must be finite and non-negative")
            object.__setattr__(self, "inference_ms", inference_ms)

        if self.timestamp_sec is not None:
            timestamp_sec = float(self.timestamp_sec)
            if not math.isfinite(timestamp_sec):
                raise ValueError("timestamp_sec must be finite")
            object.__setattr__(self, "timestamp_sec", timestamp_sec)

        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "detections", detections)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_id": self.source_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "detections": [item.to_dict() for item in self.detections],
        }
        if self.model_name is not None:
            payload["model_name"] = self.model_name
        if self.inference_ms is not None:
            payload["inference_ms"] = self.inference_ms
        if self.timestamp_sec is not None:
            payload["timestamp_sec"] = self.timestamp_sec
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DetectionBatch":
        return cls(
            source_id=payload["source_id"],
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            detections=tuple(
                Detection.from_dict(item) for item in payload.get("detections", ())
            ),
            model_name=payload.get("model_name"),
            inference_ms=payload.get("inference_ms"),
            timestamp_sec=payload.get("timestamp_sec"),
        )

    def best(self, label: Optional[str] = None) -> Optional[Detection]:
        candidates = (
            item for item in self.detections if label is None or item.label == label
        )
        return max(candidates, key=lambda item: item.confidence, default=None)

    def to_common(self) -> CommonDetectionBatch:
        """Map ``source_id`` to ``camera_id`` and drop local-only metadata."""

        return CommonDetectionBatch(
            camera_id=self.source_id,
            image_width=self.image_width,
            image_height=self.image_height,
            detections=tuple(
                detection.to_common(self.source_id) for detection in self.detections
            ),
        )
