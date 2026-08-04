"""Shared Stage 1 data contracts used between pipeline modules."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


BBox = Tuple[float, float, float, float]
Pixel = Tuple[float, float]


def _finite_tuple(
    values: Iterable[float], length: int, field_name: str
) -> tuple[float, ...]:
    converted = tuple(float(value) for value in values)
    if len(converted) != length:
        raise ValueError(f"{field_name} must contain {length} values")
    if not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{field_name} must contain only finite values")
    return converted


def _optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


@dataclass(frozen=True)
class ParsedCommand:
    """Normalized command parser output."""

    raw_command: str
    target: str
    landmark: Optional[str] = None
    relation: Optional[str] = None
    situation: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.raw_command.strip():
            raise ValueError("raw_command must not be empty")
        target = self.target.strip()
        if not target:
            raise ValueError("target must not be empty")

        object.__setattr__(self, "target", target)
        object.__setattr__(self, "landmark", _optional_text(self.landmark))
        object.__setattr__(self, "relation", _optional_text(self.relation))
        object.__setattr__(self, "situation", _optional_text(self.situation))
        object.__setattr__(self, "attributes", dict(self.attributes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_command": self.raw_command,
            "target": self.target,
            "landmark": self.landmark,
            "relation": self.relation,
            "situation": self.situation,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParsedCommand":
        return cls(
            raw_command=payload["raw_command"],
            target=payload["target"],
            landmark=payload.get("landmark"),
            relation=payload.get("relation"),
            situation=payload.get("situation"),
            attributes=dict(payload.get("attributes", {})),
        )


@dataclass(frozen=True)
class Detection:
    """One detector result in image pixel coordinates."""

    label: str
    confidence: float
    bbox: BBox
    camera_id: str
    representative_pixel: Optional[Pixel] = None
    near_landmark: Optional[str] = None
    situation: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        label = self.label.strip()
        if not label:
            raise ValueError("label must not be empty")

        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a finite value from 0 to 1")

        bbox_values = _finite_tuple(self.bbox, 4, "bbox")
        bbox: BBox = (
            bbox_values[0],
            bbox_values[1],
            bbox_values[2],
            bbox_values[3],
        )
        x1, y1, x2, y2 = bbox
        if x2 < x1 or y2 < y1:
            raise ValueError("bbox must satisfy x1 <= x2 and y1 <= y2")

        representative_values = (
            ((x1 + x2) / 2.0, y2)
            if self.representative_pixel is None
            else _finite_tuple(self.representative_pixel, 2, "representative_pixel")
        )
        representative: Pixel = (
            representative_values[0],
            representative_values[1],
        )

        camera_id = self.camera_id.strip()
        if not camera_id:
            raise ValueError("camera_id must not be empty")

        object.__setattr__(self, "label", label)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "bbox", bbox)
        object.__setattr__(self, "representative_pixel", representative)
        object.__setattr__(self, "camera_id", camera_id)
        object.__setattr__(self, "near_landmark", _optional_text(self.near_landmark))
        object.__setattr__(self, "situation", _optional_text(self.situation))
        object.__setattr__(self, "attributes", dict(self.attributes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "representative_pixel": list(self.representative_pixel),
            "camera_id": self.camera_id,
            "near_landmark": self.near_landmark,
            "situation": self.situation,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Detection":
        return cls(
            label=payload["label"],
            confidence=payload["confidence"],
            bbox=payload["bbox"],
            representative_pixel=payload.get("representative_pixel"),
            camera_id=payload["camera_id"],
            near_landmark=payload.get("near_landmark"),
            situation=payload.get("situation"),
            attributes=dict(payload.get("attributes", {})),
        )


@dataclass(frozen=True)
class DetectionBatch:
    """Common Vision Detector output passed to downstream modules."""

    camera_id: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    detections: Sequence[Detection] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        camera_id = self.camera_id.strip()
        if not camera_id:
            raise ValueError("camera_id must not be empty")

        image_width = self._validated_dimension(self.image_width, "image_width")
        image_height = self._validated_dimension(self.image_height, "image_height")
        detections = tuple(self.detections)
        if not all(isinstance(item, Detection) for item in detections):
            raise TypeError("detections must contain common Detection instances")
        if any(item.camera_id != camera_id for item in detections):
            raise ValueError(
                "every detection camera_id must match DetectionBatch.camera_id"
            )

        object.__setattr__(self, "camera_id", camera_id)
        object.__setattr__(self, "image_width", image_width)
        object.__setattr__(self, "image_height", image_height)
        object.__setattr__(self, "detections", detections)

    @staticmethod
    def _validated_dimension(value: Optional[int], field_name: str) -> Optional[int]:
        if value is None:
            return None
        converted = int(value)
        if converted <= 0:
            raise ValueError(f"{field_name} must be positive when provided")
        return converted

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "detections": [item.to_dict() for item in self.detections],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DetectionBatch":
        return cls(
            camera_id=payload["camera_id"],
            image_width=payload.get("image_width"),
            image_height=payload.get("image_height"),
            detections=tuple(
                Detection.from_dict(item) for item in payload.get("detections", ())
            ),
        )

    def best(self, label: Optional[str] = None) -> Optional[Detection]:
        """Return the highest-confidence detection, optionally for one label."""

        candidates = (
            item for item in self.detections if label is None or item.label == label
        )
        return max(candidates, key=lambda item: item.confidence, default=None)


@dataclass(frozen=True)
class SelectedTarget:
    """Target Selector output retaining its source detection."""

    detection: Detection
    representative_pixel: Pixel
    selection_score: float
    match_reason: str
    landmark: Optional[str] = None
    relation: Optional[str] = None
    situation: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.detection, Detection):
            raise TypeError("detection must be a common Detection instance")

        representative_values = _finite_tuple(
            self.representative_pixel, 2, "representative_pixel"
        )
        representative: Pixel = (
            representative_values[0],
            representative_values[1],
        )
        selection_score = float(self.selection_score)
        if not math.isfinite(selection_score):
            raise ValueError("selection_score must be finite")
        match_reason = self.match_reason.strip()
        if not match_reason:
            raise ValueError("match_reason must not be empty")

        object.__setattr__(self, "representative_pixel", representative)
        object.__setattr__(self, "selection_score", selection_score)
        object.__setattr__(self, "match_reason", match_reason)
        object.__setattr__(self, "landmark", _optional_text(self.landmark))
        object.__setattr__(self, "relation", _optional_text(self.relation))
        object.__setattr__(self, "situation", _optional_text(self.situation))

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection": self.detection.to_dict(),
            "representative_pixel": list(self.representative_pixel),
            "selection_score": self.selection_score,
            "match_reason": self.match_reason,
            "landmark": self.landmark,
            "relation": self.relation,
            "situation": self.situation,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SelectedTarget":
        return cls(
            detection=Detection.from_dict(payload["detection"]),
            representative_pixel=payload["representative_pixel"],
            selection_score=payload["selection_score"],
            match_reason=payload["match_reason"],
            landmark=payload.get("landmark"),
            relation=payload.get("relation"),
            situation=payload.get("situation"),
        )


__all__ = [
    "BBox",
    "Detection",
    "DetectionBatch",
    "ParsedCommand",
    "Pixel",
    "SelectedTarget",
]
