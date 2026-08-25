"""Common data types exchanged between the team's Stage 1 modules (v0.1).

These are internal types only. `marc_sdk.types.GroundingResult` remains the
official submission type and is not duplicated here; `result_builder` is the
single place that maps these types onto it.

Scope of v0.1 (agreed in issue #7): the four types below, together with the
module connection rules in `docs/interfaces.md`. The coordinate-transform types
(`CameraParameters`, `WorldPoint`) and every coordinate-computation algorithm
are deferred to v0.2 and must not be inferred from this module.

Pixel convention: `bbox` and all pixel coordinates are expressed in the source
CCTV frame's coordinate system. A module that infers on a resized image must
convert back before handing values over. The frame size is whatever the runtime
`CameraInfo` reports, so no fixed resolution is assumed anywhere in this module.

Field order follows issue #7 except where Python's dataclass rule forces fields
without defaults to come first. The field names, types, and nullability are
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple


def normalize_label(label: Optional[str]) -> str:
    """Normalize object labels for matching between Parser and Vision."""
    if not label:
        return ""
    label = label.lower().strip()
    label = label.replace("_", " ")
    
    synonyms = {
        "pencil case": "pencilcase",
        "sunscreen bottle": "sunblock",
        "small white bottle": "sunblock",
        "red mug": "mug",
        "small red mug": "mug",
        # Vision DEFAULT_PROMPTS use "fire hydrant"; Parser landmark key is "hydrant".
        "fire hydrant": "hydrant",
    }
    return synonyms.get(label, label)


BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)
Pixel = Tuple[float, float]  # (x, y)


@dataclass
class ParsedCommand:
    """Command Parser output: one mission command broken into its parts."""

    raw_command: str
    target: str
    landmark: Optional[str] = None
    relation: Optional[str] = None
    situation: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Detection:
    """One detected object, person, or landmark within a single CCTV frame."""

    label: str
    confidence: float
    bbox: BBox
    camera_id: str
    representative_pixel: Optional[Pixel] = None
    near_landmark: Optional[str] = None
    situation: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionBatch:
    """Vision Detector output: all detections from one CCTV frame.

    Carries the camera metadata that downstream modules need in order to relate
    pixel coordinates back to the camera that produced them.
    """

    camera_id: str
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    detections: Sequence[Detection] = field(default_factory=list)
    scene_attributes: Dict[str, float] = field(default_factory=dict)


@dataclass
class SelectedTarget:
    """Target Selector output: the chosen target and its reference landmark.

    `landmark_detection` is None when the command carries no landmark.
    """

    detection: Detection
    representative_pixel: Pixel
    selection_score: float
    landmark_detection: Optional[Detection] = None
    match_reason: str = ""
    landmark: Optional[str] = None
    relation: Optional[str] = None
    situation: Optional[str] = None
