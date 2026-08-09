"""Internal data classes for the MARC 2026 Stage 1 & 2 pipeline.

Provides typed, structured representations for communication between modules:
    - CommandParser -> ParsedCommand
    - VisionDetector -> Detection (grouped in DetectionBatch)
    - TargetSelector -> SelectedTarget
    - CoordinateTransformer -> WorldPoint
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParsedCommand:
    """Structured representation of a natural language mission command."""
    target: str = "person"                  # Primary target type (person, tumbler, umbrella, etc.)
    landmark: Optional[str] = None          # Reference landmark object (bench, taxi, trash_can, etc.)
    relation: Optional[str] = None          # Spatial relation (near, beside, behind, front, left, right, on, above)
    situation: str = "normal"               # SAR category for human targets (accident, emergency, abnormal, normal)
    attributes: Dict[str, Any] = field(default_factory=dict)  # Additional properties (e.g., landmark_color)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedCommand":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def __getitem__(self, key: str) -> Any:
        # Backward compatibility for dictionary-style indexing in tests or existing code
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@dataclass
class Detection:
    """Single 2D bounding box and metadata from VisionDetector."""
    label: str                              # Object class label
    confidence: float                       # Confidence score (0.0 to 1.0)
    bbox: List[float]                       # [x_min, y_min, x_max, y_max] in pixels
    representative_pixel: Optional[List[float]] = None  # [pixel_x, pixel_y] representing ground contact point
    situation: Optional[str] = None         # Estimated condition for person (normal, emergency, accident, abnormal)
    near_landmark: Optional[str] = None     # Landmark detected directly adjacent to this detection
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@dataclass
class SelectedTarget:
    """The final chosen target output from TargetSelector."""
    detection: Detection                    # The underlying detection candidate
    representative_pixel: Tuple[float, float] # Final computed 2D pixel coordinate for 3D grounding
    selection_score: float                  # Total matching score calculated during selection
    match_reason: str = ""                  # Explanation of why this candidate was selected

    def to_dict(self) -> Dict[str, Any]:
        res = self.detection.to_dict()
        res["representative_pixel"] = list(self.representative_pixel)
        res["selection_score"] = self.selection_score
        res["match_reason"] = self.match_reason
        return res

    def __getattr__(self, name: str) -> Any:
        # Delegate attribute access directly to underlying detection for convenience
        try:
            return getattr(self.detection, name)
        except AttributeError:
            raise AttributeError(f"'SelectedTarget' and its underlying 'Detection' have no attribute '{name}'")

    def __getitem__(self, key: str) -> Any:
        # Enable dict-like lookup delegating to detection properties + score
        if key in ("representative_pixel", "selection_score", "match_reason", "detection"):
            return getattr(self, key)
        return getattr(self.detection, key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except AttributeError:
            return default


@dataclass
class WorldPoint:
    """3D coordinates converted from image space by CoordinateTransformer."""
    x: float
    y: float
    z: float
    frame_id: str = "map"

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z]
