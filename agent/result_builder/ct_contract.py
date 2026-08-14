"""Single import surface for Coordinate Transformer types used by Result Builder.

Week 2 Integration reuses the existing CT public types as the Builder input
contract (no duplicated dataclasses). If the CT import path or packaging is
adjusted later, update this module only so Builder call sites stay stable.
"""

from agent.coordinate_transformer.types import (
    GroundingCoords,
    TransformFailure,
    TransformResult,
    WorldPoint,
)

__all__ = [
    "GroundingCoords",
    "TransformFailure",
    "TransformResult",
    "WorldPoint",
]
