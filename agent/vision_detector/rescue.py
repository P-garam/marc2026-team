"""Target-specific Vision presets validated on real R02 CCTV frames.

These presets are opt-in.  They do not replace the default lightweight or
precise presets, and camera selection remains the caller's responsibility.
"""

from __future__ import annotations

from .detector import InferencePreset


MUG_RESCUE_PRESET = InferencePreset(
    name="mug-rescue",
    prompts=("red mug",),
    confidence=0.25,
    image_size=1280,
    label_aliases=(("red mug", "mug"),),
)


__all__ = ["MUG_RESCUE_PRESET"]
