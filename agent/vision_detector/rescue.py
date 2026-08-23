"""Target-specific Vision presets validated on real R02 CCTV frames.

These presets are opt-in.  They do not replace the default lightweight or
precise presets, and camera selection remains the caller's responsibility.
"""

from __future__ import annotations

from agent.schemas import normalize_label

from .detector import InferencePreset


MUG_RESCUE_PRESET = InferencePreset(
    name="mug-rescue",
    prompts=("red mug",),
    confidence=0.25,
    image_size=1280,
    label_aliases=(("red mug", "mug"),),
)

# Targeted landmark pass: higher resolution than lightweight (416) so open-vocab
# can distinguish requested landmarks without re-running all DEFAULT_PROMPTS.
_LANDMARK_RESCUE_IMAGE_SIZE = 1280
# Targeted landmark recall 확보를 위해 mug rescue(0.25)보다 낮은 threshold 사용.
_LANDMARK_RESCUE_CONFIDENCE = 0.15


def landmark_rescue_preset(landmark: str) -> InferencePreset:
    """Build a one-prompt preset for ``parsed.landmark`` on the selected camera."""
    prompt = normalize_label(landmark)
    if not prompt:
        raise ValueError("landmark must not be empty")
    slug = prompt.replace(" ", "-")
    return InferencePreset(
        name=f"landmark-rescue-{slug}",
        prompts=(prompt,),
        confidence=_LANDMARK_RESCUE_CONFIDENCE,
        image_size=_LANDMARK_RESCUE_IMAGE_SIZE,
    )


__all__ = ["MUG_RESCUE_PRESET", "landmark_rescue_preset"]
