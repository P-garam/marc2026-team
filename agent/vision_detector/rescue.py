"""Target-specific Vision presets validated on real R02 CCTV frames.

These presets are opt-in.  They do not replace the default lightweight or
precise presets, and camera selection remains the caller's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import TYPE_CHECKING, Optional

from agent.schemas import normalize_label

from .detector import InferencePreset

if TYPE_CHECKING:
    from .detector import YOLOEVisionDetector


MUG_RESCUE_PRESET = InferencePreset(
    name="mug-rescue",
    prompts=("red mug",),
    confidence=0.25,
    image_size=1280,
    label_aliases=(("red mug", "mug"),),
)

# Experiment-only targeted rescue for canonical mug (MARC_MUG_RESCUE_R01=1).
# Not applied to lightweight, precise, or other targets.
MUG_RESCUE_PRESET_R01 = InferencePreset(
    name="mug-rescue-r01",
    prompts=("small red mug",),
    confidence=0.20,
    image_size=1280,
    label_aliases=(("small red mug", "mug"),),
)

_MUG_RESCUE_R01_ENV = "MARC_MUG_RESCUE_R01"

_TARGET_RESCUE_IMAGE_SIZE = 1280
_TARGET_RESCUE_CONFIDENCE = 0.25


def _mug_rescue_r01_enabled() -> bool:
    raw = os.environ.get(_MUG_RESCUE_R01_ENV, "")
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def target_rescue_preset(target: str) -> InferencePreset:
    """Build a one-prompt preset for ``parsed.target`` targeted rescue."""
    canonical = normalize_label(target)
    if not canonical:
        raise ValueError("target must not be empty")
    if canonical == "mug":
        if _mug_rescue_r01_enabled():
            return MUG_RESCUE_PRESET_R01
        return MUG_RESCUE_PRESET
    slug = canonical.replace(" ", "-")
    return InferencePreset(
        name=f"target-rescue-{slug}",
        prompts=(canonical,),
        confidence=_TARGET_RESCUE_CONFIDENCE,
        image_size=_TARGET_RESCUE_IMAGE_SIZE,
    )


@dataclass(frozen=True)
class ROIRescuePreset:
    """Vision-owned inference and crop settings for validated ROI rescue."""

    inference_preset: InferencePreset
    padding_ratio: float

    def __post_init__(self) -> None:
        padding_ratio = float(self.padding_ratio)
        if not math.isfinite(padding_ratio) or padding_ratio < 0.0:
            raise ValueError("ROI rescue padding_ratio must be finite and non-negative")
        object.__setattr__(self, "padding_ratio", padding_ratio)


SUNBLOCK_ROI_RESCUE_PRESET = ROIRescuePreset(
    inference_preset=InferencePreset(
        name="sunblock-roi-rescue",
        prompts=("white sunscreen bottle", "green drink bottle"),
        confidence=0.10,
        image_size=1600,
        label_aliases=(("white sunscreen bottle", "sunblock"),),
    ),
    padding_ratio=0.10,
)

_TARGET_ROI_RESCUE_PRESETS = {
    "sunblock": SUNBLOCK_ROI_RESCUE_PRESET,
}


def target_roi_rescue_preset(target: str) -> Optional[ROIRescuePreset]:
    """Return a validated target-specific ROI preset, if one is registered."""
    canonical = normalize_label(target)
    if not canonical:
        raise ValueError("target must not be empty")
    return _TARGET_ROI_RESCUE_PRESETS.get(canonical)


# Targeted landmark pass: higher resolution than lightweight (416) so open-vocab
# can distinguish requested landmarks without re-running all DEFAULT_PROMPTS.
_LANDMARK_RESCUE_IMAGE_SIZE = 1280
# Targeted landmark recall 확보를 위해 mug rescue(0.25)보다 낮은 threshold 사용.
_LANDMARK_RESCUE_CONFIDENCE = 0.15


def stage1_prewarm_prompt_catalog() -> tuple[InferencePreset, ...]:
    """Minimal YOLOE prompt tuples to warm before MARC registration.

    Six unique tuples cover lightweight DEFAULT seeding plus rescue paths whose
    prompt strings differ from DEFAULT_PROMPTS. Single-prompt rescues that reuse
    DEFAULT text (tumbler, umbrella, common landmarks) are omitted.
    """
    from .detector import DEFAULT_LIGHTWEIGHT_PRESET

    return (
        DEFAULT_LIGHTWEIGHT_PRESET,
        MUG_RESCUE_PRESET_R01,
        target_rescue_preset("sunblock"),
        target_rescue_preset("pencilcase"),
        SUNBLOCK_ROI_RESCUE_PRESET.inference_preset,
        landmark_rescue_preset("fire hydrant"),
    )


def prewarm_stage1_yoloe_prompts(
    detector: Optional["YOLOEVisionDetector"] = None,
) -> "YOLOEVisionDetector":
    """Load YOLOE (if needed) and warm the Stage 1 production prompt catalog.

    Does not require ROS, CCTV frames, or an active MARC session. Never raises —
    failures are logged and the detector is returned for reuse when possible.
    """
    from time import perf_counter

    from .detector import LOGGER, YOLOEVisionDetector

    det = detector or YOLOEVisionDetector()
    presets = stage1_prewarm_prompt_catalog()
    started = perf_counter()
    try:
        results = det.prewarm_prompt_embeddings(presets)
    except Exception as exc:
        LOGGER.warning(
            "stage1 yoloe prewarm failed: %s",
            exc,
            exc_info=True,
        )
        return det

    elapsed_ms = (perf_counter() - started) * 1000.0
    misses = sum(
        1
        for item in results
        if item.embedding_cache_source == "miss" and item.error is None
    )
    hits = sum(
        1
        for item in results
        if item.embedding_cache_hit and item.error is None
    )
    failures = sum(1 for item in results if item.error)
    LOGGER.info(
        "stage1 yoloe prewarm finished catalog_presets=%d unique_prompt_sets=%d "
        "cache_hits=%d cache_misses=%d failures=%d total_ms=%.1f",
        len(presets),
        len(results),
        hits,
        misses,
        failures,
        elapsed_ms,
    )
    return det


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


__all__ = [
    "MUG_RESCUE_PRESET",
    "MUG_RESCUE_PRESET_R01",
    "ROIRescuePreset",
    "SUNBLOCK_ROI_RESCUE_PRESET",
    "landmark_rescue_preset",
    "prewarm_stage1_yoloe_prompts",
    "stage1_prewarm_prompt_catalog",
    "target_rescue_preset",
    "target_roi_rescue_preset",
]
