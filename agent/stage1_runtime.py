"""Stage 1 runtime orchestration for MARC R02.

Wires real Mission → Parser → CCTV Vision → Selector → CT → Builder.

ROS / YOLO / MARCClient are injected at construction time so unit tests can
exercise the same control flow with fixtures.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from marc_sdk.types import GroundingResult, Mission

from agent.command_parser.parser import CommandParser
from agent.coordinate_transformer import (
    CameraIntrinsics,
    CameraPoseProvider,
    intrinsics_from_camera_info,
    make_runtime_pose_provider,
    transform_selected_target,
)
from agent.result_builder import ResultBuildError, build_grounding_result
from agent.schemas import (
    Detection,
    DetectionBatch,
    ParsedCommand,
    SelectedTarget,
    normalize_label,
)
from agent.target_selector.selector import CameraSelection, TargetSelector
from agent.vision_detector import (
    RGBFrame,
    ROSImageAdapter,
    SceneAttributeProducer,
    YOLOEVisionDetector,
    landmark_rescue_preset,
    merge_scene_attributes,
    scene_attributes_enabled,
    target_rescue_preset,
    target_roi_rescue_preset,
    usable_region_hint,
)
from agent.vision_detector.rescue import ROIRescuePreset
from agent.vision_detector.scene_attributes import SceneAttributeResult
from agent.vision_detector.tiled_rescue import (
    TiledRescueConfig,
    run_tiled_rescue,
    tiled_rescue_enabled,
)

logger = logging.getLogger(__name__)

# Upper bound on landmark-ROI inference calls during camera recovery (not target-specific).
_MAX_TARGET_ROI_LANDMARK_SOURCES = 8
_CAMERA_TOP_K_ENV = "MARC_CAMERA_TOP_K"
_SPECIALIST_RESCUE_ENV = "MARC_SPECIALIST_RESCUE_I3B"
_SPECIALIST_MODEL_PATH_ENV = "MARC_SPECIALIST_MODEL_PATH"
_SPECIALIST_TARGETS = (
    "tumbler",
    "pencilcase",
    "umbrella",
    "mug",
    "sunblock",
)
_SPECIALIST_CONFIDENCE = 0.10
_SPECIALIST_IMAGE_SIZE = 1280


def specialist_rescue_enabled(raw: Optional[str] = None) -> bool:
    """Return whether the opt-in I3B selected-camera rescue is enabled."""

    if raw is None:
        raw = os.environ.get(_SPECIALIST_RESCUE_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}

_RELATION_EVIDENCE_GUARD_ENV = "MARC_RELATION_EVIDENCE_GUARD_R01"
_LANDMARK_SUPPLEMENT_MAX_ENV = "MARC_CAMERA_LANDMARK_SUPPLEMENT_MAX"
_SPECIALIST_RESCUE_MAX_CALLS_ENV = "MARC_SPECIALIST_RESCUE_MAX_CALLS_R01"


def parse_camera_top_k(raw: Optional[str] = None) -> int:
    """Parse ``MARC_CAMERA_TOP_K``; invalid / empty / <=0 → safe default 1."""
    if raw is None:
        raw = os.environ.get(_CAMERA_TOP_K_ENV)
    if raw is None:
        return 1
    text = str(raw).strip()
    if not text:
        logger.warning("%s empty; falling back to 1", _CAMERA_TOP_K_ENV)
        return 1
    try:
        value = int(text)
    except ValueError:
        logger.warning("%s=%r invalid; falling back to 1", _CAMERA_TOP_K_ENV, raw)
        return 1
    if value <= 0:
        logger.warning("%s=%r <=0; falling back to 1", _CAMERA_TOP_K_ENV, raw)
        return 1
    return value


def relation_evidence_guard_enabled(raw: Optional[str] = None) -> bool:
    """Opt-in guard for relation-consistent delayed-commit winners (default off)."""
    if raw is None:
        raw = os.environ.get(_RELATION_EVIDENCE_GUARD_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def parse_landmark_supplement_max(raw: Optional[str] = None) -> int:
    """Max extra shortlist cameras with landmark-only LW evidence (guard on only)."""
    if raw is None:
        raw = os.environ.get(_LANDMARK_SUPPLEMENT_MAX_ENV)
    if raw is None:
        return 1
    text = str(raw).strip()
    if not text:
        return 1
    try:
        value = int(text)
    except ValueError:
        logger.warning("%s=%r invalid; falling back to 1", _LANDMARK_SUPPLEMENT_MAX_ENV, raw)
        return 1
    if value <= 0:
        return 0
    return value


def parse_specialist_rescue_max_calls(raw: Optional[str] = None) -> int:
    """Mission-wide specialist inference cap.

    Guard OFF preserves production semantics: exactly one attempt per mission.
    Guard ON allows bounded multi-camera evaluation (default 2).
    """
    if not relation_evidence_guard_enabled():
        return 1
    if raw is None:
        raw = os.environ.get(_SPECIALIST_RESCUE_MAX_CALLS_ENV)
    if raw is None:
        return 2
    text = str(raw).strip()
    if not text:
        return 2
    try:
        value = int(text)
    except ValueError:
        logger.warning(
            "%s=%r invalid; falling back to 2",
            _SPECIALIST_RESCUE_MAX_CALLS_ENV,
            raw,
        )
        return 2
    if value <= 0:
        logger.warning(
            "%s=%r <=0; falling back to 2",
            _SPECIALIST_RESCUE_MAX_CALLS_ENV,
            raw,
        )
        return 2
    return value


@dataclass
class Stage1Timings:
    """Wall-clock milliseconds for each Stage 1 step."""

    parser_ms: float = 0.0
    lightweight_ms: float = 0.0
    select_camera_ms: float = 0.0
    mug_fresh_frame_ms: float = 0.0
    refreshed_lightweight_ms: float = 0.0
    mug_camera_rescue_ms: float = 0.0
    target_camera_rescue_ms: float = 0.0
    target_roi_rescue_ms: float = 0.0
    specialist_rescue_ms: float = 0.0
    tiled_rescue_ms: float = 0.0
    precise_ms: float = 0.0
    select_target_ms: float = 0.0
    scene_attributes_ms: float = 0.0
    delayed_commit_ms: float = 0.0
    ct_ms: float = 0.0
    builder_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class Stage1RunTrace:
    """Diagnostic snapshot for one Stage 1 mission (safe to log; no secrets)."""

    command: str
    round: Optional[int] = None
    total_rounds: Optional[int] = None
    parsed_target: Optional[str] = None
    parsed_landmark: Optional[str] = None
    parsed_relation: Optional[str] = None
    lightweight_camera_count: int = 0
    selected_camera_id: Optional[str] = None
    camera_top_k: int = 1
    scene_attributes_enabled: bool = False
    scene_region_hint: Optional[str] = None
    scene_camera_count: int = 0
    delayed_commit_evaluated: int = 0
    delayed_commit_successes: int = 0
    relation_evidence_guard_enabled: bool = False
    landmark_shortlist_supplement: int = 0
    precise_detection_count: int = 0
    selected_target_label: Optional[str] = None
    selected_landmark_label: Optional[str] = None
    representative_pixel: Optional[tuple] = None
    target_source: Optional[str] = None
    anchor_source: Optional[str] = None
    target_is_fallback: Optional[bool] = None
    anchor_is_fallback: Optional[bool] = None
    target_coord: Optional[List[float]] = None
    anchor_coord: Optional[List[float]] = None
    mug_camera_rescue_calls: int = 0
    used_mug_camera_rescue: bool = False
    mug_fresh_frame_calls: int = 0
    mug_refreshed_lightweight_calls: int = 0
    used_refreshed_lightweight: bool = False
    mug_rescue_calls: int = 0
    used_mug_rescue: bool = False
    target_camera_rescue_calls: int = 0
    used_target_camera_rescue: bool = False
    target_roi_rescue_calls: int = 0
    used_target_roi_rescue: bool = False
    target_roi_landmark_rescue_calls: int = 0
    target_roi_hit_camera_count: int = 0
    target_rescue_calls: int = 0
    used_target_rescue: bool = False
    specialist_rescue_calls: int = 0
    used_specialist_rescue: bool = False
    tiled_rescue_calls: int = 0
    used_tiled_rescue: bool = False
    used_preserved_camera_target: bool = False
    preserved_camera_target_count: int = 0
    landmark_rescue_calls: int = 0
    used_landmark_rescue: bool = False
    timings: Stage1Timings = field(default_factory=Stage1Timings)
    failure: Optional[str] = None
    result: Optional[GroundingResult] = None


@dataclass
class _CameraEvalOutcome:
    """One shortlisted-camera evaluation (visible-target path only)."""

    camera_selection: CameraSelection
    preliminary_rank: int
    selected: Optional[SelectedTarget]
    precise_batch: Optional[DetectionBatch]
    soft_failure: Optional[str] = None


FrameProvider = Callable[[Any], Sequence[RGBFrame]]
PreciseFrameProvider = Callable[[Any, str], RGBFrame]
IntrinsicsProvider = Callable[[Any, str], CameraIntrinsics]
LightweightVisionFn = Callable[[Sequence[RGBFrame]], Sequence[DetectionBatch]]
PreciseVisionFn = Callable[[RGBFrame], DetectionBatch]
MugRescueVisionFn = Callable[[RGBFrame], DetectionBatch]
MugCameraRescueVisionFn = Callable[[Sequence[RGBFrame]], Sequence[DetectionBatch]]
LandmarkRescueVisionFn = Callable[[RGBFrame], DetectionBatch]
TargetRescueVisionFn = Callable[[RGBFrame], DetectionBatch]
SpecialistRescueVisionFn = Callable[[RGBFrame], DetectionBatch]
TargetCameraRescueVisionFn = Callable[[Sequence[RGBFrame]], Sequence[DetectionBatch]]
TargetRoiRescueVisionFn = Callable[[RGBFrame, Sequence[float]], DetectionBatch]
SceneProducerFn = Callable[[Sequence[RGBFrame], str], SceneAttributeResult]


def _detection_detail(batch: DetectionBatch) -> list[tuple[str, str, float]]:
    """Concise (canonical, raw, confidence) tuples for smoke logs."""
    return [
        (normalize_label(det.label), det.label, round(float(det.confidence), 3))
        for det in batch.detections
    ]


def collect_cctv_frames(client: Any) -> List[RGBFrame]:
    """Convert latest MARCClient CCTV images into ``RGBFrame`` inputs (one-shot)."""
    camera_ids = list(client.list_cctv() or [])
    frames: List[RGBFrame] = []
    missing: List[str] = []
    for camera_id in camera_ids:
        message = client.get_cctv_image(camera_id)
        if message is None:
            missing.append(camera_id)
            continue
        frames.append(ROSImageAdapter.from_message(message, camera_id))
    if missing:
        logger.warning("CCTV images missing for cameras=%s", missing)
    if not frames:
        raise ResultBuildError(
            "no CCTV RGB frames available from MARCClient",
            which="cctv",
        )
    return frames


def wait_for_cctv_frames(
    client: Any,
    timeout_s: float = 8.0,
    poll_interval_s: float = 0.1,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> List[RGBFrame]:
    """Wait briefly for CCTV discovery and first Image callbacks.

    ``marc_sdk`` pre-subscribes from READY-phase ``ground_height`` topics on a
    2.0s steady-clock timer, then caches frames after the first Image message.
    Default timeout (8s) covers late Isaac first-frame publication after stream
    activation; returns as soon as every discovered camera has a frame.

    On timeout, preserves ``collect_cctv_frames`` semantics: return whatever
    frames are already available, or raise ``ResultBuildError(which="cctv")``
    when none are ready.
    """
    if timeout_s < 0.0:
        raise ValueError("timeout_s must be non-negative")
    if poll_interval_s <= 0.0:
        raise ValueError("poll_interval_s must be positive")

    started = monotonic()
    logger.info(
        "CCTV warm-up: waiting up to %.1fs for discovered cameras and first frames",
        timeout_s,
    )

    while True:
        elapsed = monotonic() - started
        camera_ids = list(client.list_cctv() or [])
        if camera_ids:
            frames: List[RGBFrame] = []
            missing: List[str] = []
            for camera_id in camera_ids:
                message = client.get_cctv_image(camera_id)
                if message is None:
                    missing.append(camera_id)
                    continue
                frames.append(ROSImageAdapter.from_message(message, camera_id))
            if frames and not missing:
                waited_ms = (monotonic() - started) * 1000.0
                logger.info(
                    "CCTV warm-up ready cameras=%d waited_ms=%.1f",
                    len(frames),
                    waited_ms,
                )
                return frames

        if elapsed >= timeout_s:
            break
        remaining = timeout_s - elapsed
        sleep(min(poll_interval_s, remaining))

    camera_ids = list(client.list_cctv() or [])
    available: List[str] = []
    missing: List[str] = []
    for camera_id in camera_ids:
        if client.get_cctv_image(camera_id) is None:
            missing.append(camera_id)
        else:
            available.append(camera_id)
    logger.warning(
        "CCTV warm-up timeout after %.1fs available=%s missing=%s",
        timeout_s,
        available,
        missing,
    )
    # One-shot collection: partial frames OK; zero frames → same cctv error.
    return collect_cctv_frames(client)


def fetch_precise_frame(client: Any, camera_id: str) -> RGBFrame:
    message = client.get_cctv_image(camera_id)
    if message is None:
        raise ResultBuildError(
            f"precise CCTV image unavailable for camera_id={camera_id!r}",
            which="cctv",
        )
    return ROSImageAdapter.from_message(message, camera_id)


def fetch_intrinsics(client: Any, camera_id: str) -> CameraIntrinsics:
    info = client.get_cctv_info(camera_id)
    if info is None:
        raise ResultBuildError(
            f"CameraInfo unavailable for camera_id={camera_id!r}",
            which="intrinsics",
        )
    return intrinsics_from_camera_info(info)


class Stage1RuntimePipeline:
    """End-to-end Stage 1 pipeline used by the participant runtime."""

    def __init__(
        self,
        *,
        detector: Optional[YOLOEVisionDetector] = None,
        pose_provider: Optional[CameraPoseProvider] = None,
        frame_provider: Optional[FrameProvider] = None,
        precise_frame_provider: Optional[PreciseFrameProvider] = None,
        intrinsics_provider: Optional[IntrinsicsProvider] = None,
        lightweight_vision: Optional[LightweightVisionFn] = None,
        precise_vision: Optional[PreciseVisionFn] = None,
        mug_rescue_vision: Optional[MugRescueVisionFn] = None,
        mug_camera_rescue_vision: Optional[MugCameraRescueVisionFn] = None,
        landmark_rescue_vision: Optional[LandmarkRescueVisionFn] = None,
        target_rescue_vision: Optional[TargetRescueVisionFn] = None,
        specialist_rescue_vision: Optional[SpecialistRescueVisionFn] = None,
        target_camera_rescue_vision: Optional[TargetCameraRescueVisionFn] = None,
        target_roi_rescue_vision: Optional[TargetRoiRescueVisionFn] = None,
        scene_producer: Optional[SceneAttributeProducer | SceneProducerFn] = None,
    ) -> None:
        self._detector = detector
        self._pose_provider = pose_provider
        # Production default waits for SDK CCTV discovery / first Image cache.
        # Explicit frame_provider injection (tests) bypasses warm-up entirely.
        self._frame_provider = frame_provider or wait_for_cctv_frames
        self._precise_frame_provider = precise_frame_provider or fetch_precise_frame
        self._intrinsics_provider = intrinsics_provider or fetch_intrinsics
        self._lightweight_vision = lightweight_vision
        self._precise_vision = precise_vision
        self._mug_rescue_vision = mug_rescue_vision
        self._mug_camera_rescue_vision = mug_camera_rescue_vision
        self._landmark_rescue_vision = landmark_rescue_vision
        self._target_rescue_vision = target_rescue_vision
        self._specialist_rescue_vision = specialist_rescue_vision
        self._specialist_detector: Optional[YOLOEVisionDetector] = None
        self._target_camera_rescue_vision = target_camera_rescue_vision
        self._target_roi_rescue_vision = target_roi_rescue_vision
        self._scene_producer = scene_producer
        self._cached_tiled_rescue_config: Optional[TiledRescueConfig] = None
        self.last_trace: Optional[Stage1RunTrace] = None

    @staticmethod
    def _sync_mug_trace_aliases(trace: Stage1RunTrace, parsed: ParsedCommand) -> None:
        """Keep legacy mug trace fields aligned when the requested target is mug."""
        if normalize_label(parsed.target) != "mug":
            return
        trace.mug_camera_rescue_calls = trace.target_camera_rescue_calls
        trace.used_mug_camera_rescue = trace.used_target_camera_rescue
        trace.mug_rescue_calls = trace.target_rescue_calls
        trace.used_mug_rescue = trace.used_target_rescue
        trace.timings.mug_camera_rescue_ms = trace.timings.target_camera_rescue_ms

    @classmethod
    def from_connected_client(
        cls,
        client: Any,
        *,
        detector: Optional[YOLOEVisionDetector] = None,
    ) -> "Stage1RuntimePipeline":
        """Build a pipeline after ``MARCClient.connect()`` (node must exist)."""
        node = getattr(client, "node", None)
        if node is None:
            raise ResultBuildError(
                "MARCClient.node is unavailable; call connect() first",
                which="runtime",
            )
        provider = make_runtime_pose_provider(node=node, client=client)
        return cls(
            detector=detector or YOLOEVisionDetector(),
            pose_provider=provider,
        )


    def _region_hint_from_parsed(self, parsed: ParsedCommand) -> Optional[str]:
        attributes = parsed.attributes or {}
        return usable_region_hint(
            None if attributes.get("area") is None else str(attributes.get("area"))
        )

    def _run_scene_producer(
        self, frames: Sequence[RGBFrame], region_hint: str
    ) -> SceneAttributeResult:
        producer = self._scene_producer
        if producer is None:
            producer = SceneAttributeProducer()
            self._scene_producer = producer
        if isinstance(producer, SceneAttributeProducer):
            return producer.score_frames(frames, region_hint)
        return producer(frames, region_hint)

    def _apply_scene_attributes(
        self,
        parsed: ParsedCommand,
        frames: Sequence[RGBFrame],
        batches: Sequence[DetectionBatch],
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> list[DetectionBatch]:
        """Fill DetectionBatch.scene_attributes when the opt-in flag is on.

        Failures are non-fatal: empty attributes and continue with YOLOE path.
        """
        enabled = scene_attributes_enabled()
        trace.scene_attributes_enabled = enabled
        hint = self._region_hint_from_parsed(parsed)
        trace.scene_region_hint = hint
        if not enabled or hint is None:
            return [
                DetectionBatch(
                    camera_id=batch.camera_id,
                    image_width=batch.image_width,
                    image_height=batch.image_height,
                    detections=batch.detections,
                    scene_attributes={},
                )
                for batch in batches
            ]

        try:
            t0 = time.perf_counter()
            result = self._run_scene_producer(frames, hint)
            elapsed = (time.perf_counter() - t0) * 1000.0
            timings.scene_attributes_ms += elapsed
            attrs = result.attributes_by_camera()
            merged = merge_scene_attributes(batches, attrs)
            trace.scene_camera_count = len(result.scores)
            for row in result.scores:
                logger.info(
                    "[SceneAttributes] region_hint=%s camera_id=%s "
                    "raw_similarity=%.6f normalized_score=%.6f "
                    "(diagnostic_not_probability) rank=%d latency_ms=%.1f",
                    result.region_hint,
                    row.camera_id,
                    row.raw_similarity,
                    row.normalized_score,
                    row.rank,
                    row.latency_ms,
                )
            top1 = result.scores[0] if result.scores else None
            top2 = result.scores[1] if len(result.scores) > 1 else None
            margin = (
                None
                if top1 is None or top2 is None
                else top1.raw_similarity - top2.raw_similarity
            )
            logger.info(
                "[SceneSummary] region_hint=%s camera_count=%d "
                "top1_camera=%s top1_raw=%s top2_camera=%s margin=%s "
                "total_latency_ms=%.1f "
                "normalized_is_not_probability=1",
                result.region_hint,
                len(result.scores),
                None if top1 is None else top1.camera_id,
                None if top1 is None else round(top1.raw_similarity, 6),
                None if top2 is None else top2.camera_id,
                None if margin is None else round(margin, 6),
                result.total_latency_ms,
            )
            return merged
        except Exception as exc:
            logger.warning(
                "scene attributes producer failed region_hint=%s reason=%s; "
                "continuing without scene evidence",
                hint,
                exc,
                exc_info=True,
            )
            return [
                DetectionBatch(
                    camera_id=batch.camera_id,
                    image_width=batch.image_width,
                    image_height=batch.image_height,
                    detections=batch.detections,
                    scene_attributes={},
                )
                for batch in batches
            ]

    def _ensure_detector(self) -> YOLOEVisionDetector:
        if self._detector is None:
            self._detector = YOLOEVisionDetector()
        return self._detector

    def _run_lightweight(self, frames: Sequence[RGBFrame]) -> Sequence[DetectionBatch]:
        if self._lightweight_vision is not None:
            return self._lightweight_vision(frames)
        detector = self._ensure_detector()
        return detector.detect_many(frames, mode="lightweight")

    def _run_precise(self, frame: RGBFrame) -> DetectionBatch:
        if self._precise_vision is not None:
            return self._precise_vision(frame)
        detector = self._ensure_detector()
        return detector.detect_precise(frame)

    def _run_target_rescue(self, frame: RGBFrame, target: str) -> DetectionBatch:
        """Run opt-in targeted preset for ``parsed.target`` on one precise frame."""
        if self._target_rescue_vision is not None:
            return self._target_rescue_vision(frame)
        if self._mug_rescue_vision is not None:
            return self._mug_rescue_vision(frame)
        preset = target_rescue_preset(target)
        detector = self._ensure_detector()
        return detector.detect_local_with_preset(frame, preset).to_common()

    def _ensure_specialist_detector(self) -> YOLOEVisionDetector:
        """Lazily load the closed-set checkpoint without replacing its class head."""

        if self._specialist_detector is not None:
            return self._specialist_detector
        raw_path = str(os.environ.get(_SPECIALIST_MODEL_PATH_ENV, "")).strip()
        if not raw_path:
            raise RuntimeError(
                f"{_SPECIALIST_MODEL_PATH_ENV} must name the offline I3B checkpoint"
            )
        model_path = Path(raw_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"specialist checkpoint not found: {model_path}"
            )
        self._specialist_detector = YOLOEVisionDetector(
            model_path=model_path,
            prompts=_SPECIALIST_TARGETS,
            confidence=_SPECIALIST_CONFIDENCE,
            image_size=_SPECIALIST_IMAGE_SIZE,
            install_prompts=False,
        )
        return self._specialist_detector

    def _run_specialist_rescue(self, frame: RGBFrame) -> DetectionBatch:
        """Run the frozen five-class checkpoint on one selected-camera frame."""

        if self._specialist_rescue_vision is not None:
            return self._specialist_rescue_vision(frame)
        return self._ensure_specialist_detector().detect_precise(frame)

    def _run_mug_rescue(self, frame: RGBFrame) -> DetectionBatch:
        """Backward-compatible alias for mug targeted rescue."""
        return self._run_target_rescue(frame, "mug")

    def _run_target_camera_rescue(
        self, frames: Sequence[RGBFrame], target: str
    ) -> Sequence[DetectionBatch]:
        """Run targeted preset once across the given CCTV frame subset."""
        if self._target_camera_rescue_vision is not None:
            return self._target_camera_rescue_vision(frames)
        if self._mug_camera_rescue_vision is not None:
            return self._mug_camera_rescue_vision(frames)
        if self._target_rescue_vision is not None:
            return [self._target_rescue_vision(frame) for frame in frames]
        if self._mug_rescue_vision is not None:
            return [self._mug_rescue_vision(frame) for frame in frames]
        preset = target_rescue_preset(target)
        detector = self._ensure_detector()
        return [
            detector.detect_local_with_preset(frame, preset).to_common()
            for frame in frames
        ]

    def _run_mug_camera_rescue(
        self, frames: Sequence[RGBFrame]
    ) -> Sequence[DetectionBatch]:
        """Backward-compatible alias for mug camera-selection rescue."""
        return self._run_target_camera_rescue(frames, "mug")

    def _run_landmark_rescue(self, frame: RGBFrame, landmark: str) -> DetectionBatch:
        """Run opt-in landmark preset on one already-selected precise frame."""
        if self._landmark_rescue_vision is not None:
            return self._landmark_rescue_vision(frame)
        preset = landmark_rescue_preset(landmark)
        detector = self._ensure_detector()
        return detector.detect_local_with_preset(frame, preset).to_common()

    @staticmethod
    def _landmark_candidate_camera_ids(
        parsed: Any,
        batches: Sequence[DetectionBatch],
    ) -> List[str]:
        """Cameras whose refreshed Lightweight saw the parsed landmark (order preserved)."""
        landmark_raw = getattr(parsed, "landmark", None)
        landmark = normalize_label(landmark_raw) if landmark_raw else ""
        if not landmark or landmark == "unknown":
            return []
        candidates: List[str] = []
        for batch in batches:
            for det in batch.detections:
                if normalize_label(det.label) == landmark:
                    candidates.append(batch.camera_id)
                    break
        return candidates

    @staticmethod
    def _canonical_landmark_detections(
        parsed: ParsedCommand,
        batches: Sequence[DetectionBatch],
    ) -> List[tuple[str, Detection]]:
        """Return ``(camera_id, detection)`` pairs for the parsed canonical landmark."""
        landmark_raw = parsed.landmark
        if not landmark_raw:
            return []
        desired = normalize_label(landmark_raw)
        if not desired or desired == "unknown":
            return []
        found: List[tuple[str, Detection]] = []
        for batch in sorted(batches, key=lambda item: item.camera_id):
            matches = [
                det
                for det in batch.detections
                if normalize_label(det.label) == desired
            ]
            for det in sorted(matches, key=lambda item: -item.confidence):
                found.append((batch.camera_id, det))
        return found

    @staticmethod
    def _bounded_landmark_roi_sources(
        sources: Sequence[tuple[str, Detection]],
    ) -> List[tuple[str, Detection]]:
        """Deterministic, capped landmark bbox list for ROI inference."""
        ordered = sorted(
            sources,
            key=lambda item: (item[0], -item[1].confidence),
        )
        return list(ordered[:_MAX_TARGET_ROI_LANDMARK_SOURCES])

    def _run_target_roi_rescue(
        self,
        frame: RGBFrame,
        landmark_det: Detection,
        roi_config: ROIRescuePreset,
    ) -> DetectionBatch:
        if self._target_roi_rescue_vision is not None:
            return self._target_roi_rescue_vision(frame, landmark_det.bbox)
        detector = self._ensure_detector()
        return detector.detect_region(
            frame=frame,
            roi_bbox=landmark_det.bbox,
            preset=roi_config.inference_preset,
            padding_ratio=roi_config.padding_ratio,
        )

    def _discover_landmarks_for_roi(
        self,
        parsed: ParsedCommand,
        frames: Sequence[RGBFrame],
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> List[tuple[str, Detection]]:
        """Best-effort canonical landmark discovery for camera-stage ROI rescue."""
        landmark_raw = parsed.landmark
        if not landmark_raw:
            return []
        desired = normalize_label(landmark_raw)
        if not desired or desired == "unknown":
            return []

        logger.info(
            "target roi landmark discovery start landmark=%s cameras=%d",
            desired,
            len(frames),
        )
        discovered: List[tuple[str, Detection]] = []
        for frame in sorted(frames, key=lambda item: item.camera_id):
            if trace.target_roi_landmark_rescue_calls >= _MAX_TARGET_ROI_LANDMARK_SOURCES:
                break
            try:
                t_rescue = time.perf_counter()
                rescue_batch = self._run_landmark_rescue(frame, landmark_raw)
                timings.target_roi_rescue_ms += (
                    time.perf_counter() - t_rescue
                ) * 1000.0
                trace.target_roi_landmark_rescue_calls += 1
            except Exception as exc:
                logger.warning(
                    "target roi landmark discovery failed camera=%s landmark=%s reason=%s",
                    frame.camera_id,
                    desired,
                    exc,
                    exc_info=True,
                )
                continue

            try:
                if rescue_batch.camera_id != frame.camera_id:
                    raise ResultBuildError(
                        "landmark rescue batch camera_id does not match frame: "
                        f"{rescue_batch.camera_id!r} != {frame.camera_id!r}",
                        which="camera_id",
                    )
                for det in rescue_batch.detections:
                    if normalize_label(det.label) == desired:
                        discovered.append((frame.camera_id, det))
                        logger.info(
                            "target roi landmark discovery hit camera=%s landmark=%s",
                            frame.camera_id,
                            desired,
                        )
                        break
            except ResultBuildError as exc:
                logger.warning(
                    "target roi landmark discovery failed camera=%s landmark=%s reason=%s",
                    frame.camera_id,
                    desired,
                    exc,
                )

        if not discovered:
            logger.info(
                "target roi landmark discovery miss landmark=%s",
                desired,
            )
        return discovered

    def _try_target_roi_camera_rescue(
        self,
        parsed: ParsedCommand,
        refreshed_frames: Sequence[RGBFrame],
        lightweight_batches: Sequence[DetectionBatch],
        roi_config: ROIRescuePreset,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> tuple[List[DetectionBatch], bool]:
        """Run validated landmark-ROI target rescue before full-frame fallback."""
        desired = normalize_label(parsed.target)
        frames_by_id = {frame.camera_id: frame for frame in refreshed_frames}

        landmark_sources = self._bounded_landmark_roi_sources(
            self._canonical_landmark_detections(parsed, lightweight_batches)
        )
        for camera_id, landmark_det in landmark_sources:
            logger.info(
                "target roi rescue landmark source=refreshed_lightweight camera=%s",
                camera_id,
            )

        if not landmark_sources:
            landmark_sources = self._bounded_landmark_roi_sources(
                self._discover_landmarks_for_roi(
                    parsed, refreshed_frames, trace, timings
                )
            )
            for camera_id, _ in landmark_sources:
                logger.info(
                    "target roi rescue landmark source=landmark_rescue camera=%s",
                    camera_id,
                )

        if not landmark_sources:
            return list(lightweight_batches), False

        rescue_batches: List[DetectionBatch] = []
        hit_cameras: set[str] = set()
        for camera_id, landmark_det in landmark_sources:
            frame = frames_by_id.get(camera_id)
            if frame is None:
                logger.warning(
                    "target roi rescue skipped missing frame camera=%s target=%s",
                    camera_id,
                    desired,
                )
                continue

            logger.info(
                "target roi rescue start camera=%s target=%s landmark=%s",
                camera_id,
                desired,
                normalize_label(parsed.landmark or ""),
            )
            try:
                t_rescue = time.perf_counter()
                roi_batch = self._run_target_roi_rescue(frame, landmark_det, roi_config)
                elapsed_ms = (time.perf_counter() - t_rescue) * 1000.0
                timings.target_roi_rescue_ms += elapsed_ms
                trace.target_roi_rescue_calls += 1
            except Exception as exc:
                logger.warning(
                    "target roi rescue failed camera=%s target=%s reason=%s",
                    camera_id,
                    desired,
                    exc,
                    exc_info=True,
                )
                continue

            try:
                if roi_batch.camera_id != frame.camera_id:
                    raise ResultBuildError(
                        "target roi rescue batch camera_id does not match frame: "
                        f"{roi_batch.camera_id!r} != {frame.camera_id!r}",
                        which="camera_id",
                    )
                target_only = self._target_only_batch(roi_batch, desired)
                logger.info(
                    "target roi rescue detail camera=%s target=%s detections=%s latency_ms=%.1f",
                    camera_id,
                    desired,
                    _detection_detail(target_only),
                    elapsed_ms,
                )
                if target_only.detections:
                    hit_cameras.add(camera_id)
                    rescue_batches.append(roi_batch)
                    logger.info(
                        "target roi rescue hit camera=%s target=%s detections=%d latency_ms=%.1f",
                        camera_id,
                        desired,
                        len(target_only.detections),
                        elapsed_ms,
                    )
                else:
                    logger.info(
                        "target roi rescue miss camera=%s target=%s latency_ms=%.1f",
                        camera_id,
                        desired,
                        elapsed_ms,
                    )
            except ResultBuildError as exc:
                logger.warning(
                    "target roi rescue failed camera=%s target=%s reason=%s",
                    camera_id,
                    desired,
                    exc,
                )

        if not rescue_batches:
            return list(lightweight_batches), False

        merged = self._merge_target_rescue_into_batches(
            lightweight_batches,
            rescue_batches,
            desired,
        )
        trace.target_roi_hit_camera_count = len(hit_cameras)
        trace.used_target_roi_rescue = True
        return merged, True

    @staticmethod
    def _frames_for_camera_ids(
        frames: Sequence[RGBFrame],
        camera_ids: Sequence[str],
    ) -> List[RGBFrame]:
        by_id = {frame.camera_id: frame for frame in frames}
        return [by_id[camera_id] for camera_id in camera_ids if camera_id in by_id]

    @staticmethod
    def _combine_same_camera_batches(
        primary: DetectionBatch,
        secondary: DetectionBatch,
    ) -> DetectionBatch:
        """Keep primary frame metadata; append secondary detections (same camera).

        Used so mug rescue detections can re-enter ``select_target`` /
        ``select_camera`` without dropping landmark detections already found.
        """
        if primary.camera_id != secondary.camera_id:
            raise ResultBuildError(
                "cannot combine DetectionBatch from different cameras: "
                f"{primary.camera_id!r} != {secondary.camera_id!r}",
                which="camera_id",
            )
        return DetectionBatch(
            camera_id=primary.camera_id,
            image_width=primary.image_width,
            image_height=primary.image_height,
            detections=tuple(primary.detections) + tuple(secondary.detections),
            # Preserve lightweight scene evidence across rescue merges.
            scene_attributes=dict(primary.scene_attributes or {}),
        )

    @staticmethod
    def _batch_has_canonical_landmark(
        batch: DetectionBatch,
        desired_landmark: str,
    ) -> bool:
        return any(
            normalize_label(det.label) == desired_landmark for det in batch.detections
        )

    @staticmethod
    def _batch_has_canonical_target(
        batch: DetectionBatch,
        desired_target: str,
    ) -> bool:
        return any(
            normalize_label(det.label) == desired_target for det in batch.detections
        )

    @classmethod
    def _append_landmark_only_from_batch(
        cls,
        precise_batch: DetectionBatch,
        source_batch: DetectionBatch,
        desired: str,
    ) -> tuple[DetectionBatch, int]:
        """Merge only detections whose canonical label matches ``desired``."""
        if source_batch.camera_id != precise_batch.camera_id:
            raise ResultBuildError(
                "landmark merge camera_id mismatch: "
                f"source={source_batch.camera_id!r} precise={precise_batch.camera_id!r}",
                which="camera_id",
            )
        if (
            precise_batch.image_width is not None
            and source_batch.image_width is not None
            and precise_batch.image_width != source_batch.image_width
        ) or (
            precise_batch.image_height is not None
            and source_batch.image_height is not None
            and precise_batch.image_height != source_batch.image_height
        ):
            raise ResultBuildError(
                "landmark merge image size mismatch: "
                f"precise=({precise_batch.image_width}x{precise_batch.image_height}) "
                f"source=({source_batch.image_width}x{source_batch.image_height})",
                which="frame",
            )

        landmark_dets: List[Detection] = []
        for det in source_batch.detections:
            if normalize_label(det.label) != desired:
                continue
            if det.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "landmark detection camera_id mismatch: "
                    f"detection={det.camera_id!r} precise={precise_batch.camera_id!r}",
                    which="camera_id",
                )
            landmark_dets.append(det)

        if not landmark_dets:
            return precise_batch, 0

        landmark_only = DetectionBatch(
            camera_id=precise_batch.camera_id,
            image_width=source_batch.image_width,
            image_height=source_batch.image_height,
            detections=tuple(landmark_dets),
        )
        combined = cls._combine_same_camera_batches(precise_batch, landmark_only)
        return combined, len(landmark_dets)

    @classmethod
    def _append_selected_lightweight_landmark(
        cls,
        precise_batch: DetectionBatch,
        camera_selection: CameraSelection,
        parsed: ParsedCommand,
    ) -> tuple[DetectionBatch, int]:
        """Append landmark-only evidence from CameraSelection's LW batch if missing.

        Uses ``camera_selection.detection_batch`` — the exact batch
        ``select_camera`` scored — not a wholesale Lightweight merge.
        Returns ``(batch, detections_added)``.
        """
        if not parsed.landmark:
            return precise_batch, 0
        desired = normalize_label(parsed.landmark)
        if not desired:
            return precise_batch, 0
        if cls._batch_has_canonical_landmark(precise_batch, desired):
            return precise_batch, 0

        lw_batch = camera_selection.detection_batch
        if lw_batch.camera_id != camera_selection.camera_id:
            raise ResultBuildError(
                "CameraSelection detection_batch camera_id mismatch: "
                f"batch={lw_batch.camera_id!r} selection={camera_selection.camera_id!r}",
                which="camera_id",
            )
        if lw_batch.camera_id != precise_batch.camera_id:
            raise ResultBuildError(
                "lightweight landmark fallback camera_id mismatch: "
                f"lightweight={lw_batch.camera_id!r} precise={precise_batch.camera_id!r}",
                which="camera_id",
            )

        combined, added = cls._append_landmark_only_from_batch(
            precise_batch, lw_batch, desired
        )
        if added:
            logger.info(
                "landmark fallback source=lightweight camera_id=%s landmark=%s "
                "detections_added=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        return combined, added

    @classmethod
    def _append_selected_camera_target(
        cls,
        precise_batch: DetectionBatch,
        camera_selection: CameraSelection,
        parsed: ParsedCommand,
    ) -> tuple[DetectionBatch, int]:
        """Append target-only evidence from CameraSelection's batch if missing.

        Uses ``camera_selection.detection_batch`` — the exact batch
        ``select_camera`` scored (including ROI-merged targets).
        Returns ``(batch, detections_added)``.
        """
        if not parsed.target:
            return precise_batch, 0
        desired = normalize_label(parsed.target)
        if not desired:
            return precise_batch, 0
        if cls._batch_has_canonical_target(precise_batch, desired):
            logger.info(
                "target preservation skipped reason=precise_target_present "
                "camera=%s target=%s",
                precise_batch.camera_id,
                desired,
            )
            return precise_batch, 0

        source_batch = camera_selection.detection_batch
        if source_batch.camera_id != camera_selection.camera_id:
            logger.info(
                "target preservation skipped reason=camera_mismatch "
                "batch=%s selection=%s target=%s",
                source_batch.camera_id,
                camera_selection.camera_id,
                desired,
            )
            return precise_batch, 0
        if source_batch.camera_id != precise_batch.camera_id:
            logger.info(
                "target preservation skipped reason=camera_mismatch "
                "source=%s precise=%s target=%s",
                source_batch.camera_id,
                precise_batch.camera_id,
                desired,
            )
            return precise_batch, 0
        if not cls._batch_has_canonical_target(source_batch, desired):
            return precise_batch, 0

        logger.info(
            "target preservation source=camera_selection camera=%s target=%s",
            camera_selection.camera_id,
            desired,
        )
        try:
            combined, added = cls._append_target_only_from_batch(
                precise_batch, source_batch, desired
            )
        except ResultBuildError as exc:
            logger.info(
                "target preservation skipped reason=incompatible_batch "
                "camera=%s target=%s detail=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        if added:
            logger.info(
                "target preservation applied camera=%s target=%s detections=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        return combined, added

    def _try_targeted_landmark_rescue(
        self,
        precise_batch: DetectionBatch,
        precise_frame: RGBFrame,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> tuple[DetectionBatch, int]:
        """One-shot targeted open-vocab pass when requested landmark is still missing."""
        if not parsed.landmark:
            return precise_batch, 0
        desired = normalize_label(parsed.landmark)
        if not desired:
            return precise_batch, 0
        if self._batch_has_canonical_landmark(precise_batch, desired):
            return precise_batch, 0
        if trace.landmark_rescue_calls > 0:
            return precise_batch, 0

        logger.info(
            "landmark rescue start camera_id=%s landmark=%s",
            precise_batch.camera_id,
            desired,
        )
        try:
            t_rescue = time.perf_counter()
            rescue_batch = self._run_landmark_rescue(precise_frame, parsed.landmark)
            timings.precise_ms += (time.perf_counter() - t_rescue) * 1000.0
            trace.landmark_rescue_calls = 1
        except Exception as exc:
            logger.warning(
                "landmark rescue failed camera_id=%s landmark=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
                exc_info=True,
            )
            return precise_batch, 0

        try:
            logger.info(
                "landmark rescue detail camera=%s landmark=%s detections=%s",
                rescue_batch.camera_id,
                desired,
                _detection_detail(rescue_batch),
            )
            if rescue_batch.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "landmark rescue batch camera_id does not match precise batch: "
                    f"{rescue_batch.camera_id!r} != {precise_batch.camera_id!r}",
                    which="camera_id",
                )

            combined, added = self._append_landmark_only_from_batch(
                precise_batch, rescue_batch, desired
            )
        except ResultBuildError as exc:
            logger.warning(
                "landmark rescue failed camera_id=%s landmark=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        if added:
            trace.used_landmark_rescue = True
            logger.info(
                "landmark fallback source=rescue camera_id=%s landmark=%s "
                "detections_added=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        else:
            logger.info(
                "landmark rescue miss camera_id=%s landmark=%s",
                precise_batch.camera_id,
                desired,
            )
        return combined, added

    @staticmethod
    def _target_missing_from_batches(
        batches: Sequence[DetectionBatch],
        target: str,
    ) -> bool:
        desired = normalize_label(target)
        if not desired:
            return False
        for batch in batches:
            for det in batch.detections:
                if normalize_label(det.label) == desired:
                    return False
        return True

    @classmethod
    def _target_only_batch(
        cls,
        batch: DetectionBatch,
        desired: str,
    ) -> DetectionBatch:
        """Keep only detections matching the requested canonical target."""
        dets = [
            det
            for det in batch.detections
            if normalize_label(det.label) == desired
        ]
        return DetectionBatch(
            camera_id=batch.camera_id,
            image_width=batch.image_width,
            image_height=batch.image_height,
            detections=tuple(dets),
        )

    @classmethod
    def _merge_target_rescue_into_batches(
        cls,
        original: Sequence[DetectionBatch],
        rescue: Sequence[DetectionBatch],
        desired: str,
    ) -> List[DetectionBatch]:
        """Append target-only rescue detections onto matching camera batches."""
        filtered = [cls._target_only_batch(batch, desired) for batch in rescue]
        return cls._merge_batches_by_camera(original, filtered)

    @classmethod
    def _append_target_only_from_batch(
        cls,
        precise_batch: DetectionBatch,
        source_batch: DetectionBatch,
        desired: str,
    ) -> tuple[DetectionBatch, int]:
        """Merge only detections whose canonical label matches ``desired``."""
        if source_batch.camera_id != precise_batch.camera_id:
            raise ResultBuildError(
                "target merge camera_id mismatch: "
                f"source={source_batch.camera_id!r} precise={precise_batch.camera_id!r}",
                which="camera_id",
            )
        if (
            precise_batch.image_width is not None
            and source_batch.image_width is not None
            and precise_batch.image_width != source_batch.image_width
        ) or (
            precise_batch.image_height is not None
            and source_batch.image_height is not None
            and precise_batch.image_height != source_batch.image_height
        ):
            raise ResultBuildError(
                "target merge image size mismatch: "
                f"precise=({precise_batch.image_width}x{precise_batch.image_height}) "
                f"source=({source_batch.image_width}x{source_batch.image_height})",
                which="frame",
            )

        target_dets: List[Detection] = []
        for det in source_batch.detections:
            if normalize_label(det.label) != desired:
                continue
            if det.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "target detection camera_id mismatch: "
                    f"detection={det.camera_id!r} precise={precise_batch.camera_id!r}",
                    which="camera_id",
                )
            target_dets.append(det)

        if not target_dets:
            return precise_batch, 0

        target_only = DetectionBatch(
            camera_id=precise_batch.camera_id,
            image_width=source_batch.image_width,
            image_height=source_batch.image_height,
            detections=tuple(target_dets),
        )
        combined = cls._combine_same_camera_batches(precise_batch, target_only)
        return combined, len(target_dets)

    def _try_targeted_target_rescue(
        self,
        precise_batch: DetectionBatch,
        precise_frame: RGBFrame,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> tuple[DetectionBatch, int]:
        """One-shot targeted rescue when precise select_target missed the target."""
        desired = normalize_label(parsed.target)
        if not desired:
            return precise_batch, 0
        if trace.target_rescue_calls > 0:
            return precise_batch, 0
        if any(
            normalize_label(det.label) == desired for det in precise_batch.detections
        ):
            return precise_batch, 0

        logger.info(
            "target rescue start camera_id=%s target=%s",
            precise_batch.camera_id,
            desired,
        )
        try:
            t_rescue = time.perf_counter()
            rescue_batch = self._run_target_rescue(precise_frame, parsed.target)
            timings.precise_ms += (time.perf_counter() - t_rescue) * 1000.0
            trace.target_rescue_calls = 1
            self._sync_mug_trace_aliases(trace, parsed)
        except Exception as exc:
            logger.warning(
                "target rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
                exc_info=True,
            )
            return precise_batch, 0

        try:
            logger.info(
                "target rescue detail camera=%s target=%s detections=%s",
                rescue_batch.camera_id,
                desired,
                _detection_detail(rescue_batch),
            )
            if rescue_batch.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "target rescue batch camera_id does not match precise batch: "
                    f"{rescue_batch.camera_id!r} != {precise_batch.camera_id!r}",
                    which="camera_id",
                )

            combined, added = self._append_target_only_from_batch(
                precise_batch, rescue_batch, desired
            )
        except ResultBuildError as exc:
            logger.warning(
                "target rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        if added:
            trace.used_target_rescue = True
            self._sync_mug_trace_aliases(trace, parsed)
            logger.info(
                "target fallback source=rescue camera_id=%s target=%s detections_added=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        else:
            logger.info(
                "target rescue miss camera_id=%s target=%s",
                precise_batch.camera_id,
                desired,
            )
        return combined, added

    def _try_specialist_target_rescue(
        self,
        precise_batch: DetectionBatch,
        precise_frame: RGBFrame,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> tuple[DetectionBatch, int]:
        """Opt-in I3B fallback after the production target rescue misses."""

        desired = normalize_label(parsed.target)
        if not specialist_rescue_enabled() or desired not in _SPECIALIST_TARGETS:
            return precise_batch, 0

        # Existing production behavior:
        # specialist is unnecessary when the precise/production path
        # already contains the requested target.
        if any(
            normalize_label(det.label) == desired
            for det in precise_batch.detections
        ):
            return precise_batch, 0

        # Guard OFF -> production-compatible mission-wide max 1.
        # Guard ON  -> bounded multi-camera specialist evaluation,
        #              default max 2.
        max_calls = parse_specialist_rescue_max_calls()

        if trace.specialist_rescue_calls >= max_calls:
            logger.info(
                "specialist rescue skipped camera_id=%s target=%s "
                "calls=%d max_calls=%d",
                precise_batch.camera_id,
                desired,
                trace.specialist_rescue_calls,
                max_calls,
            )
            return precise_batch, 0

        logger.info(
            "specialist rescue start camera_id=%s target=%s "
            "calls=%d max_calls=%d",
            precise_batch.camera_id,
            desired,
            trace.specialist_rescue_calls,
            max_calls,
        )

        # Canonical server trace counter.
        # Count an actual specialist invocation, including a miss.
        trace.specialist_rescue_calls += 1

        try:
            started = time.perf_counter()
            rescue_batch = self._run_specialist_rescue(precise_frame)
            timings.specialist_rescue_ms += (
                time.perf_counter() - started
            ) * 1000.0
        except Exception as exc:
            logger.warning(
                "specialist rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
                exc_info=True,
            )
            return precise_batch, 0

        try:
            logger.info(
                "specialist rescue detail camera=%s target=%s detections=%s",
                rescue_batch.camera_id,
                desired,
                _detection_detail(rescue_batch),
            )

            if rescue_batch.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "specialist rescue batch camera_id does not match precise batch: "
                    f"{rescue_batch.camera_id!r} != {precise_batch.camera_id!r}",
                    which="camera_id",
                )

            combined, added = self._append_target_only_from_batch(
                precise_batch,
                rescue_batch,
                desired,
            )

        except ResultBuildError as exc:
            logger.warning(
                "specialist rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        if added:
            trace.used_specialist_rescue = True

            logger.info(
                "target fallback source=specialist camera_id=%s "
                "target=%s detections_added=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        else:
            logger.info(
                "specialist rescue miss camera_id=%s target=%s",
                precise_batch.camera_id,
                desired,
            )

        return combined, added

    @classmethod
    def _merge_batches_by_camera(
        cls,
        original: Sequence[DetectionBatch],
        rescue: Sequence[DetectionBatch],
    ) -> List[DetectionBatch]:
        """Append rescue detections onto matching original camera batches."""
        by_id = {batch.camera_id: batch for batch in original}
        for rescue_batch in rescue:
            existing = by_id.get(rescue_batch.camera_id)
            if existing is None:
                by_id[rescue_batch.camera_id] = rescue_batch
            else:
                by_id[rescue_batch.camera_id] = cls._combine_same_camera_batches(
                    existing, rescue_batch
                )
        ordered: List[DetectionBatch] = []
        seen: set[str] = set()
        for batch in original:
            ordered.append(by_id[batch.camera_id])
            seen.add(batch.camera_id)
        for rescue_batch in rescue:
            if rescue_batch.camera_id not in seen:
                ordered.append(by_id[rescue_batch.camera_id])
                seen.add(rescue_batch.camera_id)
        return ordered


    def _build_camera_shortlist(
        self,
        parsed: ParsedCommand,
        lightweight_batches: Sequence[DetectionBatch],
        top_k: int,
        trace: Stage1RunTrace,
    ) -> List[CameraSelection]:
        """Rank cameras and optionally add bounded landmark-only LW candidates."""
        ranked = TargetSelector.rank_cameras(parsed, lightweight_batches, limit=None)
        shortlist = ranked[:top_k]
        trace.relation_evidence_guard_enabled = relation_evidence_guard_enabled()
        trace.landmark_shortlist_supplement = 0

        if (
            trace.relation_evidence_guard_enabled
            and top_k > 1
            and parsed.landmark
            and parse_landmark_supplement_max() > 0
        ):
            in_shortlist = {candidate.camera_id for candidate in shortlist}
            supplement_cap = parse_landmark_supplement_max()
            added = 0
            for candidate in ranked[top_k:]:
                if candidate.camera_id in in_shortlist:
                    continue
                if not TargetSelector.landmark_only_lightweight_batch(
                    candidate.detection_batch,
                    parsed,
                ):
                    continue
                shortlist.append(candidate)
                in_shortlist.add(candidate.camera_id)
                added += 1
                logger.info(
                    "[CameraShortlist] landmark supplement camera_id=%s "
                    "preliminary_score=%s rank_after_top_k",
                    candidate.camera_id,
                    candidate.score,
                )
                if added >= supplement_cap:
                    break
            trace.landmark_shortlist_supplement = added

        return shortlist

    def _pick_delayed_commit_winner(
        self,
        successes: Sequence[_CameraEvalOutcome],
        parsed: ParsedCommand,
    ) -> _CameraEvalOutcome:
        """Pick the best delayed-commit outcome, optionally preferring relation-consistent evidence."""
        pool = list(successes)
        if (
            relation_evidence_guard_enabled()
            and parsed.landmark
            and parsed.relation
        ):
            relation_ok = [
                outcome
                for outcome in pool
                if outcome.selected is not None
                and TargetSelector.relation_evidence_accepted(
                    outcome.selected, parsed
                )
            ]
            if relation_ok:
                if len(relation_ok) < len(pool):
                    logger.info(
                        "[DelayedCommit] relation_evidence_guard kept=%d filtered=%d",
                        len(relation_ok),
                        len(pool) - len(relation_ok),
                    )
                pool = relation_ok

        pool.sort(
            key=lambda outcome: (
                -(
                    outcome.selected.selection_score
                    if outcome.selected is not None
                    else float("-inf")
                ),
                outcome.preliminary_rank,
            )
        )
        return pool[0]

    def _target_evidence_insufficient(
        self,
        precise_batch: DetectionBatch,
        parsed: ParsedCommand,
        *,
        selected: Optional[SelectedTarget] = None,
    ) -> bool:
        desired = normalize_label(parsed.target)
        if not desired:
            return False
        if not self._batch_has_canonical_target(precise_batch, desired):
            return True
        if (
            relation_evidence_guard_enabled()
            and parsed.landmark
            and parsed.relation
        ):
            probe = (
                selected
                if selected is not None
                else TargetSelector.select_target(parsed, precise_batch)
            )
            if probe is None:
                return True
            if not TargetSelector.relation_evidence_accepted(probe, parsed):
                return True
        return False

    @staticmethod
    def _batch_without_canonical_target(
        batch: DetectionBatch,
        desired_target: str,
    ) -> DetectionBatch:
        """Return a copy of ``batch`` with canonical requested-target detections removed."""
        kept = tuple(
            det
            for det in batch.detections
            if normalize_label(det.label) != desired_target
        )
        return DetectionBatch(
            camera_id=batch.camera_id,
            image_width=batch.image_width,
            image_height=batch.image_height,
            detections=kept,
            scene_attributes=dict(batch.scene_attributes or {}),
        )

    def _try_preserved_target_relation_revalidation(
        self,
        precise_batch: DetectionBatch,
        precise_frame: RGBFrame,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
        *,
        selected: Optional[SelectedTarget],
        target_preservation_added: int,
    ) -> tuple[DetectionBatch, Optional[SelectedTarget]]:
        """One-shot target rescue retry when preserved ROI target fails relation guard.

        Keeps the preserved selection as fallback when the retry misses or still
        mismatches. Does nothing when the relation guard is OFF.
        """
        if target_preservation_added <= 0 or selected is None:
            return precise_batch, selected
        if not relation_evidence_guard_enabled():
            return precise_batch, selected
        if not parsed.landmark or not parsed.relation:
            return precise_batch, selected
        if not self._target_evidence_insufficient(
            precise_batch,
            parsed,
            selected=selected,
        ):
            return precise_batch, selected

        desired = normalize_label(parsed.target)
        if not desired:
            return precise_batch, selected
        # Preserve existing one-shot target-rescue bound; do not invent a second budget.
        if trace.target_rescue_calls > 0:
            return precise_batch, selected

        logger.info(
            "preserved target relation revalidation start camera_id=%s target=%s",
            precise_batch.camera_id,
            desired,
        )

        fallback_batch = precise_batch
        fallback_selected = selected
        fallback_used_target_rescue = trace.used_target_rescue
        stripped_batch = self._batch_without_canonical_target(precise_batch, desired)

        try:
            rescued_batch, added = self._try_targeted_target_rescue(
                stripped_batch,
                precise_frame,
                parsed,
                trace,
                timings,
            )
        except Exception as exc:
            logger.info(
                "preserved target relation revalidation fallback reason=exception "
                "camera_id=%s target=%s detail=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            trace.used_target_rescue = fallback_used_target_rescue
            self._sync_mug_trace_aliases(trace, parsed)
            return fallback_batch, fallback_selected

        if not added:
            logger.info(
                "preserved target relation revalidation fallback reason=rescue_miss "
                "camera_id=%s target=%s",
                precise_batch.camera_id,
                desired,
            )
            return fallback_batch, fallback_selected

        t = time.perf_counter()
        new_selected = TargetSelector.select_target(parsed, rescued_batch)
        timings.select_target_ms += (time.perf_counter() - t) * 1000.0

        if (
            new_selected is not None
            and TargetSelector.relation_evidence_accepted(new_selected, parsed)
        ):
            logger.info(
                "preserved target relation revalidation accepted source=target_rescue "
                "camera_id=%s target=%s",
                precise_batch.camera_id,
                desired,
            )
            return rescued_batch, new_selected

        logger.info(
            "preserved target relation revalidation fallback reason=relation_mismatch "
            "camera_id=%s target=%s",
            precise_batch.camera_id,
            desired,
        )
        # Rescue evidence was not adopted; do not advertise used_target_rescue.
        trace.used_target_rescue = fallback_used_target_rescue
        self._sync_mug_trace_aliases(trace, parsed)
        return fallback_batch, fallback_selected

    def _get_tiled_rescue_config(self) -> TiledRescueConfig:
        if self._cached_tiled_rescue_config is None:
            self._cached_tiled_rescue_config = TiledRescueConfig.from_env()
        return self._cached_tiled_rescue_config

    def _should_run_tiled_rescue(
        self,
        precise_batch: DetectionBatch,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        *,
        selected: Optional[SelectedTarget] = None,
    ) -> bool:
        if not tiled_rescue_enabled():
            return False
        desired = normalize_label(parsed.target)
        if desired not in _SPECIALIST_TARGETS:
            return False
        config = self._get_tiled_rescue_config()
        if trace.tiled_rescue_calls >= config.max_calls:
            return False
        try:
            self._ensure_specialist_detector()
        except Exception:
            return False
        return self._target_evidence_insufficient(
            precise_batch,
            parsed,
            selected=selected,
        )

    def _try_tiled_rescue(
        self,
        precise_batch: DetectionBatch,
        precise_frame: RGBFrame,
        parsed: ParsedCommand,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
        *,
        selected: Optional[SelectedTarget] = None,
    ) -> tuple[DetectionBatch, int]:
        desired = normalize_label(parsed.target)
        if not self._should_run_tiled_rescue(
            precise_batch, parsed, trace, selected=selected
        ):
            return precise_batch, 0

        logger.info(
            "tiled rescue start camera_id=%s target=%s calls=%d",
            precise_batch.camera_id,
            desired,
            trace.tiled_rescue_calls,
        )
        try:
            t_rescue = time.perf_counter()
            rescue_batch = run_tiled_rescue(
                self._ensure_specialist_detector(),
                precise_frame,
                parsed.target,
                self._get_tiled_rescue_config(),
            )
            timings.tiled_rescue_ms += (time.perf_counter() - t_rescue) * 1000.0
            trace.tiled_rescue_calls += 1
        except Exception as exc:
            logger.warning(
                "tiled rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        try:
            if rescue_batch.camera_id != precise_batch.camera_id:
                raise ResultBuildError(
                    "tiled rescue batch camera_id does not match precise batch: "
                    f"{rescue_batch.camera_id!r} != {precise_batch.camera_id!r}",
                    which="camera_id",
                )
            combined, added = self._append_target_only_from_batch(
                precise_batch, rescue_batch, desired
            )
        except ResultBuildError as exc:
            logger.warning(
                "tiled rescue failed camera_id=%s target=%s reason=%s",
                precise_batch.camera_id,
                desired,
                exc,
            )
            return precise_batch, 0

        if added:
            trace.used_tiled_rescue = True
            logger.info(
                "target fallback source=tiled_rescue camera_id=%s target=%s "
                "detections_added=%d",
                precise_batch.camera_id,
                desired,
                added,
            )
        else:
            logger.info(
                "tiled rescue miss camera_id=%s target=%s",
                precise_batch.camera_id,
                desired,
            )
        return combined, added

    def _evaluate_selected_camera(
        self,
        client: Any,
        parsed: ParsedCommand,
        camera_selection: CameraSelection,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
        *,
        raise_on_target_miss: bool,
        preliminary_rank: int = 1,
    ) -> Tuple[Optional[SelectedTarget], Optional[DetectionBatch]]:
        """Run precise + selected-camera rescue/preservation + select_target.

        When ``raise_on_target_miss`` is False, a normal target miss returns
        ``(None, None)`` instead of raising so Top-K evaluation can continue.
        ``camera_id`` contract errors always raise.
        """
        t_precise = time.perf_counter()
        precise_frame = self._precise_frame_provider(client, camera_selection.camera_id)
        precise_batch = self._run_precise(precise_frame)
        precise_ms = (time.perf_counter() - t_precise) * 1000.0
        timings.precise_ms += precise_ms
        if precise_batch.camera_id != camera_selection.camera_id:
            raise ResultBuildError(
                "precise batch camera_id does not match CameraSelection: "
                f"{precise_batch.camera_id!r} != {camera_selection.camera_id!r}",
                which="camera_id",
            )
        trace.precise_detection_count = len(precise_batch.detections)
        logger.info(
            "precise camera_id=%s detections=%d",
            precise_batch.camera_id,
            len(precise_batch.detections),
        )

        t = time.perf_counter()
        selected = TargetSelector.select_target(parsed, precise_batch)
        timings.select_target_ms += (time.perf_counter() - t) * 1000.0

        target_preservation_added = 0
        target_rescue_added = 0
        specialist_rescue_added = 0
        if selected is None and trace.used_target_roi_rescue:
            precise_batch, target_preservation_added = (
                self._append_selected_camera_target(
                    precise_batch,
                    camera_selection,
                    parsed,
                )
            )
            if target_preservation_added:
                trace.precise_detection_count = len(precise_batch.detections)
                trace.used_preserved_camera_target = True
                trace.preserved_camera_target_count = target_preservation_added
                t = time.perf_counter()
                selected = TargetSelector.select_target(parsed, precise_batch)
                timings.select_target_ms += (time.perf_counter() - t) * 1000.0

        if selected is None:
            precise_batch, target_rescue_added = self._try_targeted_target_rescue(
                precise_batch,
                precise_frame,
                parsed,
                trace,
                timings,
            )
            if target_rescue_added:
                trace.precise_detection_count = len(precise_batch.detections)

        if selected is None and not target_rescue_added:
            precise_batch, specialist_rescue_added = (
                self._try_specialist_target_rescue(
                    precise_batch,
                    precise_frame,
                    parsed,
                    trace,
                    timings,
                )
            )
            if specialist_rescue_added:
                trace.precise_detection_count = len(precise_batch.detections)

        logger.info(
            "precise detail camera=%s detections=%s",
            precise_batch.camera_id,
            _detection_detail(precise_batch),
        )

        precise_batch, landmark_added = self._append_selected_lightweight_landmark(
            precise_batch,
            camera_selection,
            parsed,
        )
        if landmark_added:
            trace.precise_detection_count = len(precise_batch.detections)

        precise_batch, landmark_rescue_added = self._try_targeted_landmark_rescue(
            precise_batch,
            precise_frame,
            parsed,
            trace,
            timings,
        )
        if landmark_rescue_added:
            trace.precise_detection_count = len(precise_batch.detections)

        if (
            selected is None
            or target_rescue_added
            or specialist_rescue_added
            or landmark_added
            or landmark_rescue_added
        ):
            t = time.perf_counter()
            selected = TargetSelector.select_target(parsed, precise_batch)
            timings.select_target_ms += (time.perf_counter() - t) * 1000.0

        precise_batch, selected = self._try_preserved_target_relation_revalidation(
            precise_batch,
            precise_frame,
            parsed,
            trace,
            timings,
            selected=selected,
            target_preservation_added=target_preservation_added,
        )
        if selected is not None:
            trace.precise_detection_count = len(precise_batch.detections)

        tiled_added = 0
        precise_batch, tiled_added = self._try_tiled_rescue(
            precise_batch,
            precise_frame,
            parsed,
            trace,
            timings,
            selected=selected,
        )
        if tiled_added:
            trace.precise_detection_count = len(precise_batch.detections)
            t = time.perf_counter()
            selected = TargetSelector.select_target(parsed, precise_batch)
            timings.select_target_ms += (time.perf_counter() - t) * 1000.0

        if selected is None:
            logger.info(
                "[CameraEval] camera_id=%s rank=%d outcome=miss "
                "selected_target=false precise_ms=%.1f",
                camera_selection.camera_id,
                preliminary_rank,
                precise_ms,
            )
            if raise_on_target_miss:
                raise ResultBuildError(
                    "select_target returned no SelectedTarget",
                    which="target_selection",
                )
            return None, None

        trace.selected_target_label = selected.detection.label
        trace.selected_landmark_label = (
            selected.landmark_detection.label
            if selected.landmark_detection is not None
            else None
        )
        trace.representative_pixel = selected.representative_pixel
        logger.info(
            "select_target label=%s landmark_label=%s pixel=%s score=%s "
            "target_rescue_calls=%d used_target_rescue=%s "
            "specialist_rescue_calls=%d used_specialist_rescue=%s "
            "mug_rescue_calls=%d used_mug_rescue=%s "
            "landmark_rescue_calls=%d used_landmark_rescue=%s",
            selected.detection.label,
            trace.selected_landmark_label,
            selected.representative_pixel,
            selected.selection_score,
            trace.target_rescue_calls,
            trace.used_target_rescue,
            trace.specialist_rescue_calls,
            trace.used_specialist_rescue,
            trace.mug_rescue_calls,
            trace.used_mug_rescue,
            trace.landmark_rescue_calls,
            trace.used_landmark_rescue,
        )
        logger.info(
            "[CameraEval] camera_id=%s rank=%d outcome=success "
            "selection_score=%s match_reason=%s precise_ms=%.1f",
            camera_selection.camera_id,
            preliminary_rank,
            selected.selection_score,
            selected.match_reason,
            precise_ms,
        )
        return selected, precise_batch

    def _finalize_grounding(
        self,
        client: Any,
        parsed: ParsedCommand,
        camera_selection: CameraSelection,
        selected: SelectedTarget,
        precise_batch: DetectionBatch,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> GroundingResult:
        """Run CT + Builder for the final committed camera only."""
        t = time.perf_counter()
        intrinsics = self._intrinsics_provider(client, camera_selection.camera_id)
        coords = transform_selected_target(
            selected,
            precise_batch,
            intrinsics,
            self._pose_provider,
        )
        timings.ct_ms = (time.perf_counter() - t) * 1000.0
        target_coord = coords.target_coord_for_submission()
        anchor_coord = coords.anchor_coord_for_submission()
        trace.target_source = coords.target_submission.source.value
        trace.anchor_source = coords.anchor_submission.source.value
        trace.target_is_fallback = coords.target_submission.is_fallback
        trace.anchor_is_fallback = coords.anchor_submission.is_fallback
        trace.target_coord = target_coord
        trace.anchor_coord = anchor_coord
        logger.info(
            "ct target_source=%s target_fallback=%s target_coord=%s "
            "anchor_source=%s anchor_fallback=%s anchor_coord=%s",
            trace.target_source,
            trace.target_is_fallback,
            target_coord,
            trace.anchor_source,
            trace.anchor_is_fallback,
            anchor_coord,
        )

        t = time.perf_counter()
        result = build_grounding_result(
            parsed,
            selected,
            coords,
            precise_batch=precise_batch,
            camera_selection_id=camera_selection.camera_id,
        )
        timings.builder_ms = (time.perf_counter() - t) * 1000.0
        return result


    def run(
        self,
        command: str,
        client: Any,
        *,
        round: Optional[int] = None,
        total_rounds: Optional[int] = None,
    ) -> GroundingResult:
        """Run one Stage 1 mission command through the full pipeline."""
        t0 = time.perf_counter()
        timings = Stage1Timings()
        trace = Stage1RunTrace(
            command=command,
            round=round,
            total_rounds=total_rounds,
            timings=timings,
        )
        self.last_trace = trace

        try:
            result = self._run_inner(command, client, trace, timings)
            timings.total_ms = (time.perf_counter() - t0) * 1000.0
            trace.result = result
            self._log_success(trace)
            return result
        except ResultBuildError as exc:
            timings.total_ms = (time.perf_counter() - t0) * 1000.0
            trace.failure = f"{exc.which}: {exc}"
            self._log_failure(trace)
            raise
        except Exception as exc:
            timings.total_ms = (time.perf_counter() - t0) * 1000.0
            trace.failure = f"unexpected: {type(exc).__name__}: {exc}"
            self._log_failure(trace)
            raise

    def run_mission(self, mission: Mission, client: Any) -> GroundingResult:
        return self.run(
            mission.voice_command,
            client,
            round=getattr(mission, "round", None),
            total_rounds=getattr(mission, "total_rounds", None),
        )

    def _run_inner(
        self,
        command: str,
        client: Any,
        trace: Stage1RunTrace,
        timings: Stage1Timings,
    ) -> GroundingResult:
        if self._pose_provider is None:
            raise ResultBuildError(
                "pose_provider is not configured",
                which="runtime",
            )

        t = time.perf_counter()
        parsed = CommandParser.parse(command)
        timings.parser_ms = (time.perf_counter() - t) * 1000.0
        trace.parsed_target = parsed.target
        trace.parsed_landmark = parsed.landmark
        trace.parsed_relation = parsed.relation
        logger.info(
            "parser target=%s landmark=%s relation=%s situation=%s",
            parsed.target,
            parsed.landmark,
            parsed.relation,
            parsed.situation,
        )

        if parsed.target == "unknown":
            raise ResultBuildError(
                "parser could not identify a Stage 1 target",
                which="parser",
            )

        t = time.perf_counter()
        frames = list(self._frame_provider(client))
        lightweight_batches = list(self._run_lightweight(frames))
        timings.lightweight_ms = (time.perf_counter() - t) * 1000.0
        trace.lightweight_camera_count = len(lightweight_batches)
        logger.info(
            "lightweight cameras=%d detections=%s",
            len(lightweight_batches),
            [len(batch.detections) for batch in lightweight_batches],
        )
        for batch in lightweight_batches:
            logger.info(
                "lightweight detail camera=%s detections=%s",
                batch.camera_id,
                _detection_detail(batch),
            )

        lightweight_batches = self._apply_scene_attributes(
            parsed, frames, lightweight_batches, trace, timings
        )

        t = time.perf_counter()
        camera_selection = TargetSelector.select_camera(parsed, lightweight_batches)
        timings.select_camera_ms = (time.perf_counter() - t) * 1000.0

        target_missing = self._target_missing_from_batches(
            lightweight_batches, parsed.target
        )

        # When requested target is absent from Lightweight evidence, reacquire frames,
        # refresh Lightweight once, then optionally run one targeted rescue pass before
        # accepting landmark-only camera fallback.
        if target_missing and trace.mug_fresh_frame_calls == 0:
            t_fresh = time.perf_counter()
            refreshed_frames = list(self._frame_provider(client))
            timings.mug_fresh_frame_ms = (time.perf_counter() - t_fresh) * 1000.0
            trace.mug_fresh_frame_calls = 1
            logger.info(
                "fresh frame reacquisition cameras=%d latency_ms=%.1f",
                len(refreshed_frames),
                timings.mug_fresh_frame_ms,
            )

            t_refresh = time.perf_counter()
            refreshed_batches = list(self._run_lightweight(refreshed_frames))
            timings.refreshed_lightweight_ms = (
                time.perf_counter() - t_refresh
            ) * 1000.0
            trace.mug_refreshed_lightweight_calls = 1
            logger.info(
                "refreshed lightweight cameras=%d detections=%s latency_ms=%.1f",
                len(refreshed_batches),
                [len(batch.detections) for batch in refreshed_batches],
                timings.refreshed_lightweight_ms,
            )
            for batch in refreshed_batches:
                logger.info(
                    "refreshed lightweight detail camera=%s detections=%s",
                    batch.camera_id,
                    _detection_detail(batch),
                )

            lightweight_batches = list(refreshed_batches)
            lightweight_batches = self._apply_scene_attributes(
                parsed, refreshed_frames, lightweight_batches, trace, timings
            )
            t = time.perf_counter()
            camera_selection = TargetSelector.select_camera(parsed, lightweight_batches)
            timings.select_camera_ms += (time.perf_counter() - t) * 1000.0
            if (
                camera_selection is not None
                and not self._target_missing_from_batches(
                    lightweight_batches, parsed.target
                )
            ):
                trace.used_refreshed_lightweight = True
                logger.info(
                    "refreshed lightweight selected camera=%s",
                    camera_selection.camera_id,
                )

            if (
                self._target_missing_from_batches(lightweight_batches, parsed.target)
                and trace.target_camera_rescue_calls == 0
            ):
                desired = normalize_label(parsed.target)
                roi_config = target_roi_rescue_preset(parsed.target)
                if roi_config is None:
                    logger.info(
                        "target roi rescue config target=%s enabled=False",
                        desired,
                    )
                else:
                    logger.info(
                        "target roi rescue config target=%s enabled=True",
                        desired,
                    )
                    lightweight_batches, roi_hit = self._try_target_roi_camera_rescue(
                        parsed,
                        refreshed_frames,
                        lightweight_batches,
                        roi_config,
                        trace,
                        timings,
                    )
                    if roi_hit:
                        t = time.perf_counter()
                        camera_selection = TargetSelector.select_camera(
                            parsed, lightweight_batches
                        )
                        timings.select_camera_ms += (
                            time.perf_counter() - t
                        ) * 1000.0
                        if camera_selection is not None:
                            logger.info(
                                "target roi rescue selected camera=%s "
                                "hit_cameras=%d latency_ms=%.1f",
                                camera_selection.camera_id,
                                trace.target_roi_hit_camera_count,
                                timings.target_roi_rescue_ms,
                            )
                    elif (
                        trace.target_roi_rescue_calls > 0
                        or trace.target_roi_landmark_rescue_calls > 0
                    ):
                        logger.info("target roi fallback source=full_frame")

            if (
                self._target_missing_from_batches(lightweight_batches, parsed.target)
                and trace.target_camera_rescue_calls == 0
            ):
                desired = normalize_label(parsed.target)
                candidate_ids = self._landmark_candidate_camera_ids(
                    parsed, lightweight_batches
                )
                if candidate_ids:
                    rescue_frames = self._frames_for_camera_ids(
                        refreshed_frames, candidate_ids
                    )
                    logger.info(
                        "target rescue landmark candidates=%s",
                        candidate_ids,
                    )
                else:
                    rescue_frames = list(refreshed_frames)
                    logger.info(
                        "target rescue landmark candidates=[] "
                        "falling back to all refreshed cameras=%d",
                        len(rescue_frames),
                    )
                logger.info(
                    "target rescue start target=%s cameras=%d",
                    desired,
                    len(rescue_frames),
                )
                try:
                    t_rescue = time.perf_counter()
                    rescue_batches = list(
                        self._run_target_camera_rescue(rescue_frames, parsed.target)
                    )
                    timings.target_camera_rescue_ms = (
                        time.perf_counter() - t_rescue
                    ) * 1000.0
                    trace.target_camera_rescue_calls = 1
                    self._sync_mug_trace_aliases(trace, parsed)
                    for batch in rescue_batches:
                        target_only = self._target_only_batch(batch, desired)
                        logger.info(
                            "target rescue detail camera=%s detections=%s",
                            batch.camera_id,
                            _detection_detail(target_only),
                        )
                        if target_only.detections:
                            logger.info(
                                "target rescue hit camera=%s target=%s",
                                batch.camera_id,
                                desired,
                            )
                        else:
                            logger.info(
                                "target rescue miss camera=%s target=%s",
                                batch.camera_id,
                                desired,
                            )
                    lightweight_batches = self._merge_target_rescue_into_batches(
                        lightweight_batches, rescue_batches, desired
                    )
                except Exception as exc:
                    logger.warning(
                        "target camera rescue failed target=%s reason=%s",
                        desired,
                        exc,
                        exc_info=True,
                    )

                if not self._target_missing_from_batches(
                    lightweight_batches, parsed.target
                ):
                    t = time.perf_counter()
                    camera_selection = TargetSelector.select_camera(
                        parsed, lightweight_batches
                    )
                    timings.select_camera_ms += (time.perf_counter() - t) * 1000.0
                    if camera_selection is not None:
                        trace.used_target_camera_rescue = True
                        self._sync_mug_trace_aliases(trace, parsed)
                        logger.info(
                            "target fallback source=rescue selected camera=%s "
                            "candidates=%d latency_ms=%.1f",
                            camera_selection.camera_id,
                            len(rescue_frames),
                            timings.target_camera_rescue_ms,
                        )
                elif trace.target_camera_rescue_calls > 0:
                    logger.info(
                        "target camera rescue produced no target detections "
                        "candidates=%d latency_ms=%.1f",
                        len(rescue_frames),
                        timings.target_camera_rescue_ms,
                    )


        top_k = parse_camera_top_k()
        trace.camera_top_k = top_k

        t_rank = time.perf_counter()
        shortlist = self._build_camera_shortlist(
            parsed, lightweight_batches, top_k, trace
        )
        timings.select_camera_ms += (time.perf_counter() - t_rank) * 1000.0

        if not shortlist:
            raise ResultBuildError(
                "select_camera returned no CameraSelection",
                which="camera_selection",
            )
        if top_k > len(shortlist):
            logger.debug(
                "MARC_CAMERA_TOP_K=%d clamped to available candidates=%d",
                top_k,
                len(shortlist),
            )

        for rank_idx, candidate in enumerate(shortlist, start=1):
            logger.info(
                "[CameraRank] camera_id=%s preliminary_score=%s rank=%d reason=%s",
                candidate.camera_id,
                candidate.score,
                rank_idx,
                candidate.reason,
            )

        # K=1 (default): preserve legacy single-camera commitment path.
        if top_k == 1 or len(shortlist) == 1:
            camera_selection = shortlist[0]
            trace.selected_camera_id = camera_selection.camera_id
            logger.info(
                "select_camera camera_id=%s score=%s reason=%s "
                "mug_fresh_frame_calls=%d mug_refreshed_lightweight_calls=%d "
                "target_camera_rescue_calls=%d used_target_camera_rescue=%s "
                "mug_camera_rescue_calls=%d used_mug_camera_rescue=%s",
                camera_selection.camera_id,
                camera_selection.score,
                camera_selection.reason,
                trace.mug_fresh_frame_calls,
                trace.mug_refreshed_lightweight_calls,
                trace.target_camera_rescue_calls,
                trace.used_target_camera_rescue,
                trace.mug_camera_rescue_calls,
                trace.used_mug_camera_rescue,
            )
            selected, precise_batch = self._evaluate_selected_camera(
                client,
                parsed,
                camera_selection,
                trace,
                timings,
                raise_on_target_miss=True,
                preliminary_rank=1,
            )
            assert selected is not None and precise_batch is not None
            return self._finalize_grounding(
                client,
                parsed,
                camera_selection,
                selected,
                precise_batch,
                trace,
                timings,
            )

        # K>1: delayed commitment — evaluate shortlist, then pick by select_target score.
        t_delayed = time.perf_counter()
        outcomes: List[_CameraEvalOutcome] = []
        for rank_idx, candidate in enumerate(shortlist, start=1):
            saved_target_rescue_calls = trace.target_rescue_calls
            saved_landmark_rescue_calls = trace.landmark_rescue_calls
            saved_used_target_rescue = trace.used_target_rescue
            saved_used_landmark_rescue = trace.used_landmark_rescue
            saved_used_preserved = trace.used_preserved_camera_target
            saved_preserved_count = trace.preserved_camera_target_count
            # Allow one-shot per-camera rescues without letting earlier cams consume them.
            trace.target_rescue_calls = 0
            trace.landmark_rescue_calls = 0
            trace.used_target_rescue = False
            trace.used_landmark_rescue = False

            try:
                selected_i, precise_i = self._evaluate_selected_camera(
                    client,
                    parsed,
                    candidate,
                    trace,
                    timings,
                    raise_on_target_miss=False,
                    preliminary_rank=rank_idx,
                )
            except ResultBuildError as exc:
                if getattr(exc, "which", None) == "camera_id":
                    raise
                logger.info(
                    "[CameraEval] camera_id=%s rank=%d soft_failure=%s",
                    candidate.camera_id,
                    rank_idx,
                    exc,
                )
                selected_i, precise_i = None, None
                outcomes.append(
                    _CameraEvalOutcome(
                        camera_selection=candidate,
                        preliminary_rank=rank_idx,
                        selected=None,
                        precise_batch=None,
                        soft_failure=str(exc),
                    )
                )
            finally:
                trace.target_rescue_calls = (
                    saved_target_rescue_calls + trace.target_rescue_calls
                )
                trace.landmark_rescue_calls = (
                    saved_landmark_rescue_calls + trace.landmark_rescue_calls
                )
                trace.used_target_rescue = (
                    saved_used_target_rescue or trace.used_target_rescue
                )
                trace.used_landmark_rescue = (
                    saved_used_landmark_rescue or trace.used_landmark_rescue
                )
                if not (
                    trace.used_preserved_camera_target
                    and trace.preserved_camera_target_count
                ):
                    if saved_used_preserved:
                        trace.used_preserved_camera_target = saved_used_preserved
                        trace.preserved_camera_target_count = saved_preserved_count
                self._sync_mug_trace_aliases(trace, parsed)

            if selected_i is not None and precise_i is not None:
                outcomes.append(
                    _CameraEvalOutcome(
                        camera_selection=candidate,
                        preliminary_rank=rank_idx,
                        selected=selected_i,
                        precise_batch=precise_i,
                    )
                )
            elif not any(
                o.camera_selection.camera_id == candidate.camera_id for o in outcomes
            ):
                outcomes.append(
                    _CameraEvalOutcome(
                        camera_selection=candidate,
                        preliminary_rank=rank_idx,
                        selected=None,
                        precise_batch=None,
                        soft_failure="select_target returned no SelectedTarget",
                    )
                )

        timings.delayed_commit_ms = (time.perf_counter() - t_delayed) * 1000.0
        successes = [
            o
            for o in outcomes
            if o.selected is not None and o.precise_batch is not None
        ]
        trace.delayed_commit_evaluated = len(outcomes)
        trace.delayed_commit_successes = len(successes)

        if not successes:
            raise ResultBuildError(
                "select_target returned no SelectedTarget",
                which="target_selection",
            )

        winner = self._pick_delayed_commit_winner(successes, parsed)
        camera_selection = winner.camera_selection
        selected = winner.selected
        precise_batch = winner.precise_batch
        assert selected is not None and precise_batch is not None

        trace.selected_camera_id = camera_selection.camera_id
        trace.selected_target_label = selected.detection.label
        trace.selected_landmark_label = (
            selected.landmark_detection.label
            if selected.landmark_detection is not None
            else None
        )
        trace.representative_pixel = selected.representative_pixel
        trace.precise_detection_count = len(precise_batch.detections)

        logger.info(
            "[DelayedCommit] K=%d evaluated=%d successes=%d "
            "final_camera_id=%s final_selection_score=%s preliminary_rank=%d "
            "delayed_commit_ms=%.1f",
            top_k,
            trace.delayed_commit_evaluated,
            trace.delayed_commit_successes,
            camera_selection.camera_id,
            selected.selection_score,
            winner.preliminary_rank,
            timings.delayed_commit_ms,
        )

        return self._finalize_grounding(
            client,
            parsed,
            camera_selection,
            selected,
            precise_batch,
            trace,
            timings,
        )

    def _log_success(self, trace: Stage1RunTrace) -> None:
        result = trace.result
        logger.info(
            "stage1 ok round=%s/%s camera_id=%s target_type=%s "
            "landmark=%s relation=%s target_coord=%s anchor_coord=%s "
            "latency_ms={parser:%.1f, light:%.1f, cam:%.1f, precise:%.1f, "
            "specialist:%.1f, sel:%.1f, ct:%.1f, builder:%.1f, total:%.1f}",
            trace.round,
            trace.total_rounds,
            None if result is None else result.camera_id,
            None if result is None else result.target_type,
            None if result is None else result.landmark,
            None if result is None else result.relation,
            None if result is None else result.target_coord,
            None if result is None else result.anchor_coord,
            trace.timings.parser_ms,
            trace.timings.lightweight_ms,
            trace.timings.select_camera_ms,
            trace.timings.precise_ms,
            trace.timings.specialist_rescue_ms,
            trace.timings.select_target_ms,
            trace.timings.ct_ms,
            trace.timings.builder_ms,
            trace.timings.total_ms,
        )

    def _log_failure(self, trace: Stage1RunTrace) -> None:
        logger.error(
            "stage1 failed round=%s/%s command=%r failure=%s "
            "parsed=(%s,%s,%s) selected_camera=%s latency_total_ms=%.1f",
            trace.round,
            trace.total_rounds,
            trace.command,
            trace.failure,
            trace.parsed_target,
            trace.parsed_landmark,
            trace.parsed_relation,
            trace.selected_camera_id,
            trace.timings.total_ms,
        )
