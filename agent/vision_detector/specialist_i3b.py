"""Closed-set YOLO specialist fallback (I3B) for selected-camera target rescue.

Opt-in via ``MARC_SPECIALIST_RESCUE_I3B``.  Uses the checkpoint's embedded class
head only — never calls ``set_classes()`` (open-vocab YOLOE path).
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

from agent.schemas import DetectionBatch as CommonDetectionBatch
from agent.schemas import normalize_label

from .detector import _image_shape, _label_for, _restore_bbox, _to_list
from .image_adapter import RGBFrame
from .types import Detection as VisionDetection
from .types import DetectionBatch as VisionDetectionBatch


LOGGER = logging.getLogger(__name__)

_FLAG_ENV = "MARC_SPECIALIST_RESCUE_I3B"
_MODEL_PATH_ENV = "MARC_SPECIALIST_I3B_MODEL_PATH"
_CONFIDENCE_ENV = "MARC_SPECIALIST_I3B_CONFIDENCE"
_IMAGE_SIZE_ENV = "MARC_SPECIALIST_I3B_IMAGE_SIZE"
_DEVICE_ENV = "MARC_SPECIALIST_I3B_DEVICE"
_EXPECTED_SHA256_ENV = "MARC_SPECIALIST_I3B_SHA256"

DEFAULT_MODEL_PATH = Path("models/yoloe26n-specialist-i3b-focused-v1-best.pt")
DEFAULT_SHA256 = "0f7bf17f593a73c58af74ec51716ab65d77750cfd686b4405109b269b66db3ee"
# Matches I3B offline evaluation decision_threshold (not YOLOE target-rescue 0.25).
DEFAULT_CONFIDENCE = 0.1
DEFAULT_IMAGE_SIZE = 1280

SPECIALIST_I3B_ALLOWED_TARGETS = frozenset(
    {"mug", "tumbler", "sunblock", "pencilcase", "umbrella"}
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def specialist_rescue_i3b_enabled(raw: Optional[str] = None) -> bool:
    """Return True only when ``MARC_SPECIALIST_RESCUE_I3B`` is truthy (default off)."""
    if raw is None:
        raw = os.environ.get(_FLAG_ENV)
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def specialist_i3b_target_allowed(target: str) -> bool:
    canonical = normalize_label(target)
    return canonical in SPECIALIST_I3B_ALLOWED_TARGETS


class SpecialistI3BDetector:
    """Run one closed-set specialist checkpoint on a single CCTV frame."""

    def __init__(
        self,
        *,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        confidence: float = DEFAULT_CONFIDENCE,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: str | int = 0,
        expected_sha256: Optional[str] = DEFAULT_SHA256,
        model: Optional[Any] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.device = device
        self.expected_sha256 = expected_sha256
        self._model = model

    @classmethod
    def from_env(cls) -> "SpecialistI3BDetector":
        raw_path = os.environ.get(_MODEL_PATH_ENV, str(DEFAULT_MODEL_PATH))
        raw_conf = os.environ.get(_CONFIDENCE_ENV, str(DEFAULT_CONFIDENCE))
        raw_size = os.environ.get(_IMAGE_SIZE_ENV, str(DEFAULT_IMAGE_SIZE))
        device = os.environ.get(_DEVICE_ENV, "0")
        expected = os.environ.get(_EXPECTED_SHA256_ENV, DEFAULT_SHA256)
        return cls(
            model_path=Path(raw_path),
            confidence=float(raw_conf),
            image_size=int(raw_size),
            device=device,
            expected_sha256=expected or None,
        )

    def _load_model(self) -> Any:
        checkpoint = self.model_path.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"specialist checkpoint not found: {checkpoint}")
        if self.expected_sha256:
            digest = sha256_file(checkpoint)
            if digest != self.expected_sha256:
                raise ValueError(
                    f"specialist SHA256 mismatch for {checkpoint}: "
                    f"got {digest}, expected {self.expected_sha256}"
                )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed; install ultralytics==8.4.115"
            ) from exc
        return YOLO(str(checkpoint))

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def detect(self, frame: RGBFrame, target: str) -> CommonDetectionBatch:
        """Infer on one frame; returns common ``DetectionBatch`` (fail-closed)."""

        if not isinstance(frame, RGBFrame):
            raise TypeError("specialist detection requires an RGBFrame")
        desired = normalize_label(target)
        if not desired:
            raise ValueError("target must not be empty")

        try:
            return self._detect_inner(frame, desired)
        except Exception as exc:
            LOGGER.warning(
                "specialist i3b inference failed camera_id=%s target=%s reason=%s",
                frame.camera_id,
                desired,
                exc,
                exc_info=True,
            )
            return CommonDetectionBatch(
                camera_id=frame.camera_id,
                image_width=frame.width,
                image_height=frame.height,
                detections=(),
            )

    def _detect_inner(self, frame: RGBFrame, desired: str) -> CommonDetectionBatch:
        model = self._get_model()

        model_source = frame.to_bgr_ndarray()
        original_shape = (frame.height, frame.width)
        started = perf_counter()
        results = model.predict(
            source=model_source,
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        predict_ms = (perf_counter() - started) * 1000.0
        if not results:
            raise RuntimeError("specialist returned no result object")

        result = results[0]
        result_shape = _image_shape(result.orig_shape, "result.orig_shape")
        coordinate_shape = _image_shape(
            getattr(result, "bbox_shape", result_shape), "result.bbox_shape"
        )
        boxes = result.boxes
        detections: list[VisionDetection] = []
        if boxes is not None:
            coordinates = _to_list(boxes.xyxy)
            scores = _to_list(boxes.conf)
            class_indexes = _to_list(boxes.cls)
            names = getattr(result, "names", getattr(model, "names", {}))
            if not (len(coordinates) == len(scores) == len(class_indexes)):
                raise RuntimeError("specialist result arrays have inconsistent lengths")
            for bbox, score, class_index in zip(
                coordinates, scores, class_indexes
            ):
                model_label = _label_for(names, int(class_index))
                canonical_label = normalize_label(model_label)
                if canonical_label != desired:
                    continue
                detections.append(
                    VisionDetection(
                        label=canonical_label,
                        confidence=float(score),
                        bbox=_restore_bbox(
                            bbox,
                            coordinate_shape=coordinate_shape,
                            original_shape=original_shape,
                        ),
                    )
                )

        vision_batch = VisionDetectionBatch(
            source_id=frame.camera_id,
            image_width=frame.width,
            image_height=frame.height,
            detections=tuple(detections),
            model_name="specialist-i3b",
            inference_ms=round(predict_ms, 3),
            timestamp_sec=frame.timestamp_sec,
        )
        LOGGER.info(
            "specialist i3b detail camera=%s target=%s detections=%d latency_ms=%.1f",
            frame.camera_id,
            desired,
            len(detections),
            predict_ms,
        )
        return vision_batch.to_common()


__all__ = [
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SHA256",
    "SPECIALIST_I3B_ALLOWED_TARGETS",
    "SpecialistI3BDetector",
    "specialist_i3b_target_allowed",
    "specialist_rescue_i3b_enabled",
]
