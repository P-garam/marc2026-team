"""Offline YOLOE adapter for stored-image object detection."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Iterator, Mapping, Optional

from agent.schemas import DetectionBatch as CommonDetectionBatch

from .types import Detection as VisionDetection
from .types import DetectionBatch as VisionDetectionBatch


DEFAULT_MODEL_PATH = Path("models/yoloe-26n-seg.pt")
DEFAULT_PROMPTS = (
    "person",
    "bus",
    "cat",
    "remote control",
    "mug",
    "tumbler",
    "umbrella",
    "bench",
    "bicycle",
    "fire hydrant",
    "picnic table",
    "police car",
    "taxi",
    "trash can",
    "vending machine",
    "pencil case",
    "sunscreen bottle",
)


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _to_list(value: Any) -> list:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _label_for(names: Any, index: int) -> str:
    if isinstance(names, Mapping):
        return str(names[index])
    return str(names[index])


class YOLOEVisionDetector:
    """Run YOLOE-26N-Seg and return the shared Stage 1 contract.

    The model is loaded lazily.  A prebuilt model may be injected for unit
    tests, so the adapter can be verified without CUDA or weight files.
    """

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        prompts: Iterable[str] = DEFAULT_PROMPTS,
        confidence: float = 0.15,
        image_size: int = 640,
        device: str | int = 0,
        model: Optional[Any] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.prompts = tuple(prompt.strip() for prompt in prompts if prompt.strip())
        if not self.prompts:
            raise ValueError("at least one prompt is required")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be from 0 to 1")
        if image_size <= 0:
            raise ValueError("image_size must be positive")

        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.device = device
        self._model = model
        if self._model is not None:
            self._model.set_classes(list(self.prompts))

    def _load_model(self) -> Any:
        checkpoint = self.model_path.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"YOLOE checkpoint not found: {checkpoint}. "
                "See models/README.md for offline setup."
            )
        try:
            from ultralytics import YOLOE
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed; use the verified environment or "
                "install ultralytics==8.4.115"
            ) from exc

        # YOLOE resolves its MobileCLIP prompt encoder relative to the current
        # directory.  Keep both offline assets together under models/.
        with _working_directory(checkpoint.parent):
            model = YOLOE(str(checkpoint))
            model.set_classes(list(self.prompts))
        return model

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def detect(
        self,
        image_path: Path | str,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> CommonDetectionBatch:
        """Detect objects and expose a common ``DetectionBatch``.

        ``source_id`` is retained at the Vision boundary for compatibility and
        is mapped to the common ``camera_id`` field by the local adapter.
        """

        return self.detect_local(
            image_path=image_path,
            source_id=source_id,
            timestamp_sec=timestamp_sec,
        ).to_common()

    def detect_local(
        self,
        image_path: Path | str,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> VisionDetectionBatch:
        """Run inference and retain Vision-only diagnostic metadata."""

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")

        model = self._get_model()
        started = perf_counter()
        results = model.predict(
            source=str(path),
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (perf_counter() - started) * 1000.0
        if not results:
            raise RuntimeError("YOLOE returned no result object")

        result = results[0]
        height, width = (int(value) for value in result.orig_shape)
        boxes = result.boxes
        detections: list[VisionDetection] = []
        if boxes is not None:
            coordinates = _to_list(boxes.xyxy)
            scores = _to_list(boxes.conf)
            class_indexes = _to_list(boxes.cls)
            names = getattr(result, "names", getattr(model, "names", {}))
            if not (len(coordinates) == len(scores) == len(class_indexes)):
                raise RuntimeError("YOLOE result arrays have inconsistent lengths")
            for bbox, score, class_index in zip(
                coordinates, scores, class_indexes
            ):
                detections.append(
                    VisionDetection(
                        label=_label_for(names, int(class_index)),
                        confidence=float(score),
                        bbox=tuple(float(value) for value in bbox),
                    )
                )

        return VisionDetectionBatch(
            source_id=source_id or f"stored:{path.name}",
            image_width=width,
            image_height=height,
            detections=tuple(detections),
            model_name="YOLOE-26N-Seg",
            inference_ms=round(elapsed_ms, 3),
            timestamp_sec=timestamp_sec,
        )
