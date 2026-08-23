"""Offline YOLOE adapter for stored images and ROS-compatible CCTV frames."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from agent.schemas import DetectionBatch as CommonDetectionBatch

from .image_adapter import RGBFrame
from .tiling import (
    TiledInferenceConfig,
    deduplicate_detections,
    generate_tile_bounds,
    offset_detection,
)
from .types import Detection as VisionDetection
from .types import DetectionBatch as VisionDetectionBatch


# The Stage 1 runtime must never install packages or access GitHub implicitly.
# Ultralytics reads this variable when its utility module is first imported.
os.environ["YOLO_AUTOINSTALL"] = "false"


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


@dataclass(frozen=True)
class InferencePreset:
    """Configuration that changes inference cost without changing its output."""

    name: str
    prompts: tuple[str, ...]
    confidence: float
    image_size: int
    label_aliases: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        name = self.name.strip()
        prompts = tuple(prompt.strip() for prompt in self.prompts if prompt.strip())
        confidence = float(self.confidence)
        image_size = int(self.image_size)
        label_aliases = tuple(
            (str(source).strip(), str(target).strip())
            for source, target in self.label_aliases
        )

        if not name:
            raise ValueError("preset name must not be empty")
        if not prompts:
            raise ValueError("preset must contain at least one prompt")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("preset confidence must be from 0 to 1")
        if image_size <= 0:
            raise ValueError("preset image_size must be positive")
        if any(not source or not target for source, target in label_aliases):
            raise ValueError("preset label aliases must not be empty")
        alias_sources = [source for source, _ in label_aliases]
        if len(alias_sources) != len(set(alias_sources)):
            raise ValueError("preset label alias sources must be unique")
        unknown_sources = set(alias_sources).difference(prompts)
        if unknown_sources:
            raise ValueError("preset label alias sources must exist in prompts")

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "prompts", prompts)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "image_size", image_size)
        object.__setattr__(self, "label_aliases", label_aliases)

    def canonical_label(self, model_label: str) -> str:
        """Return the shared target label for a visual prompt label."""

        return dict(self.label_aliases).get(model_label, model_label)


DEFAULT_LIGHTWEIGHT_PRESET = InferencePreset(
    name="lightweight",
    prompts=DEFAULT_PROMPTS,
    confidence=0.10,
    image_size=416,
)
DEFAULT_PRECISE_PRESET = InferencePreset(
    name="precise",
    prompts=DEFAULT_PROMPTS,
    confidence=0.15,
    image_size=640,
)


VisionInput = Path | str | RGBFrame


def _require_offline_clip_dependency() -> None:
    """Fail before YOLOE can attempt to download its Python CLIP package."""

    try:
        import_module("clip")
    except ImportError as exc:
        raise RuntimeError(
            "the Ultralytics CLIP Python package is not installed. "
            "Runtime auto-install is disabled for offline execution. "
            "Prepare the pinned CLIP wheel on an online machine and install "
            "it before starting Vision; see docs/vision_cctv_input.md."
        ) from exc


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


def _image_shape(value: Any, field_name: str) -> tuple[int, int]:
    try:
        height, width = (int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{field_name} must contain height and width") from exc
    if width <= 0 or height <= 0:
        raise RuntimeError(f"{field_name} dimensions must be positive")
    return height, width


def _restore_bbox(
    bbox: Iterable[float],
    coordinate_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Scale and clamp an xyxy box back to the original CCTV frame."""

    coordinate_height, coordinate_width = coordinate_shape
    original_height, original_width = original_shape
    x1, y1, x2, y2 = (float(value) for value in bbox)
    scale_x = original_width / coordinate_width
    scale_y = original_height / coordinate_height

    restored = (
        max(0.0, min(float(original_width), x1 * scale_x)),
        max(0.0, min(float(original_height), y1 * scale_y)),
        max(0.0, min(float(original_width), x2 * scale_x)),
        max(0.0, min(float(original_height), y2 * scale_y)),
    )
    return restored


def _region_bounds(
    roi_bbox: Sequence[float],
    *,
    frame_width: int,
    frame_height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand and clamp one original-frame ROI to integer crop bounds."""

    try:
        values = tuple(float(value) for value in roi_bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("roi_bbox must contain four finite numbers") from exc
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("roi_bbox must contain four finite numbers")

    try:
        padding = float(padding_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError("padding_ratio must be finite and non-negative") from exc
    if not math.isfinite(padding) or padding < 0.0:
        raise ValueError("padding_ratio must be finite and non-negative")

    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("roi_bbox must satisfy x1 < x2 and y1 < y2")

    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    left = max(0, min(frame_width, math.floor(x1 - pad_x)))
    top = max(0, min(frame_height, math.floor(y1 - pad_y)))
    right = max(0, min(frame_width, math.ceil(x2 + pad_x)))
    bottom = max(0, min(frame_height, math.ceil(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError("expanded roi_bbox does not overlap the frame")
    return left, top, right, bottom


def _clamp_detection_to_frame(
    detection: VisionDetection,
    *,
    frame_width: int,
    frame_height: int,
) -> VisionDetection:
    """Clamp a remapped region detection to original CCTV frame bounds."""

    x1, y1, x2, y2 = detection.bbox
    representative = detection.representative_pixel
    if representative is not None:
        representative = (
            max(0.0, min(float(frame_width), representative[0])),
            max(0.0, min(float(frame_height), representative[1])),
        )
    return VisionDetection(
        label=detection.label,
        confidence=detection.confidence,
        bbox=(
            max(0.0, min(float(frame_width), x1)),
            max(0.0, min(float(frame_height), y1)),
            max(0.0, min(float(frame_width), x2)),
            max(0.0, min(float(frame_height), y2)),
        ),
        representative_pixel=representative,
        prompt=detection.prompt,
        mask_rle=detection.mask_rle,
    )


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
        lightweight_preset: Optional[InferencePreset] = None,
        precise_preset: Optional[InferencePreset] = None,
    ) -> None:
        configured_prompts = tuple(
            prompt.strip() for prompt in prompts if prompt.strip()
        )
        self.precise_preset = precise_preset or InferencePreset(
            name="precise",
            prompts=configured_prompts,
            confidence=confidence,
            image_size=image_size,
        )
        self.lightweight_preset = lightweight_preset or InferencePreset(
            name="lightweight",
            prompts=configured_prompts,
            confidence=DEFAULT_LIGHTWEIGHT_PRESET.confidence,
            image_size=DEFAULT_LIGHTWEIGHT_PRESET.image_size,
        )

        self.model_path = Path(model_path)
        # Compatibility attributes for existing callers and diagnostics.
        self.prompts = self.precise_preset.prompts
        self.confidence = self.precise_preset.confidence
        self.image_size = self.precise_preset.image_size
        self.device = device
        self._model = model
        self._model_was_injected = model is not None
        self._active_prompts: Optional[tuple[str, ...]] = None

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

        _require_offline_clip_dependency()

        # Keep the checkpoint and its offline prompt-encoder asset together.
        # Prompt installation below also runs from this directory.
        with _working_directory(checkpoint.parent):
            model = YOLOE(str(checkpoint))
        return model

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def detect(
        self,
        image_path: VisionInput,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> CommonDetectionBatch:
        """Run the precise path and expose a common ``DetectionBatch``.

        ``source_id`` is retained at the Vision boundary for compatibility and
        is mapped to the common ``camera_id`` field by the local adapter.
        """

        return self.detect_precise(
            image=image_path,
            source_id=source_id,
            timestamp_sec=timestamp_sec,
        )

    def detect_local(
        self,
        image_path: VisionInput,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> VisionDetectionBatch:
        """Run the precise path and retain Vision-only diagnostic metadata."""

        return self.detect_local_with_preset(
            image=image_path,
            preset=self.precise_preset,
            source_id=source_id,
            timestamp_sec=timestamp_sec,
        )

    def detect_lightweight(
        self,
        image: VisionInput,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> CommonDetectionBatch:
        """Run the camera-scan preset and return the common output type."""

        return self.detect_local_with_preset(
            image=image,
            preset=self.lightweight_preset,
            source_id=source_id,
            timestamp_sec=timestamp_sec,
        ).to_common()

    def detect_precise(
        self,
        image: VisionInput,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> CommonDetectionBatch:
        """Run the selected-camera preset and return the common output type."""

        return self.detect_local_with_preset(
            image=image,
            preset=self.precise_preset,
            source_id=source_id,
            timestamp_sec=timestamp_sec,
        ).to_common()

    def detect_precise_tiled(
        self,
        frame: RGBFrame,
        preset: InferencePreset,
        config: Optional[TiledInferenceConfig] = None,
    ) -> CommonDetectionBatch:
        """Run small-object precise detection on one selected CCTV frame.

        Camera Selection remains outside Vision. This method accepts exactly
        one ``RGBFrame`` so a caller cannot accidentally merge camera results.
        """

        return self.detect_local_tiled(
            frame=frame,
            preset=preset,
            config=config,
        ).to_common()

    def detect_region(
        self,
        frame: RGBFrame,
        roi_bbox: Sequence[float],
        preset: InferencePreset,
        padding_ratio: float = 0.25,
    ) -> CommonDetectionBatch:
        """Infer inside one landmark ROI and return original-frame coordinates.

        ``roi_bbox`` uses the original CCTV frame's ``(x1, y1, x2, y2)``
        coordinates.  The crop is expanded, clamped to the frame, and inferred
        independently.  Returned boxes are offset back to the original frame;
        the common batch retains the input frame's camera ID and full width and
        height.  Landmark reasoning and camera selection remain the caller's
        responsibility.
        """

        return self.detect_local_region(
            frame=frame,
            roi_bbox=roi_bbox,
            preset=preset,
            padding_ratio=padding_ratio,
        ).to_common()

    def detect_local_region(
        self,
        frame: RGBFrame,
        roi_bbox: Sequence[float],
        preset: InferencePreset,
        padding_ratio: float = 0.25,
    ) -> VisionDetectionBatch:
        """Run one ROI while retaining Vision-only diagnostic metadata."""

        if not isinstance(frame, RGBFrame):
            raise TypeError("region detection requires an RGBFrame")
        left, top, right, bottom = _region_bounds(
            roi_bbox,
            frame_width=frame.width,
            frame_height=frame.height,
            padding_ratio=padding_ratio,
        )
        crop_rgb = frame.to_ndarray()[top:bottom, left:right, :].copy()
        crop_frame = RGBFrame(
            camera_id=frame.camera_id,
            width=right - left,
            height=bottom - top,
            data=crop_rgb.tobytes(),
            timestamp_sec=frame.timestamp_sec,
        )
        crop_batch = self.detect_local_with_preset(crop_frame, preset)
        remapped = tuple(
            _clamp_detection_to_frame(
                offset_detection(detection, left, top),
                frame_width=frame.width,
                frame_height=frame.height,
            )
            for detection in crop_batch.detections
        )
        return VisionDetectionBatch(
            source_id=frame.camera_id,
            image_width=frame.width,
            image_height=frame.height,
            detections=deduplicate_detections(remapped, 0.50),
            model_name=crop_batch.model_name,
            inference_ms=crop_batch.inference_ms,
            timestamp_sec=frame.timestamp_sec,
        )

    def detect_local_tiled(
        self,
        frame: RGBFrame,
        preset: InferencePreset,
        config: Optional[TiledInferenceConfig] = None,
    ) -> VisionDetectionBatch:
        """Run tiled inference and restore every box to original coordinates."""

        if not isinstance(frame, RGBFrame):
            raise TypeError("tiled precise detection requires an RGBFrame")
        selected_config = config or TiledInferenceConfig()
        rgb = frame.to_ndarray()
        detections: list[VisionDetection] = []
        inference_ms = 0.0

        for x1, y1, x2, y2 in generate_tile_bounds(
            frame.width,
            frame.height,
            selected_config,
        ):
            tile_rgb = rgb[y1:y2, x1:x2, :].copy()
            tile_frame = RGBFrame(
                camera_id=frame.camera_id,
                width=x2 - x1,
                height=y2 - y1,
                data=tile_rgb.tobytes(),
                timestamp_sec=frame.timestamp_sec,
            )
            batch = self.detect_local_with_preset(tile_frame, preset)
            inference_ms += batch.inference_ms or 0.0
            detections.extend(
                offset_detection(detection, x1, y1)
                for detection in batch.detections
            )

        return VisionDetectionBatch(
            source_id=frame.camera_id,
            image_width=frame.width,
            image_height=frame.height,
            detections=deduplicate_detections(
                detections,
                selected_config.nms_iou,
            ),
            model_name="YOLOE-26N-Seg",
            inference_ms=round(inference_ms, 3),
            timestamp_sec=frame.timestamp_sec,
        )

    def detect_many(
        self,
        frames: Sequence[RGBFrame],
        mode: str = "lightweight",
    ) -> tuple[CommonDetectionBatch, ...]:
        """Detect one frame per camera without merging camera batches."""

        if mode == "lightweight":
            preset = self.lightweight_preset
        elif mode == "precise":
            preset = self.precise_preset
        else:
            raise ValueError("mode must be 'lightweight' or 'precise'")

        camera_ids = [frame.camera_id for frame in frames]
        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("detect_many requires unique camera_id values")

        return tuple(
            self.detect_local_with_preset(frame, preset).to_common()
            for frame in frames
        )

    def detect_local_with_preset(
        self,
        image: VisionInput,
        preset: InferencePreset,
        source_id: Optional[str] = None,
        timestamp_sec: Optional[float] = None,
    ) -> VisionDetectionBatch:
        """Run one input with an explicit preset and retain local metadata."""

        original_shape: Optional[tuple[int, int]]
        if isinstance(image, RGBFrame):
            if source_id is not None and source_id != image.camera_id:
                raise ValueError("source_id must match RGBFrame.camera_id")
            model_source = image.to_bgr_ndarray()
            resolved_source_id = image.camera_id
            original_shape = (image.height, image.width)
            if timestamp_sec is None:
                timestamp_sec = image.timestamp_sec
        else:
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"image not found: {path}")
            model_source = str(path)
            resolved_source_id = source_id or f"stored:{path.name}"
            original_shape = None

        model = self._get_model()
        if self._active_prompts != preset.prompts:
            if self._model_was_injected:
                model.set_classes(list(preset.prompts))
            else:
                # YOLOE resolves its MobileCLIP asset while prompt classes are
                # installed, so keep this call beside the offline checkpoint.
                with _working_directory(self.model_path.resolve().parent):
                    model.set_classes(list(preset.prompts))
            self._active_prompts = preset.prompts

        started = perf_counter()
        results = model.predict(
            source=model_source,
            imgsz=preset.image_size,
            conf=preset.confidence,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (perf_counter() - started) * 1000.0
        if not results:
            raise RuntimeError("YOLOE returned no result object")

        result = results[0]
        result_shape = _image_shape(result.orig_shape, "result.orig_shape")
        if original_shape is None:
            original_shape = result_shape
        height, width = original_shape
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
                raise RuntimeError("YOLOE result arrays have inconsistent lengths")
            for bbox, score, class_index in zip(
                coordinates, scores, class_indexes
            ):
                prompt_label = _label_for(names, int(class_index))
                canonical_label = preset.canonical_label(prompt_label)
                detections.append(
                    VisionDetection(
                        label=canonical_label,
                        confidence=float(score),
                        bbox=_restore_bbox(
                            bbox,
                            coordinate_shape=coordinate_shape,
                            original_shape=original_shape,
                        ),
                        prompt=(
                            prompt_label
                            if prompt_label != canonical_label
                            else None
                        ),
                    )
                )

        return VisionDetectionBatch(
            source_id=resolved_source_id,
            image_width=width,
            image_height=height,
            detections=tuple(detections),
            model_name="YOLOE-26N-Seg",
            inference_ms=round(elapsed_ms, 3),
            timestamp_sec=timestamp_sec,
        )
