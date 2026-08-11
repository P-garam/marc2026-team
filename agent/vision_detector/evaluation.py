"""Vision-only latency and detection-quality evaluation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Callable, Mapping, Optional, Sequence

from agent.schemas import Detection as CommonDetection
from agent.schemas import DetectionBatch as CommonDetectionBatch

from .detector import InferencePreset, VisionInput, YOLOEVisionDetector
from .image_adapter import RGBFrame


BBox = tuple[float, float, float, float]


def _normalized_bbox(values: Sequence[float]) -> BBox:
    converted = tuple(float(value) for value in values)
    if len(converted) != 4:
        raise ValueError("bbox must contain four values")
    if not all(math.isfinite(value) for value in converted):
        raise ValueError("bbox values must be finite")
    x1, y1, x2, y2 = converted
    if x2 < x1 or y2 < y1:
        raise ValueError("bbox must satisfy x1 <= x2 and y1 <= y2")
    return converted


def bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """Return intersection-over-union for two xyxy boxes."""

    left_box = _normalized_bbox(left)
    right_box = _normalized_bbox(right)
    left_x1, left_y1, left_x2, left_y2 = left_box
    right_x1, right_y1, right_x2, right_y2 = right_box

    intersection_width = max(0.0, min(left_x2, right_x2) - max(left_x1, right_x1))
    intersection_height = max(
        0.0, min(left_y2, right_y2) - max(left_y1, right_y1)
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(
        0.0, right_y2 - right_y1
    )
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


@dataclass(frozen=True)
class LatencyInput:
    """One camera input used by the latency harness."""

    camera_id: str
    image: VisionInput

    def __post_init__(self) -> None:
        camera_id = self.camera_id.strip()
        if not camera_id:
            raise ValueError("camera_id must not be empty")
        if isinstance(self.image, RGBFrame) and self.image.camera_id != camera_id:
            raise ValueError("LatencyInput camera_id must match RGBFrame.camera_id")
        object.__setattr__(self, "camera_id", camera_id)


@dataclass(frozen=True)
class CameraLatencySummary:
    camera_id: str
    samples: int
    mean_wall_ms: float
    p95_wall_ms: float
    max_wall_ms: float
    mean_inference_ms: Optional[float]


@dataclass(frozen=True)
class LatencyReport:
    mode: str
    camera_count: int
    repeats: int
    warmup: int
    total_samples: int
    mean_scan_ms: float
    p95_scan_ms: float
    max_scan_ms: float
    throughput_fps: Optional[float]
    per_camera: tuple[CameraLatencySummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("at least one sample is required")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] + (
        ordered[upper_index] - ordered[lower_index]
    ) * fraction


def _preset_for_mode(
    detector: YOLOEVisionDetector, mode: str
) -> InferencePreset:
    if mode == "lightweight":
        return detector.lightweight_preset
    if mode == "precise":
        return detector.precise_preset
    raise ValueError("mode must be 'lightweight' or 'precise'")


def measure_latency(
    detector: YOLOEVisionDetector,
    inputs: Sequence[LatencyInput],
    mode: str = "lightweight",
    repeats: int = 5,
    warmup: int = 1,
    clock: Callable[[], float] = perf_counter,
) -> LatencyReport:
    """Measure one-camera calls and complete N-camera scan latency.

    Wall time includes input conversion and result adaptation. The Vision-local
    ``inference_ms`` value is reported separately when the detector provides it.
    """

    if not inputs:
        raise ValueError("at least one camera input is required")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    camera_ids = [item.camera_id for item in inputs]
    if len(camera_ids) != len(set(camera_ids)):
        raise ValueError("latency inputs require unique camera_id values")

    preset = _preset_for_mode(detector, mode)

    def run_one(item: LatencyInput) -> tuple[float, Optional[float]]:
        started = clock()
        batch = detector.detect_local_with_preset(
            image=item.image,
            preset=preset,
            source_id=item.camera_id,
        )
        wall_ms = max(0.0, (clock() - started) * 1000.0)
        return wall_ms, batch.inference_ms

    for _ in range(warmup):
        for item in inputs:
            run_one(item)

    wall_samples: dict[str, list[float]] = {
        item.camera_id: [] for item in inputs
    }
    inference_samples: dict[str, list[float]] = {
        item.camera_id: [] for item in inputs
    }
    scan_samples: list[float] = []

    for _ in range(repeats):
        scan_started = clock()
        for item in inputs:
            wall_ms, inference_ms = run_one(item)
            wall_samples[item.camera_id].append(wall_ms)
            if inference_ms is not None:
                inference_samples[item.camera_id].append(float(inference_ms))
        scan_samples.append(max(0.0, (clock() - scan_started) * 1000.0))

    per_camera = tuple(
        CameraLatencySummary(
            camera_id=item.camera_id,
            samples=len(wall_samples[item.camera_id]),
            mean_wall_ms=round(mean(wall_samples[item.camera_id]), 3),
            p95_wall_ms=round(
                _percentile(wall_samples[item.camera_id], 0.95), 3
            ),
            max_wall_ms=round(max(wall_samples[item.camera_id]), 3),
            mean_inference_ms=(
                round(mean(inference_samples[item.camera_id]), 3)
                if inference_samples[item.camera_id]
                else None
            ),
        )
        for item in inputs
    )
    mean_scan_ms = mean(scan_samples)
    throughput = (
        len(inputs) / (mean_scan_ms / 1000.0) if mean_scan_ms > 0.0 else None
    )
    return LatencyReport(
        mode=mode,
        camera_count=len(inputs),
        repeats=repeats,
        warmup=warmup,
        total_samples=len(inputs) * repeats,
        mean_scan_ms=round(mean_scan_ms, 3),
        p95_scan_ms=round(_percentile(scan_samples, 0.95), 3),
        max_scan_ms=round(max(scan_samples), 3),
        throughput_fps=None if throughput is None else round(throughput, 3),
        per_camera=per_camera,
    )


@dataclass(frozen=True)
class GroundTruthDetection:
    label: str
    bbox: BBox

    def __post_init__(self) -> None:
        label = self.label.strip()
        if not label:
            raise ValueError("ground-truth label must not be empty")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "bbox", _normalized_bbox(self.bbox))


@dataclass(frozen=True)
class GroundTruthBatch:
    camera_id: str
    detections: tuple[GroundTruthDetection, ...]
    image_width: Optional[int] = None
    image_height: Optional[int] = None

    def __post_init__(self) -> None:
        camera_id = self.camera_id.strip()
        if not camera_id:
            raise ValueError("ground-truth camera_id must not be empty")
        detections = tuple(self.detections)
        if not all(isinstance(item, GroundTruthDetection) for item in detections):
            raise TypeError("ground truth must contain GroundTruthDetection items")
        if self.image_width is not None and self.image_width <= 0:
            raise ValueError("image_width must be positive")
        if self.image_height is not None and self.image_height <= 0:
            raise ValueError("image_height must be positive")
        object.__setattr__(self, "camera_id", camera_id)
        object.__setattr__(self, "detections", detections)


@dataclass(frozen=True)
class DetectionMetrics:
    true_positives: int
    false_positives: int
    false_negatives: int
    image_count: int

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return 0.0 if denominator == 0 else self.true_positives / denominator

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return 0.0 if denominator == 0 else self.true_positives / denominator

    @property
    def false_positive_fraction(self) -> float:
        denominator = self.true_positives + self.false_positives
        return 0.0 if denominator == 0 else self.false_positives / denominator

    @property
    def false_positives_per_image(self) -> float:
        return 0.0 if self.image_count == 0 else self.false_positives / self.image_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "image_count": self.image_count,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "false_positive_fraction": round(
                self.false_positive_fraction, 6
            ),
            "false_positives_per_image": round(
                self.false_positives_per_image, 6
            ),
        }


@dataclass(frozen=True)
class DetectionEvaluationReport:
    iou_threshold: float
    min_confidence: float
    overall: DetectionMetrics
    per_class: Mapping[str, DetectionMetrics]
    per_camera: Mapping[str, DetectionMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "min_confidence": self.min_confidence,
            "overall": self.overall.to_dict(),
            "per_class": {
                label: metrics.to_dict()
                for label, metrics in sorted(self.per_class.items())
            },
            "per_camera": {
                camera_id: metrics.to_dict()
                for camera_id, metrics in sorted(self.per_camera.items())
            },
        }


def _unique_batches(
    batches: Sequence[Any], field_name: str
) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for batch in batches:
        camera_id = batch.camera_id
        if camera_id in mapped:
            raise ValueError(f"duplicate camera_id in {field_name}: {camera_id}")
        mapped[camera_id] = batch
    return mapped


def _empty_counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0}


def _metrics(counts: Mapping[str, int], image_count: int) -> DetectionMetrics:
    return DetectionMetrics(
        true_positives=counts["tp"],
        false_positives=counts["fp"],
        false_negatives=counts["fn"],
        image_count=image_count,
    )


def evaluate_detections(
    predictions: Sequence[CommonDetectionBatch],
    ground_truth: Sequence[GroundTruthBatch],
    iou_threshold: float = 0.5,
    min_confidence: float = 0.0,
) -> DetectionEvaluationReport:
    """Evaluate detections by camera, exact label, and IoU.

    Predictions are processed from highest to lowest confidence. Each ground
    truth box may match at most one prediction.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be from 0 to 1")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be from 0 to 1")

    prediction_map = _unique_batches(predictions, "predictions")
    ground_truth_map = _unique_batches(ground_truth, "ground truth")
    camera_ids = sorted(set(prediction_map) | set(ground_truth_map))

    overall_counts = _empty_counts()
    class_counts: dict[str, dict[str, int]] = {}
    camera_metrics: dict[str, DetectionMetrics] = {}

    def add(label: str, outcome: str, camera_counts: dict[str, int]) -> None:
        overall_counts[outcome] += 1
        camera_counts[outcome] += 1
        class_counts.setdefault(label, _empty_counts())[outcome] += 1

    for camera_id in camera_ids:
        prediction_batch = prediction_map.get(camera_id)
        truth_batch = ground_truth_map.get(camera_id)
        camera_counts = _empty_counts()
        predicted = sorted(
            (
                item
                for item in (
                    prediction_batch.detections if prediction_batch else ()
                )
                if item.confidence >= min_confidence
            ),
            key=lambda item: item.confidence,
            reverse=True,
        )
        expected = truth_batch.detections if truth_batch else ()
        matched_truth: set[int] = set()

        for prediction in predicted:
            best_index: Optional[int] = None
            best_iou = -1.0
            for index, truth in enumerate(expected):
                if index in matched_truth or truth.label != prediction.label:
                    continue
                overlap = bbox_iou(prediction.bbox, truth.bbox)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            if best_index is not None and best_iou >= iou_threshold:
                matched_truth.add(best_index)
                add(prediction.label, "tp", camera_counts)
            else:
                add(prediction.label, "fp", camera_counts)

        for index, truth in enumerate(expected):
            if index not in matched_truth:
                add(truth.label, "fn", camera_counts)

        camera_metrics[camera_id] = _metrics(camera_counts, image_count=1)

    image_count = len(camera_ids)
    return DetectionEvaluationReport(
        iou_threshold=float(iou_threshold),
        min_confidence=float(min_confidence),
        overall=_metrics(overall_counts, image_count=image_count),
        per_class={
            label: _metrics(counts, image_count=image_count)
            for label, counts in class_counts.items()
        },
        per_camera=camera_metrics,
    )


def _batch_payloads(payload: Any) -> Sequence[Mapping[str, Any]]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, Mapping):
        raise ValueError("JSON must contain a batch object or batch list")
    if "batches" in payload:
        return payload["batches"]
    if "camera_id" in payload:
        return [payload]
    raise ValueError("JSON must contain 'batches' or a single camera_id batch")


def load_prediction_batches(path: Path | str) -> tuple[CommonDetectionBatch, ...]:
    """Load common DetectionBatch data from JSON."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    batches: list[CommonDetectionBatch] = []
    for batch_payload in _batch_payloads(payload):
        camera_id = str(batch_payload["camera_id"])
        detections = []
        for item in batch_payload.get("detections", ()):
            detection_camera_id = str(item.get("camera_id", camera_id))
            if detection_camera_id != camera_id:
                raise ValueError("detection camera_id must match its batch")
            representative = item.get("representative_pixel")
            detections.append(
                CommonDetection(
                    label=str(item["label"]),
                    confidence=float(item["confidence"]),
                    bbox=_normalized_bbox(item["bbox"]),
                    camera_id=camera_id,
                    representative_pixel=(
                        None
                        if representative is None
                        else tuple(float(value) for value in representative)
                    ),
                    near_landmark=item.get("near_landmark"),
                    situation=item.get("situation"),
                    attributes=dict(item.get("attributes", {})),
                )
            )
        batches.append(
            CommonDetectionBatch(
                camera_id=camera_id,
                image_width=batch_payload.get("image_width"),
                image_height=batch_payload.get("image_height"),
                detections=tuple(detections),
            )
        )
    return tuple(batches)


def load_ground_truth_batches(path: Path | str) -> tuple[GroundTruthBatch, ...]:
    """Load ground-truth camera batches from JSON."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    batches = []
    for batch_payload in _batch_payloads(payload):
        batches.append(
            GroundTruthBatch(
                camera_id=str(batch_payload["camera_id"]),
                image_width=batch_payload.get("image_width"),
                image_height=batch_payload.get("image_height"),
                detections=tuple(
                    GroundTruthDetection(
                        label=str(item["label"]),
                        bbox=_normalized_bbox(item["bbox"]),
                    )
                    for item in batch_payload.get("detections", ())
                ),
            )
        )
    return tuple(batches)
