"""Unit tests for latency and detection-quality evaluation tools."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agent.schemas import Detection, DetectionBatch
from agent.vision_detector import (
    GroundTruthBatch,
    GroundTruthDetection,
    LatencyInput,
    bbox_iou,
    evaluate_detections,
    measure_latency,
)
from agent.vision_detector.evaluation import (
    load_ground_truth_batches,
    load_prediction_batches,
)
from agent.vision_detector.types import DetectionBatch as VisionDetectionBatch


def _detection(
    camera_id: str,
    label: str,
    confidence: float,
    bbox: tuple[float, float, float, float],
) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        bbox=bbox,
        camera_id=camera_id,
    )


class DetectionEvaluationTests(unittest.TestCase):
    def test_bbox_iou(self):
        self.assertEqual(bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(bbox_iou((0, 0, 5, 5), (5, 5, 10, 10)), 0.0)
        self.assertAlmostEqual(
            bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)),
            1 / 3,
        )

    def test_reports_recall_and_false_positives_by_camera_and_class(self):
        predictions = (
            DetectionBatch(
                camera_id="camera-a",
                detections=(
                    _detection("camera-a", "person", 0.95, (0, 0, 10, 10)),
                    _detection("camera-a", "person", 0.80, (1, 1, 9, 9)),
                    _detection("camera-a", "bench", 0.70, (50, 50, 60, 60)),
                ),
            ),
            DetectionBatch(
                camera_id="camera-b",
                detections=(
                    _detection("camera-b", "person", 0.90, (20, 20, 30, 30)),
                ),
            ),
        )
        ground_truth = (
            GroundTruthBatch(
                camera_id="camera-a",
                detections=(
                    GroundTruthDetection("person", (0, 0, 10, 10)),
                    GroundTruthDetection("bench", (20, 20, 30, 30)),
                ),
            ),
            GroundTruthBatch(
                camera_id="camera-b",
                detections=(
                    GroundTruthDetection("person", (20, 20, 30, 30)),
                ),
            ),
        )

        report = evaluate_detections(predictions, ground_truth, iou_threshold=0.5)

        self.assertEqual(
            (
                report.overall.true_positives,
                report.overall.false_positives,
                report.overall.false_negatives,
            ),
            (2, 2, 1),
        )
        self.assertEqual(report.overall.precision, 0.5)
        self.assertAlmostEqual(report.overall.recall, 2 / 3)
        self.assertEqual(report.overall.false_positive_fraction, 0.5)
        self.assertEqual(report.overall.false_positives_per_image, 1.0)
        self.assertEqual(
            (
                report.per_class["person"].true_positives,
                report.per_class["person"].false_positives,
                report.per_class["person"].false_negatives,
            ),
            (2, 1, 0),
        )
        self.assertEqual(
            (
                report.per_class["bench"].true_positives,
                report.per_class["bench"].false_positives,
                report.per_class["bench"].false_negatives,
            ),
            (0, 1, 1),
        )

    def test_min_confidence_filters_predictions(self):
        predictions = (
            DetectionBatch(
                camera_id="camera-a",
                detections=(
                    _detection("camera-a", "person", 0.4, (0, 0, 10, 10)),
                ),
            ),
        )
        truth = (
            GroundTruthBatch(
                camera_id="camera-a",
                detections=(GroundTruthDetection("person", (0, 0, 10, 10)),),
            ),
        )

        report = evaluate_detections(
            predictions, truth, min_confidence=0.5
        )

        self.assertEqual(report.overall.true_positives, 0)
        self.assertEqual(report.overall.false_positives, 0)
        self.assertEqual(report.overall.false_negatives, 1)

    def test_loads_prediction_and_ground_truth_json(self):
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            predictions_path = folder_path / "predictions.json"
            truth_path = folder_path / "truth.json"
            predictions_path.write_text(
                json.dumps(
                    {
                        "camera_id": "camera-a",
                        "image_width": 10,
                        "image_height": 10,
                        "detections": [
                            {
                                "label": "person",
                                "confidence": 0.9,
                                "bbox": [0, 0, 10, 10],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            truth_path.write_text(
                json.dumps(
                    {
                        "batches": [
                            {
                                "camera_id": "camera-a",
                                "detections": [
                                    {"label": "person", "bbox": [0, 0, 10, 10]}
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            predictions = load_prediction_batches(predictions_path)
            truth = load_ground_truth_batches(truth_path)

        report = evaluate_detections(predictions, truth)
        self.assertEqual(report.overall.true_positives, 1)


class FakeLatencyDetector:
    lightweight_preset = "lightweight-preset"
    precise_preset = "precise-preset"

    def __init__(self):
        self.calls = []

    def detect_local_with_preset(self, image, preset, source_id):
        self.calls.append((image, preset, source_id))
        return VisionDetectionBatch(
            source_id=source_id,
            image_width=10,
            image_height=10,
            inference_ms=2.5 if source_id == "camera-a" else 4.5,
        )


class LatencyEvaluationTests(unittest.TestCase):
    def test_measures_one_and_n_camera_latency(self):
        detector = FakeLatencyDetector()
        inputs = (
            LatencyInput("camera-a", "unused-a.jpg"),
            LatencyInput("camera-b", "unused-b.jpg"),
        )

        report = measure_latency(
            detector=detector,
            inputs=inputs,
            mode="lightweight",
            repeats=3,
            warmup=1,
        )

        self.assertEqual(report.mode, "lightweight")
        self.assertEqual(report.camera_count, 2)
        self.assertEqual(report.total_samples, 6)
        self.assertEqual(len(detector.calls), 8)
        self.assertTrue(
            all(call[1] == "lightweight-preset" for call in detector.calls)
        )
        self.assertEqual(
            [summary.samples for summary in report.per_camera], [3, 3]
        )
        self.assertEqual(
            [summary.mean_inference_ms for summary in report.per_camera],
            [2.5, 4.5],
        )
        self.assertGreaterEqual(report.mean_scan_ms, 0.0)

    def test_rejects_duplicate_latency_camera_ids(self):
        detector = FakeLatencyDetector()
        with self.assertRaises(ValueError):
            measure_latency(
                detector,
                (
                    LatencyInput("camera-a", "unused-a.jpg"),
                    LatencyInput("camera-a", "unused-b.jpg"),
                ),
            )


if __name__ == "__main__":
    unittest.main()
