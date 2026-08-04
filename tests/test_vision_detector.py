"""Unit tests for the YOLOE result adapter; no GPU or weights required."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agent.vision_detector import Detection, DetectionBatch, YOLOEVisionDetector


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self):
        self.xyxy = FakeTensor([[100.0, 120.0, 250.0, 420.0]])
        self.conf = FakeTensor([0.91])
        self.cls = FakeTensor([0])


class FakeResult:
    orig_shape = (720, 1280)
    names = {0: "person"}

    def __init__(self, boxes=None):
        self.boxes = boxes


class FakeModel:
    names = {0: "person"}

    def __init__(self, result):
        self.result = result
        self.prompts = None
        self.predict_arguments = None

    def set_classes(self, prompts):
        self.prompts = prompts

    def predict(self, **kwargs):
        self.predict_arguments = kwargs
        return [self.result]


class YOLOEVisionDetectorTests(unittest.TestCase):
    def _image_file(self, folder: str) -> Path:
        path = Path(folder) / "frame.jpg"
        path.write_bytes(b"stored-image-placeholder")
        return path

    def test_converts_yoloe_result_to_common_format(self):
        model = FakeModel(FakeResult(FakeBoxes()))
        detector = YOLOEVisionDetector(
            prompts=("person",), confidence=0.2, device="cpu", model=model
        )
        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertEqual(batch.source_id, "stored:frame.jpg")
        self.assertEqual((batch.image_width, batch.image_height), (1280, 720))
        self.assertEqual(model.prompts, ["person"])
        self.assertEqual(model.predict_arguments["conf"], 0.2)
        self.assertEqual(
            batch.detections[0].to_dict(),
            {
                "label": "person",
                "confidence": 0.91,
                "bbox": [100.0, 120.0, 250.0, 420.0],
                "representative_pixel": [175.0, 420.0],
            },
        )

    def test_returns_empty_batch_when_model_finds_nothing(self):
        model = FakeModel(FakeResult(None))
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertEqual(batch.detections, ())

    def test_schema_round_trip_and_best_detection(self):
        payload = {
            "source_id": "stored:test.jpg",
            "image_width": 640,
            "image_height": 480,
            "detections": [
                {
                    "label": "person",
                    "confidence": 0.8,
                    "bbox": [10, 20, 30, 100],
                    "representative_pixel": [20, 100],
                },
                {
                    "label": "person",
                    "confidence": 0.9,
                    "bbox": [40, 20, 80, 120],
                    "representative_pixel": [60, 120],
                },
            ],
        }
        batch = DetectionBatch.from_dict(payload)

        self.assertEqual(batch.best("person").confidence, 0.9)
        self.assertEqual(batch.to_dict(), payload)

    def test_rejects_invalid_detection(self):
        with self.assertRaises(ValueError):
            Detection(label="person", confidence=1.1, bbox=(0, 0, 10, 10))


if __name__ == "__main__":
    unittest.main()
