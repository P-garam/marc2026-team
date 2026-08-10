"""Unit tests for the YOLOE result adapter; no GPU or weights required."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from agent.vision_detector import (
    Detection,
    DetectionBatch,
    VisionDetection,
    VisionDetectionBatch,
    YOLOEVisionDetector,
)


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

        self.assertIsInstance(batch, DetectionBatch)
        self.assertEqual(batch.camera_id, "stored:frame.jpg")
        self.assertEqual((batch.image_width, batch.image_height), (1280, 720))
        self.assertEqual(model.prompts, ["person"])
        self.assertEqual(model.predict_arguments["conf"], 0.2)
        self.assertEqual(
            asdict(batch.detections[0]),
            {
                "label": "person",
                "confidence": 0.91,
                "bbox": (100.0, 120.0, 250.0, 420.0),
                "representative_pixel": None,
                "camera_id": "stored:frame.jpg",
                "near_landmark": None,
                "situation": None,
                "attributes": {},
            },
        )

    def test_returns_empty_common_batch_when_model_finds_nothing(self):
        model = FakeModel(FakeResult(None))
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertEqual(batch.detections, ())

    def test_common_batch_preserves_target_landmark_and_image_metadata(self):
        local_batch = VisionDetectionBatch(
            source_id="camera-01",
            image_width=1920,
            image_height=1080,
            detections=(
                VisionDetection(
                    label="person",
                    confidence=0.91,
                    bbox=(100, 120, 250, 420),
                ),
                VisionDetection(
                    label="bench",
                    confidence=0.83,
                    bbox=(500, 600, 900, 900),
                ),
            ),
        )

        common_batch = local_batch.to_common()

        self.assertEqual(common_batch.camera_id, "camera-01")
        self.assertEqual(
            (common_batch.image_width, common_batch.image_height), (1920, 1080)
        )
        self.assertEqual(
            [(item.label, item.camera_id) for item in common_batch.detections],
            [("person", "camera-01"), ("bench", "camera-01")],
        )
        self.assertTrue(
            all(isinstance(item, Detection) for item in common_batch.detections)
        )
        self.assertEqual(common_batch.detections[0].bbox, (100.0, 120.0, 250.0, 420.0))
        self.assertEqual(common_batch.detections[1].bbox, (500.0, 600.0, 900.0, 900.0))
        self.assertTrue(
            all(
                item.representative_pixel is None
                for item in common_batch.detections
            )
        )

    def test_preserves_missing_representative_pixel_in_local_serialization(self):
        detection = VisionDetection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
        )

        payload = detection.to_dict()

        self.assertIsNone(detection.representative_pixel)
        self.assertIsNone(payload["representative_pixel"])
        self.assertIsNone(VisionDetection.from_dict(payload).representative_pixel)

    def test_adapter_preserves_detection_details_but_not_batch_metadata(self):
        local_detection = VisionDetection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
            prompt="person near a bus stop",
            mask_rle={"counts": "abc", "size": [720, 1280]},
        )
        local_batch = VisionDetectionBatch(
            source_id="camera-01",
            image_width=1280,
            image_height=720,
            detections=(local_detection,),
            model_name="YOLOE-26N-Seg",
            inference_ms=12.3,
            timestamp_sec=5.0,
        )

        common_batch = local_batch.to_common()
        common_payload = asdict(common_batch)

        self.assertEqual(
            common_batch.detections[0].attributes,
            {
                "prompt": "person near a bus stop",
                "mask_rle": {"counts": "abc", "size": [720, 1280]},
            },
        )
        self.assertIsNone(common_batch.detections[0].representative_pixel)
        self.assertNotIn("model_name", common_payload)
        self.assertNotIn("inference_ms", common_payload)
        self.assertNotIn("timestamp_sec", common_payload)
        self.assertEqual(
            common_payload["detections"][0]["attributes"],
            {
                "prompt": "person near a bus stop",
                "mask_rle": {"counts": "abc", "size": [720, 1280]},
            },
        )

    def test_rejects_invalid_vision_detection(self):
        with self.assertRaises(ValueError):
            VisionDetection(
                label="person",
                confidence=1.1,
                bbox=(0, 0, 10, 10),
            )


if __name__ == "__main__":
    unittest.main()
