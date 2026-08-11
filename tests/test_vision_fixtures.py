"""Contract checks for reusable Vision/Selector synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from agent.schemas import Detection, DetectionBatch


FIXTURE_PATH = (
    Path(__file__).parent
    / "fixtures"
    / "vision"
    / "multi_camera_detection_batches.json"
)


def load_multi_camera_batches() -> tuple[DetectionBatch, ...]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    batches = []
    for batch_payload in payload["batches"]:
        detections = []
        for detection_payload in batch_payload["detections"]:
            normalized = dict(detection_payload)
            normalized["bbox"] = tuple(normalized["bbox"])
            if normalized["representative_pixel"] is not None:
                normalized["representative_pixel"] = tuple(
                    normalized["representative_pixel"]
                )
            detections.append(Detection(**normalized))
        batches.append(
            DetectionBatch(
                camera_id=batch_payload["camera_id"],
                image_width=batch_payload["image_width"],
                image_height=batch_payload["image_height"],
                detections=tuple(detections),
            )
        )
    return tuple(batches)


class VisionFixtureTests(unittest.TestCase):
    def test_fixture_covers_selector_pair_scoring_cases(self):
        batches = load_multi_camera_batches()

        camera_a = batches[0]
        self.assertGreaterEqual(
            sum(item.label == "person" for item in camera_a.detections), 2
        )
        self.assertTrue(any(item.label == "bench" for item in camera_a.detections))

        target_presence = [
            any(item.label == "person" for item in batch.detections)
            for batch in batches
        ]
        self.assertEqual(target_presence, [True, False, True])

    def test_fixture_keeps_each_detection_in_its_camera_batch(self):
        for batch in load_multi_camera_batches():
            self.assertTrue(
                all(
                    detection.camera_id == batch.camera_id
                    for detection in batch.detections
                )
            )


if __name__ == "__main__":
    unittest.main()
