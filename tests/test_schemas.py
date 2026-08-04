"""Tests for the shared Stage 1 interface v0.1 contracts."""

from __future__ import annotations

import unittest

from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget


class SharedSchemaTests(unittest.TestCase):
    def test_parsed_command_round_trip_preserves_optional_fields(self):
        command = ParsedCommand(
            raw_command="버스 정류장 근처 사람",
            target="person",
            landmark="bus stop",
            relation="near",
            situation=None,
            attributes={"language": "ko"},
        )

        self.assertEqual(ParsedCommand.from_dict(command.to_dict()), command)

    def test_detection_defaults_representative_pixel_to_bottom_center(self):
        detection = Detection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
            camera_id="camera-01",
        )

        self.assertEqual(detection.representative_pixel, (175.0, 420.0))

    def test_detection_batch_rejects_mixed_camera_ids(self):
        detection = Detection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
            camera_id="camera-02",
        )

        with self.assertRaises(ValueError):
            DetectionBatch(camera_id="camera-01", detections=(detection,))

    def test_selected_target_retains_source_detection(self):
        detection = Detection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
            camera_id="camera-01",
        )
        selected = SelectedTarget(
            detection=detection,
            representative_pixel=detection.representative_pixel,
            selection_score=0.95,
            match_reason="target and landmark matched",
            landmark="bus stop",
            relation="near",
        )

        self.assertEqual(SelectedTarget.from_dict(selected.to_dict()), selected)
        self.assertIs(selected.detection, detection)


if __name__ == "__main__":
    unittest.main()
