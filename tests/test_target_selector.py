"""Unit tests for agent.target_selector.TargetSelector (compatible with unittest & pytest)."""

import unittest
from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget
from agent.target_selector.selector import TargetSelector


class TestTargetSelector(unittest.TestCase):

    def test_select_target_basic_match(self):
        parsed = ParsedCommand(
            raw_command="빨간 벤치 오른쪽에 있는 사람을 찾아라.",
            target="person",
            landmark="bench",
            relation="right",
            situation="normal"
        )
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="bench", confidence=0.95, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.88, bbox=(100.0, 120.0, 250.0, 420.0), camera_id="cam_01", near_landmark="bench"),
                Detection(label="person", confidence=0.90, bbox=(300.0, 300.0, 350.0, 400.0), camera_id="cam_01", near_landmark="taxi")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertIsInstance(selected, SelectedTarget)
        self.assertEqual(selected.detection.label, "person")
        self.assertEqual(selected.detection.near_landmark, "bench")
        # Verify score is higher than the person near taxi due to landmark matching (+45 points)
        self.assertGreater(selected.selection_score, 90.0)
        self.assertIn("Proximity to 'bench'", selected.match_reason)

    def test_select_target_situation_priority(self):
        parsed = ParsedCommand(raw_command="응급 환자", target="person", situation="emergency")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="person", confidence=0.92, situation="normal", bbox=(50.0, 50.0, 100.0, 200.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.85, situation="emergency", bbox=(150.0, 150.0, 200.0, 250.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.situation, "emergency")
        self.assertIn("SAR match 'emergency'", selected.match_reason)

    def test_attribute_matching_bonus(self):
        parsed = ParsedCommand(
            raw_command="빨간 벤치",
            target="person",
            landmark="bench",
            attributes={"landmark_color": "red"}
        )
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="person", confidence=0.88, near_landmark="bench", bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01", attributes={"landmark_color": "blue"}),
                Detection(label="person", confidence=0.88, near_landmark="bench", bbox=(100.0, 100.0, 150.0, 150.0), camera_id="cam_01", attributes={"landmark_color": "red"})
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.attributes.get("landmark_color"), "red")
        self.assertIn("Color match", selected.match_reason)

    def test_representative_pixel_provided(self):
        target = Detection(label="person", confidence=0.9, bbox=(100.0, 120.0, 250.0, 420.0), camera_id="cam_01", representative_pixel=(175.0, 420.0))
        pix = TargetSelector.get_representative_pixel(target)
        self.assertEqual(pix, (175.0, 420.0))

    def test_representative_pixel_computed_bottom_center(self):
        target = Detection(label="person", confidence=0.9, bbox=(100.0, 100.0, 200.0, 300.0), camera_id="cam_01")
        pix = TargetSelector.get_representative_pixel(target)
        # Center X: (100+200)/2 = 150.0, Bottom Y: 300.0
        self.assertEqual(pix, (150.0, 300.0))

    def test_empty_detections(self):
        selected = TargetSelector.select_target(
            ParsedCommand(raw_command="사람", target="person"), 
            DetectionBatch(camera_id="cam_01", detections=[])
        )
        self.assertIsNone(selected)


if __name__ == "__main__":
    unittest.main()
