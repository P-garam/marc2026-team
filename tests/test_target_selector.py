"""Unit tests for agent.target_selector.TargetSelector (compatible with unittest & pytest)."""

import unittest
from agent.schemas import Detection, ParsedCommand, SelectedTarget
from agent.target_selector.selector import TargetSelector


class TestTargetSelector(unittest.TestCase):

    def test_select_target_basic_match(self):
        parsed = ParsedCommand(
            target="person",
            landmark="bench",
            relation="right",
            situation="normal"
        )
        detections = [
            Detection(label="bench", confidence=0.95, bbox=[10, 10, 50, 50]),
            Detection(label="person", confidence=0.88, bbox=[100, 120, 250, 420], near_landmark="bench"),
            Detection(label="person", confidence=0.90, bbox=[300, 300, 350, 400], near_landmark="taxi")
        ]
        selected = TargetSelector.select_target(parsed, detections)
        self.assertIsNotNone(selected)
        self.assertIsInstance(selected, SelectedTarget)
        self.assertEqual(selected.label, "person")
        self.assertEqual(selected.near_landmark, "bench")
        # Verify score is higher than the person near taxi due to landmark matching (+45 points)
        self.assertGreater(selected.selection_score, 90.0)
        self.assertIn("Proximity to 'bench'", selected.match_reason)

    def test_select_target_situation_priority(self):
        parsed = {"target": "person", "situation": "emergency"}
        detections = [
            {"label": "person", "confidence": 0.92, "situation": "normal", "bbox": [50, 50, 100, 200]},
            {"label": "person", "confidence": 0.85, "situation": "emergency", "bbox": [150, 150, 200, 250]}
        ]
        selected = TargetSelector.select_target(parsed, detections)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.situation, "emergency")
        self.assertIn("SAR match 'emergency'", selected.match_reason)

    def test_attribute_matching_bonus(self):
        parsed = {"target": "person", "landmark": "bench", "attributes": {"landmark_color": "red"}}
        detections = [
            {"label": "person", "confidence": 0.88, "near_landmark": "bench", "bbox": [10, 10, 50, 50], "attributes": {"landmark_color": "blue"}},
            {"label": "person", "confidence": 0.88, "near_landmark": "bench", "bbox": [100, 100, 150, 150], "attributes": {"landmark_color": "red"}}
        ]
        selected = TargetSelector.select_target(parsed, detections)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.attributes.get("landmark_color"), "red")
        self.assertIn("Color match", selected.match_reason)

    def test_representative_pixel_provided(self):
        target = Detection(label="person", confidence=0.9, bbox=[100, 120, 250, 420], representative_pixel=[175, 420])
        pix = TargetSelector.get_representative_pixel(target)
        self.assertEqual(pix, (175.0, 420.0))

    def test_representative_pixel_computed_bottom_center(self):
        target = {"bbox": [100, 100, 200, 300]}  # x_min=100, x_max=200, y_max=300
        pix = TargetSelector.get_representative_pixel(target)
        # Center X: (100+200)/2 = 150.0, Bottom Y: 300.0
        self.assertEqual(pix, (150.0, 300.0))

    def test_empty_detections(self):
        selected = TargetSelector.select_target({"target": "person"}, [])
        self.assertIsNone(selected)


if __name__ == "__main__":
    unittest.main()
