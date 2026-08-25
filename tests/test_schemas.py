"""Contract tests for the Stage 1 common schema v0.1 (see docs/interfaces.md).

These cover only the shape of the shared dataclasses: required fields, defaults,
and that optional fields may be omitted. No module implementation is exercised.
"""

import unittest
from dataclasses import fields

from agent.schemas import (
    Detection,
    DetectionBatch,
    ParsedCommand,
    SelectedTarget,
    normalize_label,
)


def _field_names(cls):
    return {f.name for f in fields(cls)}


class TestParsedCommand(unittest.TestCase):
    def test_field_set(self):
        self.assertEqual(
            _field_names(ParsedCommand),
            {"raw_command", "target", "landmark", "relation", "situation", "attributes"},
        )

    def test_optional_fields_default(self):
        cmd = ParsedCommand(raw_command="Find the mug on the picnic table.", target="mug")
        self.assertIsNone(cmd.landmark)
        self.assertIsNone(cmd.relation)
        self.assertIsNone(cmd.situation)
        self.assertEqual(cmd.attributes, {})

    def test_attributes_not_shared_between_instances(self):
        first = ParsedCommand(raw_command="a", target="mug")
        second = ParsedCommand(raw_command="b", target="tumbler")
        first.attributes["color"] = "red"
        self.assertEqual(second.attributes, {})


class TestDetection(unittest.TestCase):
    def test_field_set(self):
        self.assertEqual(
            _field_names(Detection),
            {
                "label",
                "confidence",
                "bbox",
                "camera_id",
                "representative_pixel",
                "near_landmark",
                "situation",
                "attributes",
            },
        )

    def test_required_fields_only(self):
        det = Detection(
            label="mug",
            confidence=0.9,
            bbox=(1.0, 2.0, 3.0, 4.0),
            camera_id="rig_1_a",
        )
        self.assertIsNone(det.representative_pixel)
        self.assertIsNone(det.near_landmark)
        self.assertIsNone(det.situation)
        self.assertEqual(det.attributes, {})

    def test_camera_id_is_required(self):
        with self.assertRaises(TypeError):
            Detection(label="mug", confidence=0.9, bbox=(1.0, 2.0, 3.0, 4.0))


class TestDetectionBatch(unittest.TestCase):
    def test_field_set(self):
        self.assertEqual(
            _field_names(DetectionBatch),
            {"camera_id", "image_width", "image_height", "detections", "scene_attributes"},
        )

    def test_defaults(self):
        batch = DetectionBatch(camera_id="rig_1_a")
        self.assertIsNone(batch.image_width)
        self.assertIsNone(batch.image_height)
        self.assertEqual(list(batch.detections), [])
        self.assertEqual(batch.scene_attributes, {})

    def test_carries_camera_metadata(self):
        det = Detection(
            label="mug",
            confidence=0.9,
            bbox=(1.0, 2.0, 3.0, 4.0),
            camera_id="rig_1_a",
        )
        batch = DetectionBatch(
            camera_id="rig_1_a",
            image_width=1920,
            image_height=1080,
            detections=[det],
        )
        self.assertEqual(batch.camera_id, det.camera_id)
        self.assertEqual((batch.image_width, batch.image_height), (1920, 1080))


class TestSelectedTarget(unittest.TestCase):
    def test_field_set(self):
        self.assertEqual(
            _field_names(SelectedTarget),
            {
                "detection",
                "representative_pixel",
                "selection_score",
                "landmark_detection",
                "match_reason",
                "landmark",
                "relation",
                "situation",
            },
        )

    def test_landmark_detection_defaults_to_none(self):
        det = Detection(
            label="mug",
            confidence=0.9,
            bbox=(1.0, 2.0, 3.0, 4.0),
            camera_id="rig_1_a",
        )
        selected = SelectedTarget(
            detection=det,
            representative_pixel=(2.0, 4.0),
            selection_score=1.0,
        )
        self.assertIsNone(selected.landmark_detection)
        self.assertEqual(selected.match_reason, "")
        self.assertIsNone(selected.landmark)
        self.assertIsNone(selected.relation)
        self.assertIsNone(selected.situation)

    def test_landmark_detection_holds_a_detection(self):
        target = Detection(
            label="mug",
            confidence=0.9,
            bbox=(1.0, 2.0, 3.0, 4.0),
            camera_id="rig_1_a",
        )
        landmark = Detection(
            label="picnic_table",
            confidence=0.8,
            bbox=(0.0, 0.0, 9.0, 9.0),
            camera_id="rig_1_a",
        )
        selected = SelectedTarget(
            detection=target,
            representative_pixel=(2.0, 4.0),
            selection_score=1.0,
            landmark_detection=landmark,
            landmark="picnic_table",
            relation="on",
        )
        self.assertEqual(selected.landmark_detection.label, "picnic_table")
        self.assertEqual(
            selected.landmark_detection.camera_id, selected.detection.camera_id
        )


class TestNormalizeLabel(unittest.TestCase):
    def test_fire_hydrant_canonicalizes_to_hydrant(self):
        self.assertEqual(normalize_label("fire hydrant"), "hydrant")
        self.assertEqual(normalize_label("Fire Hydrant"), "hydrant")
        self.assertEqual(normalize_label("fire_hydrant"), "hydrant")

    def test_hydrant_stays_hydrant(self):
        self.assertEqual(normalize_label("hydrant"), "hydrant")

    def test_existing_synonyms_unchanged(self):
        self.assertEqual(normalize_label("picnic table"), "picnic table")
        self.assertEqual(normalize_label("picnic_table"), "picnic table")
        self.assertEqual(normalize_label("bench"), "bench")
        self.assertEqual(normalize_label("parking lot"), "parking lot")
        self.assertEqual(normalize_label("trash can"), "trash can")
        self.assertEqual(normalize_label("red mug"), "mug")
        self.assertEqual(normalize_label("pencil case"), "pencilcase")
        self.assertEqual(normalize_label("sunscreen bottle"), "sunblock")


if __name__ == "__main__":
    unittest.main()
