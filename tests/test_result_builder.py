"""Unit tests for Result Builder → marc_sdk.GroundingResult."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401  # test-only; must precede marc_sdk imports

from marc_sdk.types import GroundingResult

from agent.result_builder import ResultBuildError, build_grounding_result
from agent.result_builder.ct_contract import (
    GroundingCoords,
    TransformFailure,
    TransformResult,
    WorldPoint,
)
from agent.schemas import Detection, ParsedCommand, SelectedTarget


CAMERA_ID = "rig_3_b"


def _parsed(**overrides) -> ParsedCommand:
    base = dict(
        raw_command="빨간 벤치 오른쪽에 있는 사람을 찾아라.",
        target="person",
        landmark="bench",
        relation="right",
        situation=None,
    )
    base.update(overrides)
    return ParsedCommand(**base)


def _selected(**overrides) -> SelectedTarget:
    detection = Detection(
        label="person",
        confidence=0.91,
        bbox=(700.0, 460.0, 780.0, 510.0),
        camera_id=CAMERA_ID,
        representative_pixel=(740.0, 510.0),
    )
    landmark = Detection(
        label="bench",
        confidence=0.88,
        bbox=(600.0, 400.0, 700.0, 450.0),
        camera_id=CAMERA_ID,
    )
    base = dict(
        detection=detection,
        representative_pixel=(740.0, 510.0),
        selection_score=1.0,
        landmark_detection=landmark,
        match_reason="test",
        landmark="bench",
        relation="right",
        situation=None,
    )
    base.update(overrides)
    return SelectedTarget(**base)


class TestBuildGroundingResultSuccess(unittest.TestCase):
    def test_successful_coords_produce_sdk_grounding_result(self):
        parsed = _parsed()
        selected = _selected()
        coords = GroundingCoords(
            target=TransformResult.success(WorldPoint(-59.2, 148.8, 16.5)),
            anchor=TransformResult.success(WorldPoint(-59.92, 149.28, 16.5)),
        )

        result = build_grounding_result(parsed, selected, coords)

        self.assertIsInstance(result, GroundingResult)
        self.assertEqual(result.camera_id, CAMERA_ID)
        self.assertEqual(result.target_type, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "right")
        self.assertIsNone(result.situation)
        self.assertEqual(result.target_coord, [-59.2, 148.8, 16.5])
        self.assertEqual(result.anchor_coord, [-59.92, 149.28, 16.5])

    def test_target_type_comes_from_parsed_command_not_detection_label(self):
        parsed = _parsed(target="cola_can")
        selected = _selected(
            detection=Detection(
                label="person",
                confidence=0.5,
                bbox=(0.0, 0.0, 10.0, 10.0),
                camera_id=CAMERA_ID,
            ),
            landmark="bench",
            relation="near",
        )
        coords = GroundingCoords(
            target=TransformResult.success(WorldPoint(1.0, 2.0, 3.0)),
            anchor=TransformResult.success(WorldPoint(4.0, 5.0, 6.0)),
        )

        result = build_grounding_result(parsed, selected, coords)
        self.assertEqual(result.target_type, "cola_can")

    def test_sdk_landmark_field_maps_none_to_empty_string(self):
        """SDK ``landmark`` is ``str`` (default ``""``). This is field mapping only.

        It is not the landmark-absent command submission policy. That case is
        still pending CT's ``LANDMARK_NOT_REQUIRED`` / ``LANDMARK_NOT_DETECTED``
        split; see ``TestLandmarkAbsentPolicyPending``.
        """
        parsed = _parsed(landmark=None, relation=None)
        selected = _selected(landmark=None, relation=None, landmark_detection=None)
        coords = GroundingCoords(
            target=TransformResult.success(WorldPoint(1.0, 2.0, 3.0)),
            anchor=TransformResult.success(WorldPoint(1.0, 2.0, 3.0)),
        )

        result = build_grounding_result(parsed, selected, coords)
        self.assertEqual(result.landmark, "")


class TestBuildGroundingResultFailures(unittest.TestCase):
    def test_target_failure_does_not_emit_grounding_result(self):
        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.NO_EXTRINSIC),
            anchor=TransformResult.success(WorldPoint(1.0, 2.0, 3.0)),
        )

        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(_parsed(), _selected(), coords)

        self.assertEqual(ctx.exception.which, "target")
        self.assertIs(ctx.exception.failure, TransformFailure.NO_EXTRINSIC)

    def test_anchor_failure_does_not_emit_grounding_result(self):
        coords = GroundingCoords(
            target=TransformResult.success(WorldPoint(1.0, 2.0, 3.0)),
            anchor=TransformResult.failed(TransformFailure.NO_LANDMARK),
        )

        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(_parsed(), _selected(), coords)

        self.assertEqual(ctx.exception.which, "anchor")
        self.assertIs(ctx.exception.failure, TransformFailure.NO_LANDMARK)

    def test_failure_does_not_invent_zero_coordinates(self):
        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.NO_GROUND_HEIGHT),
            anchor=TransformResult.failed(TransformFailure.NO_GROUND_HEIGHT),
        )

        with self.assertRaises(ResultBuildError):
            build_grounding_result(_parsed(), _selected(), coords)


class TestLandmarkAbsentPolicyPending(unittest.TestCase):
    """Landmark-absent commands currently yield CT ``NO_LANDMARK`` on anchor.

    Final GroundingResult policy waits on CT's planned
    ``LANDMARK_NOT_REQUIRED`` / ``LANDMARK_NOT_DETECTED`` split. Until then the
    Builder refuses to invent a success path.
    """

    def test_current_no_landmark_anchor_is_not_treated_as_success(self):
        parsed = _parsed(landmark=None, relation=None)
        selected = _selected(landmark=None, relation=None, landmark_detection=None)
        coords = GroundingCoords(
            target=TransformResult.success(WorldPoint(-60.0, 150.0, 16.5)),
            anchor=TransformResult.failed(TransformFailure.NO_LANDMARK),
        )

        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(parsed, selected, coords)

        self.assertEqual(ctx.exception.which, "anchor")
        self.assertIs(ctx.exception.failure, TransformFailure.NO_LANDMARK)


if __name__ == "__main__":
    unittest.main()
