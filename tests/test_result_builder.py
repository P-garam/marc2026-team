"""Unit tests for Result Builder → marc_sdk.GroundingResult (CT v0.2)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401  # test-only; must precede marc_sdk imports

from marc_sdk.types import GroundingResult

from agent.coordinate_transformer import (
    CoordSource,
    GroundingCoords,
    SubmissionCoord,
    TransformFailure,
    TransformResult,
    WorldPoint,
)
from agent.result_builder import ResultBuildError, build_grounding_result
from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget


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


def _batch(camera_id: str = CAMERA_ID) -> DetectionBatch:
    return DetectionBatch(
        camera_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=(),
    )


def _direct(point: WorldPoint) -> SubmissionCoord:
    return SubmissionCoord(point=point, source=CoordSource.DIRECT)


def _coords_success(
    target: WorldPoint,
    anchor: WorldPoint,
) -> GroundingCoords:
    return GroundingCoords(
        target=TransformResult.success(target),
        anchor=TransformResult.success(anchor),
        target_submission=_direct(target),
        anchor_submission=_direct(anchor),
    )


class TestBuildGroundingResultSuccess(unittest.TestCase):
    def test_successful_coords_produce_sdk_grounding_result(self):
        target = WorldPoint(-59.2, 148.8, 16.5)
        anchor = WorldPoint(-59.92, 149.28, 16.5)
        result = build_grounding_result(
            _parsed(),
            _selected(),
            _coords_success(target, anchor),
            precise_batch=_batch(),
        )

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
        result = build_grounding_result(
            parsed,
            selected,
            _coords_success(WorldPoint(1.0, 2.0, 3.0), WorldPoint(4.0, 5.0, 6.0)),
            precise_batch=_batch(),
        )
        self.assertEqual(result.target_type, "cola_can")

    def test_sdk_landmark_field_maps_none_to_empty_string(self):
        parsed = _parsed(landmark=None, relation=None)
        selected = _selected(landmark=None, relation=None, landmark_detection=None)
        point = WorldPoint(1.0, 2.0, 3.0)
        result = build_grounding_result(
            parsed,
            selected,
            _coords_success(point, point),
            precise_batch=_batch(),
        )
        self.assertEqual(result.landmark, "")

    def test_camera_id_comes_from_precise_batch(self):
        result = build_grounding_result(
            _parsed(),
            _selected(),
            _coords_success(WorldPoint(1.0, 2.0, 3.0), WorldPoint(4.0, 5.0, 6.0)),
            precise_batch=_batch(CAMERA_ID),
            camera_selection_id=CAMERA_ID,
        )
        self.assertEqual(result.camera_id, CAMERA_ID)


class TestSubmissionFallbackAndFailures(unittest.TestCase):
    def test_landmark_not_required_uses_submission_not_diagnostic_ok(self):
        """Diagnostic anchor may fail; submission still carries target via OTHER_SIDE."""
        point = WorldPoint(-60.0, 150.0, 16.5)
        coords = GroundingCoords(
            target=TransformResult.success(point),
            anchor=TransformResult.failed(TransformFailure.LANDMARK_NOT_REQUIRED),
            target_submission=_direct(point),
            anchor_submission=SubmissionCoord(
                point=point, source=CoordSource.OTHER_SIDE
            ),
        )
        parsed = _parsed(landmark=None, relation=None)
        selected = _selected(landmark=None, relation=None, landmark_detection=None)

        result = build_grounding_result(
            parsed, selected, coords, precise_batch=_batch()
        )
        self.assertEqual(result.target_coord, [-60.0, 150.0, 16.5])
        self.assertEqual(result.anchor_coord, [-60.0, 150.0, 16.5])

    def test_fallback_submission_still_builds_grounding_result(self):
        """Any non-DIRECT source is fine; Builder must not require a specific source."""
        point = WorldPoint(-59.5, 149.0, 16.5)
        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.RAY_PARALLEL_TO_GROUND),
            anchor=TransformResult.failed(TransformFailure.RAY_PARALLEL_TO_GROUND),
            target_submission=SubmissionCoord(
                point=point, source=CoordSource.IMAGE_BOTTOM
            ),
            anchor_submission=SubmissionCoord(
                point=point, source=CoordSource.IMAGE_BOTTOM
            ),
        )
        result = build_grounding_result(
            _parsed(), _selected(), coords, precise_batch=_batch()
        )
        self.assertEqual(result.target_coord, [-59.5, 149.0, 16.5])
        self.assertEqual(result.anchor_coord, [-59.5, 149.0, 16.5])

    def test_missing_submission_raises_without_zero_coords(self):
        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.NO_GROUND_HEIGHT),
            anchor=TransformResult.failed(TransformFailure.NO_GROUND_HEIGHT),
            # default submission is UNAVAILABLE / None
        )
        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(_parsed(), _selected(), coords, precise_batch=_batch())
        self.assertEqual(ctx.exception.which, "target")
        self.assertNotEqual(getattr(ctx.exception, "coords", None), [0.0, 0.0, 0.0])

    def test_target_submission_none_raises(self):
        point = WorldPoint(1.0, 2.0, 3.0)
        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.NO_EXTRINSIC),
            anchor=TransformResult.success(point),
            target_submission=SubmissionCoord(source=CoordSource.UNAVAILABLE),
            anchor_submission=_direct(point),
        )
        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(_parsed(), _selected(), coords, precise_batch=_batch())
        self.assertEqual(ctx.exception.which, "target")

    def test_anchor_submission_none_raises(self):
        point = WorldPoint(1.0, 2.0, 3.0)
        coords = GroundingCoords(
            target=TransformResult.success(point),
            anchor=TransformResult.failed(TransformFailure.LANDMARK_NOT_DETECTED),
            target_submission=_direct(point),
            anchor_submission=SubmissionCoord(source=CoordSource.UNAVAILABLE),
        )
        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(_parsed(), _selected(), coords, precise_batch=_batch())
        self.assertEqual(ctx.exception.which, "anchor")

    def test_camera_id_mismatch_raises(self):
        coords = _coords_success(WorldPoint(1.0, 2.0, 3.0), WorldPoint(4.0, 5.0, 6.0))
        with self.assertRaises(ResultBuildError) as ctx:
            build_grounding_result(
                _parsed(),
                _selected(),
                coords,
                precise_batch=_batch("other_cam"),
            )
        self.assertEqual(ctx.exception.which, "camera_id")

    def test_builder_does_not_reference_bbox_bottom_by_name(self):
        import inspect
        import agent.result_builder.builder as builder

        source = inspect.getsource(builder)
        self.assertNotIn("BBOX_BOTTOM", source)
        self.assertNotIn("bbox_bottom", source)


if __name__ == "__main__":
    unittest.main()
