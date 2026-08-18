"""Multi-CCTV Stage 1 Mock E2E: Lightweight → select_camera → Precise → CT → Builder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from marc_sdk.types import GroundingResult

from agent.command_parser.parser import CommandParser
from agent.coordinate_transformer import (
    CameraIntrinsics,
    TransformFailure,
    make_mock_pose_provider,
    transform_selected_target,
)
from agent.result_builder import ResultBuildError, build_grounding_result
from agent.schemas import Detection, DetectionBatch
from agent.stage1_pipeline import run_stage1_mock_multi_camera
from agent.target_selector.selector import TargetSelector


INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)
RAW_COMMAND = "빨간 벤치 오른쪽에 있는 사람을 찾아라."

CAM_A = "rig_1_a"
CAM_B = "rig_2_b"
CAM_C = "rig_3_c"


def _batch(camera_id: str, detections) -> DetectionBatch:
    return DetectionBatch(
        camera_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=tuple(detections),
    )


class TestStage1MultiCameraMockE2E(unittest.TestCase):
    def test_selects_best_camera_and_builds_grounding_result(self):
        parsed = CommandParser.parse(RAW_COMMAND)

        # Camera A: person left of bench → relation mismatch (command wants right)
        lightweight_a = _batch(
            CAM_A,
            [
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(100.0, 400.0, 180.0, 500.0),
                    camera_id=CAM_A,
                    representative_pixel=(140.0, 500.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.85,
                    bbox=(400.0, 400.0, 500.0, 450.0),
                    camera_id=CAM_A,
                ),
            ],
        )
        # Camera B: landmark only
        lightweight_b = _batch(
            CAM_B,
            [
                Detection(
                    label="bench",
                    confidence=0.8,
                    bbox=(600.0, 400.0, 700.0, 450.0),
                    camera_id=CAM_B,
                ),
            ],
        )
        # Camera C: person to the right of bench (matches command)
        person_c = Detection(
            label="person",
            confidence=0.93,
            bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAM_C,
            representative_pixel=(740.0, 510.0),
        )
        bench_c = Detection(
            label="bench",
            confidence=0.88,
            bbox=(600.0, 400.0, 700.0, 450.0),
            camera_id=CAM_C,
        )
        lightweight_c = _batch(CAM_C, [person_c, bench_c])

        selection = TargetSelector.select_camera(
            parsed, [lightweight_a, lightweight_b, lightweight_c]
        )
        self.assertIsNotNone(selection)
        assert selection is not None
        self.assertEqual(selection.camera_id, CAM_C)

        # Precise batch for the selected camera (same detections for this mock).
        precise = _batch(CAM_C, [person_c, bench_c])
        self.assertEqual(precise.camera_id, selection.camera_id)

        result = run_stage1_mock_multi_camera(
            parsed,
            lightweight_batches=[lightweight_a, lightweight_b, lightweight_c],
            precise_batch=precise,
            intrinsics=INTRINSICS,
        )

        self.assertIsInstance(result, GroundingResult)
        self.assertEqual(result.camera_id, CAM_C)
        self.assertEqual(result.camera_id, selection.camera_id)
        self.assertEqual(result.camera_id, precise.camera_id)
        self.assertEqual(result.target_type, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "right")
        self.assertEqual(len(result.target_coord), 3)
        self.assertEqual(len(result.anchor_coord), 3)
        self.assertNotEqual(result.target_coord, [0.0, 0.0, 0.0])

    def test_precise_batch_camera_mismatch_fails(self):
        parsed = CommandParser.parse(RAW_COMMAND)
        person = Detection(
            label="person",
            confidence=0.9,
            bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAM_C,
            representative_pixel=(740.0, 510.0),
        )
        bench = Detection(
            label="bench",
            confidence=0.85,
            bbox=(600.0, 400.0, 700.0, 450.0),
            camera_id=CAM_C,
        )
        lightweight = _batch(CAM_C, [person, bench])
        wrong_precise = _batch(
            CAM_A,
            [
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(700.0, 460.0, 780.0, 510.0),
                    camera_id=CAM_A,
                    representative_pixel=(740.0, 510.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.85,
                    bbox=(600.0, 400.0, 700.0, 450.0),
                    camera_id=CAM_A,
                ),
            ],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            run_stage1_mock_multi_camera(
                parsed,
                lightweight_batches=[lightweight],
                precise_batch=wrong_precise,
                intrinsics=INTRINSICS,
            )
        self.assertEqual(ctx.exception.which, "camera_id")


class TestStage1FailureFallbackE2E(unittest.TestCase):
    def test_landmark_not_required_command_builds_result(self):
        parsed = CommandParser.parse("사람을 찾아라.")
        self.assertIsNone(parsed.landmark)

        person = Detection(
            label="person",
            confidence=0.92,
            bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAM_C,
            representative_pixel=(740.0, 510.0),
        )
        batch = _batch(CAM_C, [person])
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        assert selected is not None

        provider = make_mock_pose_provider(camera_ids=[CAM_C])
        coords = transform_selected_target(selected, batch, INTRINSICS, provider)

        self.assertTrue(coords.target.ok)
        self.assertIs(
            coords.anchor.failure, TransformFailure.LANDMARK_NOT_REQUIRED
        )
        self.assertIsNotNone(coords.target_coord_for_submission())
        self.assertIsNotNone(coords.anchor_coord_for_submission())
        self.assertEqual(
            coords.target_coord_for_submission(),
            coords.anchor_coord_for_submission(),
        )

        result = build_grounding_result(
            parsed, selected, coords, precise_batch=batch
        )
        self.assertEqual(result.camera_id, CAM_C)
        self.assertEqual(result.target_coord, result.anchor_coord)
        self.assertNotEqual(result.target_coord, [0.0, 0.0, 0.0])

    def test_unavailable_submission_raises_result_build_error(self):
        from agent.coordinate_transformer import GroundingCoords, TransformResult

        parsed = CommandParser.parse(RAW_COMMAND)
        person = Detection(
            label="person",
            confidence=0.9,
            bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAM_C,
            representative_pixel=(740.0, 510.0),
        )
        bench = Detection(
            label="bench",
            confidence=0.85,
            bbox=(600.0, 400.0, 700.0, 450.0),
            camera_id=CAM_C,
        )
        batch = _batch(CAM_C, [person, bench])
        selected = TargetSelector.select_target(parsed, batch)
        assert selected is not None

        coords = GroundingCoords(
            target=TransformResult.failed(TransformFailure.NO_INTRINSICS),
            anchor=TransformResult.failed(TransformFailure.NO_INTRINSICS),
        )
        with self.assertRaises(ResultBuildError):
            build_grounding_result(parsed, selected, coords, precise_batch=batch)


if __name__ == "__main__":
    unittest.main()
