"""Runtime orchestration tests (no ROS / YOLO / MARC server required).

Exercises Command → Parser → Lightweight → select_camera → Precise →
select_target → CT mock boundary → Builder → GroundingResult via
``Stage1RuntimePipeline`` injection hooks.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List, Sequence

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
from agent.result_builder import ResultBuildError
from agent.schemas import Detection, DetectionBatch
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.vision_detector import RGBFrame


CAM = "rig_1_a"
INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)


def _frame(camera_id: str = CAM) -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=2,
        height=2,
        data=bytes(2 * 2 * 3),
    )


def _batch(camera_id: str, detections: Sequence[Detection]) -> DetectionBatch:
    return DetectionBatch(
        camera_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=tuple(detections),
    )


def _pipeline(
    *,
    lightweight: Sequence[DetectionBatch],
    precise: DetectionBatch,
) -> Stage1RuntimePipeline:
    light_calls: List[int] = []
    precise_calls: List[str] = []

    def frame_provider(_client):
        return [_frame(batch.camera_id) for batch in lightweight]

    def precise_frame_provider(_client, camera_id: str):
        return _frame(camera_id)

    def lightweight_vision(frames: Sequence[RGBFrame]):
        light_calls.append(len(frames))
        return list(lightweight)

    def precise_vision(frame: RGBFrame):
        precise_calls.append(frame.camera_id)
        # Precise must be a distinct batch object path — never return lightweight.
        return precise

    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=[CAM, precise.camera_id]),
        frame_provider=frame_provider,
        precise_frame_provider=precise_frame_provider,
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lightweight_vision,
        precise_vision=precise_vision,
    )
    pipeline._light_calls = light_calls  # type: ignore[attr-defined]
    pipeline._precise_calls = precise_calls  # type: ignore[attr-defined]
    return pipeline


class TestStage1RuntimeCaseABC(unittest.TestCase):
    def test_case_a_mug_selects_red_mug_label(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.91,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.88,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.95,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise)
        result = pipeline.run(command, client=object(), round=1, total_rounds=3)

        self.assertEqual(result.target_type, "mug")
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline.last_trace.selected_target_label, "red mug")
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertIsNotNone(result.target_coord)
        self.assertIsNotNone(result.anchor_coord)
        self.assertGreater(pipeline.last_trace.timings.total_ms, 0.0)

    def test_case_b_sunblock_selects_small_white_bottle(self):
        command = "Find the sunblock beside the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="small white bottle",
                    confidence=0.9,
                    bbox=(120.0, 120.0, 180.0, 220.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 220.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="small white bottle",
                    confidence=0.93,
                    bbox=(120.0, 120.0, 180.0, 220.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 220.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise)
        result = pipeline.run(command, client=object())

        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.selected_target_label, "small white bottle")
        self.assertEqual(result.camera_id, CAM)

    def test_case_c_unknown_target_fails_without_arbitrary_selection(self):
        command = "Find the unicorn next to the bench."
        distractor = _batch(
            CAM,
            [
                Detection(
                    label="person",
                    confidence=0.99,
                    bbox=(100.0, 100.0, 200.0, 300.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 300.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[distractor], precise=distractor)
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "parser")
        self.assertEqual(pipeline.last_trace.parsed_target, "unknown")
        self.assertIsNone(pipeline.last_trace.selected_camera_id)
        self.assertEqual(pipeline._precise_calls, [])


class TestStage1RuntimePreciseNotReused(unittest.TestCase):
    def test_precise_vision_runs_after_camera_selection(self):
        command = "Find the mug on the picnic table."
        other = "rig_2_b"
        light_a = _batch(
            other,
            [
                Detection(
                    label="picnic table",
                    confidence=0.5,
                    bbox=(10.0, 10.0, 20.0, 20.0),
                    camera_id=other,
                ),
            ],
        )
        light_b = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.92,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        # Precise detections differ from lightweight (higher conf / extra fields path).
        precise = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.99,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.97,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light_a, light_b], precise=precise)
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertEqual(pipeline.last_trace.lightweight_camera_count, 2)
        self.assertEqual(pipeline.last_trace.precise_detection_count, 2)
        # Latency fields populated for bottleneck inspection.
        timings = pipeline.last_trace.timings
        self.assertGreaterEqual(timings.parser_ms, 0.0)
        self.assertGreaterEqual(timings.lightweight_ms, 0.0)
        self.assertGreaterEqual(timings.select_camera_ms, 0.0)
        self.assertGreaterEqual(timings.precise_ms, 0.0)
        self.assertGreaterEqual(timings.select_target_ms, 0.0)
        self.assertGreaterEqual(timings.ct_ms, 0.0)
        self.assertGreaterEqual(timings.builder_ms, 0.0)
        self.assertGreater(timings.total_ms, 0.0)


class TestStage1RuntimeCameraIdMismatch(unittest.TestCase):
    def test_precise_batch_camera_mismatch_fails(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        wrong = _batch(
            "wrong_cam",
            [
                Detection(
                    label="red mug",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id="wrong_cam",
                    representative_pixel=(150.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=wrong)
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_id")


if __name__ == "__main__":
    unittest.main()
