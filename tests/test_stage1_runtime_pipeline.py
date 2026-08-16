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
    mug_rescue: DetectionBatch | None = None,
    mug_camera_rescue: Sequence[DetectionBatch] | None = None,
    frames: Sequence[RGBFrame] | None = None,
) -> Stage1RuntimePipeline:
    light_calls: List[int] = []
    precise_calls: List[str] = []
    mug_rescue_calls: List[str] = []
    mug_camera_rescue_calls: List[List[str]] = []

    frame_list = list(frames) if frames is not None else [
        _frame(batch.camera_id) for batch in lightweight
    ]

    def frame_provider(_client):
        return list(frame_list)

    def precise_frame_provider(_client, camera_id: str):
        return _frame(camera_id)

    def lightweight_vision(frames_in: Sequence[RGBFrame]):
        light_calls.append(len(frames_in))
        return list(lightweight)

    def precise_vision(frame: RGBFrame):
        precise_calls.append(frame.camera_id)
        # Precise must be a distinct batch object path — never return lightweight.
        return precise

    def mug_rescue_vision(frame: RGBFrame):
        mug_rescue_calls.append(frame.camera_id)
        assert mug_rescue is not None
        if mug_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return mug_rescue

    def mug_camera_rescue_vision(frames_in: Sequence[RGBFrame]):
        mug_camera_rescue_calls.append([frame.camera_id for frame in frames_in])
        assert mug_camera_rescue is not None
        by_id = {batch.camera_id: batch for batch in mug_camera_rescue}
        return [
            by_id.get(frame.camera_id, _batch(frame.camera_id, []))
            for frame in frames_in
        ]

    camera_ids = sorted(
        {
            *(batch.camera_id for batch in lightweight),
            precise.camera_id,
            *([mug_rescue.camera_id] if mug_rescue is not None else []),
            *(batch.camera_id for batch in (mug_camera_rescue or ())),
            *(frame.camera_id for frame in frame_list),
        }
    )
    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=camera_ids or [CAM]),
        frame_provider=frame_provider,
        precise_frame_provider=precise_frame_provider,
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lightweight_vision,
        precise_vision=precise_vision,
        mug_rescue_vision=mug_rescue_vision if mug_rescue is not None else None,
        mug_camera_rescue_vision=(
            mug_camera_rescue_vision if mug_camera_rescue is not None else None
        ),
    )
    pipeline._light_calls = light_calls  # type: ignore[attr-defined]
    pipeline._precise_calls = precise_calls  # type: ignore[attr-defined]
    pipeline._mug_rescue_calls = mug_rescue_calls  # type: ignore[attr-defined]
    pipeline._mug_camera_rescue_calls = mug_camera_rescue_calls  # type: ignore[attr-defined]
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


class TestStage1RuntimeMugRescue(unittest.TestCase):
    def test_person_normal_path_never_calls_mug_rescue(self):
        command = "Find the person near the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 300.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 300.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = light
        # If rescue were wrongly invoked, this would fail on missing mug_rescue batch.
        pipeline = _pipeline(lightweight=[light], precise=precise)
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "person")
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertEqual(pipeline._mug_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_mug_rescue)

    def test_mug_normal_success_skips_rescue(self):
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
        precise = light
        unused_rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.99,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light], precise=precise, mug_rescue=unused_rescue
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline._mug_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_mug_rescue)

    def test_mug_precise_miss_triggers_rescue_once_on_selected_camera(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        # Normal precise sees landmark only — select_target misses mug.
        precise = light
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.32,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                    attributes={"prompt": "red mug"},
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise, mug_rescue=rescue)
        result = pipeline.run(command, client=object())

        self.assertEqual(result.target_type, "mug")
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertEqual(pipeline._mug_rescue_calls, [CAM])
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_mug_rescue)
        # Landmark from precise is preserved for downstream select_target.
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")

    def test_mug_rescue_failure_does_not_retry_or_fake_target(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = light
        empty_rescue = _batch(CAM, [])
        pipeline = _pipeline(
            lightweight=[light], precise=precise, mug_rescue=empty_rescue
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "target_selection")
        self.assertEqual(pipeline._mug_rescue_calls, [CAM])
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_mug_rescue)

    def test_camera_selection_failure_without_usable_camera_rescue(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        pipeline = _pipeline(
            lightweight=[empty],
            precise=empty,
            mug_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_selection")
        self.assertEqual(pipeline._precise_calls, [])
        self.assertEqual(pipeline._mug_rescue_calls, [])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[CAM]])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_mug_camera_rescue)
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 0)


class TestStage1MugCameraSelectionRescue(unittest.TestCase):
    def test_mug_camera_rescue_recovers_selection_and_continues(self):
        command = "Find the mug on the picnic table."
        cam_a = "rig_x_fixture"
        cam_b = "rig_y_fixture"
        empty_a = _batch(cam_a, [])
        empty_b = _batch(cam_b, [])
        rescue_a = _batch(
            cam_a,
            [
                Detection(
                    label="red mug",
                    confidence=0.32,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=cam_a,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.8,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=cam_a,
                ),
            ],
        )
        rescue_b = _batch(cam_b, [])
        precise = _batch(
            cam_a,
            [
                Detection(
                    label="red mug",
                    confidence=0.9,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=cam_a,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=cam_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty_a, empty_b],
            precise=precise,
            mug_camera_rescue=[rescue_a, rescue_b],
            frames=[_frame(cam_a), _frame(cam_b)],
        )
        result = pipeline.run(command, client=object())

        self.assertEqual(result.target_type, "mug")
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(pipeline._precise_calls, [cam_a])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[cam_a, cam_b]])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_mug_camera_rescue)
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_mug_rescue)

    def test_initial_camera_selection_success_skips_camera_rescue(self):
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
        unused = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.99,
                    bbox=(10.0, 10.0, 20.0, 20.0),
                    camera_id=CAM,
                    representative_pixel=(15.0, 20.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=light,
            mug_camera_rescue=[unused],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline._mug_camera_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_mug_camera_rescue)

    def test_non_mug_camera_miss_never_runs_camera_rescue(self):
        command = "Find the sunblock beside the picnic table."
        empty = _batch(CAM, [])
        unused = _batch(
            CAM,
            [
                Detection(
                    label="small white bottle",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 150.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(125.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty],
            precise=empty,
            mug_camera_rescue=[unused],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_selection")
        self.assertEqual(pipeline._mug_camera_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 0)

    def test_mug_camera_rescue_failure_once_no_fake_selection(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        empty_rescue = _batch(CAM, [])
        pipeline = _pipeline(
            lightweight=[empty],
            precise=empty,
            mug_camera_rescue=[empty_rescue],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_selection")
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[CAM]])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_mug_camera_rescue)
        self.assertEqual(pipeline._precise_calls, [])

    def test_camera_rescue_runs_on_all_current_frames(self):
        command = "Find the mug on the picnic table."
        cams = ["cam_a", "cam_b", "cam_c"]
        lightweight = [_batch(cam, []) for cam in cams]
        rescue = [
            _batch(cams[0], []),
            _batch(
                cams[1],
                [
                    Detection(
                        label="red mug",
                        confidence=0.4,
                        bbox=(10.0, 10.0, 40.0, 40.0),
                        camera_id=cams[1],
                        representative_pixel=(25.0, 40.0),
                    ),
                ],
            ),
            _batch(cams[2], []),
        ]
        precise = rescue[1]
        pipeline = _pipeline(
            lightweight=lightweight,
            precise=precise,
            mug_camera_rescue=rescue,
            frames=[_frame(cam) for cam in cams],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, cams[1])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [cams])
        self.assertEqual(len(pipeline._mug_camera_rescue_calls[0]), len(cams))

    def test_camera_rescue_merges_preserve_original_detections(self):
        command = "Find the mug on the picnic table."
        other = "rig_other"
        light_cam = _batch(
            CAM,
            [
                Detection(
                    label="bicycle",
                    confidence=0.4,
                    bbox=(10.0, 10.0, 50.0, 50.0),
                    camera_id=CAM,
                ),
            ],
        )
        light_other = _batch(other, [])
        rescue = [
            _batch(
                CAM,
                [
                    Detection(
                        label="red mug",
                        confidence=0.33,
                        bbox=(100.0, 100.0, 140.0, 140.0),
                        camera_id=CAM,
                        representative_pixel=(120.0, 140.0),
                    ),
                ],
            ),
            _batch(other, []),
        ]
        precise = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light_cam, light_other],
            precise=precise,
            mug_camera_rescue=rescue,
            frames=[_frame(CAM), _frame(other)],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        merged = Stage1RuntimePipeline._merge_batches_by_camera(
            [light_cam], [rescue[0]]
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].camera_id, CAM)
        self.assertEqual(
            [det.label for det in merged[0].detections],
            ["bicycle", "red mug"],
        )


if __name__ == "__main__":
    unittest.main()
