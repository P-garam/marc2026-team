"""Runtime orchestration tests (no ROS / YOLO / MARC server required).

Exercises Command → Parser → Lightweight → select_camera → Precise →
select_target → CT mock boundary → Builder → GroundingResult via
``Stage1RuntimePipeline`` injection hooks.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import List, Optional, Sequence
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
from agent.result_builder import ResultBuildError
from agent.schemas import Detection, DetectionBatch, ParsedCommand, normalize_label
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.target_selector.selector import TargetSelector
from agent.vision_detector import RGBFrame


CAM = "rig_1_a"
INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)


def _frame(camera_id: str = CAM, *, tag: bytes = b"\x00") -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=2,
        height=2,
        data=bytes(2 * 2 * 3) if tag == b"\x00" else (tag * (2 * 2 * 3))[: 2 * 2 * 3],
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
    target_rescue: DetectionBatch | None = None,
    target_camera_rescue: Sequence[DetectionBatch] | None = None,
    landmark_rescue: DetectionBatch | None = None,
    target_roi_rescue: DetectionBatch | None = None,
    target_roi_rescue_by_bbox: dict[tuple[float, float, float, float], DetectionBatch]
    | None = None,
    specialist_i3b: DetectionBatch | None = None,
    frames: Sequence[RGBFrame] | None = None,
    refreshed_frames: Sequence[RGBFrame] | None = None,
    refreshed_lightweight: Sequence[DetectionBatch] | None = None,
) -> Stage1RuntimePipeline:
    effective_target_rescue = target_rescue if target_rescue is not None else mug_rescue
    effective_target_camera_rescue = (
        target_camera_rescue
        if target_camera_rescue is not None
        else mug_camera_rescue
    )
    light_calls: List[int] = []
    light_frame_ids: List[List[int]] = []
    frame_provider_calls: List[int] = []
    precise_calls: List[str] = []
    mug_rescue_calls: List[str] = []
    mug_camera_rescue_calls: List[List[str]] = []
    mug_camera_rescue_frame_ids: List[List[int]] = []
    target_rescue_calls: List[str] = []
    target_camera_rescue_calls: List[List[str]] = []
    target_roi_rescue_calls: List[tuple[str, tuple[float, float, float, float]]] = []
    landmark_rescue_calls: List[str] = []
    specialist_i3b_calls: List[tuple[str, str]] = []

    initial_frames = list(frames) if frames is not None else [
        _frame(batch.camera_id, tag=b"\x01") for batch in lightweight
    ]
    second_frames = (
        list(refreshed_frames)
        if refreshed_frames is not None
        else [_frame(f.camera_id, tag=b"\x02") for f in initial_frames]
    )

    def frame_provider(_client):
        idx = len(frame_provider_calls)
        frame_provider_calls.append(idx)
        return list(second_frames if idx >= 1 else initial_frames)

    def precise_frame_provider(_client, camera_id: str):
        return _frame(camera_id, tag=b"\x03")

    def lightweight_vision(frames_in: Sequence[RGBFrame]):
        call_idx = len(light_calls)
        light_calls.append(len(frames_in))
        light_frame_ids.append([id(frame) for frame in frames_in])
        if call_idx == 0:
            return list(lightweight)
        if refreshed_lightweight is not None:
            return list(refreshed_lightweight)
        return list(lightweight)

    def precise_vision(frame: RGBFrame):
        precise_calls.append(frame.camera_id)
        return precise

    def mug_rescue_vision(frame: RGBFrame):
        mug_rescue_calls.append(frame.camera_id)
        target_rescue_calls.append(frame.camera_id)
        assert effective_target_rescue is not None
        if effective_target_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return effective_target_rescue

    def mug_camera_rescue_vision(frames_in: Sequence[RGBFrame]):
        ids = [frame.camera_id for frame in frames_in]
        mug_camera_rescue_calls.append(ids)
        target_camera_rescue_calls.append(ids)
        mug_camera_rescue_frame_ids.append([id(frame) for frame in frames_in])
        assert effective_target_camera_rescue is not None
        by_id = {batch.camera_id: batch for batch in effective_target_camera_rescue}
        return [
            by_id.get(frame.camera_id, _batch(frame.camera_id, []))
            for frame in frames_in
        ]

    def target_rescue_vision(frame: RGBFrame):
        return mug_rescue_vision(frame)

    def target_camera_rescue_vision(frames_in: Sequence[RGBFrame]):
        return mug_camera_rescue_vision(frames_in)

    def landmark_rescue_vision(frame: RGBFrame):
        landmark_rescue_calls.append(frame.camera_id)
        assert landmark_rescue is not None
        if landmark_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return landmark_rescue

    def target_roi_rescue_vision(frame: RGBFrame, roi_bbox: Sequence[float]):
        bbox = tuple(float(value) for value in roi_bbox)
        target_roi_rescue_calls.append((frame.camera_id, bbox))
        if target_roi_rescue_by_bbox is not None:
            batch = target_roi_rescue_by_bbox.get(bbox)
            if batch is not None:
                if batch.camera_id != frame.camera_id:
                    return _batch(frame.camera_id, [])
                return batch
        assert target_roi_rescue is not None
        if target_roi_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return target_roi_rescue

    def specialist_i3b_vision(frame: RGBFrame, target: str):
        specialist_i3b_calls.append((frame.camera_id, target))
        assert specialist_i3b is not None
        if specialist_i3b.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return specialist_i3b


    camera_ids = sorted(
        {
            *(batch.camera_id for batch in lightweight),
            *(batch.camera_id for batch in (refreshed_lightweight or ())),
            precise.camera_id,
            *(
                [effective_target_rescue.camera_id]
                if effective_target_rescue is not None
                else []
            ),
            *(batch.camera_id for batch in (effective_target_camera_rescue or ())),
            *([landmark_rescue.camera_id] if landmark_rescue is not None else []),
            *([specialist_i3b.camera_id] if specialist_i3b is not None else []),
            *(frame.camera_id for frame in initial_frames),
            *(frame.camera_id for frame in second_frames),
        }
    )
    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=camera_ids or [CAM]),
        frame_provider=frame_provider,
        precise_frame_provider=precise_frame_provider,
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lightweight_vision,
        precise_vision=precise_vision,
        mug_rescue_vision=(
            mug_rescue_vision if effective_target_rescue is not None else None
        ),
        mug_camera_rescue_vision=(
            mug_camera_rescue_vision
            if effective_target_camera_rescue is not None
            else None
        ),
        landmark_rescue_vision=(
            landmark_rescue_vision if landmark_rescue is not None else None
        ),
        target_roi_rescue_vision=(
            target_roi_rescue_vision
            if target_roi_rescue is not None or target_roi_rescue_by_bbox is not None
            else None
        ),
        specialist_i3b_vision=(
            specialist_i3b_vision if specialist_i3b is not None else None
        ),
    )
    pipeline._light_calls = light_calls  # type: ignore[attr-defined]
    pipeline._light_frame_ids = light_frame_ids  # type: ignore[attr-defined]
    pipeline._frame_provider_calls = frame_provider_calls  # type: ignore[attr-defined]
    pipeline._precise_calls = precise_calls  # type: ignore[attr-defined]
    pipeline._mug_rescue_calls = mug_rescue_calls  # type: ignore[attr-defined]
    pipeline._mug_camera_rescue_calls = mug_camera_rescue_calls  # type: ignore[attr-defined]
    pipeline._mug_camera_rescue_frame_ids = mug_camera_rescue_frame_ids  # type: ignore[attr-defined]
    pipeline._target_rescue_calls = target_rescue_calls  # type: ignore[attr-defined]
    pipeline._target_camera_rescue_calls = target_camera_rescue_calls  # type: ignore[attr-defined]
    pipeline._target_roi_rescue_calls = target_roi_rescue_calls  # type: ignore[attr-defined]
    pipeline._landmark_rescue_calls = landmark_rescue_calls  # type: ignore[attr-defined]
    pipeline._specialist_i3b_calls = specialist_i3b_calls  # type: ignore[attr-defined]
    pipeline._initial_frames = initial_frames  # type: ignore[attr-defined]
    pipeline._refreshed_frames = second_frames  # type: ignore[attr-defined]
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
                    confidence=0.9,
                    bbox=(10.0, 10.0, 50.0, 80.0),
                    camera_id=CAM,
                    representative_pixel=(30.0, 80.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[distractor], precise=distractor)
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "parser")


class TestStage1RuntimePreciseNotReused(unittest.TestCase):
    def test_precise_vision_runs_after_camera_selection(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.8,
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
        precise = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.95,
                    bbox=(110.0, 110.0, 210.0, 210.0),
                    camera_id=CAM,
                    representative_pixel=(160.0, 210.0),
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
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertEqual(pipeline._light_calls, [1])
        timings = pipeline.last_trace.timings
        self.assertGreaterEqual(timings.select_camera_ms, 0.0)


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
        pipeline = _pipeline(lightweight=[light], precise=precise)
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "person")
        self.assertEqual(pipeline._precise_calls, [CAM])
        self.assertEqual(pipeline._mug_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_mug_rescue)
        self.assertEqual(len(pipeline._frame_provider_calls), 1)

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
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)

    def test_mug_precise_miss_triggers_rescue_once_on_selected_camera(self):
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
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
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
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)

    def test_mug_rescue_failure_does_not_retry_or_fake_target(self):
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
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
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

    def test_mug_rescue_raw_small_red_mug_label_selects_canonical_mug(self):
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
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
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
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="small red mug",
                    confidence=0.24,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                    attributes={"prompt": "small red mug"},
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise, mug_rescue=rescue)
        result = pipeline.run(command, client=object())

        self.assertEqual(result.target_type, "mug")
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(pipeline._mug_rescue_calls, [CAM])
        self.assertTrue(pipeline.last_trace.used_mug_rescue)
        self.assertEqual(pipeline.last_trace.selected_target_label, "small red mug")
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")


class TestStage1MugFreshFrameRescue(unittest.TestCase):
    def test_fresh_reacquisition_once_on_mug_miss(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        recovered = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.4,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.7,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[recovered],
            precise=recovered,
            mug_camera_rescue=[_batch(CAM, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(len(pipeline._frame_provider_calls), 2)
        self.assertEqual(pipeline._light_calls, [1, 1])
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 1)
        self.assertEqual(pipeline.last_trace.mug_refreshed_lightweight_calls, 1)
        self.assertTrue(pipeline.last_trace.used_refreshed_lightweight)
        self.assertEqual(pipeline._mug_camera_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 0)

    def test_refreshed_lightweight_recovery_skips_highres_rescue(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        recovered = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.8,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = recovered
        precise_rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.35,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[recovered],
            precise=precise,
            mug_rescue=precise_rescue,
            mug_camera_rescue=[_batch(CAM, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[CAM]])
        self.assertFalse(pipeline.last_trace.used_refreshed_lightweight)
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 1)

    def test_landmark_single_candidate_narrows_highres_inputs(self):
        command = "Find the mug on the picnic table."
        cam_a, cam_b = "cam_a", "cam_b"
        empty = [_batch(cam_a, []), _batch(cam_b, [])]
        refreshed = [
            _batch(
                cam_a,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.7,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=cam_a,
                    ),
                ],
            ),
            _batch(cam_b, []),
        ]
        rescue = [
            _batch(
                cam_a,
                [
                    Detection(
                        label="red mug",
                        confidence=0.35,
                        bbox=(20.0, 20.0, 40.0, 40.0),
                        camera_id=cam_a,
                        representative_pixel=(30.0, 40.0),
                    ),
                ],
            ),
        ]
        precise = rescue[0]
        real_select = TargetSelector.select_camera
        calls = {"n": 0}

        def select_camera(parsed, batches):
            calls["n"] += 1
            # Force high-res path: fail until after rescue merge.
            if calls["n"] <= 2:
                return None
            return real_select(parsed, batches)

        pipeline = _pipeline(
            lightweight=empty,
            refreshed_lightweight=refreshed,
            precise=precise,
            mug_camera_rescue=rescue,
            frames=[_frame(cam_a, tag=b"\x11"), _frame(cam_b, tag=b"\x11")],
            refreshed_frames=[_frame(cam_a, tag=b"\x22"), _frame(cam_b, tag=b"\x22")],
        )
        with mock.patch.object(TargetSelector, "select_camera", side_effect=select_camera):
            result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[cam_a]])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)

    def test_landmark_multiple_candidates_deterministic_order(self):
        command = "Find the mug on the picnic table."
        cams = ["cam_a", "cam_b", "cam_c"]
        empty = [_batch(cam, []) for cam in cams]
        refreshed = [
            _batch(
                "cam_a",
                [
                    Detection(
                        label="picnic table",
                        confidence=0.6,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="cam_a",
                    ),
                ],
            ),
            _batch("cam_b", []),
            _batch(
                "cam_c",
                [
                    Detection(
                        label="picnic table",
                        confidence=0.5,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="cam_c",
                    ),
                ],
            ),
        ]
        rescue = [
            _batch("cam_a", []),
            _batch(
                "cam_c",
                [
                    Detection(
                        label="red mug",
                        confidence=0.4,
                        bbox=(10.0, 10.0, 30.0, 30.0),
                        camera_id="cam_c",
                        representative_pixel=(20.0, 30.0),
                    ),
                ],
            ),
        ]
        precise = rescue[1]
        real_select = TargetSelector.select_camera
        calls = {"n": 0}

        def select_camera(parsed, batches):
            calls["n"] += 1
            if calls["n"] <= 2:
                return None
            return real_select(parsed, batches)

        pipeline = _pipeline(
            lightweight=empty,
            refreshed_lightweight=refreshed,
            precise=precise,
            mug_camera_rescue=rescue,
            frames=[_frame(c, tag=b"\x11") for c in cams],
            refreshed_frames=[_frame(c, tag=b"\x22") for c in cams],
        )
        with mock.patch.object(TargetSelector, "select_camera", side_effect=select_camera):
            result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, "cam_c")
        self.assertEqual(pipeline._mug_camera_rescue_calls, [["cam_a", "cam_c"]])

    def test_no_landmark_candidate_runs_all_refreshed_frames(self):
        command = "Find the mug on the picnic table."
        cams = ["cam_a", "cam_b", "cam_c"]
        empty = [_batch(cam, []) for cam in cams]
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
        pipeline = _pipeline(
            lightweight=empty,
            refreshed_lightweight=empty,
            precise=rescue[1],
            mug_camera_rescue=rescue,
            frames=[_frame(c, tag=b"\x11") for c in cams],
            refreshed_frames=[_frame(c, tag=b"\x22") for c in cams],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, cams[1])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [cams])

    def test_highres_rescue_uses_refreshed_not_initial_frames(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.4,
                    bbox=(10.0, 10.0, 40.0, 40.0),
                    camera_id=CAM,
                    representative_pixel=(25.0, 40.0),
                ),
            ],
        )
        initial = [_frame(CAM, tag=b"\x11")]
        refreshed = [_frame(CAM, tag=b"\x22")]
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[empty],
            precise=rescue,
            mug_camera_rescue=[rescue],
            frames=initial,
            refreshed_frames=refreshed,
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(
            pipeline._mug_camera_rescue_frame_ids[0],
            [id(refreshed[0])],
        )
        self.assertNotEqual(
            pipeline._mug_camera_rescue_frame_ids[0][0],
            id(initial[0]),
        )

    def test_stale_initial_batch_not_used_in_final_selection(self):
        command = "Find the mug on the picnic table."
        other = "rig_other"
        # Initial has only non-landmark distractors → selection miss.
        initial = [
            _batch(
                other,
                [
                    Detection(
                        label="umbrella",
                        confidence=0.99,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id=other,
                    ),
                ],
            ),
            _batch(CAM, []),
        ]
        refreshed = [_batch(other, []), _batch(CAM, [])]
        rescue = [
            _batch(other, []),
            _batch(
                CAM,
                [
                    Detection(
                        label="red mug",
                        confidence=0.3,
                        bbox=(10.0, 10.0, 40.0, 40.0),
                        camera_id=CAM,
                        representative_pixel=(25.0, 40.0),
                    ),
                ],
            ),
        ]
        precise = rescue[1]
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            mug_camera_rescue=rescue,
            frames=[_frame(other, tag=b"\x11"), _frame(CAM, tag=b"\x11")],
            refreshed_frames=[_frame(other, tag=b"\x22"), _frame(CAM, tag=b"\x22")],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)

    def test_non_mug_missing_target_runs_generic_rescue(self):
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
            target_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_selection")
        self.assertEqual(len(pipeline._frame_provider_calls), 2)
        self.assertEqual(pipeline._light_calls, [1, 1])
        self.assertEqual(pipeline._target_camera_rescue_calls, [[CAM]])
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_camera_rescue)
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 1)

    def test_initial_success_skips_refresh_path(self):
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
        pipeline = _pipeline(
            lightweight=[light],
            precise=light,
            mug_camera_rescue=[_batch(CAM, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(len(pipeline._frame_provider_calls), 1)
        self.assertEqual(pipeline._light_calls, [1])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)

    def test_complete_rescue_failure_no_fake_selection(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[empty],
            precise=empty,
            mug_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "camera_selection")
        self.assertEqual(len(pipeline._frame_provider_calls), 2)
        self.assertEqual(pipeline._light_calls, [1, 1])
        self.assertEqual(pipeline._mug_camera_rescue_calls, [[CAM]])
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_mug_camera_rescue)
        self.assertEqual(pipeline._precise_calls, [])

    def test_call_limits_are_one(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.4,
                    bbox=(10.0, 10.0, 40.0, 40.0),
                    camera_id=CAM,
                    representative_pixel=(25.0, 40.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[empty],
            precise=rescue,
            mug_camera_rescue=[rescue],
        )
        pipeline.run(command, client=object())
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 1)
        self.assertEqual(pipeline.last_trace.mug_refreshed_lightweight_calls, 1)
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertEqual(len(pipeline._frame_provider_calls), 2)
        self.assertEqual(pipeline._light_calls, [1, 1])
        self.assertEqual(len(pipeline._mug_camera_rescue_calls), 1)

    def test_landmark_helper_canonicalize_picnic_table(self):
        parsed = ParsedCommand(
            raw_command="Find the mug on the picnic table.",
            target="mug",
            landmark="picnic_table",
            relation="on",
        )
        batches = [
            _batch(
                "a",
                [
                    Detection(
                        label="picnic table",
                        confidence=0.5,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="a",
                    ),
                ],
            ),
            _batch("b", []),
            _batch(
                "c",
                [
                    Detection(
                        label="picnic table",
                        confidence=0.4,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="c",
                    ),
                ],
            ),
        ]
        self.assertEqual(
            Stage1RuntimePipeline._landmark_candidate_camera_ids(parsed, batches),
            ["a", "c"],
        )


class TestStage1LightweightLandmarkFallback(unittest.TestCase):
    """Preserve CameraSelection LW landmark when Precise(+rescue) lost it."""

    def test_a_rescue_mug_plus_lw_picnic_table_landmark(self):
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
                Detection(
                    label="person",
                    confidence=0.8,
                    bbox=(50.0, 50.0, 90.0, 180.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(CAM, [])
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.32,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise, mug_rescue=rescue)
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")
        self.assertTrue(pipeline.last_trace.used_mug_rescue)
        self.assertTrue(
            any(
                "landmark fallback source=lightweight" in line and "detections_added=1" in line
                for line in cm.output
            )
        )

    def test_b_precise_landmark_skips_lw_fallback(self):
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
        precise = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.88,
                    bbox=(310.0, 310.0, 510.0, 460.0),
                    camera_id=CAM,
                ),
            ],
        )
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.4,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise, mug_rescue=rescue)
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")
        self.assertFalse(
            any("landmark fallback source=lightweight" in line for line in cm.output)
        )
        # Precise picnic table + rescue mug only (no duplicate LW landmark).
        self.assertEqual(pipeline.last_trace.precise_detection_count, 2)

    def test_c_lw_unrelated_labels_no_fallback(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.5,
                    bbox=(100.0, 100.0, 120.0, 130.0),
                    camera_id=CAM,
                    representative_pixel=(110.0, 130.0),
                ),
            ],
        )
        lw_unrelated = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
                Detection(
                    label="person",
                    confidence=0.8,
                    bbox=(3.0, 3.0, 4.0, 4.0),
                    camera_id=CAM,
                ),
            ],
        )
        parsed = ParsedCommand(
            raw_command="Find the mug on the picnic table.",
            target="mug",
            landmark="picnic_table",
            relation="on",
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=lw_unrelated,
        )
        out, added = Stage1RuntimePipeline._append_selected_lightweight_landmark(
            precise, selection, parsed
        )
        self.assertEqual(added, 0)
        self.assertEqual(len(out.detections), 1)
        self.assertIs(out, precise)
    def test_d_camera_id_mismatch_raises(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(CAM, [])
        lw = _batch(
            "rig_other",
            [
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id="rig_other",
                ),
            ],
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=lw,
        )
        parsed = ParsedCommand(
            raw_command="Find the mug on the picnic table.",
            target="mug",
            landmark="picnic_table",
            relation="on",
        )
        with self.assertRaises(ResultBuildError) as ctx:
            Stage1RuntimePipeline._append_selected_lightweight_landmark(
                precise, selection, parsed
            )
        self.assertEqual(ctx.exception.which, "camera_id")

    def test_e_image_size_mismatch_raises(self):
        from agent.target_selector.selector import CameraSelection

        precise = DetectionBatch(
            camera_id=CAM,
            image_width=1280,
            image_height=720,
            detections=(),
        )
        lw = DetectionBatch(
            camera_id=CAM,
            image_width=640,
            image_height=480,
            detections=(
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
            ),
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=lw,
        )
        parsed = ParsedCommand(
            raw_command="Find the mug on the picnic table.",
            target="mug",
            landmark="picnic_table",
            relation="on",
        )
        with self.assertRaises(ResultBuildError) as ctx:
            Stage1RuntimePipeline._append_selected_lightweight_landmark(
                precise, selection, parsed
            )
        self.assertEqual(ctx.exception.which, "frame")

    def test_f_landmark_only_not_full_lw_merge(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.4,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        lw = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
                Detection(
                    label="person",
                    confidence=0.99,
                    bbox=(10.0, 10.0, 40.0, 80.0),
                    camera_id=CAM,
                ),
                Detection(
                    label="bench",
                    confidence=0.95,
                    bbox=(50.0, 50.0, 90.0, 70.0),
                    camera_id=CAM,
                ),
            ],
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=lw,
        )
        parsed = ParsedCommand(
            raw_command="Find the mug on the picnic table.",
            target="mug",
            landmark="picnic_table",
            relation="on",
        )
        out, added = Stage1RuntimePipeline._append_selected_lightweight_landmark(
            precise, selection, parsed
        )
        self.assertEqual(added, 1)
        labels = [normalize_label(d.label) for d in out.detections]
        self.assertEqual(labels, ["mug", "picnic table"])
        self.assertNotIn("person", labels)
        self.assertNotIn("bench", labels)

    def test_g_non_mug_precise_lost_landmark_uses_lw_fallback(self):
        command = "Find the person near the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="person",
                    confidence=0.7,
                    bbox=(100.0, 100.0, 200.0, 300.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 300.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="person",
                    confidence=0.92,
                    bbox=(110.0, 110.0, 210.0, 310.0),
                    camera_id=CAM,
                    representative_pixel=(160.0, 310.0),
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise)
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "person")
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "bench")
        self.assertEqual(pipeline._mug_rescue_calls, [])
        self.assertTrue(
            any("landmark fallback source=lightweight" in line for line in cm.output)
        )

    def test_h_existing_mug_rescue_with_precise_landmark_still_works(self):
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
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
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
        self.assertEqual(pipeline._mug_rescue_calls, [CAM])
        self.assertTrue(pipeline.last_trace.used_mug_rescue)
        self.assertEqual(pipeline.last_trace.selected_landmark_label, "picnic table")


class TestStage1LandmarkRescueFallback(unittest.TestCase):
    """Targeted landmark rescue when LW preservation cannot recover the landmark."""

    def test_r1_lw_bench_only_precise_no_landmark_rescue_recovers(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline._landmark_rescue_calls, [CAM])
        self.assertTrue(pipeline.last_trace.used_landmark_rescue)
        self.assertEqual(
            normalize_label(pipeline.last_trace.selected_landmark_label or ""),
            "picnic table",
        )
        self.assertTrue(
            any(
                "landmark fallback source=rescue" in line and "detections_added=1" in line
                for line in cm.output
            )
        )

    def test_r2_lw_has_requested_landmark_skips_rescue(self):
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
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.99,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            pipeline.run(command, client=object())
        self.assertEqual(pipeline._landmark_rescue_calls, [])
        self.assertFalse(pipeline.last_trace.used_landmark_rescue)
        self.assertTrue(
            any("landmark fallback source=lightweight" in line for line in cm.output)
        )

    def test_r3_precise_has_requested_landmark_skips_rescue(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.88,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.99,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        pipeline.run(command, client=object())
        self.assertEqual(pipeline._landmark_rescue_calls, [])
        self.assertFalse(pipeline.last_trace.used_landmark_rescue)

    def test_r4_rescue_empty_keeps_fallback_without_exception(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=_batch(CAM, []),
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline._landmark_rescue_calls, [CAM])
        self.assertFalse(pipeline.last_trace.used_landmark_rescue)
        self.assertIsNone(pipeline.last_trace.selected_landmark_label)
        self.assertTrue(
            any("landmark rescue miss" in line for line in cm.output)
        )

    def test_r5_no_parsed_landmark_skips_rescue(self):
        command = "Find the person near the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="person",
                    confidence=0.7,
                    bbox=(100.0, 100.0, 200.0, 300.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 300.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = light
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.99,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        pipeline.run(command, client=object())
        self.assertEqual(pipeline._landmark_rescue_calls, [])

    def test_r6_rescue_merges_only_requested_landmark(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
                Detection(
                    label="person",
                    confidence=0.8,
                    bbox=(50.0, 50.0, 90.0, 180.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            pipeline.run(command, client=object())
        self.assertEqual(pipeline._landmark_rescue_calls, [CAM])
        self.assertTrue(
            any(
                "landmark fallback source=rescue" in line and "detections_added=1" in line
                for line in cm.output
            )
        )
        self.assertEqual(
            normalize_label(pipeline.last_trace.selected_landmark_label or ""),
            "picnic table",
        )

    def test_r7_rescue_landmark_enables_direct_anchor_not_other_side(self):
        """Regression: missing landmark used to copy target as anchor (other_side)."""
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        pipeline.run(command, client=object())
        self.assertEqual(
            normalize_label(pipeline.last_trace.selected_landmark_label or ""),
            "picnic table",
        )
        self.assertEqual(pipeline.last_trace.anchor_source, "direct")
        self.assertFalse(pipeline.last_trace.anchor_is_fallback)

    def test_r8_rescue_validation_failure_does_not_abort_pipeline(self):
        """Malformed targeted rescue output must not fail Stage 1."""
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.8,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.85,
                    bbox=(695.0, 181.0, 714.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(704.0, 200.0),
                ),
            ],
        )
        bad_rescue = DetectionBatch(
            camera_id=CAM,
            image_width=2,
            image_height=2,
            detections=(
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(0.0, 0.0, 2.0, 2.0),
                    camera_id=CAM,
                ),
            ),
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=bad_rescue,
        )
        with self.assertLogs("agent.stage1_runtime", level="WARNING") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.landmark_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_landmark_rescue)
        self.assertIsNone(pipeline.last_trace.selected_landmark_label)
        self.assertTrue(
            any(
                "landmark rescue failed" in line
                and "image size mismatch" in line
                for line in cm.output
            )
        )


class TestGenericTargetRescue(unittest.TestCase):
    def test_t1_tumbler_rescue_overrides_landmark_fallback_camera(self):
        """lf02-like: bench conf picks wrong camera until target rescue finds tumbler."""
        command = "Find the tumbler on the bench."
        rig_1_a = "rig_1_a"
        rig_3_b = "rig_3_b"
        initial = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="bench",
                        confidence=0.55,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_1_a,
                    ),
                ],
            ),
            _batch(
                rig_3_b,
                [
                    Detection(
                        label="bench",
                        confidence=0.648,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_3_b,
                    ),
                ],
            ),
        ]
        rescue = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="tumbler",
                        confidence=0.42,
                        bbox=(20.0, 20.0, 40.0, 40.0),
                        camera_id=rig_1_a,
                        representative_pixel=(30.0, 40.0),
                    ),
                ],
            ),
            _batch(rig_3_b, []),
        ]
        precise = _batch(
            rig_1_a,
            [
                Detection(
                    label="tumbler",
                    confidence=0.45,
                    bbox=(20.0, 20.0, 40.0, 40.0),
                    camera_id=rig_1_a,
                    representative_pixel=(30.0, 40.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.55,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id=rig_1_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=initial,
            precise=precise,
            target_camera_rescue=rescue,
            frames=[_frame(rig_1_a, tag=b"\x11"), _frame(rig_3_b, tag=b"\x11")],
            refreshed_frames=[_frame(rig_1_a, tag=b"\x22"), _frame(rig_3_b, tag=b"\x22")],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, rig_1_a)
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_camera_rescue)
        self.assertEqual(pipeline._target_camera_rescue_calls, [[rig_1_a, rig_3_b]])

    def test_t2_target_present_skips_all_rescue(self):
        command = "Find the tumbler on the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.85,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=light,
            target_camera_rescue=[_batch(CAM, [])],
            target_rescue=_batch(CAM, []),
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)
        self.assertEqual(pipeline._target_camera_rescue_calls, [])
        self.assertEqual(pipeline._target_rescue_calls, [])

    def test_t3_landmark_candidates_limit_camera_rescue(self):
        command = "Find the tumbler on the bench."
        cams = ["cam_a", "cam_b", "cam_c"]
        initial = [
            _batch(
                "cam_a",
                [
                    Detection(
                        label="bench",
                        confidence=0.6,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="cam_a",
                    ),
                ],
            ),
            _batch("cam_b", []),
            _batch(
                "cam_c",
                [
                    Detection(
                        label="bench",
                        confidence=0.5,
                        bbox=(1.0, 1.0, 2.0, 2.0),
                        camera_id="cam_c",
                    ),
                ],
            ),
        ]
        rescue = [_batch("cam_a", []), _batch("cam_c", [])]
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=initial,
            precise=rescue[0],
            target_camera_rescue=rescue,
            frames=[_frame(c, tag=b"\x11") for c in cams],
            refreshed_frames=[_frame(c, tag=b"\x22") for c in cams],
        )
        with self.assertRaises(ResultBuildError):
            pipeline.run(command, client=object())
        self.assertEqual(pipeline._target_camera_rescue_calls, [["cam_a", "cam_c"]])
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)

    def test_t4_no_landmark_candidates_rescue_all_cameras(self):
        command = "Find the tumbler on the bench."
        cams = ["cam_a", "cam_b", "cam_c"]
        empty = [_batch(cam, []) for cam in cams]
        rescue = empty
        pipeline = _pipeline(
            lightweight=empty,
            refreshed_lightweight=empty,
            precise=empty[0],
            target_camera_rescue=rescue,
            frames=[_frame(c, tag=b"\x11") for c in cams],
            refreshed_frames=[_frame(c, tag=b"\x22") for c in cams],
        )
        with self.assertRaises(ResultBuildError):
            pipeline.run(command, client=object())
        self.assertEqual(pipeline._target_camera_rescue_calls, [cams])

    def test_t5_precise_target_rescue_recovers_tumbler(self):
        command = "Find the tumbler on the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="bench",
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
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.35,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light], precise=precise, target_rescue=rescue
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [CAM])

    def test_t6_camera_rescue_miss_keeps_landmark_fallback_then_fails(self):
        command = "Find the tumbler on the bench."
        rig_3_b = "rig_3_b"
        initial = [
            _batch(
                rig_3_b,
                [
                    Detection(
                        label="bench",
                        confidence=0.65,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_3_b,
                    ),
                ],
            ),
        ]
        precise = _batch(
            rig_3_b,
            [
                Detection(
                    label="bench",
                    confidence=0.7,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id=rig_3_b,
                ),
                Detection(
                    label="person",
                    confidence=0.8,
                    bbox=(1.0, 1.0, 2.0, 2.0),
                    camera_id=rig_3_b,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=initial,
            precise=precise,
            target_camera_rescue=[_batch(rig_3_b, [])],
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "target_selection")
        self.assertEqual(pipeline.last_trace.selected_camera_id, rig_3_b)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_camera_rescue)

    def test_t7_precise_target_rescue_validation_failure_does_not_abort(self):
        command = "Find the tumbler on the bench."
        light = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="bench",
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
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        bad_rescue = DetectionBatch(
            camera_id=CAM,
            image_width=2,
            image_height=2,
            detections=(
                Detection(
                    label="tumbler",
                    confidence=0.42,
                    bbox=(0.0, 0.0, 2.0, 2.0),
                    camera_id=CAM,
                    representative_pixel=(1.0, 2.0),
                ),
            ),
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            target_rescue=bad_rescue,
        )
        with self.assertLogs("agent.stage1_runtime", level="WARNING") as cm:
            with self.assertRaises(ResultBuildError) as ctx:
                pipeline.run(command, client=object())
        self.assertEqual(ctx.exception.which, "target_selection")
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertTrue(
            any(
                "target rescue failed" in line and "image size mismatch" in line
                for line in cm.output
            )
        )

    def test_t8_mug_camera_and_precise_rescue_regression(self):
        command = "Find the mug on the picnic table."
        empty = _batch(CAM, [])
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="red mug",
                    confidence=0.4,
                    bbox=(10.0, 10.0, 40.0, 40.0),
                    camera_id=CAM,
                    representative_pixel=(25.0, 40.0),
                ),
            ],
        )
        precise_rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.35,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.8,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[empty],
            refreshed_lightweight=[empty],
            precise=precise,
            mug_camera_rescue=[rescue],
            mug_rescue=precise_rescue,
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.mug_camera_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_mug_camera_rescue)
        self.assertEqual(pipeline.last_trace.mug_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_mug_rescue)

    def test_t9_landmark_and_target_rescue_both_used_for_mug(self):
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
            ],
        )
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.landmark_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_landmark_rescue)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)


class TestTargetRoiCameraRescue(unittest.TestCase):
    """Camera-stage landmark ROI target rescue (PR #25 wiring)."""

    def test_r1_target_present_skips_roi_and_refresh_rescue(self):
        command = "Find the sunblock beside the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 120.0, 130.0),
                    camera_id=CAM,
                    representative_pixel=(110.0, 115.0),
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
            lightweight=[light],
            precise=light,
            target_roi_rescue=_batch(CAM, []),
            target_camera_rescue=[_batch(CAM, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 0)
        self.assertEqual(pipeline._target_roi_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)

    def test_r2_sunblock_roi_hit_from_refreshed_landmark(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [
            _batch(
                CAM,
                [
                    Detection(
                        label="bench",
                        confidence=0.7,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        roi_hit = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="bottle",
                    confidence=0.15,
                    bbox=(100.0, 100.0, 120.0, 130.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=roi_hit,
            target_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, CAM)
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_roi_rescue)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)
        self.assertEqual(pipeline._target_camera_rescue_calls, [])
        self.assertEqual(
            pipeline._target_roi_rescue_calls,
            [(CAM, landmark_bbox)],
        )
        self.assertTrue(
            any("target roi rescue config target=sunblock enabled=True" in line for line in cm.output)
        )

    def test_r3_landmark_discovery_then_roi_hit(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [_batch(CAM, [])]
        landmark_rescue_batch = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.19,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        roi_hit = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        precise = roi_hit
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
            target_roi_rescue=roi_hit,
            target_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.target_roi_landmark_rescue_calls, 1)
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_roi_rescue)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)
        self.assertTrue(
            any("target roi landmark discovery hit" in line for line in cm.output)
        )

    def test_r4_tumbler_skips_roi_and_uses_full_frame_rescue(self):
        command = "Find the tumbler on the bench."
        rig_1_a = "rig_1_a"
        rig_3_b = "rig_3_b"
        initial = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="bench",
                        confidence=0.55,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_1_a,
                    ),
                ],
            ),
            _batch(
                rig_3_b,
                [
                    Detection(
                        label="bench",
                        confidence=0.648,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_3_b,
                    ),
                ],
            ),
        ]
        rescue = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="tumbler",
                        confidence=0.42,
                        bbox=(20.0, 20.0, 40.0, 40.0),
                        camera_id=rig_1_a,
                        representative_pixel=(30.0, 40.0),
                    ),
                ],
            ),
            _batch(rig_3_b, []),
        ]
        precise = _batch(
            rig_1_a,
            [
                Detection(
                    label="tumbler",
                    confidence=0.45,
                    bbox=(20.0, 20.0, 40.0, 40.0),
                    camera_id=rig_1_a,
                    representative_pixel=(30.0, 40.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.55,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id=rig_1_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=initial,
            precise=precise,
            target_camera_rescue=rescue,
            target_roi_rescue=_batch(rig_1_a, []),
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, rig_1_a)
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 0)
        self.assertEqual(pipeline._target_roi_rescue_calls, [])
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertTrue(
            any("target roi rescue config target=tumbler enabled=False" in line for line in cm.output)
        )

    def test_r5_roi_miss_falls_back_to_full_frame_rescue(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        full_frame = [
            _batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.22,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                ],
            ),
        ]
        precise = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.22,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=_batch(CAM, []),
            target_camera_rescue=full_frame,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_roi_rescue)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_camera_rescue)
        self.assertTrue(
            any("target roi fallback source=full_frame" in line for line in cm.output)
        )

    def test_r6_roi_exception_falls_back_without_abort(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        full_frame = [
            _batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.22,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                ],
            ),
        ]
        precise = full_frame[0]

        def exploding_roi(_frame, _bbox):
            raise RuntimeError("roi inference failed")

        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_camera_rescue=full_frame,
        )
        pipeline._target_roi_rescue_vision = exploding_roi  # type: ignore[method-assign]
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)

    def test_r7_malformed_roi_batch_is_best_effort(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        bad_roi = _batch(
            "other_cam",
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id="other_cam",
                ),
            ],
        )
        full_frame = [
            _batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.22,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                ],
            ),
        ]
        precise = full_frame[0]
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=bad_roi,
            target_camera_rescue=full_frame,
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)

    def test_r8_unrelated_roi_detection_not_merged(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        roi_hit = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="bottle",
                    confidence=0.9,
                    bbox=(100.0, 100.0, 120.0, 130.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=roi_hit,
            target_camera_rescue=[_batch(CAM, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        merged = pipeline.last_trace
        self.assertIsNotNone(merged)
        self.assertEqual(pipeline.last_trace.target_roi_hit_camera_count, 1)

    def test_r9_multi_camera_selector_decides_final_camera(self):
        command = "Find the sunblock beside the picnic table."
        cam_a = "rig_1_a"
        cam_b = "rig_3_b"
        landmark_a = (300.0, 300.0, 500.0, 450.0)
        landmark_b = (100.0, 100.0, 400.0, 400.0)
        initial = [_batch(cam_a, []), _batch(cam_b, [])]
        refreshed = [
            _batch(
                cam_a,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.40,
                        bbox=landmark_a,
                        camera_id=cam_a,
                    ),
                ],
            ),
            _batch(
                cam_b,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.35,
                        bbox=landmark_b,
                        camera_id=cam_b,
                    ),
                ],
            ),
        ]
        roi_by_bbox = {
            landmark_a: _batch(
                cam_a,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.20,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=cam_a,
                        representative_pixel=(584.0, 382.0),
                    ),
                ],
            ),
            landmark_b: _batch(
                cam_b,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.80,
                        bbox=(120.0, 120.0, 140.0, 150.0),
                        camera_id=cam_b,
                        representative_pixel=(130.0, 135.0),
                    ),
                ],
            ),
        }
        precise = _batch(
            cam_b,
            [
                Detection(
                    label="sunblock",
                    confidence=0.80,
                    bbox=(120.0, 120.0, 140.0, 150.0),
                    camera_id=cam_b,
                    representative_pixel=(130.0, 135.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.35,
                    bbox=landmark_b,
                    camera_id=cam_b,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue_by_bbox=roi_by_bbox,
            target_camera_rescue=[_batch(cam_a, []), _batch(cam_b, [])],
            frames=[_frame(cam_a), _frame(cam_b)],
            refreshed_frames=[_frame(cam_a, tag=b"\x02"), _frame(cam_b, tag=b"\x02")],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, cam_b)
        self.assertEqual(pipeline.last_trace.target_roi_hit_camera_count, 2)
        self.assertEqual(len(pipeline._target_roi_rescue_calls), 2)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)

    def test_r10_mug_regression_keeps_existing_rescue(self):
        command = "Find the mug on the picnic table."
        light = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.7,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id=CAM,
                ),
            ],
        )
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=(300.0, 300.0, 500.0, 450.0),
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        mug_rescue = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.55,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="mug",
                    confidence=0.55,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            refreshed_lightweight=refreshed,
            precise=precise,
            target_camera_rescue=[mug_rescue],
            target_roi_rescue=_batch(CAM, []),
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 0)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)

    def test_r11_lf01_mug_with_landmark_rescue_regression(self):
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
                    label="mug",
                    confidence=0.91,
                    bbox=(100.0, 100.0, 200.0, 200.0),
                    camera_id=CAM,
                    representative_pixel=(150.0, 200.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            target_roi_rescue=_batch(CAM, []),
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.mug_fresh_frame_calls, 0)
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 0)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)

    def test_r12_lf04_representative_mock_flow(self):
        command = "Find the sunblock beside the picnic table."
        rig_1_a = CAM
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(rig_1_a, [])]
        refreshed = [_batch(rig_1_a, [])]
        landmark_rescue_batch = _batch(
            rig_1_a,
            [
                Detection(
                    label="picnic table",
                    confidence=0.19,
                    bbox=landmark_bbox,
                    camera_id=rig_1_a,
                ),
            ],
        )
        roi_hit = _batch(
            rig_1_a,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=rig_1_a,
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        precise = _batch(
            rig_1_a,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=rig_1_a,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.19,
                    bbox=landmark_bbox,
                    camera_id=rig_1_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            landmark_rescue=landmark_rescue_batch,
            target_roi_rescue=roi_hit,
            target_camera_rescue=[_batch(rig_1_a, [])],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, rig_1_a)
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(result.landmark, "picnic_table")
        self.assertTrue(pipeline.last_trace.used_target_roi_rescue)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 0)
        self.assertIsNotNone(result.target_coord)

    def test_r13_trace_counts_for_hit_and_miss(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        hit_pipeline = _pipeline(
            lightweight=[_batch(CAM, [])],
            refreshed_lightweight=refreshed,
            precise=_batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.27,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
            target_roi_rescue=_batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.27,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                ],
            ),
            target_camera_rescue=[_batch(CAM, [])],
        )
        hit_pipeline.run(command, client=object())
        self.assertEqual(hit_pipeline.last_trace.target_roi_rescue_calls, 1)
        self.assertEqual(hit_pipeline.last_trace.target_camera_rescue_calls, 0)

        miss_pipeline = _pipeline(
            lightweight=[_batch(CAM, [])],
            refreshed_lightweight=refreshed,
            precise=_batch(
                CAM,
                [
                    Detection(
                        label="sunblock",
                        confidence=0.22,
                        bbox=(580.0, 375.0, 588.0, 389.0),
                        camera_id=CAM,
                        representative_pixel=(584.0, 382.0),
                    ),
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
            target_roi_rescue=_batch(CAM, []),
            target_camera_rescue=[
                _batch(
                    CAM,
                    [
                        Detection(
                            label="sunblock",
                            confidence=0.22,
                            bbox=(580.0, 375.0, 588.0, 389.0),
                            camera_id=CAM,
                            representative_pixel=(584.0, 382.0),
                        ),
                    ],
                )
            ],
        )
        miss_pipeline.run(command, client=object())
        self.assertEqual(miss_pipeline.last_trace.target_roi_rescue_calls, 1)
        self.assertEqual(miss_pipeline.last_trace.target_camera_rescue_calls, 1)


class TestStage1CameraTargetPreservation(unittest.TestCase):
    """Preserve CameraSelection target evidence when Precise lost the target."""

    def test_p1_precise_target_present_skips_preservation(self):
        from agent.target_selector.selector import CameraSelection

        command = "Find the sunblock beside the picnic table."
        desired_bbox = (580.0, 375.0, 588.0, 389.0)
        light = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.27,
                    bbox=desired_bbox,
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.31,
                    bbox=desired_bbox,
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.4,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(lightweight=[light], precise=precise)
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertFalse(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.preserved_camera_target_count, 0)
        self.assertFalse(
            any("target preservation applied" in line for line in cm.output)
        )

    def test_p2_preservation_merges_camera_selection_target(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(CAM, [])
        source = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=source,
        )
        parsed = ParsedCommand(
            raw_command="Find the sunblock beside the picnic table.",
            target="sunblock",
            landmark="picnic_table",
            relation="beside",
        )
        out, added = Stage1RuntimePipeline._append_selected_camera_target(
            precise, selection, parsed
        )
        self.assertEqual(added, 1)
        labels = [normalize_label(d.label) for d in out.detections]
        self.assertEqual(labels, ["sunblock"])

    def test_p3_target_only_not_full_batch_merge(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(CAM, [])
        source = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
                Detection(
                    label="bottle",
                    confidence=0.15,
                    bbox=(100.0, 100.0, 120.0, 130.0),
                    camera_id=CAM,
                ),
                Detection(
                    label="person",
                    confidence=0.99,
                    bbox=(10.0, 10.0, 40.0, 80.0),
                    camera_id=CAM,
                ),
            ],
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=source,
        )
        parsed = ParsedCommand(
            raw_command="Find the sunblock beside the picnic table.",
            target="sunblock",
            landmark="picnic_table",
            relation="beside",
        )
        out, added = Stage1RuntimePipeline._append_selected_camera_target(
            precise, selection, parsed
        )
        self.assertEqual(added, 1)
        labels = [normalize_label(d.label) for d in out.detections]
        self.assertEqual(labels, ["sunblock"])

    def test_p4_camera_mismatch_skips_preservation(self):
        from agent.target_selector.selector import CameraSelection

        precise = _batch(CAM, [])
        source = _batch(
            "rig_other",
            [
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id="rig_other",
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=source,
        )
        parsed = ParsedCommand(
            raw_command="Find the sunblock beside the picnic table.",
            target="sunblock",
            landmark="picnic_table",
            relation="beside",
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            out, added = Stage1RuntimePipeline._append_selected_camera_target(
                precise, selection, parsed
            )
        self.assertEqual(added, 0)
        self.assertIs(out, precise)
        self.assertTrue(
            any(
                "target preservation skipped reason=camera_mismatch" in line
                for line in cm.output
            )
        )

    def test_p5_image_size_mismatch_skips_preservation(self):
        from agent.target_selector.selector import CameraSelection

        precise = DetectionBatch(
            camera_id=CAM,
            image_width=1280,
            image_height=720,
            detections=(),
        )
        source = DetectionBatch(
            camera_id=CAM,
            image_width=640,
            image_height=480,
            detections=(
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
            ),
        )
        selection = CameraSelection(
            camera_id=CAM,
            score=1.0,
            reason="test",
            detection_batch=source,
        )
        parsed = ParsedCommand(
            raw_command="Find the sunblock beside the picnic table.",
            target="sunblock",
            landmark="picnic_table",
            relation="beside",
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            out, added = Stage1RuntimePipeline._append_selected_camera_target(
                precise, selection, parsed
            )
        self.assertEqual(added, 0)
        self.assertTrue(
            any(
                "target preservation skipped reason=incompatible_batch" in line
                for line in cm.output
            )
        )

    def test_p6_preservation_success_skips_target_rescue(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(CAM, [])]
        refreshed = [
            _batch(
                CAM,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=CAM,
                    ),
                ],
            ),
        ]
        roi_hit = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.4,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=_batch(CAM, []),
            target_camera_rescue=[_batch(CAM, [])],
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.preserved_camera_target_count, 1)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [])
        self.assertTrue(
            any("target preservation applied" in line for line in cm.output)
        )

    def test_p7_no_source_target_uses_existing_target_rescue(self):
        command = "Find the sunblock beside the picnic table."
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        light = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.42,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        precise = _batch(
            CAM,
            [
                Detection(
                    label="picnic table",
                    confidence=0.4,
                    bbox=landmark_bbox,
                    camera_id=CAM,
                ),
            ],
        )
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="sunblock",
                    confidence=0.25,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=CAM,
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[light],
            precise=precise,
            target_rescue=rescue,
            target_camera_rescue=[_batch(CAM, [])],
            target_roi_rescue=_batch(CAM, []),
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertFalse(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_rescue)

    def test_p8_lf04_roi_hit_precise_miss_preservation_success(self):
        command = "Find the sunblock beside the picnic table."
        rig_1_a = "rig_1_a"
        landmark_bbox = (300.0, 300.0, 500.0, 450.0)
        initial = [_batch(rig_1_a, [])]
        refreshed = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="picnic table",
                        confidence=0.42,
                        bbox=landmark_bbox,
                        camera_id=rig_1_a,
                    ),
                ],
            ),
        ]
        roi_hit = _batch(
            rig_1_a,
            [
                Detection(
                    label="sunblock",
                    confidence=0.135,
                    bbox=(580.0, 375.0, 588.0, 389.0),
                    camera_id=rig_1_a,
                    representative_pixel=(584.0, 382.0),
                ),
            ],
        )
        precise = _batch(
            rig_1_a,
            [
                Detection(
                    label="picnic table",
                    confidence=0.38,
                    bbox=landmark_bbox,
                    camera_id=rig_1_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=refreshed,
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=_batch(rig_1_a, []),
            target_camera_rescue=[_batch(rig_1_a, [])],
            frames=[_frame(rig_1_a, tag=b"\x01")],
            refreshed_frames=[_frame(rig_1_a, tag=b"\x02")],
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, rig_1_a)
        self.assertEqual(result.target_type, "sunblock")
        self.assertTrue(pipeline.last_trace.used_target_roi_rescue)
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)
        self.assertIsNotNone(result.target_coord)
        self.assertIsNotNone(result.anchor_coord)
        self.assertTrue(
            any("target preservation applied" in line for line in cm.output)
        )

    def test_p9_lf01_mug_path_unchanged(self):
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
        self.assertEqual(pipeline.last_trace.selected_target_label, "red mug")
        self.assertFalse(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)

    def test_p10_lf02_tumbler_path_unchanged(self):
        command = "Find the tumbler on the bench."
        rig_1_a = "rig_1_a"
        rig_3_b = "rig_3_b"
        initial = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="bench",
                        confidence=0.55,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_1_a,
                    ),
                ],
            ),
            _batch(
                rig_3_b,
                [
                    Detection(
                        label="bench",
                        confidence=0.648,
                        bbox=(10.0, 10.0, 80.0, 80.0),
                        camera_id=rig_3_b,
                    ),
                ],
            ),
        ]
        rescue = [
            _batch(
                rig_1_a,
                [
                    Detection(
                        label="tumbler",
                        confidence=0.42,
                        bbox=(20.0, 20.0, 40.0, 40.0),
                        camera_id=rig_1_a,
                        representative_pixel=(30.0, 40.0),
                    ),
                ],
            ),
            _batch(rig_3_b, []),
        ]
        precise = _batch(
            rig_1_a,
            [
                Detection(
                    label="tumbler",
                    confidence=0.45,
                    bbox=(20.0, 20.0, 40.0, 40.0),
                    camera_id=rig_1_a,
                    representative_pixel=(30.0, 40.0),
                ),
                Detection(
                    label="bench",
                    confidence=0.55,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id=rig_1_a,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=initial,
            refreshed_lightweight=initial,
            precise=precise,
            target_camera_rescue=rescue,
            target_roi_rescue=_batch(rig_1_a, []),
            frames=[_frame(rig_1_a, tag=b"\x11"), _frame(rig_3_b, tag=b"\x11")],
            refreshed_frames=[_frame(rig_1_a, tag=b"\x22"), _frame(rig_3_b, tag=b"\x22")],
        )
        result = pipeline.run(command, client=object())
        self.assertEqual(result.camera_id, rig_1_a)
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline.last_trace.target_roi_rescue_calls, 0)
        self.assertEqual(pipeline.last_trace.target_camera_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_preserved_camera_target)


class TestDelayedCameraCommitment(unittest.TestCase):
    """Top-K delayed commitment orchestration (K default remains 1)."""

    def tearDown(self):
        for key in (
            "MARC_CAMERA_TOP_K",
            "MARC_MUG_RESCUE_R01",
            "MARC_LANDMARK_ROI_R01",
            "MARC_LANDMARK_CAMERA_TARGET_RESCUE_R01",
        ):
            os.environ.pop(key, None)

    def _det(self, camera_id, label, conf, bbox=(10.0, 10.0, 40.0, 40.0), **kwargs):
        return Detection(
            label=label,
            confidence=conf,
            bbox=bbox,
            camera_id=camera_id,
            representative_pixel=(
                (bbox[0] + bbox[2]) / 2.0,
                bbox[3],
            ),
            **kwargs,
        )

    def _pipeline_multi_precise(
        self,
        *,
        lightweight,
        precise_by_camera,
        frames=None,
    ):
        precise_calls: List[str] = []
        ct_calls: List[str] = []
        builder_calls: List[str] = []

        initial_frames = list(frames) if frames is not None else [
            _frame(batch.camera_id, tag=b"\x01") for batch in lightweight
        ]

        def frame_provider(_client):
            return list(initial_frames)

        def precise_frame_provider(_client, camera_id: str):
            return _frame(camera_id, tag=b"\x03")

        def lightweight_vision(frames_in):
            return list(lightweight)

        def precise_vision(frame: RGBFrame):
            precise_calls.append(frame.camera_id)
            batch = precise_by_camera.get(frame.camera_id)
            if batch is None:
                return _batch(frame.camera_id, [])
            return batch

        camera_ids = sorted(
            {
                *(batch.camera_id for batch in lightweight),
                *precise_by_camera.keys(),
                *(frame.camera_id for frame in initial_frames),
            }
        )
        real_transform = __import__(
            "agent.coordinate_transformer", fromlist=["transform_selected_target"]
        ).transform_selected_target
        real_builder = __import__(
            "agent.result_builder", fromlist=["build_grounding_result"]
        ).build_grounding_result

        def counting_transform(selected, batch, intrinsics, pose_provider):
            ct_calls.append(batch.camera_id)
            return real_transform(selected, batch, intrinsics, pose_provider)

        def counting_builder(*args, **kwargs):
            builder_calls.append(str(kwargs.get("camera_selection_id")))
            return real_builder(*args, **kwargs)

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=camera_ids),
            frame_provider=frame_provider,
            precise_frame_provider=precise_frame_provider,
            intrinsics_provider=lambda _c, _id: INTRINSICS,
            lightweight_vision=lightweight_vision,
            precise_vision=precise_vision,
        )
        pipeline._precise_calls = precise_calls  # type: ignore[attr-defined]
        pipeline._ct_calls = ct_calls  # type: ignore[attr-defined]
        pipeline._builder_calls = builder_calls  # type: ignore[attr-defined]
        self._counting_transform = counting_transform
        self._counting_builder = counting_builder
        return pipeline

    def test_k1_default_single_precise(self):
        os.environ.pop("MARC_CAMERA_TOP_K", None)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [self._det(cam_a, "mug", 0.90), self._det(cam_a, "bench", 0.50)],
            ),
            _batch(
                cam_b,
                [self._det(cam_b, "mug", 0.40), self._det(cam_b, "bench", 0.50)],
            ),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [self._det(cam_a, "mug", 0.90), self._det(cam_a, "bench", 0.50)],
            ),
            cam_b: _batch(
                cam_b,
                [self._det(cam_b, "mug", 0.95), self._det(cam_b, "bench", 0.90)],
            ),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        with mock.patch(
            "agent.stage1_runtime.transform_selected_target",
            side_effect=self._counting_transform,
        ), mock.patch(
            "agent.stage1_runtime.build_grounding_result",
            side_effect=self._counting_builder,
        ):
            result = pipeline.run(
                "Find the mug near the bench.", client=object()
            )
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(pipeline._precise_calls, [cam_a])
        self.assertEqual(pipeline._ct_calls, [cam_a])
        self.assertEqual(len(pipeline._builder_calls), 1)
        self.assertEqual(pipeline.last_trace.camera_top_k, 1)

    def test_k2_recovers_stronger_second_camera(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        cam_a, cam_b = "camera_A", "camera_B"
        # LW: A higher target conf → preliminary rank 1; B weaker.
        light = [
            _batch(
                cam_a,
                [
                    self._det(cam_a, "mug", 0.85),
                    self._det(cam_a, "bench", 0.40, bbox=(200.0, 200.0, 240.0, 240.0)),
                ],
            ),
            _batch(
                cam_b,
                [
                    self._det(cam_b, "mug", 0.55),
                    self._det(cam_b, "bench", 0.80, bbox=(30.0, 30.0, 80.0, 80.0)),
                ],
            ),
        ]
        # Precise: A has mismatched geometry (low score); B has relation-friendly pair.
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    self._det(cam_a, "mug", 0.30, bbox=(200.0, 10.0, 220.0, 30.0)),
                    self._det(cam_a, "bench", 0.40, bbox=(10.0, 100.0, 50.0, 160.0)),
                ],
            ),
            cam_b: _batch(
                cam_b,
                [
                    self._det(cam_b, "mug", 0.70, bbox=(40.0, 10.0, 60.0, 30.0)),
                    self._det(cam_b, "bench", 0.90, bbox=(30.0, 30.0, 80.0, 90.0)),
                ],
            ),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        with mock.patch(
            "agent.stage1_runtime.transform_selected_target",
            side_effect=self._counting_transform,
        ), mock.patch(
            "agent.stage1_runtime.build_grounding_result",
            side_effect=self._counting_builder,
        ):
            result = pipeline.run(
                "Find the mug on the bench.", client=object()
            )
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b})
        self.assertEqual(result.camera_id, cam_b)
        self.assertEqual(pipeline._ct_calls, [cam_b])
        self.assertEqual(len(pipeline._builder_calls), 1)
        self.assertEqual(pipeline.last_trace.delayed_commit_successes, 2)
        self.assertGreaterEqual(pipeline.last_trace.timings.delayed_commit_ms, 0.0)

    def test_k2_first_camera_miss_continues(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(cam_a, [self._det(cam_a, "mug", 0.90)]),
            _batch(cam_b, [self._det(cam_b, "mug", 0.50)]),
        ]
        precise_by = {
            cam_a: _batch(cam_a, []),  # precise miss
            cam_b: _batch(cam_b, [self._det(cam_b, "mug", 0.80)]),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        result = pipeline.run("Find the mug.", client=object())
        self.assertEqual(result.camera_id, cam_b)
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b})
        self.assertEqual(pipeline.last_trace.delayed_commit_evaluated, 2)
        self.assertEqual(pipeline.last_trace.delayed_commit_successes, 1)

    def test_k2_all_candidates_fail(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(cam_a, [self._det(cam_a, "mug", 0.90)]),
            _batch(cam_b, [self._det(cam_b, "mug", 0.80)]),
        ]
        precise_by = {
            cam_a: _batch(cam_a, []),
            cam_b: _batch(cam_b, []),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        with self.assertRaises(ResultBuildError) as ctx:
            pipeline.run("Find the mug.", client=object())
        self.assertEqual(ctx.exception.which, "target_selection")
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b})

    def test_evidence_isolation_across_cameras(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [
                    self._det(cam_a, "mug", 0.70),
                    self._det(cam_a, "bench", 0.99),
                ],
            ),
            _batch(
                cam_b,
                [self._det(cam_b, "mug", 0.60)],
            ),
        ]
        # Precise A: mug only (landmark must come from A's LW, not B).
        # Precise B: mug + should not receive A's landmark.
        precise_by = {
            cam_a: _batch(cam_a, [self._det(cam_a, "mug", 0.50)]),
            cam_b: _batch(cam_b, [self._det(cam_b, "mug", 0.55)]),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        result = pipeline.run(
            "Find the mug near the bench.", client=object()
        )
        # Winner should prefer A because LW landmark preservation enables proximity.
        self.assertEqual(result.camera_id, cam_a)
        self.assertIsNotNone(pipeline.last_trace.selected_landmark_label)

    def test_invalid_top_k_falls_back_to_1(self):
        from agent.stage1_runtime import parse_camera_top_k

        self.assertEqual(parse_camera_top_k(""), 1)
        self.assertEqual(parse_camera_top_k("0"), 1)
        self.assertEqual(parse_camera_top_k("-3"), 1)
        self.assertEqual(parse_camera_top_k("abc"), 1)
        os.environ["MARC_CAMERA_TOP_K"] = "nope"
        self.assertEqual(parse_camera_top_k(), 1)

    def test_top_k_clamped_to_available(self):
        os.environ["MARC_CAMERA_TOP_K"] = "9"
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(cam_a, [self._det(cam_a, "mug", 0.90)]),
            _batch(cam_b, [self._det(cam_b, "mug", 0.40)]),
        ]
        precise_by = {
            cam_a: _batch(cam_a, [self._det(cam_a, "mug", 0.90)]),
            cam_b: _batch(cam_b, [self._det(cam_b, "mug", 0.40)]),
        }
        pipeline = self._pipeline_multi_precise(
            lightweight=light, precise_by_camera=precise_by
        )
        result = pipeline.run("Find the mug.", client=object())
        self.assertEqual(result.camera_id, cam_a)
        # Only two valid candidates exist → both evaluated, not nine.
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b})
        self.assertEqual(pipeline.last_trace.delayed_commit_evaluated, 2)


if __name__ == "__main__":
    unittest.main()


class TestSpecialistI3bRuntimeIntegration(unittest.TestCase):
    """MARC_SPECIALIST_RESCUE_I3B wiring in selected-camera evaluation."""

    def tearDown(self):
        os.environ.pop("MARC_SPECIALIST_RESCUE_I3B", None)

    def test_flag_off_skips_specialist(self):
        os.environ.pop("MARC_SPECIALIST_RESCUE_I3B", None)
        precise = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[
                _batch(
                    CAM,
                    [
                        Detection(
                            label="tumbler",
                            confidence=0.9,
                            bbox=(100.0, 100.0, 200.0, 200.0),
                            camera_id=CAM,
                            representative_pixel=(150.0, 200.0),
                        ),
                        Detection(
                            label="bench",
                            confidence=0.85,
                            bbox=(300.0, 300.0, 500.0, 450.0),
                            camera_id=CAM,
                        ),
                    ],
                )
            ],
            precise=precise,
            target_rescue=_batch(CAM, []),
            specialist_i3b=_batch(
                CAM,
                [
                    Detection(
                        label="tumbler",
                        confidence=0.5,
                        bbox=(100.0, 100.0, 140.0, 140.0),
                        camera_id=CAM,
                        representative_pixel=(120.0, 140.0),
                    ),
                ],
            ),
        )
        with self.assertRaises(ResultBuildError):
            pipeline.run("Find the tumbler on the bench.", client=object())
        self.assertEqual(pipeline._specialist_i3b_calls, [])

    def test_flag_on_target_rescue_success_skips_specialist(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        precise = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        rescue = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.35,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[
                _batch(
                    CAM,
                    [
                        Detection(
                            label="tumbler",
                            confidence=0.9,
                            bbox=(100.0, 100.0, 200.0, 200.0),
                            camera_id=CAM,
                            representative_pixel=(150.0, 200.0),
                        ),
                        Detection(
                            label="bench",
                            confidence=0.85,
                            bbox=(300.0, 300.0, 500.0, 450.0),
                            camera_id=CAM,
                        ),
                    ],
                )
            ],
            precise=precise,
            target_rescue=rescue,
            specialist_i3b=_batch(CAM, []),
        )
        result = pipeline.run("Find the tumbler on the bench.", client=object())
        self.assertEqual(result.target_type, "tumbler")
        self.assertTrue(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._specialist_i3b_calls, [])

    def test_flag_on_target_rescue_miss_uses_specialist_on_selected_camera(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        precise = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        specialist = _batch(
            CAM,
            [
                Detection(
                    label="tumbler",
                    confidence=0.42,
                    bbox=(100.0, 100.0, 140.0, 140.0),
                    camera_id=CAM,
                    representative_pixel=(120.0, 140.0),
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[
                _batch(
                    CAM,
                    [
                        Detection(
                            label="tumbler",
                            confidence=0.9,
                            bbox=(100.0, 100.0, 200.0, 200.0),
                            camera_id=CAM,
                            representative_pixel=(150.0, 200.0),
                        ),
                        Detection(
                            label="bench",
                            confidence=0.85,
                            bbox=(300.0, 300.0, 500.0, 450.0),
                            camera_id=CAM,
                        ),
                    ],
                )
            ],
            precise=precise,
            target_rescue=_batch(CAM, []),
            specialist_i3b=specialist,
        )
        result = pipeline.run("Find the tumbler on the bench.", client=object())
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline._specialist_i3b_calls, [(CAM, "tumbler")])
        self.assertTrue(pipeline.last_trace.used_specialist_i3b_rescue)
        self.assertEqual(pipeline.last_trace.specialist_i3b_calls, 1)

    def test_flag_on_disallowed_target_skips_specialist(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        precise = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )
        pipeline = _pipeline(
            lightweight=[
                _batch(
                    CAM,
                    [
                        Detection(
                            label="bench",
                            confidence=0.85,
                            bbox=(300.0, 300.0, 500.0, 450.0),
                            camera_id=CAM,
                        ),
                    ],
                )
            ],
            precise=precise,
            target_rescue=_batch(CAM, []),
            specialist_i3b=_batch(CAM, []),
        )
        with self.assertRaises(ResultBuildError):
            pipeline.run("Find the person on the bench.", client=object())
        self.assertEqual(pipeline._specialist_i3b_calls, [])

    def test_flag_on_specialist_error_fail_closed(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        precise = _batch(
            CAM,
            [
                Detection(
                    label="bench",
                    confidence=0.9,
                    bbox=(300.0, 300.0, 500.0, 450.0),
                    camera_id=CAM,
                ),
            ],
        )

        def boom(_frame: RGBFrame, _target: str):
            raise RuntimeError("specialist boom")

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[CAM]),
            frame_provider=lambda _c: [_frame(CAM)],
            precise_frame_provider=lambda _c, _id: _frame(CAM),
            intrinsics_provider=lambda _c, _id: INTRINSICS,
            lightweight_vision=lambda frames: [
                _batch(
                    CAM,
                    [
                        Detection(
                            label="tumbler",
                            confidence=0.9,
                            bbox=(100.0, 100.0, 200.0, 200.0),
                            camera_id=CAM,
                            representative_pixel=(150.0, 200.0),
                        ),
                        Detection(
                            label="bench",
                            confidence=0.85,
                            bbox=(300.0, 300.0, 500.0, 450.0),
                            camera_id=CAM,
                        ),
                    ],
                )
            ],
            precise_vision=lambda _f: precise,
            target_rescue_vision=lambda _f: _batch(CAM, []),
            specialist_i3b_vision=boom,
        )
        with self.assertRaises(ResultBuildError):
            pipeline.run("Find the tumbler on the bench.", client=object())
        self.assertEqual(pipeline.last_trace.specialist_i3b_calls, 0)
        self.assertFalse(pipeline.last_trace.used_specialist_i3b_rescue)



