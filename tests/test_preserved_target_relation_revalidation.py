"""Preserved ROI target relation revalidation (guard ON, default OFF path unchanged)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import List, Sequence

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
from agent.schemas import Detection, DetectionBatch, ParsedCommand
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.target_selector.selector import TargetSelector
from agent.vision_detector import RGBFrame


CAM = "rig_1_a"
INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)

# Landmark large enough that "beside" threshold is generous when bottoms align.
LANDMARK_BBOX = (300.0, 300.0, 500.0, 450.0)
# Preserved ROI target: high score via proximity, but bottom alignment fails beside.
PRESERVED_MISMATCH_BBOX = (580.0, 375.0, 588.0, 389.0)
PRESERVED_PIXEL = (584.0, 382.0)
# Relation-consistent beside candidate (adjacent, bottoms aligned).
RESCUE_MATCH_BBOX = (505.0, 340.0, 540.0, 390.0)
RESCUE_MATCH_PIXEL = (522.0, 365.0)
# Another mismatch candidate for retry-still-mismatch case.
RESCUE_MISMATCH_BBOX = (900.0, 80.0, 950.0, 130.0)
RESCUE_MISMATCH_PIXEL = (925.0, 105.0)

COMMAND = "Find the sunblock beside the picnic table."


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


def _det(
    label: str,
    confidence: float,
    bbox,
    *,
    camera_id: str = CAM,
    pixel=None,
) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        bbox=bbox,
        camera_id=camera_id,
        representative_pixel=pixel,
    )


def _pipeline(
    *,
    precise: DetectionBatch,
    target_roi_rescue: DetectionBatch,
    target_rescue: DetectionBatch | None,
    landmark_in_refreshed: bool = True,
) -> Stage1RuntimePipeline:
    """ROI hit + precise miss path that triggers camera-target preservation."""

    initial = [_batch(CAM, [])]
    refreshed_dets = []
    if landmark_in_refreshed:
        refreshed_dets.append(
            _det("picnic table", 0.42, LANDMARK_BBOX),
        )
    refreshed = [_batch(CAM, refreshed_dets)]

    target_rescue_calls: List[str] = []
    effective_rescue = target_rescue

    def lightweight_vision(frames_in):
        return list(initial) if len(frames_in) else list(initial)

    light_calls: List[int] = []

    def lightweight_vision_tracked(frames_in):
        idx = len(light_calls)
        light_calls.append(idx)
        if idx == 0:
            return list(initial)
        return list(refreshed)

    def precise_vision(frame: RGBFrame):
        return precise

    def target_rescue_vision(frame: RGBFrame):
        target_rescue_calls.append(frame.camera_id)
        assert effective_rescue is not None
        if effective_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return effective_rescue

    def target_roi_rescue_vision(frame: RGBFrame, roi_bbox: Sequence[float]):
        if target_roi_rescue.camera_id != frame.camera_id:
            return _batch(frame.camera_id, [])
        return target_roi_rescue

    def target_camera_rescue_vision(frames_in: Sequence[RGBFrame]):
        return [_batch(f.camera_id, []) for f in frames_in]

    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=[CAM]),
        frame_provider=lambda _c: [_frame(CAM, tag=b"\x01")],
        precise_frame_provider=lambda _c, cid: _frame(cid, tag=b"\x03"),
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lightweight_vision_tracked,
        precise_vision=precise_vision,
        target_rescue_vision=target_rescue_vision if target_rescue is not None else None,
        target_roi_rescue_vision=target_roi_rescue_vision,
        target_camera_rescue_vision=target_camera_rescue_vision,
    )
    pipeline._target_rescue_calls = target_rescue_calls  # type: ignore[attr-defined]
    return pipeline


class TestPreservedTargetRelationRevalidation(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("MARC_RELATION_EVIDENCE_GUARD_R01", None)
        os.environ.pop("MARC_TILED_RESCUE_R01", None)
        os.environ.pop("MARC_CAMERA_TOP_K", None)

    def _assert_preserved_mismatch_geometry(self):
        parsed = ParsedCommand(
            raw_command=COMMAND,
            target="sunblock",
            landmark="picnic table",
            relation="beside",
        )
        preserved = _det(
            "sunblock",
            0.135,
            PRESERVED_MISMATCH_BBOX,
            pixel=PRESERVED_PIXEL,
        )
        landmark = _det("picnic table", 0.4, LANDMARK_BBOX)
        selected = TargetSelector.select_target(
            parsed, _batch(CAM, [preserved, landmark])
        )
        self.assertIsNotNone(selected)
        self.assertFalse(
            TargetSelector.relation_evidence_accepted(selected, parsed)
        )

    def test_a_guard_on_retry_finds_relation_consistent_target(self):
        """A: mismatch preserved + relation-consistent rescue -> adopt rescue."""
        self._assert_preserved_mismatch_geometry()
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        roi_hit = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        precise = _batch(CAM, [_det("picnic table", 0.4, LANDMARK_BBOX)])
        rescue = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.25,
                    RESCUE_MATCH_BBOX,
                    pixel=RESCUE_MATCH_PIXEL,
                ),
            ],
        )
        pipeline = _pipeline(
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=rescue,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(COMMAND, client=object())

        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(
            pipeline.last_trace.representative_pixel, RESCUE_MATCH_PIXEL
        )
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [CAM])
        self.assertTrue(
            any(
                "preserved target relation revalidation accepted source=target_rescue"
                in line
                for line in cm.output
            )
        )
        parsed = ParsedCommand(
            raw_command=COMMAND,
            target="sunblock",
            landmark="picnic table",
            relation="beside",
        )
        # Final selected geometry must be relation-accepted.
        final = TargetSelector.select_target(
            parsed,
            _batch(
                CAM,
                [
                    _det(
                        "sunblock",
                        0.25,
                        RESCUE_MATCH_BBOX,
                        pixel=RESCUE_MATCH_PIXEL,
                    ),
                    _det("picnic table", 0.4, LANDMARK_BBOX),
                ],
            ),
        )
        self.assertTrue(TargetSelector.relation_evidence_accepted(final, parsed))

    def test_b_guard_on_retry_miss_keeps_preserved(self):
        """B: rescue miss -> keep preserved target (not None)."""
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        roi_hit = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        precise = _batch(CAM, [_det("picnic table", 0.4, LANDMARK_BBOX)])
        pipeline = _pipeline(
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=_batch(CAM, []),
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(COMMAND, client=object())

        self.assertEqual(result.target_type, "sunblock")
        self.assertIsNotNone(pipeline.last_trace.result)
        self.assertEqual(
            pipeline.last_trace.representative_pixel, PRESERVED_PIXEL
        )
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [CAM])
        self.assertTrue(
            any(
                "fallback reason=rescue_miss" in line for line in cm.output
            )
        )

    def test_c_guard_on_retry_also_mismatches_keeps_preserved(self):
        """C: rescue target also relation-mismatch -> keep preserved."""
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        roi_hit = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        precise = _batch(CAM, [_det("picnic table", 0.4, LANDMARK_BBOX)])
        rescue = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.40,
                    RESCUE_MISMATCH_BBOX,
                    pixel=RESCUE_MISMATCH_PIXEL,
                ),
            ],
        )
        pipeline = _pipeline(
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=rescue,
        )
        with self.assertLogs("agent.stage1_runtime", level="INFO") as cm:
            result = pipeline.run(COMMAND, client=object())

        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(
            pipeline.last_trace.representative_pixel, PRESERVED_PIXEL
        )
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 1)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertTrue(
            any(
                "fallback reason=relation_mismatch" in line for line in cm.output
            )
        )

    def test_d_guard_off_no_extra_rescue(self):
        """D: guard OFF -> byte-for-byte prior behavior (no revalidation rescue)."""
        os.environ.pop("MARC_RELATION_EVIDENCE_GUARD_R01", None)
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        roi_hit = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        precise = _batch(CAM, [_det("picnic table", 0.4, LANDMARK_BBOX)])
        rescue = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.25,
                    RESCUE_MATCH_BBOX,
                    pixel=RESCUE_MATCH_PIXEL,
                ),
            ],
        )
        pipeline = _pipeline(
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=rescue,
        )
        result = pipeline.run(COMMAND, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(
            pipeline.last_trace.representative_pixel, PRESERVED_PIXEL
        )
        self.assertTrue(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [])

    def test_e_precise_target_present_skips_preservation_and_revalidation(self):
        """E: precise already has target -> no preservation / no revalidation rescue."""
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        roi_hit = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        precise_pixel = (510.0, 360.0)
        precise = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.55,
                    RESCUE_MATCH_BBOX,
                    pixel=precise_pixel,
                ),
                _det("picnic table", 0.4, LANDMARK_BBOX),
            ],
        )
        rescue = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.99,
                    RESCUE_MISMATCH_BBOX,
                    pixel=RESCUE_MISMATCH_PIXEL,
                ),
            ],
        )
        pipeline = _pipeline(
            precise=precise,
            target_roi_rescue=roi_hit,
            target_rescue=rescue,
        )
        result = pipeline.run(COMMAND, client=object())
        self.assertEqual(result.target_type, "sunblock")
        self.assertEqual(pipeline.last_trace.representative_pixel, precise_pixel)
        self.assertFalse(pipeline.last_trace.used_preserved_camera_target)
        self.assertEqual(pipeline.last_trace.target_rescue_calls, 0)
        self.assertFalse(pipeline.last_trace.used_target_rescue)
        self.assertEqual(pipeline._target_rescue_calls, [])

    def test_f_no_relation_skips_revalidation(self):
        """F: command without relation -> no revalidation even with preservation flag."""
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_R01"] = "0"

        from agent.stage1_runtime import Stage1RunTrace, Stage1Timings

        command = "Find the sunblock."
        parsed = ParsedCommand(
            raw_command=command,
            target="sunblock",
            landmark=None,
            relation=None,
        )
        preserved_batch = _batch(
            CAM,
            [
                _det(
                    "sunblock",
                    0.135,
                    PRESERVED_MISMATCH_BBOX,
                    pixel=PRESERVED_PIXEL,
                ),
            ],
        )
        selected = TargetSelector.select_target(parsed, preserved_batch)
        self.assertIsNotNone(selected)

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[CAM]),
            frame_provider=lambda _c: [_frame(CAM)],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: INTRINSICS,
        )
        rescue_calls: List[str] = []

        def target_rescue_vision(frame: RGBFrame):
            rescue_calls.append(frame.camera_id)
            return _batch(
                frame.camera_id,
                [
                    _det(
                        "sunblock",
                        0.25,
                        RESCUE_MATCH_BBOX,
                        pixel=RESCUE_MATCH_PIXEL,
                    ),
                ],
            )

        pipeline._target_rescue_vision = target_rescue_vision  # type: ignore[method-assign]
        trace = Stage1RunTrace(command=command)
        timings = Stage1Timings()
        out_batch, out_selected = pipeline._try_preserved_target_relation_revalidation(
            preserved_batch,
            _frame(CAM),
            parsed,
            trace,
            timings,
            selected=selected,
            target_preservation_added=1,
        )
        self.assertIs(out_batch, preserved_batch)
        self.assertIs(out_selected, selected)
        self.assertEqual(trace.target_rescue_calls, 0)
        self.assertFalse(trace.used_target_rescue)
        self.assertEqual(rescue_calls, [])


if __name__ == "__main__":
    unittest.main()
