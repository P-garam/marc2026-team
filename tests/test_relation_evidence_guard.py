"""Relation-evidence guard and bounded landmark shortlist supplements (default OFF)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Sequence
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import make_mock_pose_provider
from agent.schemas import Detection, DetectionBatch, ParsedCommand
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.target_selector.selector import TargetSelector
from agent.vision_detector import RGBFrame


INTRINSICS = __import__(
    "agent.coordinate_transformer", fromlist=["CameraIntrinsics"]
).CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)


def _frame(camera_id: str, tag: bytes = b"\x03") -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=2,
        height=2,
        data=tag * (2 * 2 * 3),
    )


def _det(
    camera_id: str,
    label: str,
    confidence: float,
    bbox=(100.0, 80.0, 200.0, 180.0),
) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        bbox=bbox,
        camera_id=camera_id,
    )


def _batch(camera_id: str, detections: Sequence[Detection]) -> DetectionBatch:
    return DetectionBatch(
        camera_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=tuple(detections),
    )


def _pipeline_k2(
    *,
    lightweight: Sequence[DetectionBatch],
    precise_by_camera: Dict[str, DetectionBatch],
    specialist_by_camera: Dict[str, DetectionBatch] | None = None,
    target_rescue_by_camera: Dict[str, DetectionBatch] | None = None,
) -> Stage1RuntimePipeline:
    precise_calls: List[str] = []
    specialist_calls: List[tuple[str, str]] = []

    def lightweight_vision(frames_in):
        return list(lightweight)

    def precise_vision(frame: RGBFrame):
        precise_calls.append(frame.camera_id)
        return precise_by_camera.get(frame.camera_id, _batch(frame.camera_id, []))

    def specialist_vision(frame: RGBFrame, target: str):
        specialist_calls.append((frame.camera_id, target))
        if specialist_by_camera is None:
            return _batch(frame.camera_id, [])
        return specialist_by_camera.get(frame.camera_id, _batch(frame.camera_id, []))

    def target_rescue_vision(frame: RGBFrame):
        if target_rescue_by_camera is None:
            return _batch(frame.camera_id, [])
        return target_rescue_by_camera.get(frame.camera_id, _batch(frame.camera_id, []))

    camera_ids = sorted(
        {
            *(b.camera_id for b in lightweight),
            *precise_by_camera.keys(),
            *(specialist_by_camera or {}).keys(),
            *(target_rescue_by_camera or {}).keys(),
        }
    )
    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=camera_ids),
        frame_provider=lambda _c: [_frame(cid) for cid in camera_ids],
        precise_frame_provider=lambda _c, cid: _frame(cid),
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lightweight_vision,
        precise_vision=precise_vision,
        target_rescue_vision=target_rescue_vision,
        specialist_i3b_vision=specialist_vision if specialist_by_camera else None,
    )
    pipeline._precise_calls = precise_calls  # type: ignore[attr-defined]
    pipeline._specialist_calls = specialist_calls  # type: ignore[attr-defined]
    return pipeline


class TestRelationEvidenceAccepted(unittest.TestCase):
    def test_beside_mismatch_rejected(self):
        parsed = ParsedCommand(
            raw_command="umbrella beside trash can",
            target="umbrella",
            landmark="trash can",
            relation="beside",
        )
        target = _det("cam", "umbrella", 0.8, bbox=(400.0, 80.0, 450.0, 180.0))
        landmark = _det("cam", "trash can", 0.9, bbox=(100.0, 80.0, 200.0, 180.0))
        batch = _batch("cam", [target, landmark])
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertFalse(TargetSelector.relation_evidence_accepted(selected, parsed))

    def test_beside_match_accepted(self):
        parsed = ParsedCommand(
            raw_command="umbrella beside trash can",
            target="umbrella",
            landmark="trash can",
            relation="beside",
        )
        target = _det("cam", "umbrella", 0.5, bbox=(210.0, 80.0, 260.0, 180.0))
        landmark = _det("cam", "trash can", 0.9, bbox=(100.0, 80.0, 200.0, 180.0))
        batch = _batch("cam", [target, landmark])
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertTrue(TargetSelector.relation_evidence_accepted(selected, parsed))

    def test_unsupported_relation_not_accepted(self):
        parsed = ParsedCommand(
            raw_command="umbrella above trash can",
            target="umbrella",
            landmark="trash can",
            relation="above",
        )
        target = _det("cam", "umbrella", 0.8, bbox=(210.0, 80.0, 260.0, 180.0))
        landmark = _det("cam", "trash can", 0.9, bbox=(100.0, 80.0, 200.0, 180.0))
        batch = _batch("cam", [target, landmark])
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertFalse(TargetSelector.relation_evidence_accepted(selected, parsed))

    def test_wrong_landmark_label_not_accepted(self):
        parsed = ParsedCommand(
            raw_command="umbrella beside trash can",
            target="umbrella",
            landmark="trash can",
            relation="beside",
        )
        target = _det("cam", "umbrella", 0.8, bbox=(210.0, 80.0, 260.0, 180.0))
        landmark = _det("cam", "bench", 0.9, bbox=(100.0, 80.0, 200.0, 180.0))
        batch = _batch("cam", [target, landmark])
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertFalse(TargetSelector.relation_evidence_accepted(selected, parsed))


class TestRelationEvidenceGuardRuntime(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("MARC_CAMERA_TOP_K", None)
        os.environ.pop("MARC_RELATION_EVIDENCE_GUARD_R01", None)
        os.environ.pop("MARC_SPECIALIST_RESCUE_I3B", None)
        os.environ.pop("MARC_SPECIALIST_RESCUE_MAX_CALLS_R01", None)
        os.environ.pop("MARC_CAMERA_LANDMARK_SUPPLEMENT_MAX", None)

    def test_guard_off_higher_mismatch_score_wins(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.40),
                    _det(cam_b, "trash can", 0.80, bbox=trash),
                ],
            ),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            cam_b: _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.49, bbox=(210.0, 80.0, 260.0, 180.0)),
                    _det(cam_b, "trash can", 0.90, bbox=trash),
                ],
            ),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_a)
        self.assertFalse(pipeline.last_trace.relation_evidence_guard_enabled)

    def test_guard_on_prefers_relation_consistent_camera(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.40),
                    _det(cam_b, "trash can", 0.80, bbox=trash),
                ],
            ),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            cam_b: _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.49, bbox=(210.0, 80.0, 260.0, 180.0)),
                    _det(cam_b, "trash can", 0.90, bbox=trash),
                ],
            ),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_b)
        self.assertTrue(pipeline.last_trace.relation_evidence_guard_enabled)

    def test_specialist_miss_on_first_camera_allows_second_when_guard_on(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(cam_a, [_det(cam_a, "umbrella", 0.90), _det(cam_a, "trash can", 0.5, bbox=trash)]),
            _batch(cam_b, [_det(cam_b, "trash can", 0.85, bbox=trash)]),
        ]
        precise_by = {
            cam_a: _batch(cam_a, [_det(cam_a, "trash can", 0.5, bbox=trash)]),
            cam_b: _batch(cam_b, [_det(cam_b, "trash can", 0.85, bbox=trash)]),
        }
        specialist_by = {
            cam_a: _batch(cam_a, []),
            cam_b: _batch(
                cam_b,
                [_det(cam_b, "umbrella", 0.56, bbox=(210.0, 80.0, 260.0, 180.0))],
            ),
        }
        pipeline = _pipeline_k2(
            lightweight=light,
            precise_by_camera=precise_by,
            specialist_by_camera=specialist_by,
            target_rescue_by_camera={
                cam_a: _batch(cam_a, []),
                cam_b: _batch(cam_b, []),
            },
        )
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_b)
        self.assertEqual(
            pipeline._specialist_calls,
            [(cam_a, "umbrella"), (cam_b, "umbrella")],
        )
        self.assertEqual(pipeline.last_trace.specialist_i3b_calls, 2)
        self.assertTrue(pipeline.last_trace.used_specialist_i3b_rescue)

    def test_guard_off_specialist_max_one_call_even_after_miss(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        beside_ok = (210.0, 80.0, 260.0, 180.0)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.40, bbox=beside_ok),
                    _det(cam_b, "trash can", 0.85, bbox=trash),
                ],
            ),
        ]
        precise_by = {
            cam_a: _batch(cam_a, [_det(cam_a, "trash can", 0.85, bbox=trash)]),
            cam_b: _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.56, bbox=beside_ok),
                    _det(cam_b, "trash can", 0.85, bbox=trash),
                ],
            ),
        }
        specialist_by = {
            cam_a: _batch(cam_a, []),
            cam_b: _batch(cam_b, []),
        }
        pipeline = _pipeline_k2(
            lightweight=light,
            precise_by_camera=precise_by,
            specialist_by_camera=specialist_by,
            target_rescue_by_camera={cam_a: _batch(cam_a, []), cam_b: _batch(cam_b, [])},
        )
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_b)
        self.assertEqual(pipeline._specialist_calls, [(cam_a, "umbrella")])
        self.assertEqual(pipeline.last_trace.specialist_i3b_calls, 1)
        self.assertFalse(pipeline.last_trace.used_specialist_i3b_rescue)

    def test_guard_on_max_calls_two_blocks_third_specialist(self):
        os.environ["MARC_CAMERA_TOP_K"] = "3"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        os.environ["MARC_SPECIALIST_RESCUE_MAX_CALLS_R01"] = "2"
        trash = (100.0, 80.0, 200.0, 180.0)
        beside_ok = (210.0, 80.0, 260.0, 180.0)
        cam_a, cam_b, cam_c = "camera_A", "camera_B", "camera_C"
        light = [
            _batch(cam_a, [_det(cam_a, "trash can", 0.90, bbox=trash)]),
            _batch(cam_b, [_det(cam_b, "trash can", 0.85, bbox=trash)]),
            _batch(
                cam_c,
                [
                    _det(cam_c, "umbrella", 0.35, bbox=beside_ok),
                    _det(cam_c, "trash can", 0.80, bbox=trash),
                ],
            ),
        ]
        precise_by = {
            cam_a: _batch(cam_a, [_det(cam_a, "trash can", 0.90, bbox=trash)]),
            cam_b: _batch(cam_b, [_det(cam_b, "trash can", 0.85, bbox=trash)]),
            cam_c: _batch(
                cam_c,
                [
                    _det(cam_c, "umbrella", 0.56, bbox=beside_ok),
                    _det(cam_c, "trash can", 0.80, bbox=trash),
                ],
            ),
        }
        specialist_by = {
            cam_a: _batch(cam_a, []),
            cam_b: _batch(cam_b, []),
            cam_c: _batch(
                cam_c,
                [_det(cam_c, "umbrella", 0.56, bbox=beside_ok)],
            ),
        }
        empty_rescue = {
            cam_a: _batch(cam_a, []),
            cam_b: _batch(cam_b, []),
            cam_c: _batch(cam_c, []),
        }
        pipeline = _pipeline_k2(
            lightweight=light,
            precise_by_camera=precise_by,
            specialist_by_camera=specialist_by,
            target_rescue_by_camera=empty_rescue,
        )
        result = pipeline.run("Find the umbrella beside the trash can.", client=object())
        self.assertEqual(result.camera_id, cam_c)
        self.assertEqual(
            pipeline._specialist_calls,
            [(cam_a, "umbrella"), (cam_b, "umbrella")],
        )
        self.assertEqual(pipeline.last_trace.specialist_i3b_calls, 2)

    def test_no_relation_ok_candidates_fallback_to_winner_pool(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b = "camera_A", "camera_B"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.40, bbox=(500.0, 80.0, 550.0, 180.0)),
                    _det(cam_b, "trash can", 0.80, bbox=trash),
                ],
            ),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 1.0, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.85, bbox=trash),
                ],
            ),
            cam_b: _batch(
                cam_b,
                [
                    _det(cam_b, "umbrella", 0.49, bbox=(500.0, 80.0, 550.0, 180.0)),
                    _det(cam_b, "trash can", 0.90, bbox=trash),
                ],
            ),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_a)

    def test_landmark_supplement_capped_at_one(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        os.environ["MARC_CAMERA_LANDMARK_SUPPLEMENT_MAX"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b, cam_c, cam_d = "camera_A", "camera_B", "camera_C", "camera_D"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 0.95, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.30, bbox=trash),
                ],
            ),
            _batch(cam_b, [_det(cam_b, "umbrella", 0.20)]),
            _batch(cam_c, [_det(cam_c, "trash can", 0.88, bbox=trash)]),
            _batch(cam_d, [_det(cam_d, "trash can", 0.87, bbox=trash)]),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 0.95, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.30, bbox=trash),
                ],
            ),
            cam_b: _batch(cam_b, []),
            cam_c: _batch(
                cam_c,
                [
                    _det(cam_c, "umbrella", 0.55, bbox=(210.0, 80.0, 260.0, 180.0)),
                    _det(cam_c, "trash can", 0.88, bbox=trash),
                ],
            ),
            cam_d: _batch(cam_d, [_det(cam_d, "trash can", 0.87, bbox=trash)]),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        pipeline.run("Find the umbrella beside the trash can.", client=object())
        self.assertEqual(pipeline.last_trace.landmark_shortlist_supplement, 1)
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b, cam_c})
        self.assertNotIn(cam_d, pipeline._precise_calls)

    def test_landmark_supplement_adds_third_camera_when_guard_on(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        cam_a, cam_b, cam_c = "camera_A", "camera_B", "camera_C"
        light = [
            _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 0.95, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.30, bbox=trash),
                ],
            ),
            _batch(cam_b, [_det(cam_b, "umbrella", 0.20)]),
            _batch(cam_c, [_det(cam_c, "trash can", 0.88, bbox=trash)]),
        ]
        precise_by = {
            cam_a: _batch(
                cam_a,
                [
                    _det(cam_a, "umbrella", 0.95, bbox=(400.0, 80.0, 450.0, 180.0)),
                    _det(cam_a, "trash can", 0.30, bbox=trash),
                ],
            ),
            cam_b: _batch(cam_b, []),
            cam_c: _batch(
                cam_c,
                [
                    _det(cam_c, "umbrella", 0.55, bbox=(210.0, 80.0, 260.0, 180.0)),
                    _det(cam_c, "trash can", 0.88, bbox=trash),
                ],
            ),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        result = pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        self.assertEqual(result.camera_id, cam_c)
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b, cam_c})
        self.assertEqual(pipeline.last_trace.landmark_shortlist_supplement, 1)

    def test_no_landmark_command_skips_supplement(self):
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        cam_a, cam_b, cam_c = "camera_A", "camera_B", "camera_C"
        light = [
            _batch(cam_a, [_det(cam_a, "umbrella", 0.95)]),
            _batch(cam_b, [_det(cam_b, "umbrella", 0.40)]),
            _batch(cam_c, [_det(cam_c, "bench", 0.90)]),
        ]
        precise_by = {
            cam_a: _batch(cam_a, [_det(cam_a, "umbrella", 0.95)]),
            cam_b: _batch(cam_b, [_det(cam_b, "umbrella", 0.80)]),
        }
        pipeline = _pipeline_k2(lightweight=light, precise_by_camera=precise_by)
        result = pipeline.run("Find the umbrella.", client=object())
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(set(pipeline._precise_calls), {cam_a, cam_b})
        self.assertEqual(pipeline.last_trace.landmark_shortlist_supplement, 0)

    def test_lf01_regression_guard_off(self):
        os.environ.pop("MARC_RELATION_EVIDENCE_GUARD_R01", None)
        cam = "rig_1_a"
        light = _batch(
            cam,
            [
                _det(cam, "mug", 0.91, bbox=(100.0, 100.0, 200.0, 200.0)),
                _det(cam, "picnic table", 0.88, bbox=(300.0, 300.0, 500.0, 450.0)),
            ],
        )
        precise = _batch(
            cam,
            [
                _det(cam, "mug", 0.95, bbox=(100.0, 100.0, 200.0, 200.0)),
                _det(cam, "picnic table", 0.9, bbox=(300.0, 300.0, 500.0, 450.0)),
            ],
        )
        pipeline = _pipeline_k2(
            lightweight=[light],
            precise_by_camera={cam: precise},
        )
        result = pipeline.run("Find the mug on the picnic table.", client=object())
        self.assertEqual(result.target_type, "mug")


if __name__ == "__main__":
    unittest.main()
