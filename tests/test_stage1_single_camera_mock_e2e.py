"""Single-CCTV Stage 1 Mock E2E: Parser → Selector → CT → Builder → GroundingResult.

Uses real CommandParser, TargetSelector, CT (``make_mock_pose_provider``), and
Result Builder. No MARC simulator / Dataset Generator / ROS runtime required.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401  # test-only; must precede marc_sdk imports

from marc_sdk.types import GroundingResult

from agent.command_parser.parser import CommandParser
from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
from agent.schemas import Detection, DetectionBatch
from agent.stage1_pipeline import run_stage1_mock_single_camera


CAMERA_ID = "rig_3_b"
GROUND_Z = 16.5

INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)

RAW_COMMAND = "빨간 벤치 오른쪽에 있는 사람을 찾아라."


class TestStage1SingleCameraMockE2E(unittest.TestCase):
    def test_stage1_single_camera_mock_e2e(self):
        parsed = CommandParser.parse(RAW_COMMAND)
        self.assertEqual(parsed.target, "person")
        self.assertEqual(parsed.landmark, "bench")
        self.assertEqual(parsed.relation, "right")

        person = Detection(
            label="person",
            confidence=0.93,
            bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID,
            representative_pixel=(740.0, 510.0),
        )
        bench = Detection(
            label="bench",
            confidence=0.88,
            bbox=(600.0, 400.0, 700.0, 450.0),
            camera_id=CAMERA_ID,
        )
        batch = DetectionBatch(
            camera_id=CAMERA_ID,
            image_width=1280,
            image_height=720,
            detections=(person, bench),
        )

        provider = make_mock_pose_provider(camera_ids=[CAMERA_ID])
        result = run_stage1_mock_single_camera(
            parsed,
            precise_batch=batch,
            intrinsics=INTRINSICS,
            pose_provider=provider,
        )

        self.assertIsInstance(result, GroundingResult)
        self.assertEqual(result.camera_id, CAMERA_ID)
        self.assertEqual(result.target_type, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "right")
        self.assertEqual(len(result.target_coord), 3)
        self.assertEqual(len(result.anchor_coord), 3)
        self.assertNotEqual(result.target_coord, [0.0, 0.0, 0.0])
        self.assertNotEqual(result.anchor_coord, [0.0, 0.0, 0.0])

        # Expected world point for representative pixel (740, 510) under mock cam.
        self.assertAlmostEqual(result.target_coord[0], -59.2, places=6)
        self.assertAlmostEqual(result.target_coord[1], 148.8, places=6)
        self.assertAlmostEqual(result.target_coord[2], GROUND_Z, places=6)

        # Landmark uses bbox bottom-center → (650, 450).
        self.assertAlmostEqual(result.anchor_coord[0], -59.92, places=6)
        self.assertAlmostEqual(result.anchor_coord[1], 149.28, places=6)
        self.assertAlmostEqual(result.anchor_coord[2], GROUND_Z, places=6)


if __name__ == "__main__":
    unittest.main()
