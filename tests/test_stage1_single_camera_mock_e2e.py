"""Single-CCTV Stage 1 Mock E2E: Parser → Selector → CT → Builder → GroundingResult.

Uses the real CommandParser, TargetSelector, Coordinate Transformer
(``StaticCameraPoseProvider`` + ``transform_selected_target``), and Result Builder.
No MARC simulator / Dataset Generator / ROS runtime required.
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
from agent.coordinate_transformer.camera_pose_provider import StaticCameraPoseProvider
from agent.coordinate_transformer.transformer import transform_selected_target
from agent.coordinate_transformer.types import CameraExtrinsic, CameraIntrinsics
from agent.result_builder import build_grounding_result
from agent.schemas import Detection, DetectionBatch
from agent.target_selector.selector import TargetSelector


CAMERA_ID = "rig_3_b"
GROUND_Z = 16.5

# Same synthetic camera used by CT unit tests (downward-looking).
INTRINSICS = CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)
DOWNWARD_CAM = CameraExtrinsic(
    position_world=(-60.0, 150.0, 24.5),
    rotation_cam_to_world=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
)

# Parser-supported Korean command (see tests/test_command_parser.py).
RAW_COMMAND = "빨간 벤치 오른쪽에 있는 사람을 찾아라."


class TestStage1SingleCameraMockE2E(unittest.TestCase):
    def test_stage1_single_camera_mock_e2e(self):
        # 1) Real parser
        parsed = CommandParser.parse(RAW_COMMAND)
        self.assertEqual(parsed.target, "person")
        self.assertEqual(parsed.landmark, "bench")
        self.assertEqual(parsed.relation, "right")

        # 2) Synthetic precise DetectionBatch for one CCTV
        # Target pixel (740, 510) matches the CT hand-calculated example.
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

        # 3) Real selector
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected.detection.label, "person")
        self.assertEqual(selected.detection.camera_id, CAMERA_ID)
        self.assertIsNotNone(selected.landmark_detection)
        self.assertEqual(selected.landmark_detection.label, "bench")
        self.assertEqual(selected.landmark, "bench")
        self.assertEqual(selected.relation, "right")

        # 4) Real CT with StaticCameraPoseProvider (no platform)
        provider = StaticCameraPoseProvider(
            extrinsics={CAMERA_ID: DOWNWARD_CAM},
            ground_heights={CAMERA_ID: GROUND_Z},
        )
        coords = transform_selected_target(selected, batch, INTRINSICS, provider)
        self.assertTrue(coords.target.ok, coords.target.failure)
        self.assertTrue(coords.anchor.ok, coords.anchor.failure)

        # 5) Real Result Builder → official SDK type
        result = build_grounding_result(parsed, selected, coords)

        self.assertIsInstance(result, GroundingResult)
        self.assertEqual(result.camera_id, CAMERA_ID)
        self.assertEqual(result.target_type, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "right")
        self.assertEqual(len(result.target_coord), 3)
        self.assertEqual(len(result.anchor_coord), 3)

        # Expected world point for representative pixel (740, 510) under this camera.
        self.assertAlmostEqual(result.target_coord[0], -59.2, places=6)
        self.assertAlmostEqual(result.target_coord[1], 148.8, places=6)
        self.assertAlmostEqual(result.target_coord[2], GROUND_Z, places=6)

        # Landmark uses bbox bottom-center fallback → (650, 450).
        self.assertAlmostEqual(result.anchor_coord[0], -59.92, places=6)
        self.assertAlmostEqual(result.anchor_coord[1], 149.28, places=6)
        self.assertAlmostEqual(result.anchor_coord[2], GROUND_Z, places=6)


if __name__ == "__main__":
    unittest.main()
