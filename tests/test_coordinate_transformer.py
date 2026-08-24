"""coordinate_transformer test.

실행:
    $env:PYTHONPATH = "<저장소 루트>"
    python tests/test_coordinate_transformer.py
"""

import itertools
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.coordinate_transformer.camera_pose_provider import (
    CameraPoseProvider,
    RuntimeCameraPoseProvider,
    StaticCameraPoseProvider,
    make_mock_pose_provider,
    quaternion_to_rotation_matrix,
)
from agent.coordinate_transformer.transformer import (
    bottom_center_of,
    intersect_ray_with_plane,
    intersect_ray_with_vertical_line,
    pixel_to_ray,
    pixel_to_world,
    representative_pixel_of,
    transform_selected_target,
    world_to_pixel,
    _decide_support,
    _landmark_footprint,
    _select_elevated_column,
)
from agent.coordinate_transformer.types import (
    CameraExtrinsic,
    CameraIntrinsics,
    CoordSource,
    TransformFailure,
    WorldPoint,
)
from agent.schemas import Detection, DetectionBatch, SelectedTarget

"""# Mock 카메라"""

INTRINSICS = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720)

# 지면에서 8m 위에 매달려 똑바로 아래를 내려다보는 카메라.
DOWNWARD_CAM = CameraExtrinsic(
    position_world=(-60.0, 150.0, 24.5),
    rotation_cam_to_world=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
)

# 수평으로 world +X 방향을 바라보는 카메라.
HORIZONTAL_CAM = CameraExtrinsic(
    position_world=(0.0, 0.0, 20.0),
    rotation_cam_to_world=(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
)

# 지면 3.5m 위에서 30도로 world +Y 쪽을 내려다보는 카메라.
# 실제 CCTV(지면 위 2.7~5m, 6~17m 앞을 봄)와 같은 사각 시야다.
# `on` 처리는 "bbox 아래변 = 카메라에 가까운 쪽 접지선"을 전제하므로 수직 하방 카메라로는
# 검증할 수 없다. DOWNWARD_CAM에서는 bbox 아래변이 오히려 물체의 윗면이 된다.
_SIN30, _COS30 = 0.5, math.sqrt(3.0) / 2.0
OBLIQUE_CAM = CameraExtrinsic(
    position_world=(0.0, 0.0, 20.0),
    rotation_cam_to_world=(1.0, 0.0, 0.0, 0.0, -_SIN30, _COS30, 0.0, -_COS30, -_SIN30),
)

# ground height
GROUND_Z = 16.5

CAMERA_ID = "rig_3_b"


class TestPixelToWorld(unittest.TestCase):
    """픽셀 좌표계 -> world 좌표계 변환 테스트"""

    def test_hand_calculated_example(self):
        result = pixel_to_world((740.0, 510.0), INTRINSICS, DOWNWARD_CAM, GROUND_Z)

        self.assertTrue(result.ok)
        self.assertIsNone(result.failure)
        self.assertAlmostEqual(result.point.x, -59.2, places=6)
        self.assertAlmostEqual(result.point.y, 148.8, places=6)
        self.assertAlmostEqual(result.point.z, GROUND_Z, places=6)

    def test_center_pixel_lands_directly_below_camera(self):
        """기대: 카메라 바로 밑이 나와야 함."""
        result = pixel_to_world((640.0, 360.0), INTRINSICS, DOWNWARD_CAM, GROUND_Z)

        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.point.x, -60.0, places=6)
        self.assertAlmostEqual(result.point.y, 150.0, places=6)

    def test_result_z_is_exactly_the_ground_plane(self):
        """기대: 여기서 부동소수점 오차가 발생하면 안됨."""
        result = pixel_to_world((1100.0, 700.0), INTRINSICS, DOWNWARD_CAM, GROUND_Z)

        self.assertTrue(result.ok)
        self.assertEqual(result.point.z, GROUND_Z)


class TestRay(unittest.TestCase):
    def test_ray_starts_at_camera_position(self):
        origin, _direction = pixel_to_ray((740.0, 510.0), INTRINSICS, DOWNWARD_CAM)
        self.assertEqual(origin, DOWNWARD_CAM.position_world)

    def test_downward_camera_produces_downward_ray(self):
        _origin, direction = pixel_to_ray((740.0, 510.0), INTRINSICS, DOWNWARD_CAM)

        self.assertAlmostEqual(direction[0], 0.1, places=6)
        self.assertAlmostEqual(direction[1], -0.15, places=6)
        self.assertAlmostEqual(direction[2], -1.0, places=6)
        self.assertLess(direction[2], 0.0, "내려다보는 카메라의 광선은 아래를 향해야 함")

    def test_uncalibrated_intrinsics_are_rejected(self):
        """기대: fx가 분모이므로 0이면 계산을 하면 안됨."""
        broken = CameraIntrinsics(fx=0.0, fy=0.0, cx=640.0, cy=360.0)
        with self.assertRaises(ValueError):
            pixel_to_ray((740.0, 510.0), broken, DOWNWARD_CAM)


class TestDepthIsLost(unittest.TestCase):
    """기대: 픽셀 하나가 ray에 대응하는 것 확인."""

    def test_points_along_one_ray_share_a_pixel(self):
        # 같은 광선 위의 서로 다른 두 점 (t = 8, t = 4)
        near = WorldPoint(x=-59.6, y=149.4, z=20.5)
        far = WorldPoint(x=-59.2, y=148.8, z=16.5)

        pixel_near = world_to_pixel(near, INTRINSICS, DOWNWARD_CAM)
        pixel_far = world_to_pixel(far, INTRINSICS, DOWNWARD_CAM)

        self.assertAlmostEqual(pixel_near[0], pixel_far[0], places=6)
        self.assertAlmostEqual(pixel_near[1], pixel_far[1], places=6)


class TestRoundTrip(unittest.TestCase):
    """기대: 정방향으로 만든 픽셀을 역투영하면 원래 점이 돌아와야 함."""

    def test_world_to_pixel_to_world(self):
        original = WorldPoint(x=-55.0, y=145.0, z=GROUND_Z)

        pixel = world_to_pixel(original, INTRINSICS, DOWNWARD_CAM)
        self.assertIsNotNone(pixel)

        result = pixel_to_world(pixel, INTRINSICS, DOWNWARD_CAM, GROUND_Z)

        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.point.x, original.x, places=6)
        self.assertAlmostEqual(result.point.y, original.y, places=6)
        self.assertAlmostEqual(result.point.z, original.z, places=6)

    def test_round_trip_holds_with_non_zero_skew(self):
        """기대: skew는 ROS 규격상 0이지만 0이 아니어도 식이 일관되는지 확인."""
        skewed = CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, skew=5.0, width=1280, height=720
        )
        original = WorldPoint(x=-57.0, y=147.0, z=GROUND_Z)

        pixel = world_to_pixel(original, skewed, DOWNWARD_CAM)
        result = pixel_to_world(pixel, skewed, DOWNWARD_CAM, GROUND_Z)

        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.point.x, original.x, places=6)
        self.assertAlmostEqual(result.point.y, original.y, places=6)

    def test_point_behind_camera_has_no_pixel(self):
        behind = WorldPoint(x=-60.0, y=150.0, z=30.0) 
        self.assertIsNone(world_to_pixel(behind, INTRINSICS, DOWNWARD_CAM))


class TestFailures(unittest.TestCase):
    def test_no_intrinsics(self):
        result = pixel_to_world((740.0, 510.0), None, DOWNWARD_CAM, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.NO_INTRINSICS)

    def test_uncalibrated_camera(self):
        # ROS 규격: K가 전부 0이면 보정되지 않은 카메라임.
        uncalibrated = CameraIntrinsics(fx=0.0, fy=0.0, cx=0.0, cy=0.0)
        result = pixel_to_world((740.0, 510.0), uncalibrated, DOWNWARD_CAM, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.UNCALIBRATED)

    def test_distortion_is_not_supported_yet(self):
        distorted = CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0,
            distortion=(-0.3, 0.1, 0.0, 0.0, 0.0), distortion_model="plumb_bob",
        )
        result = pixel_to_world((740.0, 510.0), distorted, DOWNWARD_CAM, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.DISTORTION_UNSUPPORTED)

    def test_all_zero_distortion_is_fine(self):
        no_distortion = CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, distortion=(0.0, 0.0, 0.0, 0.0, 0.0)
        )
        result = pixel_to_world((740.0, 510.0), no_distortion, DOWNWARD_CAM, GROUND_Z)
        self.assertTrue(result.ok)

    def test_no_extrinsic(self):
        result = pixel_to_world((740.0, 510.0), INTRINSICS, None, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.NO_EXTRINSIC)

    def test_ray_parallel_to_ground(self):
        result = pixel_to_world((640.0, 360.0), INTRINSICS, HORIZONTAL_CAM, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.RAY_PARALLEL_TO_GROUND)

    def test_intersection_behind_camera(self):
        result = pixel_to_world((640.0, 260.0), INTRINSICS, HORIZONTAL_CAM, GROUND_Z)
        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.INTERSECTION_BEHIND_CAMERA)


class TestGroundHeightError(unittest.TestCase):
    """지면 높이를 틀렸을 때 오차 분석."""

    def test_steep_view_is_barely_affected(self):
        correct = pixel_to_world((740.0, 510.0), INTRINSICS, DOWNWARD_CAM, GROUND_Z)
        wrong = pixel_to_world((740.0, 510.0), INTRINSICS, DOWNWARD_CAM, GROUND_Z - 0.1)

        error = math.dist(
            (correct.point.x, correct.point.y), (wrong.point.x, wrong.point.y)
        )
        # 거의 수직으로 내려다보므로 10cm 오차가 2cm 미만.
        self.assertLess(error, 0.02)

    def test_shallow_view_amplifies_the_error(self):
        # 수평 10 : 수직 1 로 완만하게 내려다보는 ray.
        origin = (0.0, 0.0, 20.0)
        direction = (1.0, 0.0, -0.1)

        correct = intersect_ray_with_plane(origin, direction, 12.0)
        wrong = intersect_ray_with_plane(origin, direction, 11.9)

        error = math.dist(
            (correct.point.x, correct.point.y), (wrong.point.x, wrong.point.y)
        )
        # 같은 10cm인데 오차가 1m로 커짐. -> 수평거리/높이차 비율만큼 증폭됨.
        self.assertAlmostEqual(error, 1.0, places=6)


class TestRepresentativePixel(unittest.TestCase):
    def test_bottom_center_formula(self):
        self.assertEqual(bottom_center_of((100.0, 120.0, 250.0, 420.0)), (175.0, 420.0))

    def test_uses_representative_pixel_when_present(self):
        detection = Detection(
            label="person", confidence=0.9, bbox=(100.0, 120.0, 250.0, 420.0),
            camera_id=CAMERA_ID, representative_pixel=(200.0, 400.0),
        )
        self.assertEqual(representative_pixel_of(detection), (200.0, 400.0))

    def test_falls_back_to_bottom_center(self):
        detection = Detection(
            label="person", confidence=0.9, bbox=(100.0, 120.0, 250.0, 420.0),
            camera_id=CAMERA_ID,
        )
        self.assertEqual(representative_pixel_of(detection), (175.0, 420.0))


class _RecordingPoseProvider:
    """조회 호출을 기록하는 provider."""

    def __init__(self, inner):
        self._inner = inner
        self.extrinsic_queries = []
        self.ground_height_queries = []

    def get_extrinsic(self, camera_id):
        self.extrinsic_queries.append(camera_id)
        return self._inner.get_extrinsic(camera_id)

    def get_ground_height(self, camera_id):
        self.ground_height_queries.append(camera_id)
        return self._inner.get_ground_height(camera_id)


class TestTransformSelectedTarget(unittest.TestCase):
    """파이프라인 연결부. provider는 mock."""

    def setUp(self):
        self.provider = StaticCameraPoseProvider(
            extrinsics={CAMERA_ID: DOWNWARD_CAM},
            ground_heights={CAMERA_ID: GROUND_Z},
        )
        self.target_detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        self.batch = DetectionBatch(
            camera_id=CAMERA_ID, image_width=1280, image_height=720,
            detections=[self.target_detection],
        )

    def _selected(self, landmark_detection=None, landmark=None):
        return SelectedTarget(
            detection=self.target_detection,
            representative_pixel=(740.0, 510.0),
            selection_score=0.8,
            landmark_detection=landmark_detection,
            landmark=landmark,
        )

    def test_target_and_anchor_are_both_resolved(self):
        landmark = Detection(
            label="bench", confidence=0.8, bbox=(600.0, 400.0, 700.0, 450.0),
            camera_id=CAMERA_ID,
        )
        coords = transform_selected_target(
            self._selected(landmark), self.batch, INTRINSICS, self.provider
        )

        self.assertTrue(coords.target.ok)
        self.assertTrue(coords.anchor.ok)
        self.assertAlmostEqual(coords.target.point.x, -59.2, places=6)
        self.assertAlmostEqual(coords.target.point.y, 148.8, places=6)
        self.assertAlmostEqual(coords.anchor.point.x, -59.92, places=6)
        self.assertAlmostEqual(coords.anchor.point.y, 149.28, places=6)

    def test_missing_landmark_fails_only_the_anchor(self):
        coords = transform_selected_target(
            self._selected(None), self.batch, INTRINSICS, self.provider
        )

        self.assertTrue(coords.target.ok, "랜드마크가 없어도 대상 좌표는 출력되어야 함.")
        self.assertFalse(coords.anchor.ok)

    def test_command_without_landmark_reports_not_required(self):
        """명령에 랜드마크가 없음."""
        coords = transform_selected_target(
            self._selected(landmark_detection=None, landmark=None),
            self.batch, INTRINSICS, self.provider,
        )

        self.assertIs(coords.anchor.failure, TransformFailure.LANDMARK_NOT_REQUIRED)

    def test_command_with_undetected_landmark_reports_not_detected(self):
        """명령에 랜드마크는 존재하나 이 프레임에서 안 잡힘."""
        coords = transform_selected_target(
            self._selected(landmark_detection=None, landmark="bench"),
            self.batch, INTRINSICS, self.provider,
        )

        self.assertIs(coords.anchor.failure, TransformFailure.LANDMARK_NOT_DETECTED)

    def test_pose_is_queried_even_without_intrinsics(self):
        """intrinsics가 없어도 extrinsic, ground_height는 조회되어야 함.
        """
        spy = _RecordingPoseProvider(self.provider)
        coords = transform_selected_target(self._selected(), self.batch, None, spy)

        self.assertIs(coords.target.failure, TransformFailure.NO_INTRINSICS)
        self.assertEqual(spy.extrinsic_queries, [CAMERA_ID])
        self.assertEqual(spy.ground_height_queries, [CAMERA_ID])

    def test_pose_is_queried_even_on_frame_size_mismatch(self):
        """프레임 크기가 어긋나 픽셀을 못 써도 camera pose는 확보."""
        resized = DetectionBatch(
            camera_id=CAMERA_ID, image_width=640, image_height=360,
            detections=[self.target_detection],
        )
        spy = _RecordingPoseProvider(self.provider)
        coords = transform_selected_target(self._selected(), resized, INTRINSICS, spy)

        self.assertIs(coords.target.failure, TransformFailure.FRAME_SIZE_MISMATCH)
        self.assertEqual(spy.extrinsic_queries, [CAMERA_ID])
        self.assertEqual(spy.ground_height_queries, [CAMERA_ID])

    def test_frame_size_mismatch_is_caught(self):
        """리사이즈된 프레임에서 나온 픽셀은 K와 기준이 어긋나므로 block."""
        resized = DetectionBatch(
            camera_id=CAMERA_ID, image_width=640, image_height=360,
            detections=[self.target_detection],
        )
        coords = transform_selected_target(
            self._selected(None), resized, INTRINSICS, self.provider
        )

        self.assertFalse(coords.target.ok)
        self.assertIs(coords.target.failure, TransformFailure.FRAME_SIZE_MISMATCH)

    def test_unknown_frame_size_is_not_treated_as_mismatch(self):
        """크기를 모를 경우 block 하면 안됨."""
        unknown = DetectionBatch(camera_id=CAMERA_ID, detections=[self.target_detection])
        coords = transform_selected_target(
            self._selected(None), unknown, INTRINSICS, self.provider
        )
        self.assertTrue(coords.target.ok)

    def test_provider_without_extrinsic_reports_the_blocker(self):
        """extrinsic을 못 구한 상태를 재현."""
        empty = StaticCameraPoseProvider()
        coords = transform_selected_target(
            self._selected(None), self.batch, INTRINSICS, empty
        )

        self.assertFalse(coords.target.ok)
        self.assertIs(coords.target.failure, TransformFailure.NO_EXTRINSIC)

    def test_provider_without_ground_height(self):
        no_ground = StaticCameraPoseProvider(extrinsics={CAMERA_ID: DOWNWARD_CAM})
        coords = transform_selected_target(
            self._selected(None), self.batch, INTRINSICS, no_ground
        )

        self.assertFalse(coords.target.ok)
        self.assertIs(coords.target.failure, TransformFailure.NO_GROUND_HEIGHT)


class TestSubmissionFallbackChain(unittest.TestCase):
    """제출 좌표 fallback chain (graceful degradation).

    Issue #15 4절 기준. 실행 순서 :
    (chain 전) 자기 bbox 재시도 -> level 1 반대쪽 복사 -> level 2 이미지 하단 중앙
    -> level 3 카메라 바로 아래 -> level 4 None.

    핵심 불변조건: 어떤 경로로도 [0, 0, 0]은 나오지 않음.
    """

    def setUp(self):
        self.down = StaticCameraPoseProvider(
            extrinsics={CAMERA_ID: DOWNWARD_CAM},
            ground_heights={CAMERA_ID: GROUND_Z},
        )
        # 수평 카메라는 화면 위쪽 픽셀이 하늘을 향해 지면과 만나지 않음.
        self.horizontal = StaticCameraPoseProvider(
            extrinsics={CAMERA_ID: HORIZONTAL_CAM},
            ground_heights={CAMERA_ID: GROUND_Z},
        )

    def _run(self, detection, provider, landmark_detection=None, landmark=None,
             intrinsics=INTRINSICS, image_size=(1280, 720)):
        width, height = image_size if image_size else (None, None)
        batch = DetectionBatch(
            camera_id=CAMERA_ID, image_width=width, image_height=height,
            detections=[detection],
        )
        selected = SelectedTarget(
            detection=detection,
            representative_pixel=detection.representative_pixel,
            selection_score=0.8,
            landmark_detection=landmark_detection,
            landmark=landmark,
        )
        return transform_selected_target(selected, batch, intrinsics, provider)

    def test_success_is_marked_direct_and_not_a_fallback(self):
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        coords = self._run(detection, self.down)

        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)
        self.assertFalse(coords.target_submission.is_fallback)
        self.assertEqual(coords.target_coord_for_submission(), [-59.2, 148.8, GROUND_Z])

    def test_per_side_retry_uses_bbox_bottom_when_representative_pixel_fails(self):
        """vision이 준 대표 픽셀이 하늘을 가리켜도 bbox 바닥으로 계산.

        Issue #15 §4에 없는 CT 자체 추가분. chain 진입 전에 먼저 시도.
        """
        detection = Detection(
            label="person", confidence=0.9,
            bbox=(600.0, 200.0, 700.0, 500.0),
            camera_id=CAMERA_ID,
            representative_pixel=(650.0, 260.0),  # 하늘
        )
        coords = self._run(detection, self.horizontal)

        self.assertIs(coords.target.failure, TransformFailure.INTERSECTION_BEHIND_CAMERA)
        self.assertIs(coords.target_submission.source, CoordSource.BBOX_BOTTOM)

        coord = coords.target_coord_for_submission()
        self.assertAlmostEqual(coord[0], 25.0, places=6)
        self.assertAlmostEqual(coord[1], -0.25, places=6)
        self.assertAlmostEqual(coord[2], GROUND_Z, places=6)

    def test_fallback_level_1_copies_the_other_side_when_landmark_was_not_detected(self):
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        coords = self._run(detection, self.down, landmark="bench")

        self.assertIs(coords.anchor.failure, TransformFailure.LANDMARK_NOT_DETECTED)
        self.assertIs(coords.anchor_submission.source, CoordSource.OTHER_SIDE)
        self.assertEqual(
            coords.anchor_coord_for_submission(),
            coords.target_coord_for_submission(),
        )

    def test_fallback_level_1_also_fills_anchor_when_command_had_no_landmark(self):
        """랜드마크가 명령에 없어도 anchor를 비우지 않음.

        비우면 marc_sdk가 [0,0,0]으로 패딩하기에 오류.
        """
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        coords = self._run(detection, self.down, landmark=None)

        self.assertIs(coords.anchor.failure, TransformFailure.LANDMARK_NOT_REQUIRED)
        self.assertIsNotNone(coords.anchor_coord_for_submission())
        self.assertIs(coords.anchor_submission.source, CoordSource.OTHER_SIDE)

    def test_fallback_level_1_copies_anchor_to_target_when_only_anchor_succeeds(self):
        """복사는 양방향이어야 함. anchor -> target 방향."""
        target_detection = Detection(
            label="person", confidence=0.9,
            bbox=(600.0, 100.0, 700.0, 300.0),   # 전부 화면 위쪽 = 하늘
            camera_id=CAMERA_ID, representative_pixel=(650.0, 260.0),
        )
        landmark_detection = Detection(
            label="bench", confidence=0.8,
            bbox=(600.0, 400.0, 700.0, 500.0),   # 화면 아래쪽 = 지면과 만남
            camera_id=CAMERA_ID,
        )
        coords = self._run(
            target_detection, self.horizontal,
            landmark_detection=landmark_detection, landmark="bench",
        )

        self.assertFalse(coords.target.ok)
        self.assertTrue(coords.anchor.ok)
        self.assertIs(coords.target_submission.source, CoordSource.OTHER_SIDE)
        self.assertEqual(
            coords.target_coord_for_submission(),
            coords.anchor_coord_for_submission(),
        )

    def test_fallback_level_2_projects_the_image_bottom_center(self):
        """둘 다 실패했지만 재료가 있으면 이미지 하단 중앙을 지면에 투영.

        물체 정보가 아니라 이 카메라가 보는 지면 중 가장 가까운 지점임.
        """
        detection = Detection(
            label="person", confidence=0.9,
            bbox=(600.0, 100.0, 700.0, 300.0),   # bbox 전체가 화면 위쪽
            camera_id=CAMERA_ID,
            representative_pixel=(650.0, 260.0),
        )
        coords = self._run(detection, self.horizontal)

        self.assertFalse(coords.target.ok)
        self.assertIs(coords.target_submission.source, CoordSource.IMAGE_BOTTOM)

        # 픽셀 (640, 720) -> 광선 (1, 0, -0.36) -> t = 3.5/0.36
        coord = coords.target_coord_for_submission()
        self.assertAlmostEqual(coord[0], 3.5 / 0.36, places=6)
        self.assertAlmostEqual(coord[1], 0.0, places=6)
        self.assertAlmostEqual(coord[2], GROUND_Z, places=6)
        self.assertEqual(coords.anchor_coord_for_submission(), coord)

    def test_fallback_level_3_applies_when_image_size_is_unknown(self):
        """이미지 크기를 모르면 level 2를 못 쓰므로 카메라 바로 아래로 내려감."""
        no_size = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=640.0, cy=360.0)
        detection = Detection(
            label="person", confidence=0.9,
            bbox=(600.0, 100.0, 700.0, 300.0),
            camera_id=CAMERA_ID, representative_pixel=(650.0, 260.0),
        )
        coords = self._run(
            detection, self.horizontal, intrinsics=no_size, image_size=None
        )

        self.assertFalse(coords.target.ok)
        self.assertIs(coords.target_submission.source, CoordSource.CAMERA_NADIR)
        self.assertEqual(coords.target_coord_for_submission(), [0.0, 0.0, GROUND_Z])
        self.assertEqual(coords.anchor_coord_for_submission(), [0.0, 0.0, GROUND_Z])

    def test_fallback_level_3_applies_when_intrinsics_are_missing(self):
        """intrinsics가 없어도 camera pose만 있으면 fallback."""
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        coords = self._run(detection, self.down, intrinsics=None)

        self.assertIs(coords.target.failure, TransformFailure.NO_INTRINSICS)
        self.assertIs(coords.target_submission.source, CoordSource.CAMERA_NADIR)
        self.assertEqual(coords.target_coord_for_submission(), [-60.0, 150.0, GROUND_Z])

    def test_fallback_level_4_returns_none_when_there_is_nothing_to_build_from(self):
        """camera pose를 모르면 None."""
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        coords = self._run(detection, StaticCameraPoseProvider())

        self.assertIs(coords.target.failure, TransformFailure.NO_EXTRINSIC)
        self.assertIs(coords.target_submission.source, CoordSource.UNAVAILABLE)
        self.assertIsNone(coords.target_coord_for_submission())
        self.assertIsNone(coords.anchor_coord_for_submission())

    def test_no_path_ever_produces_the_origin(self):
        """[0,0,0] 어떤 실패 경로로도 나오면 안 됨."""
        detection = Detection(
            label="person", confidence=0.9, bbox=(600.0, 100.0, 700.0, 300.0),
            camera_id=CAMERA_ID, representative_pixel=(650.0, 260.0),
        )
        providers = [
            self.down,
            self.horizontal,
            StaticCameraPoseProvider(),
            StaticCameraPoseProvider(extrinsics={CAMERA_ID: DOWNWARD_CAM}),
        ]

        for provider in providers:
            for landmark in (None, "bench"):
                coords = self._run(detection, provider, landmark=landmark)
                for coord in (
                    coords.target_coord_for_submission(),
                    coords.anchor_coord_for_submission(),
                ):
                    self.assertNotEqual(coord, [0.0, 0.0, 0.0])


def _fake_tf(position, quaternion):
    """geometry_msgs/TransformStamped Mock 코드. ROS 없이 구조만 맞춤."""
    x, y, z = position
    qx, qy, qz, qw = quaternion
    return SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=x, y=y, z=z),
            rotation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
        )
    )


class _FakeTfBuffer:
    """tf2_ros.Buffer Mock 코드. lookup 인자를 기록."""

    def __init__(self, transforms=None, raises=None):
        self._transforms = transforms or {}
        self._raises = raises
        self.calls = []

    def lookup_transform(self, target_frame, source_frame, time):
        self.calls.append((target_frame, source_frame))
        if self._raises is not None:
            raise self._raises
        if source_frame not in self._transforms:
            raise LookupError(f'frame "{source_frame}" does not exist')
        return self._transforms[source_frame]


class _FakeClient:
    """MARCClient 중 CT가 쓰는 함수 하나만."""

    def __init__(self, ground_heights=None):
        self._ground_heights = ground_heights or {}
        self.calls = []

    def get_cctv_ground_height(self, camera_id):
        self.calls.append(camera_id)
        return self._ground_heights.get(camera_id)


# TF가 보내올 값. X축 180도 회전 = 똑바로 아래를 내려다보는 optical 자세.
# 이 쿼터니언이 DOWNWARD_CAM 행렬과 같아야 mock 경로와 런타임 경로가 일치.
DOWNWARD_QUAT = (1.0, 0.0, 0.0, 0.0)   # (x, y, z, w)


class TestQuaternionToRotationMatrix(unittest.TestCase):
    """쿼터니언(4) -> 회전행렬(9). 순수 산술이라 ROS 없이 전부 검증 가능."""

    def test_identity_quaternion_gives_the_identity_matrix(self):
        """축 뒤집기가 들어가면 여기서 걸림."""
        matrix = quaternion_to_rotation_matrix(x=0.0, y=0.0, z=0.0, w=1.0)

        self.assertEqual(matrix, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    def test_x_axis_180_matches_the_verified_downward_camera(self):
        matrix = quaternion_to_rotation_matrix(
            x=DOWNWARD_QUAT[0], y=DOWNWARD_QUAT[1],
            z=DOWNWARD_QUAT[2], w=DOWNWARD_QUAT[3],
        )

        for actual, expected in zip(matrix, DOWNWARD_CAM.rotation_cam_to_world):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_non_unit_quaternion_is_normalized(self):
        """부동소수점 누적으로 크기가 1을 벗어나도 축척이 섞이면 안 됨."""
        matrix = quaternion_to_rotation_matrix(x=0.0, y=0.0, z=0.0, w=2.0)

        self.assertEqual(matrix, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    def test_rotation_preserves_length(self):
        """회전행렬이면 벡터 길이를 바꾸지 않음."""
        matrix = quaternion_to_rotation_matrix(x=0.3, y=-0.2, z=0.5, w=0.79)
        extrinsic = CameraExtrinsic(position_world=(0.0, 0.0, 0.0), rotation_cam_to_world=matrix)

        rotated = extrinsic.rotate_to_world((1.0, 2.0, -3.0))

        self.assertAlmostEqual(math.sqrt(sum(v * v for v in rotated)), math.sqrt(14.0), places=9)

    def test_zero_quaternion_returns_none(self):
        self.assertIsNone(quaternion_to_rotation_matrix(x=0.0, y=0.0, z=0.0, w=0.0))

    def test_components_are_keyword_only(self):
        """(x,y,z,w)와 (w,x,y,z) 순서 혼동을 언어 차원에서 막음."""
        with self.assertRaises(TypeError):
            quaternion_to_rotation_matrix(1.0, 0.0, 0.0, 0.0)


class TestRuntimeCameraPoseProvider(unittest.TestCase):
    """MARC 2026.R01 런타임 provider. tf buffer / client를 가짜로 주입해 검증."""

    def setUp(self):
        self.tf_buffer = _FakeTfBuffer(
            transforms={CAMERA_ID: _fake_tf((-60.0, 150.0, 24.5), DOWNWARD_QUAT)}
        )
        self.client = _FakeClient(ground_heights={CAMERA_ID: GROUND_Z})
        self.provider = RuntimeCameraPoseProvider(
            tf_buffer=self.tf_buffer,
            client=self.client,
            time_factory=lambda: None,   # rclpy.time.Time() 대신
        )

    def test_satisfies_the_protocol(self):
        self.assertIsInstance(self.provider, CameraPoseProvider)

    def test_camera_id_is_used_as_the_tf_frame_name(self):
        """R01 : TF 프레임 이름 = camera_id 자체."""
        self.provider.get_extrinsic(CAMERA_ID)

        _target, source = self.tf_buffer.calls[0]
        self.assertEqual(source, CAMERA_ID)

    def test_lookup_direction_is_camera_to_world(self):
        """lookup_transform(world, camera_id)여야 rotation_cam_to_world가 나옴.

        인자를 뒤집으면 역방향 변환이 오기 때문임.
        """
        self.provider.get_extrinsic(CAMERA_ID)

        self.assertEqual(self.tf_buffer.calls, [("world", CAMERA_ID)])

    def test_extrinsic_carries_translation_and_rotation(self):
        extrinsic = self.provider.get_extrinsic(CAMERA_ID)

        self.assertEqual(extrinsic.position_world, (-60.0, 150.0, 24.5))
        for actual, expected in zip(
            extrinsic.rotation_cam_to_world, DOWNWARD_CAM.rotation_cam_to_world
        ):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_unknown_frame_becomes_none_instead_of_raising(self):
        """tf2 예외가 파이프라인 밖으로 새어나가면 안 됨."""
        self.assertIsNone(self.provider.get_extrinsic("rig_9_z"))

    def test_lookup_exception_becomes_none(self):
        broken = RuntimeCameraPoseProvider(
            tf_buffer=_FakeTfBuffer(raises=RuntimeError("tf tree not connected")),
            client=self.client,
            time_factory=lambda: None,
        )
        self.assertIsNone(broken.get_extrinsic(CAMERA_ID))

    def test_ground_height_delegates_to_the_sdk(self):
        """R01의 get_cctv_ground_height()에 그대로 위임."""
        self.assertEqual(self.provider.get_ground_height(CAMERA_ID), GROUND_Z)
        self.assertEqual(self.client.calls, [CAMERA_ID])

    def test_unknown_camera_ground_height_is_none(self):
        self.assertIsNone(self.provider.get_ground_height("rig_9_z"))

    def test_optical_convention_reproduces_the_hand_calculated_example(self):
        """
        TF 쿼터니언 -> 회전행렬 -> 광선 -> 지면 교차까지 한 번에 통과.
        """
        detection = Detection(
            label="cola_can", confidence=0.9, bbox=(700.0, 460.0, 780.0, 510.0),
            camera_id=CAMERA_ID, representative_pixel=(740.0, 510.0),
        )
        batch = DetectionBatch(
            camera_id=CAMERA_ID, image_width=1280, image_height=720, detections=[detection],
        )
        selected = SelectedTarget(
            detection=detection, representative_pixel=(740.0, 510.0), selection_score=0.8,
        )

        coords = transform_selected_target(selected, batch, INTRINSICS, self.provider)

        self.assertTrue(coords.target.ok)
        self.assertAlmostEqual(coords.target.point.x, -59.2, places=9)
        self.assertAlmostEqual(coords.target.point.y, 148.8, places=9)
        self.assertAlmostEqual(coords.target.point.z, GROUND_Z, places=9)

    def test_module_imports_without_ros(self):
        import agent.coordinate_transformer.camera_pose_provider as module

        self.assertFalse(hasattr(module, "rclpy"))
        self.assertFalse(hasattr(module, "tf2_ros"))


class TestPublicApi(unittest.TestCase):
    """패키지 루트로 12개 항목 공개
    """

    def test_all_public_names_import_from_package_root(self):
        from agent.coordinate_transformer import (  # noqa: F401
            CameraIntrinsics,
            CameraPoseProvider,
            CoordSource,
            GroundingCoords,
            SubmissionCoord,
            TransformFailure,
            TransformResult,
            WorldPoint,
            intrinsics_from_camera_info,
            make_mock_pose_provider,
            make_runtime_pose_provider,
            transform_selected_target,
        )

    def test_dunder_all_lists_exactly_the_public_names(self):
        import agent.coordinate_transformer as ct

        self.assertEqual(
            sorted(ct.__all__),
            sorted([
                "GroundingCoords", "SubmissionCoord", "CoordSource",
                "TransformResult", "TransformFailure", "WorldPoint",
                "transform_selected_target", "intrinsics_from_camera_info",
                "CameraPoseProvider", "CameraIntrinsics",
                "make_mock_pose_provider", "make_runtime_pose_provider",
            ]),
        )

    def test_private_types_stay_out_of_dunder_all(self):
        """비공개 항목"""
        import agent.coordinate_transformer as ct

        for name in (
            "CameraExtrinsic", "Vec3", "Mat3",
            "StaticCameraPoseProvider", "RuntimeCameraPoseProvider",
            "quaternion_to_rotation_matrix",
        ):
            self.assertNotIn(name, ct.__all__)

    def test_contract_types_reject_positional_arguments(self):
        """kw_only=True."""
        from agent.coordinate_transformer import (
            CameraIntrinsics, GroundingCoords, TransformResult,
        )

        with self.assertRaises(TypeError):
            CameraIntrinsics(1000.0, 1000.0, 640.0, 360.0)

        with self.assertRaises(TypeError):
            TransformResult(WorldPoint(x=0.0, y=0.0, z=0.0), None)

        result = TransformResult.failed(TransformFailure.NO_EXTRINSIC)
        with self.assertRaises(TypeError):
            GroundingCoords(result, result)

    def test_contract_types_accept_keyword_arguments(self):
        intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=640.0, cy=360.0)
        self.assertEqual(intrinsics.fx, 1000.0)
        self.assertEqual(intrinsics.cx, 640.0)


class TestMockPoseProvider(unittest.TestCase):
    """make_mock_pose_provider() : Integration Mock E2E 전용 팩토리.
    """

    def test_importable_from_package_root(self):
        from agent.coordinate_transformer import make_mock_pose_provider

        self.assertTrue(callable(make_mock_pose_provider))

    def test_satisfies_the_protocol(self):
        from agent.coordinate_transformer import CameraPoseProvider

        provider = make_mock_pose_provider(camera_ids=[CAMERA_ID])
        self.assertIsInstance(provider, CameraPoseProvider)

    def test_single_camera_gets_non_none_pose_and_ground_height(self):
        provider = make_mock_pose_provider(camera_ids=[CAMERA_ID])

        self.assertIsNotNone(provider.get_extrinsic(CAMERA_ID))
        self.assertIsNotNone(provider.get_ground_height(CAMERA_ID))

    def test_every_requested_camera_id_resolves(self):
        camera_ids = ["rig_1_a", "rig_2_b", "rig_3_c"]
        provider = make_mock_pose_provider(camera_ids=camera_ids)

        for camera_id in camera_ids:
            self.assertIsNotNone(provider.get_extrinsic(camera_id), camera_id)
            self.assertIsNotNone(provider.get_ground_height(camera_id), camera_id)

    def test_unknown_camera_id_returns_none(self):
        provider = make_mock_pose_provider(camera_ids=["rig_1_a"])

        self.assertIsNone(provider.get_extrinsic("rig_9_z"))
        self.assertIsNone(provider.get_ground_height("rig_9_z"))

    def test_cameras_sit_at_different_places(self):
        provider = make_mock_pose_provider(camera_ids=["rig_1_a", "rig_2_b"])

        first = provider.get_extrinsic("rig_1_a").position_world
        second = provider.get_extrinsic("rig_2_b").position_world
        self.assertNotEqual(first, second)

    def test_layout_does_not_depend_on_input_order(self):
        forward = make_mock_pose_provider(camera_ids=["rig_1_a", "rig_2_b"])
        reversed_ = make_mock_pose_provider(camera_ids=["rig_2_b", "rig_1_a"])

        for camera_id in ("rig_1_a", "rig_2_b"):
            self.assertEqual(
                forward.get_extrinsic(camera_id),
                reversed_.get_extrinsic(camera_id),
                camera_id,
            )

    def test_produces_a_usable_world_coordinate(self):
        provider = make_mock_pose_provider(camera_ids=[CAMERA_ID])
        extrinsic = provider.get_extrinsic(CAMERA_ID)
        ground_height = provider.get_ground_height(CAMERA_ID)

        result = pixel_to_world(
            (INTRINSICS.cx, INTRINSICS.cy), INTRINSICS, extrinsic, ground_height
        )

        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.point.x, extrinsic.position_world[0], places=6)
        self.assertAlmostEqual(result.point.y, extrinsic.position_world[1], places=6)
        self.assertAlmostEqual(result.point.z, ground_height, places=6)


FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "coordinate_transformer"
    / "rig_1_a_real_measurement.json"
)


class TestVerticalLineIntersection(unittest.TestCase):
    """ray와 랜드마크 연직선의 최근접점, 그 가드들."""

    def test_recovers_the_point_directly_above_the_column(self):
        """ray가 연직선을 실제로 통과하면 그 통과점이 그대로 나옴."""
        result = intersect_ray_with_vertical_line(
            (0.0, 0.0, 20.0), (0.0, 1.0, -1.0), (0.0, 2.0), GROUND_Z
        )

        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.point.y, 2.0, places=9)
        self.assertAlmostEqual(result.point.z, 18.0, places=9)

    def test_column_behind_the_camera_fails(self):
        result = intersect_ray_with_vertical_line(
            (0.0, 0.0, 20.0), (0.0, 1.0, -1.0), (0.0, -2.0), GROUND_Z
        )

        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.INTERSECTION_BEHIND_CAMERA)

    def test_ray_without_horizontal_component_fails(self):
        """똑바로 아래를 향하는 ray는 연직선과의 최근접점이 하나로 정해지지 않음."""
        result = intersect_ray_with_vertical_line(
            (0.0, 0.0, 20.0), (0.0, 0.0, -1.0), (0.0, 2.0), GROUND_Z
        )

        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.RAY_VERTICAL)

    def test_height_below_ground_fails(self):
        """연직선이 너무 멀어 교차 높이가 지면 아래로 내려가면 랜드마크 오매칭으로 판정."""
        result = intersect_ray_with_vertical_line(
            (0.0, 0.0, 20.0), (0.0, 1.0, -1.0), (0.0, 100.0), GROUND_Z
        )

        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.SUPPORT_HEIGHT_IMPLAUSIBLE)

    def test_height_above_the_camera_fails(self):
        """카메라보다 높이 있는 물체는 이 문제 설정에 없음."""
        result = intersect_ray_with_vertical_line(
            (0.0, 0.0, 20.0), (0.0, 1.0, 1.0), (0.0, 2.0), GROUND_Z
        )

        self.assertFalse(result.ok)
        self.assertIs(result.failure, TransformFailure.SUPPORT_HEIGHT_IMPLAUSIBLE)


class TestElevatedTarget(unittest.TestCase):
    """on/above 관계.
    """

    # 테이블: 지면에서 1m 높이, world x는 -1~1, y는 5.5~7
    TABLE_MIN = (-1.0, 5.5, GROUND_Z)
    TABLE_MAX = (1.0, 7.0, GROUND_Z + 1.0)
    MUG_ON_TABLE = (0.2, 6.2, GROUND_Z + 1.0)   # 테이블 윗면에 놓인 대상
    CAN_UNDER_TABLE = (0.6, 6.4, GROUND_Z)      # 지면이지만 픽셀은 테이블 bbox 안에 찍힘

    def setUp(self):
        self.provider = StaticCameraPoseProvider(
            extrinsics={CAMERA_ID: OBLIQUE_CAM},
            ground_heights={CAMERA_ID: GROUND_Z},
        )
        self.landmark = Detection(
            label="picnic table",
            confidence=0.4,
            bbox=self._bbox_of(self.TABLE_MIN, self.TABLE_MAX),
            camera_id=CAMERA_ID,
        )

    def _pixel_of(self, point):
        return world_to_pixel(WorldPoint(*point), INTRINSICS, OBLIQUE_CAM)

    def _bbox_of(self, low, high):
        """world 직육면체의 꼭짓점 8개를 투영해 감싸는 bbox."""
        corners = [self._pixel_of(corner) for corner in itertools.product(*zip(low, high))]
        return (
            min(u for u, _v in corners),
            min(v for _u, v in corners),
            max(u for u, _v in corners),
            max(v for _u, v in corners),
        )

    def _run(self, point, relation, landmark_detection="keep"):
        pixel = self._pixel_of(point)
        u, v = pixel
        # 대표 픽셀이 bbox 바닥 중앙이 되도록 작은 bbox를 만듦(대상의 접촉점).
        detection = Detection(
            label="mug", confidence=0.6, bbox=(u - 7.0, v - 14.0, u + 7.0, v),
            camera_id=CAMERA_ID, representative_pixel=pixel,
        )
        selected = SelectedTarget(
            detection=detection,
            representative_pixel=pixel,
            selection_score=0.9,
            landmark_detection=(
                self.landmark if landmark_detection == "keep" else landmark_detection
            ),
            landmark="picnic_table",
            relation=relation,
        )
        batch = DetectionBatch(
            camera_id=CAMERA_ID, image_width=1280, image_height=720,
            detections=[detection],
        )
        return transform_selected_target(selected, batch, INTRINSICS, self.provider)

    @staticmethod
    def _error(coords, truth):
        point = coords.target_submission.point
        return math.dist((point.x, point.y, point.z), truth)

    def test_landmark_bbox_stays_inside_the_frame(self):
        """전제 확인: 이 mock 장면은 실제 탐지기가 낼 법한 bbox를 만듦."""
        x1, y1, x2, y2 = self.landmark.bbox

        self.assertGreaterEqual(x1, 0.0)
        self.assertGreaterEqual(y1, 0.0)
        self.assertLessEqual(x2, 1280.0)
        self.assertLessEqual(y2, 720.0)

    def test_on_relation_uses_the_landmark_column(self):
        coords = self._run(self.MUG_ON_TABLE, "on")

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertFalse(coords.target_submission.is_fallback)

    def test_on_relation_beats_the_ground_plane_by_several_meters(self):
        elevated = self._error(self._run(self.MUG_ON_TABLE, "on"), self.MUG_ON_TABLE)
        grounded = self._error(self._run(self.MUG_ON_TABLE, "beside"), self.MUG_ON_TABLE)

        self.assertLess(elevated, 1.2)
        self.assertGreater(grounded, 2.5)
        self.assertLess(elevated, grounded)

    def test_above_relation_is_treated_like_on(self):
        coords = self._run(self.MUG_ON_TABLE, "above")

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)

    def test_relation_is_matched_case_insensitively(self):
        coords = self._run(self.MUG_ON_TABLE, "  On ")

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)

    def test_missing_relation_falls_back_to_the_geometric_gate(self):
        """사람 문제는 situation만 오므로
        relation이 비어 있을 때는 bbox 기하만으로 판정.
        """
        coords = self._run(self.MUG_ON_TABLE, None)

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertLess(self._error(coords, self.MUG_ON_TABLE), 1.2)

    def test_geometric_gate_rejects_a_ground_object_inside_the_landmark_bbox(self):
        """bbox 포함만으로는 부족. 테이블 아래 지면 물체도 bbox 안에 찍힘."""
        pixel = self._pixel_of(self.CAN_UNDER_TABLE)
        x1, y1, x2, y2 = self.landmark.bbox
        self.assertTrue(x1 <= pixel[0] <= x2 and y1 <= pixel[1] <= y2)

        coords = self._run(self.CAN_UNDER_TABLE, None)

        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)
        self.assertLess(self._error(coords, self.CAN_UNDER_TABLE), 1e-6)

    def test_wrong_on_relation_reverts_to_the_ground_plane(self):
        """지면 물체에 on이 잘못 붙어도 기하가 막음. 하방이 현재 동작으로 고정."""
        reverted = self._run(self.CAN_UNDER_TABLE, "on")
        plain = self._run(self.CAN_UNDER_TABLE, "beside")

        self.assertIs(reverted.target_submission.source, CoordSource.GROUND_REVERTED)
        self.assertFalse(reverted.target_submission.is_fallback)
        self.assertEqual(
            reverted.target_coord_for_submission(), plain.target_coord_for_submission()
        )

    def test_relation_outranks_the_geometric_gate(self):
        """near로 명시되면 기하가 얹혔다고 봐도 지면을 사용. relation이 1차 근거."""
        coords = self._run(self.MUG_ON_TABLE, "near")

        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)

    def test_without_a_landmark_detection_the_elevated_path_cannot_run(self):
        """연직선의 근거가 랜드마크이므로 pairing이 실패하면 지면으로 돌아감."""
        coords = self._run(self.MUG_ON_TABLE, "on", landmark_detection=None)

        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)
        self.assertGreater(self._error(coords, self.MUG_ON_TABLE), 2.5)

    def test_anchor_stays_on_the_ground_plane(self):
        """랜드마크는 정의상 지면에 있음."""
        coords = self._run(self.MUG_ON_TABLE, "on")

        self.assertIs(coords.anchor_submission.source, CoordSource.DIRECT)
        self.assertAlmostEqual(coords.anchor_submission.point.z, GROUND_Z, places=9)


class TestRealServerMeasurement(unittest.TestCase):
    """GPU 서버 실측값 회귀 테스트.

    실제 K·extrinsic·ground_height(`rig_1_a`) + 실제 Vision bbox + 플랫폼 정답 좌표.
    """

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        info = cls.fixture["camera_info"]
        k = info["k"]
        cls.intrinsics = CameraIntrinsics(
            fx=k[0], fy=k[4], cx=k[2], cy=k[5], skew=k[1],
            width=info["width"], height=info["height"],
            distortion=tuple(info["d"]), distortion_model=info["distortion_model"],
        )
        cls.camera_id = cls.fixture["camera_id"]
        cls.extrinsic = CameraExtrinsic(
            position_world=tuple(cls.fixture["position_world"]),
            rotation_cam_to_world=tuple(cls.fixture["rotation_cam_to_world"]),
        )
        cls.ground_height = cls.fixture["ground_height"]
        cls.provider = StaticCameraPoseProvider(
            extrinsics={cls.camera_id: cls.extrinsic},
            ground_heights={cls.camera_id: cls.ground_height},
        )

    def _case(self, problem_id):
        return next(c for c in self.fixture["cases"] if c["problem_id"] == problem_id)

    def _solve(self, case, relation="keep"):
        truth = case["target_coord"]
        pixel = world_to_pixel(WorldPoint(*truth), self.intrinsics, self.extrinsic)
        u, v = pixel
        detection = Detection(
            label=case["target_type"], confidence=0.6,
            bbox=(u - 7.0, v - 14.0, u + 7.0, v),
            camera_id=self.camera_id, representative_pixel=pixel,
        )
        spec = self.fixture["landmarks"][case["landmark"]]
        landmark = Detection(
            label=spec["label"], confidence=spec["confidence"],
            bbox=tuple(spec["bbox"]), camera_id=self.camera_id,
        )
        selected = SelectedTarget(
            detection=detection, representative_pixel=pixel, selection_score=0.9,
            landmark_detection=landmark, landmark=case["landmark"],
            relation=case["relation"] if relation == "keep" else relation,
        )
        batch = DetectionBatch(
            camera_id=self.camera_id, image_width=1280, image_height=720,
            detections=[detection],
        )
        coords = transform_selected_target(selected, batch, self.intrinsics, self.provider)
        point = coords.target_submission.point
        return coords, math.dist((point.x, point.y, point.z), truth)

    def test_mug_on_picnic_table(self):
        case = self._case("lf01_mug_table")
        coords, elevated = self._solve(case)
        _plain, grounded = self._solve(case, relation="beside")

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertLess(elevated, 0.55)      # improved from ~0.706 m with bbox-center column
        self.assertGreater(grounded, 3.0)   # 기존 방식 3.157 m

    def test_tumbler_on_bench(self):
        case = self._case("lf02_tumbler_bench")
        coords, elevated = self._solve(case)
        _plain, grounded = self._solve(case, relation="beside")

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertLess(elevated, 0.3)      # 실측 0.216 m
        self.assertGreater(grounded, 2.0)   # 기존 방식 2.211 m

    def test_sunblock_beside_picnic_table_is_unchanged(self):
        """지면 물체는 건드리지 않음. on 처리가 회귀를 만들지 않는지 확인."""
        coords, error = self._solve(self._case("lf04_sunblock_table"))

        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)
        self.assertLess(error, 0.5)         # 실측 0.460 m
        self.assertAlmostEqual(
            coords.target_submission.point.z, self.ground_height, places=9
        )

    def test_geometric_gate_alone_reproduces_the_relation_result(self):
        """relation을 지운 사람 문제 경로에서도 같은 판정이 나오는지 확인."""
        expectations = [
            ("lf01_mug_table", CoordSource.LANDMARK_COLUMN),
            ("lf02_tumbler_bench", CoordSource.LANDMARK_COLUMN),
            ("lf04_sunblock_table", CoordSource.DIRECT),
        ]
        for problem_id, expected in expectations:
            with self.subTest(problem_id=problem_id):
                coords, _error = self._solve(self._case(problem_id), relation=None)
                self.assertIs(coords.target_submission.source, expected)

    def test_wrong_on_relation_on_a_ground_object_reverts(self):
        coords, error = self._solve(self._case("lf04_sunblock_table"), relation="on")

        self.assertIs(coords.target_submission.source, CoordSource.GROUND_REVERTED)
        self.assertLess(error, 0.5)


class TestSupportColumnSelection(unittest.TestCase):
    """bbox-center support column with W/2 fallback (rig_1_a real measurement)."""

    LF01_E2E_PIXEL = (705.04, 201.18)
    GT_MUG = (-58.62067, 119.96513, 17.44791)
    JUICE = (-58.86855, 120.04492, 17.38063)

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        info = cls.fixture["camera_info"]
        k = info["k"]
        cls.intrinsics = CameraIntrinsics(
            fx=k[0], fy=k[4], cx=k[2], cy=k[5], skew=k[1],
            width=info["width"], height=info["height"],
            distortion=tuple(info["d"]), distortion_model=info["distortion_model"],
        )
        cls.camera_id = cls.fixture["camera_id"]
        cls.extrinsic = CameraExtrinsic(
            position_world=tuple(cls.fixture["position_world"]),
            rotation_cam_to_world=tuple(cls.fixture["rotation_cam_to_world"]),
        )
        cls.ground_height = cls.fixture["ground_height"]
        cls.provider = StaticCameraPoseProvider(
            extrinsics={cls.camera_id: cls.extrinsic},
            ground_heights={cls.camera_id: cls.ground_height},
        )

    def _case(self, problem_id):
        return next(c for c in self.fixture["cases"] if c["problem_id"] == problem_id)

    def _landmark(self, case):
        spec = self.fixture["landmarks"][case["landmark"]]
        return Detection(
            label=spec["label"],
            confidence=spec["confidence"],
            bbox=tuple(spec["bbox"]),
            camera_id=self.camera_id,
        )

    def _solve(
        self,
        case,
        *,
        relation="keep",
        pixel_override=None,
    ):
        truth = case["target_coord"]
        pixel = pixel_override or world_to_pixel(
            WorldPoint(*truth), self.intrinsics, self.extrinsic
        )
        u, v = pixel
        detection = Detection(
            label=case["target_type"],
            confidence=0.6,
            bbox=(u - 7.0, v - 14.0, u + 7.0, v),
            camera_id=self.camera_id,
            representative_pixel=pixel,
        )
        landmark = self._landmark(case)
        selected = SelectedTarget(
            detection=detection,
            representative_pixel=pixel,
            selection_score=0.9,
            landmark_detection=landmark,
            landmark=case["landmark"],
            relation=case["relation"] if relation == "keep" else relation,
        )
        batch = DetectionBatch(
            camera_id=self.camera_id,
            image_width=1280,
            image_height=720,
            detections=[detection, landmark],
        )
        coords = transform_selected_target(
            selected, batch, self.intrinsics, self.provider
        )
        point = coords.target_submission.point
        error = math.dist((point.x, point.y, point.z), truth)
        return coords, error, selected, landmark

    def _w2_baseline_error(self, case, pixel):
        footprint = _landmark_footprint(
            self._landmark(case), self.intrinsics, self.extrinsic, self.ground_height
        )
        origin, direction = pixel_to_ray(pixel, self.intrinsics, self.extrinsic)
        result = intersect_ray_with_vertical_line(
            origin, direction, footprint.column_w2, self.ground_height
        )
        truth = case["target_coord"]
        return math.dist((result.point.x, result.point.y, result.point.z), truth)

    def test_t1_lf01_e2e_pixel_bbox_center_selected(self):
        case = self._case("lf01_mug_table")
        coords, error, selected, landmark = self._solve(
            case, pixel_override=self.LF01_E2E_PIXEL
        )
        support, footprint, bc_reason, bc_z = _decide_support(
            selected, self.intrinsics, self.extrinsic, self.ground_height
        )
        w2_error = self._w2_baseline_error(case, self.LF01_E2E_PIXEL)

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertEqual(support.column_source, "bbox_center")
        self.assertIsNone(bc_reason)
        self.assertIsNotNone(bc_z)
        self.assertLess(error, w2_error)
        self.assertLess(error, 0.55)

    def test_t2_lf01_attribution_wins_over_juice(self):
        case = self._case("lf01_mug_table")
        coords, _error, _selected, _landmark = self._solve(
            case, pixel_override=self.LF01_E2E_PIXEL
        )
        point = coords.target_submission.point
        submitted = (point.x, point.y, point.z)
        d_mug = math.dist(submitted, self.GT_MUG)
        d_juice = math.dist(submitted, self.JUICE)
        self.assertLess(d_mug, d_juice)

    def test_t3_lf02_bbox_center_invalid_w2_fallback(self):
        case = self._case("lf02_tumbler_bench")
        coords, error, selected, landmark = self._solve(case)
        support, footprint, bc_reason, _bc_z = _decide_support(
            selected, self.intrinsics, self.extrinsic, self.ground_height
        )

        self.assertIs(coords.target_submission.source, CoordSource.LANDMARK_COLUMN)
        self.assertEqual(support.column_source, "w2_fallback")
        self.assertEqual(bc_reason, TransformFailure.SUPPORT_HEIGHT_IMPLAUSIBLE.value)
        self.assertAlmostEqual(error, 0.216, delta=0.02)

    def test_t4_lf04_beside_direct_unchanged(self):
        case = self._case("lf04_sunblock_table")
        coords, error, _, _ = self._solve(case)
        self.assertIs(coords.target_submission.source, CoordSource.DIRECT)
        self.assertLess(error, 0.5)
        self.assertAlmostEqual(
            coords.target_submission.point.z, self.ground_height, places=9
        )

    def test_t5_lf04_wrong_on_ground_reverted_unchanged(self):
        case = self._case("lf04_sunblock_table")
        coords, error, _, _ = self._solve(case, relation="on")
        self.assertIs(coords.target_submission.source, CoordSource.GROUND_REVERTED)
        self.assertLess(error, 0.5)

    def test_t6_lf02_proves_bbox_center_invalid_fallback(self):
        case = self._case("lf02_tumbler_bench")
        truth = case["target_coord"]
        pixel = world_to_pixel(WorldPoint(*truth), self.intrinsics, self.extrinsic)
        landmark = self._landmark(case)
        footprint = _landmark_footprint(
            landmark, self.intrinsics, self.extrinsic, self.ground_height
        )
        column_xy, source, _z, reason = _select_elevated_column(
            pixel, footprint, self.intrinsics, self.extrinsic, self.ground_height
        )
        self.assertEqual(source, "w2_fallback")
        self.assertEqual(reason, TransformFailure.SUPPORT_HEIGHT_IMPLAUSIBLE.value)
        self.assertEqual(column_xy, footprint.column_w2)

    def test_t7_bbox_center_preferred_over_w2_when_valid(self):
        case = self._case("lf01_mug_table")
        truth = case["target_coord"]
        pixel = world_to_pixel(WorldPoint(*truth), self.intrinsics, self.extrinsic)
        landmark = self._landmark(case)
        footprint = _landmark_footprint(
            landmark, self.intrinsics, self.extrinsic, self.ground_height
        )
        column_xy, source, target_z, reason = _select_elevated_column(
            pixel, footprint, self.intrinsics, self.extrinsic, self.ground_height
        )
        self.assertEqual(source, "bbox_center")
        self.assertIsNone(reason)
        self.assertIsNotNone(target_z)
        self.assertNotEqual(column_xy, footprint.column_w2)


if __name__ == "__main__":
    unittest.main()

