"""픽셀 좌표계 -> world 3D 좌표계 변환 모듈.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

from agent.coordinate_transformer.camera_pose_provider import CameraPoseProvider
from agent.coordinate_transformer.types import (
    CameraExtrinsic,
    CameraIntrinsics,
    CoordSource,
    GroundingCoords,
    SubmissionCoord,
    TransformFailure,
    TransformResult,
    Vec3,
    WorldPoint,
)
from agent.schemas import BBox, Detection, DetectionBatch, Pixel, SelectedTarget

Vec2 = Tuple[float, float]
"""world 좌표의 수평 성분 (x, y). 단위 meter."""

ELEVATED_RELATIONS = frozenset({"on", "above"})
"""on / above 관계.
"""


def bottom_center_of(bbox: BBox) -> Pixel:
    """bbox의 아래쪽 중앙점.
    """
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def representative_pixel_of(detection: Detection) -> Pixel:
    """Detection의 대표 픽셀. 없으면 bbox 아래쪽 중앙으로 대체."""
    if detection.representative_pixel is not None:
        return detection.representative_pixel
    return bottom_center_of(detection.bbox)


def pixel_to_ray(
    pixel: Pixel,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
) -> Tuple[Vec3, Vec3]:
    """픽셀 하나를 world 기준 ray(시작점, 방향)로 변환. 지면 가정은 아직 하지 않음.
    """
    if not intrinsics.is_calibrated:
        raise ValueError(
            "보정되지 않은 intrinsics로 역투영 불가 "
            f"(fx={intrinsics.fx}, fy={intrinsics.fy})"
        )

    u, v = pixel

    # 역변환
    y = (v - intrinsics.cy) / intrinsics.fy
    x = (u - intrinsics.cx - intrinsics.skew * y) / intrinsics.fx

    direction_camera: Vec3 = (x, y, 1.0)
    direction_world = extrinsic.rotate_to_world(direction_camera)
    return extrinsic.position_world, direction_world


def intersect_ray_with_plane(
    origin: Vec3,
    direction: Vec3,
    plane_z: float,
) -> TransformResult:
    """ray를 ground height가 `plane_z`인 수평면과 교차.

    주의: `direction_z`가 0에 아주 가까우면 `t`가 극단적으로 커져
    현실성 없는 좌표가 출력됨. 이 경우를 처리할 임계값은 아직 두지 않아 미해결 사항으로 기록 예정.
    """
    if direction[2] == 0.0:
        return TransformResult.failed(TransformFailure.RAY_PARALLEL_TO_GROUND)

    t = (plane_z - origin[2]) / direction[2]
    if t < 0.0:
        # 교차점이 카메라 뒤에 있음.(의미 없음)
        return TransformResult.failed(TransformFailure.INTERSECTION_BEHIND_CAMERA)

    return TransformResult.success(
        WorldPoint(
            x=origin[0] + t * direction[0],
            y=origin[1] + t * direction[1],
            z=plane_z,
        )
    )


def intersect_ray_with_vertical_line(
    origin: Vec3,
    direction: Vec3,
    column_xy: Vec2,
    ground_height: float,
) -> TransformResult:
    """ray 위에서 column_xy를 지나는 연직선과 수평거리가 최소인 점.
    """
    dx, dy, dz = direction
    denominator = dx * dx + dy * dy
    if denominator == 0.0:
        # ray가 똑바로 아래를 향해 수평 성분이 없음. 연직선과 최근접점이 하나로 안 정해짐.
        return TransformResult.failed(TransformFailure.RAY_VERTICAL)

    t = ((column_xy[0] - origin[0]) * dx + (column_xy[1] - origin[1]) * dy) / denominator
    if t <= 0.0:
        return TransformResult.failed(TransformFailure.INTERSECTION_BEHIND_CAMERA)

    z = origin[2] + t * dz
    # 물체는 지면보다 위 카메라보다 아래여야 함. 벗어나면 랜드마크 오매칭으로 판정.
    if not ground_height <= z <= origin[2]:
        return TransformResult.failed(TransformFailure.SUPPORT_HEIGHT_IMPLAUSIBLE)

    return TransformResult.success(
        WorldPoint(x=origin[0] + t * dx, y=origin[1] + t * dy, z=z)
    )


def pixel_to_world(
    pixel: Pixel,
    intrinsics: Optional[CameraIntrinsics],
    extrinsic: Optional[CameraExtrinsic],
    ground_height: float,
    support_column: Optional[Vec2] = None,
) -> TransformResult:
    """픽셀 하나를 world 좌표로 역투영.

    support_column이 None이면 z = ground_height 평면
    값이 있으면 그 수평 위치를 지나는 연직선.
    """
    if intrinsics is None:
        return TransformResult.failed(TransformFailure.NO_INTRINSICS)
    if not intrinsics.is_calibrated:
        return TransformResult.failed(TransformFailure.UNCALIBRATED)
    if intrinsics.has_distortion:
        return TransformResult.failed(TransformFailure.DISTORTION_UNSUPPORTED)
    if extrinsic is None:
        return TransformResult.failed(TransformFailure.NO_EXTRINSIC)

    origin, direction = pixel_to_ray(pixel, intrinsics, extrinsic)
    if support_column is None:
        return intersect_ray_with_plane(origin, direction, ground_height)
    return intersect_ray_with_vertical_line(origin, direction, support_column, ground_height)


def world_to_pixel(
    point: WorldPoint,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
) -> Optional[Pixel]:
    """world 좌표를 픽셀로 투영. `pixel_to_world()`의 정방향.

    검증 및 mock 데이터 생성을 위해서 구현함.
    """
    cx_pos, cy_pos, cz_pos = extrinsic.position_world
    offset: Vec3 = (point.x - cx_pos, point.y - cy_pos, point.z - cz_pos)
    x_cam, y_cam, z_cam = extrinsic.rotate_to_camera(offset)

    if z_cam <= 0.0:
        return None

    # 원근 나눗셈.
    x = x_cam / z_cam
    y = y_cam / z_cam

    u = intrinsics.fx * x + intrinsics.skew * y + intrinsics.cx
    v = intrinsics.fy * y + intrinsics.cy
    return (u, v)


def _frame_size_matches(batch: DetectionBatch, intrinsics: CameraIntrinsics) -> bool:
    """픽셀이 측정된 프레임 크기가 K가 정의된 프레임 크기와 같은지 확인.
    둘 중 한쪽이라도 크기를 모르면 검사하지 않고 통과.
    """
    if batch.image_width is not None and intrinsics.width is not None:
        if batch.image_width != intrinsics.width:
            return False
    if batch.image_height is not None and intrinsics.height is not None:
        if batch.image_height != intrinsics.height:
            return False
    return True


def _camera_nadir(
    extrinsic: Optional[CameraExtrinsic],
    ground_height: Optional[float],
) -> Optional[WorldPoint]:
    """카메라 바로 아래 지면점. fallback level 3.
    """
    if extrinsic is None or ground_height is None:
        return None
    x, y, _z = extrinsic.position_world
    return WorldPoint(x=x, y=y, z=ground_height)


def _both_sides_failed(
    failure: TransformFailure,
    extrinsic: Optional[CameraExtrinsic] = None,
    ground_height: Optional[float] = None,
) -> GroundingCoords:
    """target과 anchor가 같은 사유로 함께 실패한 결과.

    픽셀을 못 쓰는 사유이므로 fallback level 2·1은 건너뛰고 3 아니면 4.
    """
    failed = TransformResult.failed(failure)
    nadir = _camera_nadir(extrinsic, ground_height)
    submission = (
        SubmissionCoord(point=nadir, source=CoordSource.CAMERA_NADIR)
        if nadir is not None
        else SubmissionCoord()
    )
    return GroundingCoords(
        target=failed,
        anchor=failed,
        target_submission=submission,
        anchor_submission=submission,
    )


def _retry_pixel(detection: Optional[Detection]) -> Optional[Pixel]:
    """chain 진입 전 재시도 픽셀. bbox 바닥 중앙.
    """
    if detection is None:
        return None
    return bottom_center_of(detection.bbox)


def _image_bottom_center(
    batch: DetectionBatch,
    intrinsics: CameraIntrinsics,
) -> Optional[Pixel]:
    """이미지 전체의 하단 중앙 픽셀. fallback level 2용.
    """
    width = batch.image_width if batch.image_width is not None else intrinsics.width
    height = batch.image_height if batch.image_height is not None else intrinsics.height
    if width is None or height is None:
        return None
    return (width / 2.0, float(height))


def _landmark_footprint(
    landmark: Detection,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
    ground_height: float,
) -> Optional["_FootprintEstimate"]:
    """랜드마크의 지면 발자국을 bbox 아래변으로 추정."""
    x1, y1, x2, y2 = landmark.bbox
    near = pixel_to_world(((x1 + x2) / 2.0, y2), intrinsics, extrinsic, ground_height)
    left = pixel_to_world((x1, y2), intrinsics, extrinsic, ground_height)
    right = pixel_to_world((x2, y2), intrinsics, extrinsic, ground_height)
    if not (near.ok and left.ok and right.ok):
        return None

    camera_xy = extrinsic.position_world[:2]
    near_xy = (near.point.x, near.point.y)
    near_distance = math.dist(camera_xy, near_xy)
    if near_distance == 0.0:
        return None

    width = math.dist((left.point.x, left.point.y), (right.point.x, right.point.y))
    unit_x = (near_xy[0] - camera_xy[0]) / near_distance
    unit_y = (near_xy[1] - camera_xy[1]) / near_distance
    column_w2 = (near_xy[0] + unit_x * width / 2.0, near_xy[1] + unit_y * width / 2.0)

    bbox_center = pixel_to_world(((x1 + x2) / 2.0, (y1 + y2) / 2.0), intrinsics, extrinsic, ground_height)
    bbox_center_xy = (
        (bbox_center.point.x, bbox_center.point.y) if bbox_center.ok else None
    )

    return _FootprintEstimate(
        landmark_bbox=landmark.bbox,
        near_xy=near_xy,
        bbox_center_xy=bbox_center_xy,
        width=width,
        column_w2=column_w2,
        far_distance=near_distance + width,
    )


@dataclass(frozen=True)
class _FootprintEstimate:
    landmark_bbox: BBox
    near_xy: Vec2
    bbox_center_xy: Optional[Vec2]
    width: float
    column_w2: Vec2
    far_distance: float


def _select_elevated_column(
    target_pixel: Pixel,
    footprint: _FootprintEstimate,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
    ground_height: float,
) -> tuple[Vec2, str, Optional[float], Optional[str]]:
    """Pick support column: bbox-center when target-ray intersection is valid, else W/2."""
    origin, direction = pixel_to_ray(target_pixel, intrinsics, extrinsic)
    column_w2 = footprint.column_w2

    if footprint.bbox_center_xy is None:
        return column_w2, "w2_fallback", None, "bbox_center_ground_unavailable"

    bc_result = intersect_ray_with_vertical_line(
        origin, direction, footprint.bbox_center_xy, ground_height
    )
    if bc_result.ok:
        return (
            footprint.bbox_center_xy,
            "bbox_center",
            bc_result.point.z,
            None,
        )

    reason = (
        bc_result.failure.value
        if bc_result.failure is not None
        else "intersection_failed"
    )
    return column_w2, "w2_fallback", None, reason


def _log_support_column(
    footprint: _FootprintEstimate,
    *,
    column_xy: Vec2,
    column_source: str,
    bbox_center_target_z: Optional[float],
    bbox_center_valid: bool,
    bbox_center_reason: Optional[str],
) -> None:
    logger.info(
        "ct support landmark_bbox=%s near_xy=%s bbox_center_xy=%s width=%.4f col_w2=%s",
        footprint.landmark_bbox,
        footprint.near_xy,
        footprint.bbox_center_xy,
        footprint.width,
        footprint.column_w2,
    )
    if bbox_center_valid:
        logger.info(
            "ct support candidate=bbox_center target_z=%s valid=True",
            bbox_center_target_z,
        )
    else:
        logger.info(
            "ct support candidate=bbox_center valid=False reason=%s",
            bbox_center_reason,
        )
    logger.info(
        "ct support column_source=%s column_xy=%s",
        column_source,
        column_xy,
    )


def _looks_elevated(
    pixel: Pixel,
    landmark: Detection,
    far_distance: float,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
    ground_height: float,
) -> bool:
    """대상이 랜드마크 위에 얹혀 보이는지를 bbox 기하만으로 판정.
    """
    x1, y1, x2, y2 = landmark.bbox
    u, v = pixel
    if not (x1 <= u <= x2 and y1 <= v <= y2):
        return False

    grounded = pixel_to_world(pixel, intrinsics, extrinsic, ground_height)
    if not grounded.ok:
        return False

    camera_xy = extrinsic.position_world[:2]
    return math.dist(camera_xy, (grounded.point.x, grounded.point.y)) > far_distance


@dataclass(frozen=True)
class _Support:
    """대표 픽셀 ray의 깊이를 확정할 제약.

    `column_xy`가 None이면 지면 평면, 값이 있으면 그 수평 위치의 연직선을 사용.
    """

    column_xy: Optional[Vec2] = None
    reverted: bool = False
    column_source: Optional[str] = None

    @property
    def source(self) -> CoordSource:
        if self.column_xy is not None:
            return CoordSource.LANDMARK_COLUMN
        return CoordSource.GROUND_REVERTED if self.reverted else CoordSource.DIRECT


def _decide_support(
    selected: SelectedTarget,
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
    ground_height: float,
) -> tuple[_Support, Optional[_FootprintEstimate], Optional[str], Optional[float]]:
    """대상이 랜드마크 위에 얹혀 있는지 판정.

    1차는 relation
    2차는 bbox 기하

    둘이 어긋나면 지면으로 되돌림.

    Returns ``(support, footprint, bbox_center_invalid_reason, bbox_center_target_z)``.
    """
    # 1차.
    relation = (selected.relation or "").strip().lower()
    if relation and relation not in ELEVATED_RELATIONS:
        return _Support(), None, None, None

    landmark = selected.landmark_detection
    if landmark is None:
        return _Support(), None, None, None

    footprint = _landmark_footprint(landmark, intrinsics, extrinsic, ground_height)
    if footprint is None:
        return _Support(), None, None, None

    # 2차.
    looks_elevated = _looks_elevated(
        selected.representative_pixel,
        landmark,
        footprint.far_distance,
        intrinsics,
        extrinsic,
        ground_height,
    )
    if not looks_elevated:
        return _Support(reverted=bool(relation)), footprint, None, None

    column_xy, column_source, bc_target_z, bc_reason = _select_elevated_column(
        selected.representative_pixel,
        footprint,
        intrinsics,
        extrinsic,
        ground_height,
    )
    return (
        _Support(column_xy=column_xy, column_source=column_source),
        footprint,
        bc_reason,
        bc_target_z,
    )


def _resolve_one_side(
    result: TransformResult,
    detection: Optional[Detection],
    intrinsics: CameraIntrinsics,
    extrinsic: CameraExtrinsic,
    ground_height: float,
    support: _Support = _Support(),
) -> SubmissionCoord:
    """좌표 한쪽의 제출값을 결정. bbox 재시도까지만 담당.
    """
    if result.ok:
        return SubmissionCoord(point=result.point, source=support.source)

    retry = _retry_pixel(detection)
    if retry is not None:
        retried = pixel_to_world(
            retry, intrinsics, extrinsic, ground_height, support_column=support.column_xy
        )
        if retried.ok:
            return SubmissionCoord(point=retried.point, source=CoordSource.BBOX_BOTTOM)

    return SubmissionCoord()


def transform_selected_target(
    selected: SelectedTarget,
    batch: DetectionBatch,
    intrinsics: Optional[CameraIntrinsics],
    pose_provider: CameraPoseProvider,
) -> GroundingCoords:
    """파이프라인 연결부. 선택된 대상과 랜드마크를 각각 world 좌표로 변환.
    """

    camera_id = batch.camera_id
    extrinsic = pose_provider.get_extrinsic(camera_id)
    ground_height = pose_provider.get_ground_height(camera_id)

    # 픽셀 역투영을 불가능하게 만드는 사유.
    if intrinsics is None:
        return _both_sides_failed(TransformFailure.NO_INTRINSICS, extrinsic, ground_height)
    if not _frame_size_matches(batch, intrinsics):
        return _both_sides_failed(TransformFailure.FRAME_SIZE_MISMATCH, extrinsic, ground_height)
    if extrinsic is None:
        return _both_sides_failed(TransformFailure.NO_EXTRINSIC, extrinsic, ground_height)
    if ground_height is None:
        return _both_sides_failed(TransformFailure.NO_GROUND_HEIGHT, extrinsic, ground_height)

    # 대상만 지면 가정이 깨질 수 있음. 랜드마크(anchor)는 정의상 지면에 있음.
    support, footprint, bc_reason, bc_target_z = _decide_support(
        selected, intrinsics, extrinsic, ground_height
    )
    if footprint is not None and support.column_xy is not None:
        _log_support_column(
            footprint,
            column_xy=support.column_xy,
            column_source=support.column_source or "w2_fallback",
            bbox_center_target_z=bc_target_z,
            bbox_center_valid=support.column_source == "bbox_center",
            bbox_center_reason=bc_reason,
        )
    target = pixel_to_world(
        selected.representative_pixel,
        intrinsics,
        extrinsic,
        ground_height,
        support_column=support.column_xy,
    )
    if support.column_xy is not None and not target.ok:
        # 연직선 경로가 가드에 걸림.
        support = _Support(reverted=True)
        target = pixel_to_world(
            selected.representative_pixel, intrinsics, extrinsic, ground_height
        )

    #   - 명령에 랜드마크 이름이 있는데 탐지가 없음 -> 탐지 실패
    #   - 명령에 랜드마크 이름 자체가 없음          -> 정상
    if selected.landmark_detection is not None:
        anchor = pixel_to_world(
            representative_pixel_of(selected.landmark_detection),
            intrinsics,
            extrinsic,
            ground_height,
        )
    elif selected.landmark:
        anchor = TransformResult.failed(TransformFailure.LANDMARK_NOT_DETECTED)
    else:
        anchor = TransformResult.failed(TransformFailure.LANDMARK_NOT_REQUIRED)

    # chain 진입 전 : 각자 자기 bbox로 재시도.
    target_submission = _resolve_one_side(
        target, selected.detection, intrinsics, extrinsic, ground_height, support
    )
    anchor_submission = _resolve_one_side(
        anchor, selected.landmark_detection, intrinsics, extrinsic, ground_height
    )

    # fallback level 1 : 한쪽만 확보됐으면 반대쪽에 복사.
    if target_submission.point is None and anchor_submission.point is not None:
        target_submission = SubmissionCoord(
            point=anchor_submission.point, source=CoordSource.OTHER_SIDE
        )
    elif anchor_submission.point is None and target_submission.point is not None:
        anchor_submission = SubmissionCoord(
            point=target_submission.point, source=CoordSource.OTHER_SIDE
        )

    # fallback level 2 : 양쪽 다 비었고 재료가 있으면 이미지 하단 중앙을 지면에 투영.
    if target_submission.point is None:
        pixel = _image_bottom_center(batch, intrinsics)
        if pixel is not None:
            projected = pixel_to_world(pixel, intrinsics, extrinsic, ground_height)
            if projected.ok:
                both = SubmissionCoord(
                    point=projected.point, source=CoordSource.IMAGE_BOTTOM
                )
                target_submission = both
                anchor_submission = both

    # fallback level 3 : level 2도 못 쓰면 카메라 바로 아래 지면점.
    # 여기까지 왔을 때 level 4(None)는 안 나옴.
    # extrinsic, ground_height가 확보된 경로이므로 nadir는 항상 계산됨.
    if target_submission.point is None:
        nadir = _camera_nadir(extrinsic, ground_height)
        both = (
            SubmissionCoord(point=nadir, source=CoordSource.CAMERA_NADIR)
            if nadir is not None
            else SubmissionCoord()
        )
        target_submission = both
        anchor_submission = both

    return GroundingCoords(
        target=target,
        anchor=anchor,
        target_submission=target_submission,
        anchor_submission=anchor_submission,
    )
