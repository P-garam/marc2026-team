"""픽셀 좌표계 -> world 3D 좌표계 변환 모듈.
"""

from __future__ import annotations

from typing import Optional, Tuple

from agent.coordinate_transformer.camera_pose_provider import CameraPoseProvider
from agent.coordinate_transformer.types import (
    CameraExtrinsic,
    CameraIntrinsics,
    GroundingCoords,
    TransformFailure,
    TransformResult,
    Vec3,
    WorldPoint,
)
from agent.schemas import BBox, Detection, DetectionBatch, Pixel, SelectedTarget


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


def pixel_to_world(
    pixel: Pixel,
    intrinsics: Optional[CameraIntrinsics],
    extrinsic: Optional[CameraExtrinsic],
    ground_height: float,
) -> TransformResult:
    """픽셀 하나를 `z = ground_height` 평면 위의 world 좌표로 역투영.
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
    return intersect_ray_with_plane(origin, direction, ground_height)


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


def transform_selected_target(
    selected: SelectedTarget,
    batch: DetectionBatch,
    intrinsics: Optional[CameraIntrinsics],
    pose_provider: CameraPoseProvider,
) -> GroundingCoords:
    """파이프라인 연결부. 선택된 대상과 랜드마크를 각각 world 좌표로 변환.
    """
    if intrinsics is None:
        failure = TransformResult.failed(TransformFailure.NO_INTRINSICS)
        return GroundingCoords(target=failure, anchor=failure)

    if not _frame_size_matches(batch, intrinsics):
        failure = TransformResult.failed(TransformFailure.FRAME_SIZE_MISMATCH)
        return GroundingCoords(target=failure, anchor=failure)

    camera_id = batch.camera_id
    extrinsic = pose_provider.get_extrinsic(camera_id)
    if extrinsic is None:
        failure = TransformResult.failed(TransformFailure.NO_EXTRINSIC)
        return GroundingCoords(target=failure, anchor=failure)

    ground_height = pose_provider.get_ground_height(camera_id)
    if ground_height is None:
        failure = TransformResult.failed(TransformFailure.NO_GROUND_HEIGHT)
        return GroundingCoords(target=failure, anchor=failure)

    target = pixel_to_world(
        selected.representative_pixel, intrinsics, extrinsic, ground_height
    )

    # anchor가 없는 이유는 두 가지이고 성격이 정반대다.
    #   - 명령에 랜드마크 이름이 있는데 탐지가 없음 -> 우리 쪽 탐지 실패
    #   - 명령에 랜드마크 이름 자체가 없음          -> 정상. 계산할 대상이 없을 뿐
    # 폴백 정책과 로그 해석이 갈리므로 한 값으로 뭉치지 않는다.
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

    return GroundingCoords(target=target, anchor=anchor)
