"""coordinate_transformer 내부에서만 사용하는 타입들.
이 파일은 ROS를 import하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[float, float, float, float, float, float, float, float, float]
"""3x3 회전행렬을 가로로 : (r00, r01, r02, r10, r11, r12, r20, r21, r22)."""


@dataclass(frozen=True, kw_only=True)
class CameraIntrinsics:
    """카메라 내부 파라미터.

    kw_only=True
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: Optional[int] = None
    height: Optional[int] = None
    skew: float = 0.0
    distortion: Tuple[float, ...] = ()
    distortion_model: str = ""

    @property
    def is_calibrated(self) -> bool:
        """K가 전부 0이면 False.
        """
        return self.fx != 0.0 and self.fy != 0.0

    @property
    def has_distortion(self) -> bool:
        """렌즈 왜곡이 있어 핀홀 공식만으로는 정확하지 않은 경우 True.
        TODO : MARC의 가상 CCTV가 왜곡이 있는지 확인 필요.
        """
        return any(coefficient != 0.0 for coefficient in self.distortion)


@dataclass(frozen=True)
class CameraExtrinsic:
    """카메라 외부 파라미터.
    """

    position_world: Vec3
    rotation_cam_to_world: Mat3

    def rotate_to_world(self, v: Vec3) -> Vec3:
        """카메라 좌표계 벡터를 world 좌표계로 회전.
        """
        r = self.rotation_cam_to_world
        x, y, z = v
        return (
            r[0] * x + r[1] * y + r[2] * z,
            r[3] * x + r[4] * y + r[5] * z,
            r[6] * x + r[7] * y + r[8] * z,
        )

    def rotate_to_camera(self, v: Vec3) -> Vec3:
        """world 좌표계 벡터를 카메라 좌표계로 회전.
        """
        r = self.rotation_cam_to_world
        x, y, z = v
        return (
            r[0] * x + r[3] * y + r[6] * z,
            r[1] * x + r[4] * y + r[7] * z,
            r[2] * x + r[5] * y + r[8] * z,
        )


@dataclass(frozen=True)
class WorldPoint:
    """world 좌표계의 한 점. 단위 : 미터
    """

    x: float
    y: float
    z: float

    def as_tuple(self) -> Vec3:
        return (self.x, self.y, self.z)

    def as_list(self) -> List[float]:
        """`GroundingResult`의 좌표 필드를 채우는 `result_builder`용 편의 함수.

        단순 형식 변환일 뿐이며, `marc_sdk.types.GroundingResult`로의 매핑 책임은
        `docs/interfaces.md`대로 `result_builder` 한 곳에 그대로 둔다.
        """
        return [self.x, self.y, self.z]


class TransformFailure(Enum):
    """픽셀 좌표계에서 world 좌표계로 변환 실패했을 때의 에러타입.

    로그 / 진단용. 실제 제출 좌표는 `GroundingCoords`의
    `target_coord_for_submission()` / `anchor_coord_for_submission()`에 있음.
    """

    NO_INTRINSICS = "no_intrinsics"
    """`get_cctv_info()`가 이 카메라의 메시지를 아직 받지 못함."""

    UNCALIBRATED = "uncalibrated"
    """intrinsic K가 전부 0"""

    DISTORTION_UNSUPPORTED = "distortion_unsupported"
    """`CameraInfo.d`가 0이 아님. 아직 왜곡 보정은 구현하지 않음."""

    NO_EXTRINSIC = "no_extrinsic"
    """extrinsic를 확보하지 못함."""

    NO_GROUND_HEIGHT = "no_ground_height"
    """이 카메라의 ground height를 모름."""

    FRAME_SIZE_MISMATCH = "frame_size_mismatch"
    """픽셀이 측정된 프레임 크기가 K가 정의된 프레임 크기와 다름.
    """

    RAY_PARALLEL_TO_GROUND = "ray_parallel_to_ground"
    """ray에 수직 성분이 없어 지면 평면과 교차하지 않음."""

    INTERSECTION_BEHIND_CAMERA = "intersection_behind_camera"
    """교차점이 카메라 뒤에 있음. (픽셀이 위(하늘)를 가리킴)"""

    NO_LANDMARK = "no_landmark"
    """`SelectedTarget.landmark_detection`이 None이라 anchor를 계산할 수 없음.

    deprecated : CT는 이 값을 더 이상 반환하지 않음.
    아래 `LANDMARK_NOT_REQUIRED` / `LANDMARK_NOT_DETECTED`로 대체됨.
    """

    LANDMARK_NOT_REQUIRED = "landmark_not_required"
    """명령 자체에 랜드마크가 없어 anchor를 계산할 필요가 없음.
    """

    LANDMARK_NOT_DETECTED = "landmark_not_detected"
    """명령에는 랜드마크가 있으나 이 프레임에서 탐지되지 않음.
    """


@dataclass(frozen=True, kw_only=True)
class TransformResult:
    """좌표 하나 또는 좌표가 없는 이유. 둘 중 하나만 채워짐."""

    point: Optional[WorldPoint] = None
    failure: Optional[TransformFailure] = None

    @property
    def ok(self) -> bool:
        return self.point is not None

    @classmethod
    def success(cls, point: WorldPoint) -> "TransformResult":
        return cls(point=point)

    @classmethod
    def failed(cls, failure: TransformFailure) -> "TransformResult":
        return cls(failure=failure)


@dataclass(frozen=True, kw_only=True)
class GroundingCoords:
    """`GroundingResult` 제출에 필요한 좌표 두 개.

    kw_only=True
    """

    target: TransformResult
    anchor: TransformResult


def intrinsics_from_camera_info(msg: Any) -> CameraIntrinsics:
    """`sensor_msgs/CameraInfo` 메시지에서 intrinsic 파라미터를 가져옴.
    """
    k = getattr(msg, "k", None)
    if k is None:
        k = getattr(msg, "K", None)
    if k is None:
        raise ValueError("CameraInfo k 와 K 모두 없음")

    k = [float(value) for value in k]
    if len(k) != 9:
        raise ValueError(f"CameraInfo의 K는 값 9개여야 하는데 {len(k)}개임")

    d = getattr(msg, "d", None)
    if d is None:
        d = getattr(msg, "D", None)

    return CameraIntrinsics(
        fx=k[0],
        fy=k[4],
        cx=k[2],
        cy=k[5],
        skew=k[1],
        width=getattr(msg, "width", None),
        height=getattr(msg, "height", None),
        distortion=tuple(float(value) for value in d) if d else (),
        distortion_model=getattr(msg, "distortion_model", "") or "",
    )
