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

    RAY_VERTICAL = "ray_vertical"
    """광선에 수평 성분이 없어 랜드마크 연직선과의 최근접점이 하나로 정해지지 않음."""

    SUPPORT_HEIGHT_IMPLAUSIBLE = "support_height_implausible"
    """랜드마크 연직선과의 교차 높이가 지면~카메라 범위 밖임.
    """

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


class CoordSource(Enum):
    """제출 좌표가 어디서 나왔는지. 로그 / 진단용.

    fallback chain의 어느 단계에서 나온 값인지를 나타냄.
    `DIRECT`가 아니면 fallback이며 단계가 내려갈수록 오차가 커짐.
    """

    DIRECT = "direct"
    """대표 픽셀 역투영 성공. 지면 평면으로 깊이를 확정함. fallback 아님."""

    LANDMARK_COLUMN = "landmark_column"
    """대표 픽셀 역투영 성공. 단 지면 평면이 아니라 랜드마크 연직선으로 깊이를 확정함.
    """

    GROUND_REVERTED = "ground_reverted"
    """연직선 경로를 시도했으나 가드에 걸려 지면 평면으로 되돌린 값.
    """

    BBOX_BOTTOM = "bbox_bottom"
    """chain 진입 전 재시도 : 대표 픽셀이 실패해 bbox 바닥 중앙으로 다시 뽑은 값.

    Issue #15 §4에는 없는 CT 자체 추가분임. 
    물체별 정보를 쓰는 유일한 fallback이라 level 1보다 정확함. PR 참고사항으로 공유 후 합의 예정.
    """

    OTHER_SIDE = "other_side"
    """fallback level 1 : 반대쪽(target<->anchor) 좌표를 복사한 값."""

    IMAGE_BOTTOM = "image_bottom"
    """fallback level 2 : 이미지 하단 중앙 픽셀을 지면에 투영한 값.
    """

    CAMERA_NADIR = "camera_nadir"
    """fallback level 3 : 카메라 바로 아래 지면점. 오차 수십 m."""

    UNAVAILABLE = "unavailable"
    """fallback level 4 : 만들 재료가 없음. `point`는 None."""


DIRECT_SOURCES = frozenset(
    {CoordSource.DIRECT, CoordSource.LANDMARK_COLUMN, CoordSource.GROUND_REVERTED}
)
"""대표 픽셀을 그대로 역투영해 얻은 출처."""


@dataclass(frozen=True, kw_only=True)
class SubmissionCoord:
    """실제로 제출할 좌표 하나와 그 출처.
    """

    point: Optional[WorldPoint] = None
    source: CoordSource = CoordSource.UNAVAILABLE

    @property
    def is_fallback(self) -> bool:
        return self.source not in DIRECT_SOURCES

    def as_list(self) -> Optional[List[float]]:
        """제출용 [x, y, z] 낼 값이 없으면 None.

        None을 [0, 0, 0]으로 바꾸지 말 것.
        지면이 z≈16.5이므로 원점은 맵 바깥 수백 m 지점임.
        """
        return None if self.point is None else self.point.as_list()


@dataclass(frozen=True, kw_only=True)
class GroundingCoords:
    """`GroundingResult` 제출에 필요한 좌표 두 개.

    target / anchor는 역투영 시도 결과(진단용),
    *_submission은 fallback chain까지 적용해 최종 결정된 제출값임.
    kw_only=True
    """

    target: TransformResult
    anchor: TransformResult
    target_submission: SubmissionCoord = SubmissionCoord()
    anchor_submission: SubmissionCoord = SubmissionCoord()

    def target_coord_for_submission(self) -> Optional[List[float]]:
        """GroundingResult.target_coord에 넣을 값. 없으면 None."""
        return self.target_submission.as_list()

    def anchor_coord_for_submission(self) -> Optional[List[float]]:
        """GroundingResult.anchor_coord에 넣을 값. 없으면 None."""
        return self.anchor_submission.as_list()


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
