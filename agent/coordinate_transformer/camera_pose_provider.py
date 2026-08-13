"""extrinsic 와 ground height를 여기에 분리.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, runtime_checkable

from agent.coordinate_transformer.types import CameraExtrinsic, Mat3


@runtime_checkable
class CameraPoseProvider(Protocol):
    """`camera_id`로 extrinsic과 ground_height를 조회하는 인터페이스.

    아직 값을 모르거나 조회에 실패하면 `None` 반환.
    """

    def get_extrinsic(self, camera_id: str) -> Optional[CameraExtrinsic]:
        ...

    def get_ground_height(self, camera_id: str) -> Optional[float]:
        ...


class StaticCameraPoseProvider:
    """테스트용 provider. 경연 런타임에서는 사용 X.
    """

    def __init__(
        self,
        extrinsics: Optional[Mapping[str, CameraExtrinsic]] = None,
        ground_heights: Optional[Mapping[str, float]] = None,
    ) -> None:
        self._extrinsics: Dict[str, CameraExtrinsic] = dict(extrinsics or {})
        self._ground_heights: Dict[str, float] = dict(ground_heights or {})

    def get_extrinsic(self, camera_id: str) -> Optional[CameraExtrinsic]:
        return self._extrinsics.get(camera_id)

    def get_ground_height(self, camera_id: str) -> Optional[float]:
        return self._ground_heights.get(camera_id)


"""# Mock 카메라 구성

`make_mock_pose_provider()`가 쓰는 값.
실제 MARC 값이 아니므로 런타임 코드에서 쓰지 말 것.
"""

_MOCK_ROTATION_DOWNWARD: Mat3 = (
    1.0, 0.0, 0.0,
    0.0, -1.0, 0.0,
    0.0, 0.0, -1.0,
)
"""똑바로 아래를 내려다보는 회전.
"""

_MOCK_GROUND_HEIGHT = 16.5
"""지면 평면의 world z."""

_MOCK_CAMERA_HEIGHT = 24.5
"""카메라의 world z. 지면에서 8m 위."""

_MOCK_FIRST_CAMERA_XY = (-60.0, 150.0)
"""첫 카메라의 (x, y)."""

_MOCK_CAMERA_SPACING_M = 40.0
"""카메라 간 x 간격.
"""


def make_mock_pose_provider(camera_ids: Sequence[str]) -> "CameraPoseProvider":
    """Mock E2E용 pose provider. 테스트 전용이며 런타임에서 쓰지 말 것.**

    """
    extrinsics: Dict[str, CameraExtrinsic] = {}
    ground_heights: Dict[str, float] = {}

    for index, camera_id in enumerate(sorted(set(camera_ids))):
        x = _MOCK_FIRST_CAMERA_XY[0] + _MOCK_CAMERA_SPACING_M * index
        extrinsics[camera_id] = CameraExtrinsic(
            position_world=(x, _MOCK_FIRST_CAMERA_XY[1], _MOCK_CAMERA_HEIGHT),
            rotation_cam_to_world=_MOCK_ROTATION_DOWNWARD,
        )
        ground_heights[camera_id] = _MOCK_GROUND_HEIGHT

    return StaticCameraPoseProvider(
        extrinsics=extrinsics,
        ground_heights=ground_heights,
    )


"""# MARC 2026.R01 런타임 provider

extrinsic  : /tf_static, TF 프레임 이름 = camera_id 그 자체
ground     : client.get_cctv_ground_height(camera_id)
"""

WORLD_FRAME = "world"
"""TF 트리의 루트."""


def quaternion_to_rotation_matrix(
    *,
    x: float,
    y: float,
    z: float,
    w: float,
) -> Optional[Mat3]:
    """쿼터니언을 3x3 회전행렬로.
    """
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return None

    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    # 표준 쿼터니언->회전행렬 공식. 축 뒤집기(axis flip)를 넣지 않는다.
    # CCTV 프레임과 CameraInfo.K가 둘 다 ROS optical 규약이라 그대로 이어진다.
    return (
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y),
    )


class RuntimeCameraPoseProvider:
    """경연 런타임용 provider. MARC 2026.R01 기준.
    """

    def __init__(
        self,
        *,
        tf_buffer: Any,
        client: Any,
        world_frame: str = WORLD_FRAME,
        time_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._tf_buffer = tf_buffer
        self._client = client
        self._world_frame = world_frame
        self._time_factory = time_factory
        self._tf_listener: Any = None  # GC 방지용.

    def _latest_time(self) -> Any:
        """tf2에 가장 최근 값을 요청할 때 쓰는 시각."""
        if self._time_factory is not None:
            return self._time_factory()
        from rclpy.time import Time  # 런타임에만 필요

        return Time()

    def get_extrinsic(self, camera_id: str) -> Optional[CameraExtrinsic]:
        """camera_id를 TF 프레임 이름으로 써서 camera->world 변환을 조회.

        lookup_transform(target, source)의 인자 순서가 방향을 정함.
        (world, camera_id)는 camera 좌표를 world로 옮기는 변환이며
        이것이 CameraExtrinsic.rotation_cam_to_world가 요구하는 방향임.
        """
        try:
            transform = self._tf_buffer.lookup_transform(
                self._world_frame, camera_id, self._latest_time()
            )
        except Exception:
            return None

        if transform is None:
            return None

        translation = transform.transform.translation
        rotation = transform.transform.rotation

        matrix = quaternion_to_rotation_matrix(
            x=rotation.x, y=rotation.y, z=rotation.z, w=rotation.w
        )
        if matrix is None:
            return None

        return CameraExtrinsic(
            position_world=(
                float(translation.x),
                float(translation.y),
                float(translation.z),
            ),
            rotation_cam_to_world=matrix,
        )

    def get_ground_height(self, camera_id: str) -> Optional[float]:
        """SDK의 get_cctv_ground_height()에 위임.
        """
        return self._client.get_cctv_ground_height(camera_id)


def make_runtime_pose_provider(
    *,
    node: Any,
    client: Any,
    world_frame: str = WORLD_FRAME,
) -> "CameraPoseProvider":
    """경연 런타임용 provider를 ROS 배선까지 해서 생성함.
    """
    from tf2_ros import Buffer, TransformListener  # 런타임에만 필요

    tf_buffer = Buffer()
    provider = RuntimeCameraPoseProvider(
        tf_buffer=tf_buffer,
        client=client,
        world_frame=world_frame,
    )

    provider._tf_listener = TransformListener(tf_buffer, node)
    return provider
