"""extrinsic 와 ground height를 여기에 분리.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Protocol, Sequence, runtime_checkable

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
