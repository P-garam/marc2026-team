"""extrinsic 와 ground height를 여기에 분리.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Protocol

from agent.coordinate_transformer.types import CameraExtrinsic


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
