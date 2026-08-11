"""ROS-compatible RGB image input without a ROS runtime dependency."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional


RGB8_CHANNELS = 3


def _timestamp_from_message(message: Any) -> Optional[float]:
    """Read a ROS 2-style header timestamp when one is available."""

    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None

    seconds = getattr(stamp, "sec", getattr(stamp, "secs", None))
    nanoseconds = getattr(stamp, "nanosec", getattr(stamp, "nsecs", None))
    if seconds is None:
        return None

    value = float(seconds)
    if nanoseconds is not None:
        value += float(nanoseconds) / 1_000_000_000.0
    return value


@dataclass(frozen=True)
class RGBFrame:
    """One packed ``rgb8`` CCTV frame and its source metadata.

    ``data`` contains exactly ``width * height * 3`` bytes. ROS row padding is
    removed by :class:`ROSImageAdapter`, keeping the type independent of ROS.
    """

    camera_id: str
    width: int
    height: int
    data: bytes
    timestamp_sec: Optional[float] = None

    def __post_init__(self) -> None:
        camera_id = self.camera_id.strip()
        if not camera_id:
            raise ValueError("camera_id must not be empty")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")

        packed = bytes(self.data)
        expected_size = self.width * self.height * RGB8_CHANNELS
        if len(packed) != expected_size:
            raise ValueError(
                f"rgb8 data must contain exactly {expected_size} bytes; "
                f"received {len(packed)}"
            )

        timestamp = self.timestamp_sec
        if timestamp is not None:
            timestamp = float(timestamp)
            if not math.isfinite(timestamp):
                raise ValueError("timestamp_sec must be finite")

        object.__setattr__(self, "camera_id", camera_id)
        object.__setattr__(self, "data", packed)
        object.__setattr__(self, "timestamp_sec", timestamp)

    def to_ndarray(self) -> Any:
        """Convert the packed bytes to an ``H x W x 3`` RGB array.

        NumPy is intentionally imported only for actual frame inference. This
        keeps adapter and metadata tests runnable without the GPU environment.
        """

        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "NumPy is required for ROS-frame inference. Install the "
                "offline Vision dependencies before processing CCTV frames."
            ) from exc

        return np.frombuffer(self.data, dtype=np.uint8).reshape(
            self.height, self.width, RGB8_CHANNELS
        )

    def to_bgr_ndarray(self) -> Any:
        """Convert ``rgb8`` to the BGR array expected by Ultralytics."""

        return self.to_ndarray()[:, :, ::-1].copy()


class ROSImageAdapter:
    """Convert a ``sensor_msgs/Image``-like object into :class:`RGBFrame`.

    The object is accessed by attributes only, so unit tests can use a small
    mock instead of importing ROS or ``sensor_msgs``.
    """

    @staticmethod
    def from_message(message: Any, camera_id: str) -> RGBFrame:
        encoding = str(getattr(message, "encoding", "")).lower()
        if encoding != "rgb8":
            raise ValueError(
                f"unsupported image encoding {encoding!r}; expected 'rgb8'"
            )

        try:
            width = int(message.width)
            height = int(message.height)
            step = int(message.step)
            raw = bytes(message.data)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "image message must provide width, height, step, and byte data"
            ) from exc

        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")

        packed_row_size = width * RGB8_CHANNELS
        if step < packed_row_size:
            raise ValueError(
                f"image step must be at least {packed_row_size} bytes for rgb8"
            )

        expected_size = step * height
        if len(raw) < expected_size:
            raise ValueError(
                f"image data is shorter than step * height ({expected_size} bytes)"
            )

        if step == packed_row_size:
            packed = raw[:expected_size]
        else:
            packed = b"".join(
                raw[row_start : row_start + packed_row_size]
                for row_start in range(0, expected_size, step)
            )

        return RGBFrame(
            camera_id=camera_id,
            width=width,
            height=height,
            data=packed,
            timestamp_sec=_timestamp_from_message(message),
        )
