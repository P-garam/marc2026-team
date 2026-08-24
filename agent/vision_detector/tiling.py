"""Selected-camera tiling helpers for small-object precise detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .types import Detection


@dataclass(frozen=True)
class TiledInferenceConfig:
    """How to split one selected CCTV frame for precise inference.

    This configuration is intentionally separate from the lightweight scan
    preset. Tiling every camera is expensive; callers should use it only after
    Camera Selection has chosen a camera that needs small-object recovery.
    """

    tile_size: int = 320
    overlap: int = 80
    nms_iou: float = 0.50

    def __post_init__(self) -> None:
        tile_size = int(self.tile_size)
        overlap = int(self.overlap)
        nms_iou = float(self.nms_iou)
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")
        if not 0 <= overlap < tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou must be from 0 to 1")
        object.__setattr__(self, "tile_size", tile_size)
        object.__setattr__(self, "overlap", overlap)
        object.__setattr__(self, "nms_iou", nms_iou)


@dataclass(frozen=True)
class RegionSearchConfig:
    """How to search a caller-selected region at one or more crop scales.

    Camera and landmark selection deliberately stay outside Vision.  The
    caller supplies one original-frame region, then this configuration controls
    only how that region is expanded and split into overlapping inference
    windows.
    """

    window_sizes: tuple[int, ...] = (160,)
    overlap_ratio: float = 0.50
    padding_ratio: float = 0.10
    nms_iou: float = 0.50
    max_windows: Optional[int] = None

    def __post_init__(self) -> None:
        window_sizes = tuple(int(size) for size in self.window_sizes)
        overlap_ratio = float(self.overlap_ratio)
        padding_ratio = float(self.padding_ratio)
        nms_iou = float(self.nms_iou)
        max_windows = (
            None if self.max_windows is None else int(self.max_windows)
        )

        if not window_sizes or any(size <= 0 for size in window_sizes):
            raise ValueError("window_sizes must contain positive values")
        if len(window_sizes) != len(set(window_sizes)):
            raise ValueError("window_sizes must not contain duplicates")
        if not 0.0 <= overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must satisfy 0 <= value < 1")
        if padding_ratio < 0.0:
            raise ValueError("padding_ratio must be non-negative")
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou must be from 0 to 1")
        if max_windows is not None and max_windows <= 0:
            raise ValueError("max_windows must be positive when provided")

        object.__setattr__(self, "window_sizes", window_sizes)
        object.__setattr__(self, "overlap_ratio", overlap_ratio)
        object.__setattr__(self, "padding_ratio", padding_ratio)
        object.__setattr__(self, "nms_iou", nms_iou)
        object.__setattr__(self, "max_windows", max_windows)


def generate_tile_bounds(
    width: int,
    height: int,
    config: TiledInferenceConfig,
) -> tuple[tuple[int, int, int, int], ...]:
    """Cover the original image, including its right and bottom edges."""

    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")

    def starts(length: int) -> list[int]:
        if length <= config.tile_size:
            return [0]
        stride = config.tile_size - config.overlap
        values = list(range(0, length - config.tile_size + 1, stride))
        final = length - config.tile_size
        if values[-1] != final:
            values.append(final)
        return values

    return tuple(
        (
            x1,
            y1,
            min(width, x1 + config.tile_size),
            min(height, y1 + config.tile_size),
        )
        for y1 in starts(height)
        for x1 in starts(width)
    )


def generate_region_search_bounds(
    region_bounds: Sequence[int],
    config: RegionSearchConfig,
) -> tuple[tuple[int, int, int, int], ...]:
    """Generate original-frame windows that fully cover one clamped region."""

    if len(region_bounds) != 4:
        raise ValueError("region_bounds must contain four values")
    left, top, right, bottom = (int(value) for value in region_bounds)
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("region_bounds must have positive area")

    windows: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for window_size in config.window_sizes:
        overlap = int(window_size * config.overlap_ratio)
        tile_config = TiledInferenceConfig(
            tile_size=window_size,
            overlap=overlap,
            nms_iou=config.nms_iou,
        )
        for x1, y1, x2, y2 in generate_tile_bounds(width, height, tile_config):
            bounds = (x1 + left, y1 + top, x2 + left, y2 + top)
            if bounds not in seen:
                seen.add(bounds)
                windows.append(bounds)

    if config.max_windows is not None and len(windows) > config.max_windows:
        raise ValueError(
            "region search requires "
            f"{len(windows)} windows, exceeding max_windows="
            f"{config.max_windows}"
        )
    return tuple(windows)


def _bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    left_x1, left_y1, left_x2, left_y2 = left
    right_x1, right_y1, right_x2, right_y2 = right
    intersection_width = max(
        0.0, min(left_x2, right_x2) - max(left_x1, right_x1)
    )
    intersection_height = max(
        0.0, min(left_y2, right_y2) - max(left_y1, right_y1)
    )
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(0.0, right_y2 - right_y1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def offset_detection(detection: Detection, x_offset: int, y_offset: int) -> Detection:
    """Map a tile-relative detection back into the original frame."""

    x1, y1, x2, y2 = detection.bbox
    representative = detection.representative_pixel
    if representative is not None:
        representative = (
            representative[0] + x_offset,
            representative[1] + y_offset,
        )
    return Detection(
        label=detection.label,
        confidence=detection.confidence,
        bbox=(
            x1 + x_offset,
            y1 + y_offset,
            x2 + x_offset,
            y2 + y_offset,
        ),
        representative_pixel=representative,
        prompt=detection.prompt,
        mask_rle=detection.mask_rle,
    )


def deduplicate_detections(
    detections: Sequence[Detection],
    iou_threshold: float,
) -> tuple[Detection, ...]:
    """Apply label-aware NMS after tile coordinates have been restored."""

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be from 0 to 1")
    kept: list[Detection] = []
    for candidate in sorted(
        detections,
        key=lambda item: item.confidence,
        reverse=True,
    ):
        duplicate = any(
            candidate.label == existing.label
            and _bbox_iou(candidate.bbox, existing.bbox) >= iou_threshold
            for existing in kept
        )
        if not duplicate:
            kept.append(candidate)
    return tuple(kept)
