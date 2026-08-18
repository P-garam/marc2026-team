"""Stage 1 orchestration helpers (Mock E2E + future runtime wiring).

This module wires Parser → Selector → CT → Result Builder without depending on
ROS or MARCClient. Runtime code should inject:

- ``pose_provider`` from ``make_runtime_pose_provider(node=..., client=...)``
- ``intrinsics`` from ``intrinsics_from_camera_info(client.get_cctv_info(...))``
- CCTV frames / DetectionBatches from Vision on real images

Those runtime pieces are intentionally not implemented here.
"""

from __future__ import annotations

from typing import Optional, Sequence

from marc_sdk.types import GroundingResult

from agent.coordinate_transformer import (
    CameraIntrinsics,
    CameraPoseProvider,
    GroundingCoords,
    make_mock_pose_provider,
    transform_selected_target,
)
from agent.result_builder import ResultBuildError, build_grounding_result
from agent.schemas import DetectionBatch, ParsedCommand, SelectedTarget
from agent.target_selector.selector import CameraSelection, TargetSelector


def select_and_transform(
    parsed: ParsedCommand,
    *,
    lightweight_batches: Sequence[DetectionBatch],
    precise_batch: DetectionBatch,
    intrinsics: CameraIntrinsics,
    pose_provider: CameraPoseProvider,
) -> tuple[CameraSelection, SelectedTarget, GroundingCoords]:
    """Multi-CCTV selection + CT. Caller supplies the precise batch for the chosen camera.

    Runtime extension: after ``select_camera``, Integration must run Precise Vision
    on ``CameraSelection.camera_id`` and pass that batch as ``precise_batch``.
    """
    camera_selection = TargetSelector.select_camera(parsed, lightweight_batches)
    if camera_selection is None:
        raise ResultBuildError(
            "select_camera returned no CameraSelection",
            which="camera_selection",
        )

    if precise_batch.camera_id != camera_selection.camera_id:
        raise ResultBuildError(
            "precise batch camera_id does not match CameraSelection: "
            f"{precise_batch.camera_id!r} != {camera_selection.camera_id!r}",
            which="camera_id",
        )

    selected = TargetSelector.select_target(parsed, precise_batch)
    if selected is None:
        raise ResultBuildError(
            "select_target returned no SelectedTarget",
            which="target_selection",
        )

    coords = transform_selected_target(
        selected, precise_batch, intrinsics, pose_provider
    )
    return camera_selection, selected, coords


def run_stage1_mock_multi_camera(
    parsed: ParsedCommand,
    *,
    lightweight_batches: Sequence[DetectionBatch],
    precise_batch: DetectionBatch,
    intrinsics: CameraIntrinsics,
    pose_provider: Optional[CameraPoseProvider] = None,
) -> GroundingResult:
    """Offline Multi-CCTV Mock E2E entrypoint (fixture DetectionBatches)."""
    camera_ids = [batch.camera_id for batch in lightweight_batches]
    if precise_batch.camera_id not in camera_ids:
        camera_ids.append(precise_batch.camera_id)
    provider = pose_provider or make_mock_pose_provider(camera_ids=camera_ids)

    camera_selection, selected, coords = select_and_transform(
        parsed,
        lightweight_batches=lightweight_batches,
        precise_batch=precise_batch,
        intrinsics=intrinsics,
        pose_provider=provider,
    )
    return build_grounding_result(
        parsed,
        selected,
        coords,
        precise_batch=precise_batch,
        camera_selection_id=camera_selection.camera_id,
    )


def run_stage1_mock_single_camera(
    parsed: ParsedCommand,
    *,
    precise_batch: DetectionBatch,
    intrinsics: CameraIntrinsics,
    pose_provider: Optional[CameraPoseProvider] = None,
) -> GroundingResult:
    """Offline Single-CCTV Mock E2E (skip camera selection)."""
    provider = pose_provider or make_mock_pose_provider(
        camera_ids=[precise_batch.camera_id]
    )
    selected = TargetSelector.select_target(parsed, precise_batch)
    if selected is None:
        raise ResultBuildError(
            "select_target returned no SelectedTarget",
            which="target_selection",
        )
    coords = transform_selected_target(
        selected, precise_batch, intrinsics, provider
    )
    return build_grounding_result(
        parsed,
        selected,
        coords,
        precise_batch=precise_batch,
        camera_selection_id=None,
    )
