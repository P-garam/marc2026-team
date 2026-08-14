"""Map Stage 1 internal results onto ``marc_sdk.types.GroundingResult``.

Uses CT v0.2 package-root types and submission helpers only.
Does not invent zero-coordinate fallbacks (SDK ``_coord3`` would pad them).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

from marc_sdk.types import GroundingResult

from agent.coordinate_transformer import (
    GroundingCoords,
    TransformFailure,
)
from agent.schemas import DetectionBatch, ParsedCommand, SelectedTarget

logger = logging.getLogger(__name__)


class ResultBuildError(Exception):
    """Raised when a successful ``GroundingResult`` cannot be built.

    Does not invent a submission fallback (for example zero coordinates).
    May carry the CT diagnostic ``TransformFailure`` when available.
    """

    def __init__(
        self,
        message: str,
        *,
        which: str,
        failure: Optional[TransformFailure] = None,
    ) -> None:
        super().__init__(message)
        self.which = which
        self.failure = failure


def _require_submission_coord(
    coords: GroundingCoords,
    which: str,
) -> List[float]:
    if which == "target":
        value = coords.target_coord_for_submission()
        diagnostic = coords.target
        submission = coords.target_submission
    elif which == "anchor":
        value = coords.anchor_coord_for_submission()
        diagnostic = coords.anchor
        submission = coords.anchor_submission
    else:
        raise ValueError(f"unknown coordinate side: {which}")

    if value is None:
        failure = diagnostic.failure
        raise ResultBuildError(
            f"{which} submission coordinate is unavailable"
            + (f" ({failure.value})" if failure is not None else ""),
            which=which,
            failure=failure,
        )

    # Generic fallback logging only — do not branch on specific CoordSource values.
    if submission.is_fallback:
        logger.info(
            "%s submission used fallback source=%s",
            which,
            submission.source.value,
        )
    return value


def _assert_camera_id_consistency(
    *,
    precise_batch: DetectionBatch,
    selected: SelectedTarget,
    camera_selection_id: Optional[str],
) -> str:
    """Return the canonical camera_id or raise on mismatch.

    Canonical source: precise ``DetectionBatch.camera_id``.
    """
    camera_id = precise_batch.camera_id
    selected_id = selected.detection.camera_id

    mismatches: list[str] = []
    if selected_id != camera_id:
        mismatches.append(
            f"SelectedTarget.detection.camera_id={selected_id!r}"
        )
    if camera_selection_id is not None and camera_selection_id != camera_id:
        mismatches.append(f"CameraSelection.camera_id={camera_selection_id!r}")

    if mismatches:
        raise ResultBuildError(
            "camera_id inconsistency: "
            f"precise DetectionBatch.camera_id={camera_id!r} vs "
            + ", ".join(mismatches),
            which="camera_id",
            failure=None,
        )
    return camera_id


def build_grounding_result(
    parsed: ParsedCommand,
    selected: SelectedTarget,
    coords: GroundingCoords,
    *,
    precise_batch: DetectionBatch,
    camera_selection_id: Optional[str] = None,
) -> GroundingResult:
    """Build an official ``GroundingResult`` from CT submission coordinates.

    Mapping (Week 2 / Issue #16):

    - ``camera_id`` ← ``precise_batch.camera_id``
    - ``target_type`` ← ``parsed.target``
    - ``landmark`` ← ``selected.landmark`` (``None`` → ``""``)
    - ``relation`` ← ``selected.relation``
    - ``situation`` ← ``selected.situation``
    - ``target_coord`` ← ``coords.target_coord_for_submission()``
    - ``anchor_coord`` ← ``coords.anchor_coord_for_submission()``

    Raises ``ResultBuildError`` only when a submission coordinate is ``None``
    or camera_id consistency fails. Never invents ``[0, 0, 0]``.
    """

    camera_id = _assert_camera_id_consistency(
        precise_batch=precise_batch,
        selected=selected,
        camera_selection_id=camera_selection_id,
    )

    target_coord = _require_submission_coord(coords, "target")
    anchor_coord = _require_submission_coord(coords, "anchor")

    landmark = selected.landmark if selected.landmark is not None else ""

    return GroundingResult(
        camera_id=camera_id,
        target_type=parsed.target,
        anchor_coord=anchor_coord,
        target_coord=target_coord,
        landmark=landmark,
        relation=selected.relation,
        situation=selected.situation,
    )
