"""Map Stage 1 internal results onto ``marc_sdk.types.GroundingResult``.

This is the only team module that constructs the official submission type.
Coordinate types are imported through ``ct_contract`` so a future CT import-path
change stays localized.
"""

from __future__ import annotations

from typing import List, Optional

from marc_sdk.types import GroundingResult

from agent.result_builder.ct_contract import (
    GroundingCoords,
    TransformFailure,
    TransformResult,
)
from agent.schemas import ParsedCommand, SelectedTarget


class ResultBuildError(Exception):
    """Raised when a successful ``GroundingResult`` cannot be built.

    Does not invent a submission fallback (for example zero coordinates).
    Preserves the CT ``TransformFailure`` that blocked the build.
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


def _require_success(result: TransformResult, which: str) -> List[float]:
    if not result.ok or result.point is None:
        raise ResultBuildError(
            f"{which} coordinate transform did not succeed"
            + (f" ({result.failure.value})" if result.failure is not None else ""),
            which=which,
            failure=result.failure,
        )
    return result.point.as_list()


def build_grounding_result(
    parsed: ParsedCommand,
    selected: SelectedTarget,
    coords: GroundingCoords,
) -> GroundingResult:
    """Build an official ``GroundingResult`` from a successful CT outcome.

    Mapping (Week 2, single-camera success path):

    - ``camera_id`` ← ``selected.detection.camera_id``
    - ``target_type`` ← ``parsed.target``
    - ``landmark`` ← ``selected.landmark`` (``None`` → ``""``)
    - ``relation`` ← ``selected.relation``
    - ``situation`` ← ``selected.situation``
    - ``target_coord`` ← successful ``coords.target`` ``WorldPoint``
    - ``anchor_coord`` ← successful ``coords.anchor`` ``WorldPoint``

    Both target and anchor transforms must succeed. Landmark-absent command
    policy (current CT ``NO_LANDMARK`` on anchor) is intentionally not finalized
    here and will raise ``ResultBuildError`` until CT distinguishes
    ``LANDMARK_NOT_REQUIRED`` from detection failure.
    """

    target_coord = _require_success(coords.target, "target")
    anchor_coord = _require_success(coords.anchor, "anchor")

    landmark = selected.landmark if selected.landmark is not None else ""

    return GroundingResult(
        camera_id=selected.detection.camera_id,
        target_type=parsed.target,
        anchor_coord=anchor_coord,
        target_coord=target_coord,
        landmark=landmark,
        relation=selected.relation,
        situation=selected.situation,
    )
