"""Result building: internal pipeline results → official GroundingResult."""

from agent.result_builder.builder import ResultBuildError, build_grounding_result

__all__ = [
    "ResultBuildError",
    "build_grounding_result",
]
