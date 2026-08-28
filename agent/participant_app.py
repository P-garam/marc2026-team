"""Team Stage 1 participant application for MARC R02 runtime.

Replaces the demo ``MockVLAGrounding`` path with the real team pipeline:

Mission → Parser → Lightweight Vision → select_camera → Precise Vision
→ select_target → CT runtime provider → Result Builder → submit_grounding

Official ``demo/participant_app.py`` is left untouched as the baseline reference.
"""

from __future__ import annotations

import logging

from marc_sdk import MARCClient

from agent.result_builder import ResultBuildError
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.vision_detector.detector import YOLOEVisionDetector
from agent.vision_detector.rescue import prewarm_stage1_yoloe_prompts

log = logging.getLogger("agent.participant_app")


class Stage1Participant:
    """SDK participant that runs the team's Stage 1 grounding pipeline."""

    def __init__(self) -> None:
        self.client = MARCClient.from_env()
        self.pipeline: Stage1RuntimePipeline | None = None
        self._detector: YOLOEVisionDetector | None = None
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.client.on_mission(self._on_mission)
        self.client.on_score(self._on_score)
        self.client.on_state_change(self._on_state_change)
        self.client.on_time_expired(self._on_time_expired)

    def _ensure_pipeline(self) -> Stage1RuntimePipeline:
        if self.pipeline is None:
            if self.client.node is None:
                raise RuntimeError(
                    "Stage1RuntimePipeline requires connect() before mission handling"
                )
            detector = self._detector
            self.pipeline = Stage1RuntimePipeline.from_connected_client(
                self.client,
                detector=detector,
            )
            log.info("Stage1RuntimePipeline ready (runtime pose provider attached)")
        return self.pipeline

    def _on_mission(self, mission) -> None:
        log.info(
            "[Stage1] round %s/%s command=%r",
            mission.round,
            mission.total_rounds,
            mission.voice_command,
        )
        if not self.client.ensure_fresh_session():
            log.error(
                "[Stage1] session refresh failed; "
                "mission processing cannot safely submit"
            )
            return
        pipeline = self._ensure_pipeline()
        try:
            result = pipeline.run_mission(mission, self.client)
        except ResultBuildError as exc:
            log.error(
                "[Stage1] grounding failed (%s): %s — not submitting",
                exc.which,
                exc,
            )
            return
        except Exception:
            log.exception("[Stage1] unexpected pipeline failure — not submitting")
            return

        seq = self.client.submit_grounding(result)
        log.info(
            "[Stage1] submitted grounding seq=%s camera_id=%s target_type=%s",
            seq,
            result.camera_id,
            result.target_type,
        )

    def _on_score(self, score) -> None:
        log.info("[SCORE] %s", score)

    def _on_state_change(self, old, new) -> None:
        log.info("[STATE] %s -> %s", old, new)

    def _on_time_expired(self, which) -> None:
        log.info("[TIME] expired: %s", which)

    def run(self) -> None:
        detector = YOLOEVisionDetector()
        try:
            detector = prewarm_stage1_yoloe_prompts(detector)
        except Exception:
            log.warning(
                "[Stage1] vision prewarm failed; continuing with detector",
                exc_info=True,
            )
        self._detector = detector

        if not self.client.connect():
            raise SystemExit(
                "Registration failed — check the runtime and MARC_TOKEN "
                "(token value is not logged)."
            )

        self.pipeline = Stage1RuntimePipeline.from_connected_client(
            self.client,
            detector=detector,
        )
        log.info("Stage1RuntimePipeline ready (runtime pose provider attached)")
        self.client.run()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    Stage1Participant().run()


if __name__ == "__main__":
    main()
