"""YOLOE prompt-embedding prewarm (no GPU / weights required)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.participant_app import Stage1Participant
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.vision_detector.detector import (
    DEFAULT_LIGHTWEIGHT_PRESET,
    DEFAULT_PROMPTS,
    InferencePreset,
    PromptPrewarmResult,
    YOLOEVisionDetector,
)
from agent.vision_detector.rescue import (
    MUG_RESCUE_PRESET_R01,
    SUNBLOCK_ROI_RESCUE_PRESET,
    prewarm_stage1_yoloe_prompts,
    stage1_prewarm_prompt_catalog,
)
from test_vision_detector import FakeModel


_EXPECTED_TUPLES = (
    DEFAULT_LIGHTWEIGHT_PRESET.prompts,
    ("small red mug",),
    ("sunblock",),
    ("pencilcase",),
    ("white sunscreen bottle", "green drink bottle"),
    ("hydrant",),
)


class TestStage1PrewarmCatalog(unittest.TestCase):
    def test_catalog_has_six_unique_prompt_tuples(self):
        catalog = stage1_prewarm_prompt_catalog()
        self.assertEqual(len(catalog), 6)
        tuples = [preset.prompts for preset in catalog]
        self.assertEqual(len(set(tuples)), 6)
        self.assertEqual(tuple(tuples), _EXPECTED_TUPLES)

    def test_catalog_uses_r01_mug_not_legacy_red_mug(self):
        mug_entries = [
            preset
            for preset in stage1_prewarm_prompt_catalog()
            if preset.prompts == ("small red mug",)
        ]
        self.assertEqual(len(mug_entries), 1)
        self.assertIs(mug_entries[0], MUG_RESCUE_PRESET_R01)

    def test_catalog_excludes_precise_duplicate_tuple(self):
        tuples = {preset.prompts for preset in stage1_prewarm_prompt_catalog()}
        self.assertIn(DEFAULT_PROMPTS, tuples)
        self.assertEqual(len(tuples), 6)


class TestPromptEmbeddingPrewarm(unittest.TestCase):
    def test_prewarm_does_not_call_predict(self):
        model = FakeModel(None)
        detector = YOLOEVisionDetector(model=model)
        prewarm_stage1_yoloe_prompts(detector)
        self.assertEqual(model.predict_history, [])

    def test_prewarm_records_failure_without_raising(self):
        model = FakeModel(None)

        def boom(_prompts, embeddings=None):
            raise RuntimeError("embedding boom")

        model.set_classes = boom
        detector = YOLOEVisionDetector(model=model)
        one = InferencePreset(
            name="solo",
            prompts=("umbrella",),
            confidence=0.1,
            image_size=416,
        )
        results = detector.prewarm_prompt_embeddings([one])
        self.assertEqual(len(results), 1)
        self.assertIsNotNone(results[0].error)
        self.assertIn("embedding boom", results[0].error)

    def test_prewarm_result_fields(self):
        model = FakeModel(None)
        detector = YOLOEVisionDetector(model=model)
        preset = InferencePreset(
            name="solo",
            prompts=("umbrella",),
            confidence=0.1,
            image_size=416,
        )
        results = detector.prewarm_prompt_embeddings([preset])
        self.assertEqual(len(results), 1)
        item = results[0]
        self.assertIsInstance(item, PromptPrewarmResult)
        self.assertEqual(item.preset_name, "solo")
        self.assertEqual(item.prompts, ("umbrella",))
        self.assertIsNone(item.error)

    def test_prewarm_helper_returns_same_detector_instance(self):
        model = FakeModel(None)
        detector = YOLOEVisionDetector(model=model)
        warmed = prewarm_stage1_yoloe_prompts(detector)
        self.assertIs(warmed, detector)


class TestParticipantPrewarmLifecycle(unittest.TestCase):
    def test_pipeline_reuses_prewarmed_detector(self):
        model = FakeModel(None)
        detector = YOLOEVisionDetector(model=model)
        prewarm_stage1_yoloe_prompts(detector)

        pipeline = Stage1RuntimePipeline(
            detector=detector,
            pose_provider=MagicMock(),
        )
        self.assertIs(pipeline._detector, detector)

    def test_prewarm_exception_does_not_block_connect(self):
        participant = Stage1Participant.__new__(Stage1Participant)
        participant.client = MagicMock()
        participant.pipeline = None
        participant._detector = None
        participant._register_handlers = lambda: None
        participant.client.connect.return_value = True

        with patch(
            "agent.participant_app.prewarm_stage1_yoloe_prompts",
            side_effect=RuntimeError("prewarm boom"),
        ):
            with patch.object(
                Stage1RuntimePipeline,
                "from_connected_client",
                return_value=MagicMock(),
            ) as factory:
                with patch.object(participant.client, "run"):
                    participant.run()

        participant.client.connect.assert_called_once()
        factory.assert_called_once()
        passed_detector = factory.call_args.kwargs.get("detector")
        self.assertIsInstance(passed_detector, YOLOEVisionDetector)


class TestRuntimeComposeMugEnv(unittest.TestCase):
    def test_runtime_compose_defaults_mug_rescue_r01_to_one(self):
        compose_path = Path(__file__).resolve().parent.parent / (
            "runtime/docker-compose.runtime.yml"
        )
        text = compose_path.read_text(encoding="utf-8")
        self.assertIn(
            "MARC_MUG_RESCUE_R01: \"${MARC_MUG_RESCUE_R01:-1}\"",
            text,
        )


if __name__ == "__main__":
    unittest.main()
