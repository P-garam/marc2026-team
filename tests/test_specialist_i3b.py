"""Unit tests for closed-set specialist I3B rescue (no GPU / weights required)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from agent.schemas import Detection, DetectionBatch
from agent.vision_detector import RGBFrame
from agent.vision_detector.specialist_i3b import (
    DEFAULT_SHA256,
    SpecialistI3BDetector,
    specialist_i3b_target_allowed,
    specialist_rescue_i3b_enabled,
)
from test_vision_detector import FakeBoxes, FakeModel, FakeResult


def _frame(camera_id: str = "rig_1_a") -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=1280,
        height=720,
        data=bytes(1280 * 720 * 3),
    )


class TestSpecialistI3bFlag(unittest.TestCase):
    def tearDown(self):
        for key in (
            "MARC_SPECIALIST_RESCUE_I3B",
            "MARC_SPECIALIST_I3B_MODEL_PATH",
            "MARC_SPECIALIST_I3B_SHA256",
        ):
            os.environ.pop(key, None)

    def test_flag_default_off(self):
        os.environ.pop("MARC_SPECIALIST_RESCUE_I3B", None)
        self.assertFalse(specialist_rescue_i3b_enabled())

    def test_flag_on(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        self.assertTrue(specialist_rescue_i3b_enabled())

    def test_allowed_targets(self):
        self.assertTrue(specialist_i3b_target_allowed("mug"))
        self.assertTrue(specialist_i3b_target_allowed("pencil case"))
        self.assertFalse(specialist_i3b_target_allowed("bench"))
        self.assertFalse(specialist_i3b_target_allowed("person"))


class TestSpecialistI3bDetector(unittest.TestCase):
    def tearDown(self):
        for key in (
            "MARC_SPECIALIST_RESCUE_I3B",
            "MARC_SPECIALIST_I3B_MODEL_PATH",
            "MARC_SPECIALIST_I3B_SHA256",
        ):
            os.environ.pop(key, None)

    def test_detect_filters_to_requested_target(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[10.0, 10.0, 40.0, 40.0], [50.0, 50.0, 80.0, 80.0]],
                    confidence=[0.9, 0.8],
                    classes=[0, 1],
                ),
                names={0: "mug", 1: "tumbler"},
            )
        )
        detector = SpecialistI3BDetector(model=model, expected_sha256=None)
        batch = detector.detect(_frame(), "tumbler")
        self.assertEqual(len(batch.detections), 1)
        self.assertEqual(batch.detections[0].label, "tumbler")
        self.assertFalse(hasattr(model, "set_classes") and model.prompt_history)

    def test_set_classes_never_called(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(classes=[0]),
                names={0: "mug"},
            )
        )
        detector = SpecialistI3BDetector(model=model, expected_sha256=None)
        detector.detect(_frame(), "mug")
        self.assertEqual(model.prompt_history, [])
        self.assertEqual(model.class_embedding_history, [])

    def test_missing_model_fail_closed(self):
        detector = SpecialistI3BDetector(
            model_path=Path("/nonexistent/specialist.pt"),
            expected_sha256=None,
        )
        batch = detector.detect(_frame(), "mug")
        self.assertEqual(batch.detections, ())

    def test_inference_error_fail_closed(self):
        model = FakeModel(FakeResult(FakeBoxes(classes=[0]), names={0: "mug"}))

        def boom(**_kwargs):
            raise RuntimeError("gpu boom")

        model.predict = boom
        detector = SpecialistI3BDetector(model=model, expected_sha256=None)
        batch = detector.detect(_frame(), "mug")
        self.assertEqual(batch.detections, ())

    def test_sha256_mismatch_fail_closed(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"not-a-real-checkpoint")
            path = Path(handle.name)
        try:
            detector = SpecialistI3BDetector(
                model_path=path,
                expected_sha256=DEFAULT_SHA256,
            )
            batch = detector.detect(_frame(), "mug")
            self.assertEqual(batch.detections, ())
        finally:
            path.unlink(missing_ok=True)

    def test_from_env_uses_model_path(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"x")
            path = Path(handle.name)
        os.environ["MARC_SPECIALIST_I3B_MODEL_PATH"] = str(path)
        os.environ["MARC_SPECIALIST_I3B_SHA256"] = ""
        detector = SpecialistI3BDetector.from_env()
        self.assertEqual(detector.model_path, path)
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
