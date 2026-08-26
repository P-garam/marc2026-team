"""Unit tests for generic MobileCLIP scene attribute producer (no weights)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Any, Sequence
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.schemas import Detection, DetectionBatch
from agent.vision_detector.image_adapter import RGBFrame
from agent.vision_detector.scene_attributes import (
    SceneAttributeProducer,
    SceneAttributeResult,
    SceneCameraScore,
    merge_scene_attributes,
    render_prompts,
    scene_attributes_enabled,
    softmax_scores,
    usable_region_hint,
)


def _frame(camera_id: str, tag: int = 1) -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=2,
        height=2,
        data=bytes([tag, tag, tag] * 4),
    )


class _FakeEncoder:
    def __init__(self) -> None:
        self.text_calls = 0
        self.image_calls = 0
        self._text_prompts: tuple[str, ...] | None = None

    def encode_text(self, prompts: Sequence[str]) -> Any:
        self.text_calls += 1
        self._text_prompts = tuple(prompts)
        return ("text", tuple(prompts))

    def encode_image_frame(self, frame: RGBFrame) -> Any:
        self.image_calls += 1
        # Deterministic fake embedding key.
        return ("image", frame.camera_id, frame.data[0])

    def similarity(self, image_features: Any, text_features: Any) -> float:
        _kind, camera_id, tag = image_features
        # Higher tag → higher similarity; stable per camera.
        base = {"camera_A": 0.10, "camera_B": 0.40, "camera_C": 0.25}.get(
            camera_id, 0.01
        )
        return float(base + tag * 0.001)

    def logit_scale(self) -> float:
        return 10.0


class SceneAttributeHelperTests(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("MARC_SCENE_ATTRIBUTES_R01", None)

    def test_flag_default_off(self):
        os.environ.pop("MARC_SCENE_ATTRIBUTES_R01", None)
        self.assertFalse(scene_attributes_enabled())

    def test_flag_on(self):
        self.assertTrue(scene_attributes_enabled("1"))
        self.assertFalse(scene_attributes_enabled("0"))

    def test_usable_region_hint(self):
        self.assertIsNone(usable_region_hint(None))
        self.assertIsNone(usable_region_hint(""))
        self.assertIsNone(usable_region_hint("  "))
        self.assertIsNone(usable_region_hint("unknown"))
        self.assertEqual(usable_region_hint("transit_hub"), "transit_hub")

    def test_render_prompts_arbitrary_hint(self):
        self.assertEqual(
            render_prompts("transit station", ("a CCTV image of {region_hint}",)),
            ("a CCTV image of transit station",),
        )

    def test_softmax_sums_to_one(self):
        scores = softmax_scores(
            {"camera_A": 0.1, "camera_B": 0.2, "camera_C": 0.4}, 10.0
        )
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=7)
        self.assertGreater(scores["camera_C"], scores["camera_B"])


class SceneAttributeProducerTests(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("MARC_SCENE_ATTRIBUTES_R01", None)

    def test_score_frames_text_once_per_call(self):
        encoder = _FakeEncoder()
        producer = SceneAttributeProducer(encoder)
        frames = [_frame("camera_A", 1), _frame("camera_B", 2), _frame("camera_C", 3)]
        result = producer.score_frames(frames, "transit_hub")
        self.assertEqual(encoder.text_calls, 1)
        self.assertEqual(encoder.image_calls, 3)
        self.assertEqual(producer.text_encode_calls, 1)
        self.assertEqual(producer.image_encode_calls, 3)
        self.assertEqual(result.region_hint, "transit_hub")
        attrs = result.attributes_by_camera()
        # Primary evidence is raw similarity, not softmax.
        self.assertIn("transit_hub", attrs["camera_B"])
        self.assertAlmostEqual(attrs["camera_B"]["transit_hub"], 0.402, places=5)
        self.assertEqual(result.scores[0].camera_id, "camera_B")
        self.assertAlmostEqual(
            sum(row.normalized_score for row in result.scores), 1.0, places=7
        )

    def test_merge_overwrites_scene_attributes_preserves_detections(self):
        det = Detection(
            label="mug",
            confidence=0.5,
            bbox=(1, 2, 3, 4),
            camera_id="camera_A",
        )
        batches = [
            DetectionBatch(
                camera_id="camera_A",
                detections=(det,),
                scene_attributes={"stale": 0.9},
            ),
            DetectionBatch(camera_id="camera_B", detections=(), scene_attributes={}),
        ]
        merged = merge_scene_attributes(
            batches,
            {"camera_A": {"transit_hub": 0.2}, "camera_B": {"transit_hub": 0.5}},
        )
        self.assertEqual(merged[0].detections[0].label, "mug")
        self.assertEqual(merged[0].scene_attributes, {"transit_hub": 0.2})
        self.assertNotIn("stale", merged[0].scene_attributes)
        self.assertEqual(merged[1].scene_attributes, {"transit_hub": 0.5})

    def test_deterministic_ranking(self):
        encoder = _FakeEncoder()
        producer = SceneAttributeProducer(encoder)
        frames = [_frame("camera_A"), _frame("camera_B")]
        first = producer.score_frames(frames, "open_area")
        second = producer.score_frames(frames, "open_area")
        self.assertEqual(
            [row.camera_id for row in first.scores],
            [row.camera_id for row in second.scores],
        )
        self.assertEqual(
            [row.raw_similarity for row in first.scores],
            [row.raw_similarity for row in second.scores],
        )


class SceneRuntimeWiringTests(unittest.TestCase):
    def tearDown(self) -> None:
        for key in (
            "MARC_SCENE_ATTRIBUTES_R01",
            "MARC_CAMERA_TOP_K",
            "MARC_MUG_RESCUE_R01",
            "MARC_LANDMARK_ROI_R01",
            "MARC_LANDMARK_CAMERA_TARGET_RESCUE_R01",
        ):
            os.environ.pop(key, None)

    def _det(self, camera_id, label, conf):
        return Detection(
            label=label,
            confidence=conf,
            bbox=(10.0, 10.0, 40.0, 40.0),
            camera_id=camera_id,
            representative_pixel=(25.0, 40.0),
        )

    def test_flag_off_skips_producer(self):
        from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
        from agent.stage1_runtime import Stage1RuntimePipeline

        os.environ.pop("MARC_SCENE_ATTRIBUTES_R01", None)
        cam_a, cam_b = "camera_A", "camera_B"
        calls = {"n": 0}

        def exploding_producer(frames, hint):
            calls["n"] += 1
            raise AssertionError("producer must not run when flag off")

        light = [
            DetectionBatch(camera_id=cam_a, detections=(self._det(cam_a, "mug", 0.9),)),
            DetectionBatch(camera_id=cam_b, detections=(self._det(cam_b, "mug", 0.4),)),
        ]

        def lightweight_vision(frames):
            return list(light)

        def precise_vision(frame):
            return DetectionBatch(
                camera_id=frame.camera_id,
                detections=(self._det(frame.camera_id, "mug", 0.9),),
            )

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam_a, cam_b]),
            frame_provider=lambda _c: [
                _frame(cam_a),
                _frame(cam_b),
            ],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: CameraIntrinsics(
                fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
            ),
            lightweight_vision=lightweight_vision,
            precise_vision=precise_vision,
            scene_producer=exploding_producer,
        )
        result = pipeline.run("Find the mug.", client=object())
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(calls["n"], 0)
        self.assertFalse(pipeline.last_trace.scene_attributes_enabled)

    def test_flag_on_merges_raw_scores_into_rank_path(self):
        from agent.command_parser.parser import CommandParser
        from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
        from agent.schemas import ParsedCommand
        from agent.stage1_runtime import Stage1RuntimePipeline
        from agent.target_selector.selector import TargetSelector

        os.environ["MARC_SCENE_ATTRIBUTES_R01"] = "1"
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        cam_a, cam_b = "camera_A", "camera_B"

        light = [
            DetectionBatch(
                camera_id=cam_a,
                detections=(self._det(cam_a, "mug", 0.20),),
            ),
            DetectionBatch(
                camera_id=cam_b,
                detections=(self._det(cam_b, "mug", 0.21),),
            ),
        ]

        class Producer:
            def __init__(self):
                self.calls = 0
                self.last_hint = None

            def __call__(self, frames, hint):
                self.calls += 1
                self.last_hint = hint
                scores = (
                    SceneCameraScore(cam_b, 0.41, 0.7, 1, 1.0),
                    SceneCameraScore(cam_a, 0.11, 0.3, 2, 1.0),
                )
                return SceneAttributeResult(
                    region_hint=hint,
                    prompts=(f"a CCTV image of {hint}",),
                    scores=scores,
                    text_latency_ms=1.0,
                    total_latency_ms=2.0,
                    logit_scale=10.0,
                )

        producer = Producer()
        seen = {}
        real_rank = TargetSelector.rank_cameras

        def wrapping_rank(parsed, batches, limit=None):
            seen["batches"] = list(batches)
            return real_rank(parsed, batches, limit=limit)

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam_a, cam_b]),
            frame_provider=lambda _c: [_frame(cam_a), _frame(cam_b)],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: CameraIntrinsics(
                fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
            ),
            lightweight_vision=lambda frames: list(light),
            precise_vision=lambda frame: DetectionBatch(
                camera_id=frame.camera_id,
                detections=(self._det(frame.camera_id, "mug", 0.5),),
            ),
            scene_producer=producer,
        )

        parsed = ParsedCommand(
            raw_command="Find the mug near the transit hub.",
            target="mug",
            landmark=None,
            relation=None,
            attributes={"area": "transit_hub"},
        )
        with mock.patch.object(CommandParser, "parse", return_value=parsed), mock.patch.object(
            TargetSelector, "rank_cameras", side_effect=wrapping_rank
        ):
            result = pipeline.run(parsed.raw_command, client=object())

        self.assertEqual(producer.calls, 1)
        self.assertEqual(producer.last_hint, "transit_hub")
        self.assertTrue(pipeline.last_trace.scene_attributes_enabled)
        by_id = {batch.camera_id: batch for batch in seen["batches"]}
        self.assertEqual(by_id[cam_b].scene_attributes["transit_hub"], 0.41)
        self.assertEqual(by_id[cam_a].scene_attributes["transit_hub"], 0.11)
        # Scene-only fallback + K=2 evaluates both; higher scene camera preferred if both succeed.
        self.assertIn(result.camera_id, {cam_a, cam_b})
        ranked = TargetSelector.rank_cameras(parsed, seen["batches"], limit=2)
        self.assertEqual(ranked[0].camera_id, cam_b)

    def test_producer_exception_continues(self):
        from agent.command_parser.parser import CommandParser
        from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
        from agent.schemas import ParsedCommand
        from agent.stage1_runtime import Stage1RuntimePipeline

        os.environ["MARC_SCENE_ATTRIBUTES_R01"] = "1"
        cam_a = "camera_A"

        def boom(frames, hint):
            raise RuntimeError("encoder missing")

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam_a]),
            frame_provider=lambda _c: [_frame(cam_a)],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: CameraIntrinsics(
                fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
            ),
            lightweight_vision=lambda frames: [
                DetectionBatch(
                    camera_id=cam_a,
                    detections=(self._det(cam_a, "mug", 0.8),),
                )
            ],
            precise_vision=lambda frame: DetectionBatch(
                camera_id=frame.camera_id,
                detections=(self._det(frame.camera_id, "mug", 0.8),),
            ),
            scene_producer=boom,
        )
        parsed = ParsedCommand(
            raw_command="x",
            target="mug",
            attributes={"area": "transit_hub"},
        )
        with mock.patch.object(CommandParser, "parse", return_value=parsed):
            result = pipeline.run("x", client=object())
        self.assertEqual(result.camera_id, cam_a)

    def test_none_hint_skips_inference(self):
        from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
        from agent.stage1_runtime import Stage1RuntimePipeline

        os.environ["MARC_SCENE_ATTRIBUTES_R01"] = "1"
        cam_a = "camera_A"
        calls = {"n": 0}

        def producer(frames, hint):
            calls["n"] += 1
            raise AssertionError("must not run without hint")

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam_a]),
            frame_provider=lambda _c: [_frame(cam_a)],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: CameraIntrinsics(
                fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
            ),
            lightweight_vision=lambda frames: [
                DetectionBatch(
                    camera_id=cam_a,
                    detections=(self._det(cam_a, "mug", 0.8),),
                )
            ],
            precise_vision=lambda frame: DetectionBatch(
                camera_id=frame.camera_id,
                detections=(self._det(frame.camera_id, "mug", 0.8),),
            ),
            scene_producer=producer,
        )
        result = pipeline.run("Find the mug.", client=object())
        self.assertEqual(result.camera_id, cam_a)
        self.assertEqual(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
