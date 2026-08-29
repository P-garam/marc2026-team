"""Generic 3x2 tiled I3B specialist rescue tests (default OFF)."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Sequence
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import make_mock_pose_provider
from agent.result_builder import ResultBuildError
from agent.schemas import Detection, DetectionBatch
from agent.stage1_runtime import Stage1RuntimePipeline
from agent.vision_detector import RGBFrame
from agent.vision_detector.detector import InferencePreset, YOLOEVisionDetector
from agent.vision_detector.tiled_rescue import (
    TiledRescueConfig,
    admit_tile_candidate,
    generate_grid_tile_bounds,
    make_tiled_rescue_preset,
    run_tiled_rescue,
    tiled_rescue_enabled,
)
from agent.vision_detector.types import Detection as VisionDetection
from agent.vision_detector.types import DetectionBatch as VisionDetectionBatch


CAM = "rig_1_a"
SPECIALIST_PRESET = InferencePreset(
    name="specialist",
    prompts=("mug", "tumbler", "bench"),
    confidence=0.15,
    image_size=1280,
)
INTRINSICS = __import__(
    "agent.coordinate_transformer", fromlist=["CameraIntrinsics"]
).CameraIntrinsics(
    fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
)


def _frame(camera_id: str = CAM, tag: bytes = b"\x03") -> RGBFrame:
    return RGBFrame(
        camera_id=camera_id,
        width=1280,
        height=720,
        data=tag * (1280 * 720 * 3),
    )


def _det(
    label: str,
    confidence: float,
    bbox=(100.0, 100.0, 200.0, 200.0),
    camera_id: str = CAM,
    attributes: Dict | None = None,
) -> Detection:
    return Detection(
        label=label,
        confidence=confidence,
        bbox=bbox,
        camera_id=camera_id,
        representative_pixel=(150.0, 150.0),
        attributes=dict(attributes or {}),
    )


def _batch(
    detections: Sequence[Detection],
    camera_id: str = CAM,
) -> DetectionBatch:
    return DetectionBatch(
        camera_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=tuple(detections),
    )


def _vision_batch(
    detections: Sequence[VisionDetection],
    camera_id: str = CAM,
) -> VisionDetectionBatch:
    return VisionDetectionBatch(
        source_id=camera_id,
        image_width=1280,
        image_height=720,
        detections=tuple(detections),
    )


def _vision_det(
    label: str,
    confidence: float,
    bbox=(100.0, 100.0, 200.0, 200.0),
) -> VisionDetection:
    return VisionDetection(
        label=label,
        confidence=confidence,
        bbox=bbox,
        representative_pixel=(150.0, 150.0),
    )


def _mock_specialist_detector() -> mock.Mock:
    detector = mock.Mock(spec=YOLOEVisionDetector)
    detector.precise_preset = SPECIALIST_PRESET
    return detector


def _expected_diagnostic_bounds(
    width: int,
    height: int,
    cols: int,
    rows: int,
    overlap: float,
) -> tuple[tuple[int, int, int, int], ...]:
    base_w = math.ceil(width / cols)
    base_h = math.ceil(height / rows)
    tile_w = min(width, math.ceil(base_w * (1 + overlap)))
    tile_h = min(height, math.ceil(base_h * (1 + overlap)))

    def linspace_int(start: int, stop: int, count: int) -> tuple[int, ...]:
        if count == 1:
            return (int(round(start)),)
        return tuple(
            int(round(start + index * (stop - start) / (count - 1)))
            for index in range(count)
        )

    xs = linspace_int(0, width - tile_w, cols)
    ys = linspace_int(0, height - tile_h, rows)
    return tuple((x, y, x + tile_w, y + tile_h) for y in ys for x in xs)


def _pipeline(
    *,
    lightweight: DetectionBatch,
    precise: DetectionBatch,
    target_rescue: DetectionBatch | None = None,
    specialist_rescue: DetectionBatch | None = None,
    specialist_detector: mock.Mock | None = None,
) -> Stage1RuntimePipeline:
    specialist_calls: List[str] = []

    def specialist_rescue_vision(frame: RGBFrame):
        specialist_calls.append(frame.camera_id)
        if specialist_rescue is None:
            return _batch([])
        return specialist_rescue

    pipeline = Stage1RuntimePipeline(
        pose_provider=make_mock_pose_provider(camera_ids=[CAM]),
        frame_provider=lambda _c: [_frame()],
        precise_frame_provider=lambda _c, _id: _frame(),
        intrinsics_provider=lambda _c, _id: INTRINSICS,
        lightweight_vision=lambda frames: [lightweight],
        precise_vision=lambda _f: precise,
        target_rescue_vision=lambda _f: target_rescue or _batch([]),
        specialist_rescue_vision=(
            specialist_rescue_vision if specialist_rescue is not None else None
        ),
    )
    if specialist_detector is not None:
        pipeline._specialist_detector = specialist_detector
    pipeline._specialist_rescue_calls = specialist_calls  # type: ignore[attr-defined]
    return pipeline


class TestTiledRescueConfig(unittest.TestCase):
    def test_flag_default_off(self):
        os.environ.pop("MARC_TILED_RESCUE_R01", None)
        self.assertFalse(tiled_rescue_enabled())

    def test_grid_bounds_1280x720_matches_diagnostic_geometry(self):
        bounds = generate_grid_tile_bounds(1280, 720, 3, 2, 0.20)
        expected = (
            (0, 0, 513, 432),
            (384, 0, 897, 432),
            (767, 0, 1280, 432),
            (0, 288, 513, 720),
            (384, 288, 897, 720),
            (767, 288, 1280, 720),
        )
        self.assertEqual(bounds, expected)
        self.assertEqual(bounds, _expected_diagnostic_bounds(1280, 720, 3, 2, 0.20))

    def test_low_conf_preset_preserves_specialist_prompts(self):
        detector = _mock_specialist_detector()
        config = TiledRescueConfig()
        preset = make_tiled_rescue_preset(detector, config)
        self.assertEqual(preset.prompts, detector.precise_preset.prompts)
        self.assertEqual(preset.label_aliases, detector.precise_preset.label_aliases)
        self.assertEqual(preset.confidence, config.candidate_min_conf)
        self.assertEqual(preset.image_size, config.image_size)


class TestTiledAdmission(unittest.TestCase):
    def test_strong_tile_admitted_without_full_support(self):
        config = TiledRescueConfig()
        det = _det("mug", 0.20)
        self.assertTrue(
            admit_tile_candidate(
                det, _batch([]), "mug", config, preset=SPECIALIST_PRESET
            )
        )

    def test_weak_tile_with_i3b_full_support_admitted(self):
        config = TiledRescueConfig()
        full = _batch([_det("mug", 0.06, bbox=(100.0, 100.0, 200.0, 200.0))])
        weak = _det("mug", 0.08, bbox=(105.0, 105.0, 205.0, 205.0))
        self.assertTrue(
            admit_tile_candidate(
                weak, full, "mug", config, preset=SPECIALIST_PRESET
            )
        )

    def test_weak_without_i3b_full_support_rejected(self):
        config = TiledRescueConfig()
        full = _batch([_det("mug", 0.06, bbox=(500.0, 500.0, 600.0, 600.0))])
        weak = _det("mug", 0.08, bbox=(105.0, 105.0, 205.0, 205.0))
        self.assertFalse(
            admit_tile_candidate(
                weak, full, "mug", config, preset=SPECIALIST_PRESET
            )
        )


class TestTiledFullSupportFlow(unittest.TestCase):
    def test_weak_tile_rejects_production_precise_only_support(self):
        config = TiledRescueConfig(cols=2, rows=1, overlap_ratio=0.0)
        frame = _frame()
        detector = _mock_specialist_detector()

        def fake_detect(tile_frame, preset):
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                return _vision_batch([])
            return _vision_batch(
                [_vision_det("mug", 0.08, bbox=(105.0, 105.0, 205.0, 205.0))]
            )

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertEqual(batch.detections, ())
        self.assertEqual(detector.detect_local_with_preset.call_count, 3)

    def test_weak_tile_admitted_with_i3b_low_conf_full_support(self):
        config = TiledRescueConfig(cols=2, rows=1, overlap_ratio=0.0)
        frame = _frame()
        detector = _mock_specialist_detector()

        def fake_detect(tile_frame, preset):
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                return _vision_batch(
                    [_vision_det("mug", 0.06, bbox=(100.0, 100.0, 200.0, 200.0))]
                )
            return _vision_batch(
                [_vision_det("mug", 0.08, bbox=(105.0, 105.0, 205.0, 205.0))]
            )

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertGreaterEqual(len(batch.detections), 1)
        admitted = next(
            det for det in batch.detections if det.confidence < config.strong_tile_conf
        )
        self.assertAlmostEqual(admitted.confidence, 0.08)
        self.assertGreaterEqual(
            admitted.attributes.get("supporting_full_conf", 0.0), 0.05
        )
        self.assertGreaterEqual(
            admitted.attributes.get("cross_scale_iou", 0.0), 0.50
        )

    def test_strong_tile_admitted_when_full_support_inference_fails(self):
        config = TiledRescueConfig(cols=2, rows=1, overlap_ratio=0.0)
        frame = _frame()
        detector = _mock_specialist_detector()

        def fake_detect(tile_frame, preset):
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                raise RuntimeError("full support boom")
            return _vision_batch(
                [_vision_det("mug", 0.20, bbox=(110.0, 110.0, 160.0, 160.0))]
            )

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertGreaterEqual(len(batch.detections), 1)
        self.assertTrue(
            all(det.confidence >= config.strong_tile_conf for det in batch.detections)
        )

    def test_tile_inference_exception_returns_empty(self):
        config = TiledRescueConfig(cols=2, rows=1, overlap_ratio=0.0)
        frame = _frame()
        detector = _mock_specialist_detector()

        def fake_detect(tile_frame, preset):
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                return _vision_batch([])
            raise RuntimeError("tile boom")

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertEqual(batch.detections, ())

    def test_overlap_duplicate_nms(self):
        config = TiledRescueConfig(cols=3, rows=2, overlap_ratio=0.20)
        frame = _frame()
        detector = _mock_specialist_detector()
        bounds = generate_grid_tile_bounds(1280, 720, 3, 2, 0.20)
        tile_index = 0

        def fake_detect(tile_frame, preset):
            nonlocal tile_index
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                return _vision_batch([])
            x1, y1, _, _ = bounds[tile_index]
            tile_index += 1
            if tile_index <= 2:
                gx, gy, gw, gh = 400.0, 200.0, 50.0, 50.0
                local = (gx - x1, gy - y1, gx - x1 + gw, gy - y1 + gh)
                return _vision_batch([_vision_det("mug", 0.20, bbox=local)])
            return _vision_batch([])

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertEqual(len(batch.detections), 1)


class TestTiledRescueRuntime(unittest.TestCase):
    def tearDown(self):
        for key in (
            "MARC_TILED_RESCUE_R01",
            "MARC_SPECIALIST_RESCUE_I3B",
            "MARC_RELATION_EVIDENCE_GUARD_R01",
            "MARC_TILED_RESCUE_MAX_CALLS",
            "MARC_CAMERA_TOP_K",
        ):
            os.environ.pop(key, None)

    def test_flag_off_never_runs_tiled(self):
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        mug = _det("mug", 0.9, bbox=(100.0, 100.0, 200.0, 200.0))
        detector = _mock_specialist_detector()
        pipeline = _pipeline(
            lightweight=_batch([mug, bench]),
            precise=_batch([mug, bench]),
            specialist_detector=detector,
        )
        pipeline.run("Find the mug on the bench.", client=object())
        detector.detect_local_with_preset.assert_not_called()
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 0)

    def test_flag_on_sufficient_evidence_skips_tiled(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        mug = _det("mug", 0.9, bbox=(100.0, 100.0, 200.0, 200.0))
        detector = _mock_specialist_detector()
        pipeline = _pipeline(
            lightweight=_batch([mug, bench]),
            precise=_batch([mug, bench]),
            specialist_detector=detector,
        )
        pipeline.run("Find the mug on the bench.", client=object())
        detector.detect_local_with_preset.assert_not_called()
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 0)

    def test_target_missing_runs_tiled(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        detector = _mock_specialist_detector()
        detector.detect_local_with_preset.return_value = _vision_batch(
            [_vision_det("mug", 0.20, bbox=(110.0, 110.0, 160.0, 160.0))]
        )
        pipeline = _pipeline(
            lightweight=_batch([_det("mug", 0.9), bench]),
            precise=_batch([bench]),
            specialist_detector=detector,
        )
        result = pipeline.run("Find the mug on the bench.", client=object())
        self.assertEqual(result.target_type, "mug")
        self.assertGreater(detector.detect_local_with_preset.call_count, 0)
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_tiled_rescue)

    def test_target_present_relation_guard_off_skips_tiled(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        mug = _det("mug", 0.9, bbox=(100.0, 100.0, 200.0, 200.0))
        detector = _mock_specialist_detector()
        pipeline = _pipeline(
            lightweight=_batch([mug, bench]),
            precise=_batch([mug, bench]),
            specialist_detector=detector,
        )
        pipeline.run("Find the mug on the bench.", client=object())
        detector.detect_local_with_preset.assert_not_called()
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 0)

    def test_target_present_relation_guard_on_accepted_skips_tiled(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        umbrella = _det("umbrella", 0.5, bbox=(210.0, 80.0, 260.0, 180.0))
        trash = _det("trash can", 0.9, bbox=(100.0, 80.0, 200.0, 180.0))
        detector = _mock_specialist_detector()
        pipeline = _pipeline(
            lightweight=_batch([umbrella, trash]),
            precise=_batch([umbrella, trash]),
            specialist_detector=detector,
        )
        pipeline.run(
            "Find the umbrella beside the trash can.", client=object()
        )
        detector.detect_local_with_preset.assert_not_called()
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 0)

    def test_target_present_relation_guard_on_rejected_runs_tiled(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        mug_mismatch = _det("mug", 0.9, bbox=(400.0, 80.0, 450.0, 180.0))
        trash_det = _det("trash can", 0.85, bbox=trash)
        detector = _mock_specialist_detector()
        detector.detect_local_with_preset.return_value = _vision_batch(
            [_vision_det("mug", 0.20, bbox=(210.0, 80.0, 260.0, 180.0))]
        )
        pipeline = _pipeline(
            lightweight=_batch([mug_mismatch, trash_det]),
            precise=_batch([mug_mismatch, trash_det]),
            specialist_detector=detector,
        )
        result = pipeline.run(
            "Find the mug beside the trash can.", client=object()
        )
        self.assertEqual(result.target_type, "mug")
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 1)

    def test_runtime_order_tiled_after_landmark_evidence(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        os.environ["MARC_RELATION_EVIDENCE_GUARD_R01"] = "1"
        trash = (100.0, 80.0, 200.0, 180.0)
        mug_mismatch = _det("mug", 0.9, bbox=(400.0, 80.0, 450.0, 180.0))
        trash_det = _det("trash can", 0.85, bbox=trash)
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        detector = _mock_specialist_detector()
        detector.detect_local_with_preset.return_value = _vision_batch(
            [_vision_det("mug", 0.20, bbox=(210.0, 80.0, 260.0, 180.0))]
        )
        pipeline = _pipeline(
            lightweight=_batch([mug_mismatch, trash_det, bench]),
            precise=_batch([mug_mismatch, trash_det]),
            specialist_detector=detector,
        )
        call_order: List[str] = []
        original_landmark = pipeline._append_selected_lightweight_landmark
        original_tiled = pipeline._try_tiled_rescue

        def track_landmark(*args, **kwargs):
            call_order.append("landmark_append")
            return original_landmark(*args, **kwargs)

        def track_tiled(*args, **kwargs):
            call_order.append("tiled_rescue")
            return original_tiled(*args, **kwargs)

        pipeline._append_selected_lightweight_landmark = track_landmark  # type: ignore[method-assign]
        pipeline._try_tiled_rescue = track_tiled  # type: ignore[method-assign]
        pipeline.run("Find the mug beside the trash can.", client=object())
        self.assertIn("landmark_append", call_order)
        self.assertIn("tiled_rescue", call_order)
        self.assertLess(
            call_order.index("landmark_append"),
            call_order.index("tiled_rescue"),
        )

    def test_call_budget_enforced(self):
        os.environ["MARC_TILED_RESCUE_R01"] = "1"
        os.environ["MARC_TILED_RESCUE_MAX_CALLS"] = "1"
        os.environ["MARC_CAMERA_TOP_K"] = "2"
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        cam_a, cam_b = "camera_A", "camera_B"
        light_a = _batch([_det("mug", 0.9, camera_id=cam_a), bench])
        light_b = _batch([_det("mug", 0.8, camera_id=cam_b), bench])
        precise_by = {
            cam_a: _batch([bench], camera_id=cam_a),
            cam_b: _batch([bench], camera_id=cam_b),
        }
        detector = _mock_specialist_detector()
        detector.detect_local_with_preset.return_value = _vision_batch([])

        def precise_vision(frame: RGBFrame):
            return precise_by.get(
                frame.camera_id,
                _batch([], camera_id=frame.camera_id),
            )

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam_a, cam_b]),
            frame_provider=lambda _c: [_frame(cam_a), _frame(cam_b)],
            precise_frame_provider=lambda _c, cid: _frame(cid),
            intrinsics_provider=lambda _c, _id: INTRINSICS,
            lightweight_vision=lambda frames: [light_a, light_b],
            precise_vision=precise_vision,
            target_rescue_vision=lambda f: _batch([], camera_id=f.camera_id),
        )
        pipeline._specialist_detector = detector
        with self.assertRaises(ResultBuildError):
            pipeline.run("Find the mug on the bench.", client=object())
        self.assertEqual(pipeline.last_trace.tiled_rescue_calls, 1)

    def test_coordinate_restoration(self):
        config = TiledRescueConfig(cols=2, rows=1, overlap_ratio=0.0)
        frame = _frame()
        detector = _mock_specialist_detector()

        def fake_detect(tile_frame, preset):
            if tile_frame.width == frame.width and tile_frame.height == frame.height:
                return _vision_batch([])
            return _vision_batch(
                [_vision_det("mug", 0.20, bbox=(10.0, 10.0, 20.0, 20.0))]
            )

        detector.detect_local_with_preset.side_effect = fake_detect
        batch = run_tiled_rescue(detector, frame, "mug", config)
        self.assertGreaterEqual(len(batch.detections), 1)
        x1, y1, x2, y2 = batch.detections[0].bbox
        self.assertGreaterEqual(x1, 0.0)
        self.assertLess(x2, frame.width)

    def test_specialist_contract_fields_preserved(self):
        os.environ["MARC_SPECIALIST_RESCUE_I3B"] = "1"
        bench = _det("bench", 0.9, bbox=(300.0, 300.0, 500.0, 450.0))
        specialist = _batch(
            [_det("tumbler", 0.42, bbox=(110.0, 110.0, 150.0, 150.0))]
        )
        pipeline = _pipeline(
            lightweight=_batch([_det("tumbler", 0.9), bench]),
            precise=_batch([bench]),
            specialist_rescue=specialist,
        )
        result = pipeline.run("Find the tumbler on the bench.", client=object())
        self.assertEqual(result.target_type, "tumbler")
        self.assertEqual(pipeline.last_trace.specialist_rescue_calls, 1)
        self.assertTrue(pipeline.last_trace.used_specialist_rescue)


if __name__ == "__main__":
    unittest.main()
