"""Unit tests for the YOLOE result adapter; no GPU or weights required."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.vision_detector import (
    DEFAULT_LIGHTWEIGHT_PRESET,
    DEFAULT_PRECISE_PRESET,
    Detection,
    DetectionBatch,
    InferencePreset,
    MUG_RESCUE_PRESET,
    MUG_RESCUE_PRESET_R01,
    ROIRescuePreset,
    RGBFrame,
    RegionSearchConfig,
    SUNBLOCK_ROI_RESCUE_PRESET,
    TiledInferenceConfig,
    VisionDetection,
    VisionDetectionBatch,
    YOLOEVisionDetector,
    landmark_rescue_preset,
    target_rescue_preset,
    target_roi_rescue_preset,
)
from agent.vision_detector.detector import _require_offline_clip_dependency
from agent.vision_detector.tiling import generate_region_search_bounds


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeTextRow:
    """One prompt row sliced from a FakeTextPE, shaped like (D,)."""

    def __init__(self, values):
        self.values = list(values)

    @property
    def shape(self):
        return (len(self.values),)

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return FakeTextRow(self.values)

    def to(self, device):
        return self

    @classmethod
    def stack_rows(cls, rows):
        return FakeTextPE([list(row.values) for row in rows])


class FakeTextPE:
    """Minimal (1, N, D) stand-in for YOLOE get_text_pe output."""

    def __init__(self, rows):
        self.rows = [list(row) for row in rows]

    @classmethod
    def from_prompts(cls, prompts, dim: int = 4):
        rows = []
        for prompt in prompts:
            # Deterministic, prompt-independent "embedding" for reuse tests.
            seed = sum(ord(ch) for ch in prompt) + 17
            rows.append([((seed + offset) % 97) / 97.0 for offset in range(dim)])
        return cls(rows)

    @property
    def shape(self):
        n = len(self.rows)
        d = len(self.rows[0]) if n else 0
        return (1, n, d)

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return FakeTextPE(self.rows)

    def to(self, device):
        return self

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and item[0] == 0:
            return FakeTextRow(self.rows[item[1]])
        raise IndexError(item)

    def __eq__(self, other):
        return isinstance(other, FakeTextPE) and self.rows == other.rows


class FakeBoxes:
    def __init__(self, xyxy=None, confidence=None, classes=None):
        self.xyxy = FakeTensor(xyxy or [[100.0, 120.0, 250.0, 420.0]])
        self.conf = FakeTensor(confidence or [0.91])
        self.cls = FakeTensor(classes or [0])


class FakeResult:
    def __init__(
        self,
        boxes=None,
        orig_shape=(720, 1280),
        names=None,
        bbox_shape=None,
    ):
        self.boxes = boxes
        self.orig_shape = orig_shape
        self.names = names or {0: "person"}
        if bbox_shape is not None:
            self.bbox_shape = bbox_shape


class FakeModel:
    names = {0: "person"}

    def __init__(self, result):
        self.results = list(result) if isinstance(result, (list, tuple)) else [result]
        self.prompts = None
        self.prompt_history = []
        self.embedding_history = []
        self.class_embedding_history = []
        self.predict_arguments = None
        self.predict_history = []

    def get_text_pe(self, prompts):
        self.embedding_history.append(list(prompts))
        return FakeTextPE.from_prompts(prompts)

    def set_classes(self, prompts, embeddings=None):
        self.prompts = prompts
        self.prompt_history.append(prompts)
        self.class_embedding_history.append(embeddings)

    def predict(self, **kwargs):
        self.predict_arguments = kwargs
        self.predict_history.append(kwargs)
        return [self.results.pop(0)]


class YOLOEVisionDetectorTests(unittest.TestCase):
    def _image_file(self, folder: str) -> Path:
        path = Path(folder) / "frame.jpg"
        path.write_bytes(b"stored-image-placeholder")
        return path

    def test_converts_yoloe_result_to_common_format(self):
        model = FakeModel(FakeResult(FakeBoxes()))
        detector = YOLOEVisionDetector(
            prompts=("person",), confidence=0.2, device="cpu", model=model
        )
        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertIsInstance(batch, DetectionBatch)
        self.assertEqual(batch.camera_id, "stored:frame.jpg")
        self.assertEqual((batch.image_width, batch.image_height), (1280, 720))
        self.assertEqual(model.prompts, ["person"])
        self.assertEqual(model.predict_arguments["conf"], 0.2)
        self.assertEqual(
            asdict(batch.detections[0]),
            {
                "label": "person",
                "confidence": 0.91,
                "bbox": (100.0, 120.0, 250.0, 420.0),
                "representative_pixel": None,
                "camera_id": "stored:frame.jpg",
                "near_landmark": None,
                "situation": None,
                "attributes": {},
            },
        )

    def test_returns_empty_common_batch_when_model_finds_nothing(self):
        model = FakeModel(FakeResult(None))
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertEqual(batch.detections, ())

    def test_closed_set_checkpoint_mode_does_not_replace_trained_classes(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(confidence=[0.34]),
                names={0: "tumbler"},
            )
        )
        detector = YOLOEVisionDetector(
            prompts=("tumbler", "pencilcase", "umbrella", "mug", "sunblock"),
            confidence=0.10,
            image_size=1280,
            device="cpu",
            model=model,
            install_prompts=False,
        )

        with tempfile.TemporaryDirectory() as folder:
            batch = detector.detect(self._image_file(folder))

        self.assertEqual(model.prompt_history, [])
        self.assertEqual(model.embedding_history, [])
        self.assertEqual(model.predict_arguments["conf"], 0.10)
        self.assertEqual(model.predict_arguments["imgsz"], 1280)
        self.assertEqual(batch.detections[0].label, "tumbler")
        self.assertFalse(detector.last_timing.prompt_changed)
        self.assertEqual(
            detector.last_timing.embedding_cache_source,
            "checkpoint",
        )

    def test_common_batch_preserves_target_landmark_and_image_metadata(self):
        local_batch = VisionDetectionBatch(
            source_id="camera-01",
            image_width=1920,
            image_height=1080,
            detections=(
                VisionDetection(
                    label="person",
                    confidence=0.91,
                    bbox=(100, 120, 250, 420),
                ),
                VisionDetection(
                    label="bench",
                    confidence=0.83,
                    bbox=(500, 600, 900, 900),
                ),
            ),
        )

        common_batch = local_batch.to_common()

        self.assertEqual(common_batch.camera_id, "camera-01")
        self.assertEqual(
            (common_batch.image_width, common_batch.image_height), (1920, 1080)
        )
        self.assertEqual(
            [(item.label, item.camera_id) for item in common_batch.detections],
            [("person", "camera-01"), ("bench", "camera-01")],
        )
        self.assertTrue(
            all(isinstance(item, Detection) for item in common_batch.detections)
        )
        self.assertEqual(common_batch.detections[0].bbox, (100.0, 120.0, 250.0, 420.0))
        self.assertEqual(common_batch.detections[1].bbox, (500.0, 600.0, 900.0, 900.0))
        self.assertTrue(
            all(
                item.representative_pixel is None
                for item in common_batch.detections
            )
        )

    def test_preserves_missing_representative_pixel_in_local_serialization(self):
        detection = VisionDetection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
        )

        payload = detection.to_dict()

        self.assertIsNone(detection.representative_pixel)
        self.assertIsNone(payload["representative_pixel"])
        self.assertIsNone(VisionDetection.from_dict(payload).representative_pixel)

    def test_adapter_preserves_detection_details_but_not_batch_metadata(self):
        local_detection = VisionDetection(
            label="person",
            confidence=0.91,
            bbox=(100, 120, 250, 420),
            prompt="person near a bus stop",
            mask_rle={"counts": "abc", "size": [720, 1280]},
        )
        local_batch = VisionDetectionBatch(
            source_id="camera-01",
            image_width=1280,
            image_height=720,
            detections=(local_detection,),
            model_name="YOLOE-26N-Seg",
            inference_ms=12.3,
            timestamp_sec=5.0,
        )

        common_batch = local_batch.to_common()
        common_payload = asdict(common_batch)

        self.assertEqual(
            common_batch.detections[0].attributes,
            {
                "prompt": "person near a bus stop",
                "mask_rle": {"counts": "abc", "size": [720, 1280]},
            },
        )
        self.assertIsNone(common_batch.detections[0].representative_pixel)
        self.assertNotIn("model_name", common_payload)
        self.assertNotIn("inference_ms", common_payload)
        self.assertNotIn("timestamp_sec", common_payload)
        self.assertEqual(
            common_payload["detections"][0]["attributes"],
            {
                "prompt": "person near a bus stop",
                "mask_rle": {"counts": "abc", "size": [720, 1280]},
            },
        )

    def test_rejects_invalid_vision_detection(self):
        with self.assertRaises(ValueError):
            VisionDetection(
                label="person",
                confidence=1.1,
                bbox=(0, 0, 10, 10),
            )

    def test_disables_ultralytics_runtime_auto_install(self):
        self.assertEqual(os.environ.get("YOLO_AUTOINSTALL"), "false")

    def test_missing_clip_fails_before_runtime_auto_install(self):
        with patch(
            "agent.vision_detector.detector.import_module",
            side_effect=ModuleNotFoundError("clip is missing"),
        ):
            with self.assertRaisesRegex(RuntimeError, "auto-install is disabled"):
                _require_offline_clip_dependency()

    def test_restores_resized_bbox_to_original_ros_frame(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(xyxy=[[50.0, 60.0, 125.0, 210.0]]),
                orig_shape=(360, 640),
            )
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frame = RGBFrame(
            camera_id="camera-resized",
            width=1280,
            height=720,
            data=bytes(1280 * 720 * 3),
            timestamp_sec=3.25,
        )

        with patch.object(RGBFrame, "to_bgr_ndarray", return_value="fake-array"):
            batch = detector.detect_precise(frame)

        self.assertEqual((batch.image_width, batch.image_height), (1280, 720))
        self.assertEqual(batch.camera_id, "camera-resized")
        self.assertEqual(batch.detections[0].bbox, (100.0, 120.0, 250.0, 420.0))
        self.assertEqual(model.predict_arguments["source"], "fake-array")

    def test_lightweight_and_precise_share_common_output_type(self):
        model = FakeModel(
            [FakeResult(FakeBoxes()), FakeResult(FakeBoxes())]
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            lightweight = detector.detect_lightweight(image)
            precise = detector.detect_precise(image)

        self.assertIsInstance(lightweight, DetectionBatch)
        self.assertIsInstance(precise, DetectionBatch)
        self.assertEqual(
            model.predict_history[0]["conf"],
            DEFAULT_LIGHTWEIGHT_PRESET.confidence,
        )
        self.assertEqual(
            model.predict_history[0]["imgsz"],
            DEFAULT_LIGHTWEIGHT_PRESET.image_size,
        )
        self.assertEqual(
            model.predict_history[1]["conf"], DEFAULT_PRECISE_PRESET.confidence
        )
        self.assertEqual(
            model.predict_history[1]["imgsz"], DEFAULT_PRECISE_PRESET.image_size
        )

    def test_presets_can_separate_prompts_and_execution_settings(self):
        model = FakeModel(
            [FakeResult(FakeBoxes()), FakeResult(FakeBoxes())]
        )
        detector = YOLOEVisionDetector(
            model=model,
            lightweight_preset=InferencePreset(
                "lightweight", ("person",), 0.05, 320
            ),
            precise_preset=InferencePreset(
                "precise", ("person", "bench"), 0.25, 960
            ),
        )
        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_lightweight(image)
            detector.detect_precise(image)

        self.assertEqual(model.prompt_history, [["person"], ["person", "bench"]])
        self.assertEqual(
            [(call["conf"], call["imgsz"]) for call in model.predict_history],
            [(0.05, 320), (0.25, 960)],
        )

    def test_prompt_embeddings_are_cached_across_preset_switches(self):
        model = FakeModel([FakeResult(), FakeResult(), FakeResult(), FakeResult()])
        detector = YOLOEVisionDetector(model=model)
        first = InferencePreset("first", ("picnic table",), 0.15, 1280)
        second = InferencePreset(
            "second",
            ("white sunscreen bottle",),
            0.10,
            1600,
        )

        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_local_with_preset(image, first)
            detector.detect_local_with_preset(image, second)
            detector.detect_local_with_preset(image, first)

            cached_timing = detector.last_timing
            detector.detect_local_with_preset(image, first)
            unchanged_timing = detector.last_timing

        self.assertEqual(
            model.embedding_history,
            [["picnic table"], ["white sunscreen bottle"]],
        )
        self.assertEqual(
            model.prompt_history,
            [
                ["picnic table"],
                ["white sunscreen bottle"],
                ["picnic table"],
            ],
        )
        self.assertTrue(all(model.class_embedding_history))
        self.assertTrue(cached_timing.prompt_changed)
        self.assertTrue(cached_timing.embedding_cache_hit)
        self.assertEqual(cached_timing.embedding_cache_source, "tuple")
        self.assertEqual(cached_timing.embedding_ms, 0.0)
        self.assertGreaterEqual(cached_timing.set_classes_ms, 0.0)
        self.assertGreaterEqual(cached_timing.predict_ms, 0.0)
        self.assertFalse(unchanged_timing.prompt_changed)
        self.assertIsNone(unchanged_timing.embedding_cache_hit)
        self.assertIsNone(unchanged_timing.embedding_cache_source)
        self.assertEqual(unchanged_timing.set_classes_ms, 0.0)

    def test_prompt_embedding_subset_reuse_avoids_get_text_pe(self):
        model = FakeModel(
            [FakeResult() for _ in range(5)]
        )
        detector = YOLOEVisionDetector(model=model)
        multi = InferencePreset(
            "multi",
            ("taxi", "trash can", "vending machine"),
            0.15,
            640,
        )
        singles = [
            InferencePreset("taxi", ("taxi",), 0.15, 1280),
            InferencePreset("trash", ("trash can",), 0.15, 1280),
            InferencePreset("vending", ("vending machine",), 0.15, 1280),
        ]

        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_local_with_preset(image, multi)
            timings = []
            for preset in singles:
                detector.detect_local_with_preset(image, preset)
                timings.append(detector.last_timing)

        self.assertEqual(model.embedding_history, [list(multi.prompts)])
        self.assertEqual(
            [timing.embedding_cache_source for timing in timings],
            ["prompt_reuse", "prompt_reuse", "prompt_reuse"],
        )
        self.assertTrue(all(timing.embedding_cache_hit for timing in timings))
        self.assertTrue(all(timing.embedding_ms == 0.0 for timing in timings))
        self.assertEqual(
            model.class_embedding_history[1],
            FakeTextPE.from_prompts(("taxi",)),
        )
        self.assertEqual(
            model.class_embedding_history[2],
            FakeTextPE.from_prompts(("trash can",)),
        )
        self.assertEqual(
            model.class_embedding_history[3],
            FakeTextPE.from_prompts(("vending machine",)),
        )

    def test_prompt_embedding_reuse_preserves_request_order(self):
        model = FakeModel([FakeResult(), FakeResult(), FakeResult()])
        detector = YOLOEVisionDetector(model=model)
        first = InferencePreset(
            "first", ("taxi", "trash can"), 0.15, 640
        )
        reordered = InferencePreset(
            "reordered", ("trash can", "taxi"), 0.15, 640
        )

        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_local_with_preset(image, first)
            detector.detect_local_with_preset(image, reordered)

        self.assertEqual(model.embedding_history, [list(first.prompts)])
        self.assertEqual(
            detector.last_timing.embedding_cache_source, "prompt_reuse"
        )
        self.assertEqual(
            model.class_embedding_history[-1],
            FakeTextPE.from_prompts(("trash can", "taxi")),
        )
        self.assertEqual(model.prompt_history[-1], ["trash can", "taxi"])

    def test_prompt_embedding_mixed_miss_does_not_partial_compose(self):
        model = FakeModel([FakeResult(), FakeResult()])
        detector = YOLOEVisionDetector(model=model)
        known = InferencePreset("known", ("taxi", "trash can"), 0.15, 640)
        mixed = InferencePreset(
            "mixed", ("taxi", "brand new prompt"), 0.15, 640
        )

        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_local_with_preset(image, known)
            detector.detect_local_with_preset(image, mixed)

        self.assertEqual(
            model.embedding_history,
            [list(known.prompts), list(mixed.prompts)],
        )
        self.assertEqual(detector.last_timing.embedding_cache_source, "miss")
        self.assertFalse(detector.last_timing.embedding_cache_hit)
        self.assertEqual(
            model.class_embedding_history[-1],
            FakeTextPE.from_prompts(mixed.prompts),
        )

    def test_prompt_embedding_duplicate_prompts_reuse(self):
        model = FakeModel([FakeResult(), FakeResult()])
        detector = YOLOEVisionDetector(model=model)
        multi = InferencePreset("multi", ("taxi", "bench"), 0.15, 640)
        dup = InferencePreset("dup", ("taxi", "taxi"), 0.15, 640)

        with tempfile.TemporaryDirectory() as folder:
            image = self._image_file(folder)
            detector.detect_local_with_preset(image, multi)
            detector.detect_local_with_preset(image, dup)

        self.assertEqual(model.embedding_history, [list(multi.prompts)])
        self.assertEqual(detector.last_timing.embedding_cache_source, "prompt_reuse")
        self.assertEqual(
            model.class_embedding_history[-1],
            FakeTextPE.from_prompts(("taxi", "taxi")),
        )
        self.assertEqual(model.prompt_history[-1], ["taxi", "taxi"])

    def test_mug_rescue_uses_explicit_preset_and_common_contract(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[695.0, 181.0, 714.0, 200.0]],
                    confidence=[0.32],
                ),
                names={0: "red mug"},
            )
        )
        detector = YOLOEVisionDetector(model=model)

        with tempfile.TemporaryDirectory() as folder:
            local = detector.detect_local_with_preset(
                self._image_file(folder),
                MUG_RESCUE_PRESET,
                source_id="rig_1_a",
            )

        common = local.to_common()
        self.assertEqual(MUG_RESCUE_PRESET.prompts, ("red mug",))
        self.assertEqual(MUG_RESCUE_PRESET.image_size, 1280)
        self.assertEqual(MUG_RESCUE_PRESET.confidence, 0.25)
        self.assertEqual(model.predict_arguments["imgsz"], 1280)
        self.assertEqual(model.predict_arguments["conf"], 0.25)
        self.assertEqual(common.camera_id, "rig_1_a")
        self.assertEqual(common.detections[0].camera_id, "rig_1_a")
        self.assertEqual(common.detections[0].label, "mug")
        self.assertEqual(common.detections[0].confidence, 0.32)
        self.assertEqual(
            common.detections[0].bbox,
            (695.0, 181.0, 714.0, 200.0),
        )
        self.assertEqual(
            common.detections[0].attributes,
            {"prompt": "red mug"},
        )
        self.assertEqual(
            (DEFAULT_LIGHTWEIGHT_PRESET.image_size,
             DEFAULT_LIGHTWEIGHT_PRESET.confidence),
            (416, 0.10),
        )

    def test_landmark_rescue_preset_normalizes_landmark_prompt(self):
        preset = landmark_rescue_preset("picnic_table")
        self.assertEqual(preset.prompts, ("picnic table",))
        self.assertEqual(preset.image_size, 1280)
        self.assertEqual(preset.confidence, 0.15)
        self.assertEqual(preset.name, "landmark-rescue-picnic-table")

        bench = landmark_rescue_preset("bench")
        self.assertEqual(bench.prompts, ("bench",))
        self.assertEqual(bench.name, "landmark-rescue-bench")

    def test_target_rescue_preset_reuses_mug_and_builds_generic(self):
        mug = target_rescue_preset("mug")
        self.assertIs(mug, MUG_RESCUE_PRESET)

        tumbler = target_rescue_preset("tumbler")
        self.assertEqual(tumbler.prompts, ("tumbler",))
        self.assertEqual(tumbler.image_size, 1280)
        self.assertEqual(tumbler.confidence, 0.25)
        self.assertEqual(tumbler.name, "target-rescue-tumbler")

    def test_mug_rescue_r01_env_off_keeps_baseline_preset(self):
        with patch.dict(os.environ, {"MARC_MUG_RESCUE_R01": ""}, clear=False):
            os.environ.pop("MARC_MUG_RESCUE_R01", None)
            mug = target_rescue_preset("mug")
        self.assertIs(mug, MUG_RESCUE_PRESET)
        self.assertEqual(mug.prompts, ("red mug",))
        self.assertEqual(mug.confidence, 0.25)
        self.assertEqual(mug.image_size, 1280)

    def test_mug_rescue_r01_env_on_uses_small_red_mug_preset(self):
        with patch.dict(os.environ, {"MARC_MUG_RESCUE_R01": "1"}, clear=False):
            mug = target_rescue_preset("mug")
            tumbler = target_rescue_preset("tumbler")
            sunblock = target_roi_rescue_preset("sunblock")
        self.assertIs(mug, MUG_RESCUE_PRESET_R01)
        self.assertEqual(mug.prompts, ("small red mug",))
        self.assertEqual(mug.confidence, 0.20)
        self.assertEqual(mug.image_size, 1280)
        self.assertEqual(mug.canonical_label("small red mug"), "mug")
        self.assertEqual(
            (DEFAULT_LIGHTWEIGHT_PRESET.image_size,
             DEFAULT_LIGHTWEIGHT_PRESET.confidence),
            (416, 0.10),
        )
        self.assertEqual(
            (DEFAULT_PRECISE_PRESET.image_size,
             DEFAULT_PRECISE_PRESET.confidence),
            (640, 0.15),
        )
        self.assertEqual(tumbler.prompts, ("tumbler",))
        self.assertEqual(tumbler.confidence, 0.25)
        self.assertEqual(tumbler.image_size, 1280)
        self.assertIs(sunblock, SUNBLOCK_ROI_RESCUE_PRESET)

    def test_mug_rescue_r01_maps_small_red_mug_to_canonical_mug(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[695.0, 181.0, 714.0, 200.0]],
                    confidence=[0.24],
                ),
                names={0: "small red mug"},
            )
        )
        detector = YOLOEVisionDetector(model=model)

        with tempfile.TemporaryDirectory() as folder:
            local = detector.detect_local_with_preset(
                self._image_file(folder),
                MUG_RESCUE_PRESET_R01,
                source_id="cam_01",
            )

        common = local.to_common()
        self.assertEqual(model.predict_arguments["imgsz"], 1280)
        self.assertEqual(model.predict_arguments["conf"], 0.20)
        self.assertEqual(common.detections[0].label, "mug")
        self.assertEqual(common.detections[0].confidence, 0.24)
        self.assertEqual(
            common.detections[0].attributes,
            {"prompt": "small red mug"},
        )

    def test_target_roi_rescue_preset_exposes_validated_sunblock_contract(self):
        config = target_roi_rescue_preset("sunblock")
        self.assertIs(config, SUNBLOCK_ROI_RESCUE_PRESET)
        self.assertIs(
            target_roi_rescue_preset("sunscreen_bottle"),
            SUNBLOCK_ROI_RESCUE_PRESET,
        )

        preset = config.inference_preset
        self.assertEqual(preset.name, "sunblock-roi-rescue")
        self.assertEqual(
            preset.prompts,
            ("white sunscreen bottle", "green drink bottle"),
        )
        self.assertEqual(preset.image_size, 1600)
        self.assertEqual(preset.confidence, 0.10)
        self.assertEqual(
            preset.label_aliases,
            (("white sunscreen bottle", "sunblock"),),
        )
        self.assertEqual(
            preset.canonical_label("white sunscreen bottle"),
            "sunblock",
        )
        self.assertEqual(
            preset.canonical_label("green drink bottle"),
            "green drink bottle",
        )
        self.assertEqual(config.padding_ratio, 0.10)

    def test_target_roi_rescue_preset_skips_unvalidated_targets(self):
        self.assertIsNone(target_roi_rescue_preset("tumbler"))
        with self.assertRaisesRegex(ValueError, "target must not be empty"):
            target_roi_rescue_preset("  ")
        with self.assertRaisesRegex(ValueError, "padding_ratio"):
            ROIRescuePreset(MUG_RESCUE_PRESET, -0.1)

    def test_visual_prompt_alias_preserves_canonical_common_label(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(),
                names={0: "black thermos"},
            )
        )
        detector = YOLOEVisionDetector(model=model)
        preset = InferencePreset(
            "tumbler-small-object",
            ("black thermos",),
            0.01,
            960,
            label_aliases=(("black thermos", "tumbler"),),
        )

        with tempfile.TemporaryDirectory() as folder:
            local = detector.detect_local_with_preset(
                self._image_file(folder),
                preset,
                source_id="rig_7_a",
            )

        common = local.to_common()
        self.assertEqual(common.detections[0].label, "tumbler")
        self.assertEqual(
            common.detections[0].attributes,
            {"prompt": "black thermos"},
        )

    def test_preset_rejects_alias_source_missing_from_prompts(self):
        with self.assertRaisesRegex(ValueError, "must exist in prompts"):
            InferencePreset(
                "invalid-alias",
                ("tumbler",),
                0.1,
                640,
                label_aliases=(("black thermos", "tumbler"),),
            )

    def test_tiled_precise_restores_original_coordinates_and_deduplicates(self):
        model = FakeModel(
            [
                FakeResult(
                    FakeBoxes(
                        xyxy=[[1.0, 0.0, 2.0, 2.0]],
                        confidence=[0.8],
                    ),
                    orig_shape=(2, 2),
                ),
                FakeResult(
                    FakeBoxes(
                        xyxy=[[0.0, 0.0, 1.0, 2.0]],
                        confidence=[0.7],
                    ),
                    orig_shape=(2, 2),
                ),
            ]
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frame = RGBFrame(
            camera_id="rig-selected",
            width=3,
            height=2,
            data=bytes(3 * 2 * 3),
            timestamp_sec=4.5,
        )

        batch = detector.detect_precise_tiled(
            frame,
            preset=InferencePreset("small-object", ("person",), 0.01, 960),
            config=TiledInferenceConfig(tile_size=2, overlap=1, nms_iou=0.5),
        )

        self.assertEqual(batch.camera_id, "rig-selected")
        self.assertEqual((batch.image_width, batch.image_height), (3, 2))
        self.assertEqual(len(batch.detections), 1)
        self.assertEqual(batch.detections[0].confidence, 0.8)
        self.assertEqual(batch.detections[0].bbox, (1.0, 0.0, 2.0, 2.0))
        self.assertEqual(len(model.predict_history), 2)
        self.assertTrue(
            all(call["source"].shape == (2, 2, 3) for call in model.predict_history)
        )

    def test_selected_camera_tiled_precise_preserves_alias_and_common_contract(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[0.0, 0.0, 1.0, 1.0]],
                    confidence=[0.25],
                ),
                orig_shape=(2, 2),
                names={0: "black thermos"},
            )
        )
        detector = YOLOEVisionDetector(model=model)
        frame = RGBFrame(
            camera_id="rig-selected",
            width=2,
            height=2,
            data=bytes(2 * 2 * 3),
        )
        preset = InferencePreset(
            "selected-camera-tumbler",
            ("black thermos",),
            0.01,
            960,
            label_aliases=(("black thermos", "tumbler"),),
        )

        batch = detector.detect_precise_tiled(
            frame,
            preset=preset,
            config=TiledInferenceConfig(tile_size=2, overlap=0),
        )

        self.assertIsInstance(batch, DetectionBatch)
        self.assertEqual(batch.camera_id, "rig-selected")
        self.assertEqual((batch.image_width, batch.image_height), (2, 2))
        self.assertEqual(batch.detections[0].camera_id, "rig-selected")
        self.assertEqual(batch.detections[0].label, "tumbler")
        self.assertEqual(batch.detections[0].bbox, (0.0, 0.0, 1.0, 1.0))
        self.assertEqual(
            batch.detections[0].attributes,
            {"prompt": "black thermos"},
        )

    def test_region_detection_restores_original_coordinates_and_metadata(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[1.0, 2.0, 4.0, 5.0]],
                    confidence=[0.42],
                ),
                orig_shape=(6, 6),
                names={0: "outdoor picnic table"},
            )
        )
        detector = YOLOEVisionDetector(model=model)
        frame = RGBFrame(
            camera_id="rig_3_b",
            width=10,
            height=8,
            data=bytes(10 * 8 * 3),
            timestamp_sec=12.5,
        )
        preset = InferencePreset(
            "picnic-table-region-test",
            ("outdoor picnic table",),
            0.15,
            1280,
            label_aliases=(("outdoor picnic table", "picnic table"),),
        )

        batch = detector.detect_region(
            frame,
            roi_bbox=(2.0, 1.0, 6.0, 5.0),
            preset=preset,
            padding_ratio=0.25,
        )

        self.assertIsInstance(batch, DetectionBatch)
        self.assertEqual(batch.camera_id, "rig_3_b")
        self.assertEqual((batch.image_width, batch.image_height), (10, 8))
        self.assertEqual(len(batch.detections), 1)
        detection = batch.detections[0]
        self.assertEqual(detection.camera_id, "rig_3_b")
        self.assertEqual(detection.label, "picnic table")
        self.assertEqual(detection.bbox, (2.0, 2.0, 5.0, 5.0))
        self.assertEqual(
            detection.attributes,
            {"prompt": "outdoor picnic table"},
        )
        self.assertEqual(model.predict_arguments["source"].shape, (6, 6, 3))
        self.assertEqual(model.predict_arguments["imgsz"], 1280)
        self.assertEqual(model.predict_arguments["conf"], 0.15)

    def test_region_detection_clamps_crop_and_result_to_original_frame(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[[-2.0, -1.0, 20.0, 20.0]],
                    confidence=[0.5],
                ),
                orig_shape=(3, 5),
            )
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frame = RGBFrame(
            camera_id="rig-edge",
            width=10,
            height=8,
            data=bytes(10 * 8 * 3),
        )

        batch = detector.detect_region(
            frame,
            roi_bbox=(0.0, 0.0, 3.0, 2.0),
            preset=InferencePreset("person-region", ("person",), 0.1, 640),
            padding_ratio=0.5,
        )

        self.assertEqual(model.predict_arguments["source"].shape, (3, 5, 3))
        self.assertEqual(batch.detections[0].bbox, (0.0, 0.0, 5.0, 3.0))

    def test_region_detection_deduplicates_canonical_alias_results(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    xyxy=[
                        [1.0, 1.0, 4.0, 4.0],
                        [1.0, 1.0, 4.0, 4.0],
                    ],
                    confidence=[0.8, 0.7],
                    classes=[0, 1],
                ),
                orig_shape=(6, 6),
                names={0: "picnic table", 1: "outdoor picnic table"},
            )
        )
        detector = YOLOEVisionDetector(model=model)
        frame = RGBFrame(
            camera_id="rig-dedup",
            width=8,
            height=8,
            data=bytes(8 * 8 * 3),
        )
        preset = InferencePreset(
            "picnic-table-region-dedup",
            ("picnic table", "outdoor picnic table"),
            0.1,
            640,
            label_aliases=(("outdoor picnic table", "picnic table"),),
        )

        batch = detector.detect_region(
            frame,
            roi_bbox=(1.0, 1.0, 7.0, 7.0),
            preset=preset,
            padding_ratio=0.0,
        )

        self.assertEqual(len(batch.detections), 1)
        self.assertEqual(batch.detections[0].label, "picnic table")
        self.assertEqual(batch.detections[0].confidence, 0.8)
        self.assertEqual(batch.detections[0].bbox, (2.0, 2.0, 5.0, 5.0))

    def test_region_detection_rejects_invalid_roi(self):
        detector = YOLOEVisionDetector(model=FakeModel(FakeResult(None)))
        frame = RGBFrame(
            camera_id="rig-invalid",
            width=10,
            height=8,
            data=bytes(10 * 8 * 3),
        )
        preset = InferencePreset("person-region", ("person",), 0.1, 640)

        invalid_cases = (
            ((1.0, 1.0, 1.0, 3.0), 0.25),
            ((20.0, 20.0, 30.0, 30.0), 0.25),
            ((1.0, 1.0, 3.0), 0.25),
            ((1.0, 1.0, 3.0, 3.0), -0.1),
            ((1.0, 1.0, 3.0, 3.0), None),
        )
        for roi_bbox, padding_ratio in invalid_cases:
            with self.subTest(roi_bbox=roi_bbox, padding_ratio=padding_ratio):
                with self.assertRaises(ValueError):
                    detector.detect_region(
                        frame,
                        roi_bbox=roi_bbox,
                        preset=preset,
                        padding_ratio=padding_ratio,
                    )

        with self.assertRaises(TypeError):
            detector.detect_region(  # type: ignore[arg-type]
                "not-a-frame",
                roi_bbox=(1.0, 1.0, 3.0, 3.0),
                preset=preset,
            )

    def test_region_search_restores_coordinates_deduplicates_and_keeps_metadata(self):
        model = FakeModel(
            [
                FakeResult(
                    FakeBoxes(
                        xyxy=[[3.0, 1.0, 4.0, 3.0]],
                        confidence=[0.8],
                    ),
                    orig_shape=(4, 4),
                ),
                FakeResult(
                    FakeBoxes(
                        xyxy=[[1.0, 1.0, 2.0, 3.0]],
                        confidence=[0.7],
                    ),
                    orig_shape=(4, 4),
                ),
            ]
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frame = RGBFrame(
            camera_id="rig-search",
            width=8,
            height=6,
            data=bytes(8 * 6 * 3),
            timestamp_sec=8.5,
        )

        batch = detector.detect_region_search(
            frame,
            search_bbox=(1.0, 1.0, 7.0, 5.0),
            preset=InferencePreset("person-search", ("person",), 0.1, 640),
            config=RegionSearchConfig(
                window_sizes=(4,),
                overlap_ratio=0.5,
                padding_ratio=0.0,
                nms_iou=0.5,
            ),
        )

        self.assertIsInstance(batch, DetectionBatch)
        self.assertEqual(batch.camera_id, "rig-search")
        self.assertEqual((batch.image_width, batch.image_height), (8, 6))
        self.assertEqual(len(batch.detections), 1)
        self.assertEqual(batch.detections[0].confidence, 0.8)
        self.assertEqual(batch.detections[0].bbox, (4.0, 2.0, 5.0, 4.0))
        self.assertEqual(len(model.predict_history), 2)
        self.assertTrue(
            all(call["source"].shape == (4, 4, 3) for call in model.predict_history)
        )

    def test_region_search_checks_window_budget_before_inference(self):
        model = FakeModel(FakeResult(None))
        detector = YOLOEVisionDetector(model=model)
        frame = RGBFrame(
            camera_id="rig-budget",
            width=10,
            height=10,
            data=bytes(10 * 10 * 3),
        )

        with self.assertRaisesRegex(ValueError, "exceeding max_windows=15"):
            detector.detect_region_search(
                frame,
                search_bbox=(0.0, 0.0, 10.0, 10.0),
                preset=InferencePreset("person-search", ("person",), 0.1, 640),
                config=RegionSearchConfig(
                    window_sizes=(4,),
                    overlap_ratio=0.5,
                    padding_ratio=0.0,
                    max_windows=15,
                ),
            )

        self.assertEqual(model.predict_history, [])

    def test_region_search_config_rejects_invalid_values(self):
        invalid_configs = (
            {"window_sizes": ()},
            {"window_sizes": (160, 160)},
            {"window_sizes": (0,)},
            {"overlap_ratio": 1.0},
            {"padding_ratio": -0.1},
            {"nms_iou": 1.1},
            {"max_windows": 0},
        )
        for values in invalid_configs:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    RegionSearchConfig(**values)

    def test_region_search_generates_multiple_scales_in_original_coordinates(self):
        bounds = generate_region_search_bounds(
            (2, 3, 8, 7),
            RegionSearchConfig(
                window_sizes=(4, 6),
                overlap_ratio=0.5,
                padding_ratio=0.0,
            ),
        )

        self.assertEqual(
            bounds,
            (
                (2, 3, 6, 7),
                (4, 3, 8, 7),
                (2, 3, 8, 7),
            ),
        )

    def test_multi_camera_results_remain_separate(self):
        model = FakeModel(
            [
                FakeResult(FakeBoxes(), orig_shape=(2, 2)),
                FakeResult(None, orig_shape=(2, 2)),
                FakeResult(
                    FakeBoxes(xyxy=[[0.0, 0.0, 1.0, 1.0]]),
                    orig_shape=(2, 2),
                ),
            ]
        )
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frames = tuple(
            RGBFrame(
                camera_id=f"camera-{index}",
                width=2,
                height=2,
                data=bytes(12),
            )
            for index in ("a", "b", "c")
        )

        with patch.object(
            RGBFrame,
            "to_bgr_ndarray",
            autospec=True,
            side_effect=lambda frame: f"array:{frame.camera_id}",
        ):
            batches = detector.detect_many(frames, mode="lightweight")

        self.assertIsInstance(batches, tuple)
        self.assertEqual(
            [batch.camera_id for batch in batches],
            ["camera-a", "camera-b", "camera-c"],
        )
        self.assertEqual([len(batch.detections) for batch in batches], [1, 0, 1])
        self.assertEqual(
            [item["source"] for item in model.predict_history],
            ["array:camera-a", "array:camera-b", "array:camera-c"],
        )
        for batch in batches:
            self.assertTrue(
                all(
                    detection.camera_id == batch.camera_id
                    for detection in batch.detections
                )
            )

    def test_multi_camera_rejects_duplicate_camera_ids(self):
        model = FakeModel(FakeResult(None, orig_shape=(1, 1)))
        detector = YOLOEVisionDetector(prompts=("person",), model=model)
        frames = (
            RGBFrame("camera-a", 1, 1, bytes(3)),
            RGBFrame("camera-a", 1, 1, bytes(3)),
        )

        with self.assertRaises(ValueError):
            detector.detect_many(frames)


if __name__ == "__main__":
    unittest.main()
