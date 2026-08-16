"""Unit tests for the R02 target-stability diagnostic runner."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.vision_a6000_smoke.capture_r02_cctv_frames import (
    brightness_sample,
    packed_rgb8,
    write_rgb8_png,
)
from tools.vision_a6000_smoke.run_target_stability import (
    ProbeProfile,
    assess_detections,
    deduplicate_detections,
    generate_tiles,
    load_manifest,
    load_profiles,
    render_markdown_report,
    summarize_results,
)
from tools.vision_a6000_smoke.run_lightweight_label_audit import (
    bbox_contains,
    parse_candidate_labels,
    summarize as summarize_lightweight,
)


class FakeROSImage:
    encoding = "rgb8"
    width = 2
    height = 2
    step = 8
    data = bytes([1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 99, 99])


class R02CaptureHelperTests(unittest.TestCase):
    def test_packs_rgb8_rows_without_padding(self):
        self.assertEqual(
            packed_rgb8(FakeROSImage()),
            bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        )

    def test_brightness_sample_handles_empty_and_regular_data(self):
        self.assertEqual(brightness_sample(b""), (0.0, 0))
        self.assertEqual(brightness_sample(bytes([0, 10, 20])), (10.0, 20))

    def test_writes_standard_library_rgb8_png(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            write_rgb8_png(
                path,
                width=2,
                height=1,
                packed=bytes([255, 0, 0, 0, 255, 0]),
            )

            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


class TargetStabilityParsingTests(unittest.TestCase):
    def test_repository_profiles_cover_all_notions_targets(self):
        path = (
            Path(__file__).parents[1]
            / "tools"
            / "vision_a6000_smoke"
            / "target_stability_profiles.json"
        )

        profiles = load_profiles(path)

        self.assertEqual(
            set(profiles), {"tumbler", "mug", "sunblock", "pencilcase"}
        )
        self.assertTrue(
            all(items[0].name == "lightweight-current" for items in profiles.values())
        )
        self.assertTrue(
            all(
                items[0].image_size == 416 and items[0].confidence == 0.10
                for items in profiles.values()
            )
        )
        tiled = [item for item in profiles["tumbler"] if item.strategy == "tiled"]
        self.assertGreaterEqual(len(tiled), 3)
        self.assertTrue(all(item.tile_size == 320 for item in tiled))

    def test_manifest_rejects_image_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "camera_id": "rig_1_a",
                                "image": "../secret.png",
                                "targets": {},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "safe path"):
                load_manifest(path)


class TargetStabilityAssessmentTests(unittest.TestCase):
    def test_lightweight_audit_candidate_label_override(self):
        labels = parse_candidate_labels(
            ["tumbler=black thermos", "tumbler=travel mug"]
        )

        self.assertEqual(labels["tumbler"], ("black thermos", "travel mug"))
        self.assertEqual(labels["sunblock"], ("sunscreen bottle",))

    def test_lightweight_audit_summarizes_positive_and_negative_cameras(self):
        rows = [
            {
                "target_assessments": {
                    "mug": {
                        "present": True,
                        "candidate_survives_at_target": True,
                        "candidate_detections": [{"label": "mug"}],
                        "detections_at_expected_location": [{"label": "mug"}],
                    }
                }
            },
            {
                "target_assessments": {
                    "mug": {
                        "present": False,
                        "candidate_survives_at_target": False,
                        "candidate_detections": [{"label": "mug"}],
                        "detections_at_expected_location": [],
                    }
                }
            },
        ]

        summary = summarize_lightweight(rows)["mug"]

        self.assertTrue(summary["lightweight_candidate_survives"])
        self.assertEqual(summary["labels_at_positive_target"], ["mug"])
        self.assertEqual(summary["false_positive_cameras"], 1)

    def test_lightweight_audit_bbox_contains_expected_pixel(self):
        self.assertTrue(bbox_contains((1, 2, 5, 6), (3, 4)))
        self.assertFalse(bbox_contains((1, 2, 5, 6), (7, 4)))

    def test_tiles_cover_original_edges(self):
        tiles = generate_tiles(1280, 720, tile_size=320, overlap=80)

        self.assertEqual(len(tiles), 15)
        self.assertIn((0, 0, 320, 320), tiles)
        self.assertIn((960, 400, 1280, 720), tiles)

    def test_tiled_detections_are_deduplicated_after_coordinate_restore(self):
        detections = [
            {"label": "tumbler", "confidence": 0.8, "bbox": [10, 10, 30, 30]},
            {"label": "tumbler", "confidence": 0.7, "bbox": [11, 11, 31, 31]},
            {"label": "cup", "confidence": 0.9, "bbox": [11, 11, 31, 31]},
        ]

        deduplicated = deduplicate_detections(detections)

        self.assertEqual(len(deduplicated), 2)
        self.assertEqual(
            [(item["label"], item["confidence"]) for item in deduplicated],
            [("cup", 0.9), ("tumbler", 0.8)],
        )

    def test_matches_expected_pixel_and_counts_extra_detection(self):
        detections = [
            {"confidence": 0.8, "bbox": [10, 10, 20, 20]},
            {"confidence": 0.4, "bbox": [100, 100, 110, 110]},
        ]

        report = assess_detections(
            detections,
            {"present": True, "expected_pixel": [15, 15]},
        )

        self.assertEqual(report["status"], "TARGET_DETECTED")
        self.assertTrue(report["target_match"])
        self.assertEqual(report["matched_detection_index"], 0)
        self.assertEqual(report["false_positive_count"], 1)

    def test_negative_camera_marks_all_candidates_as_false_positive(self):
        report = assess_detections(
            [{"confidence": 0.6, "bbox": [1, 1, 5, 5]}],
            {"present": False},
        )

        self.assertEqual(report["status"], "FALSE_POSITIVE")
        self.assertEqual(report["false_positive_count"], 1)

    def test_present_without_location_is_not_claimed_as_true_positive(self):
        report = assess_detections(
            [{"confidence": 0.6, "bbox": [1, 1, 5, 5]}],
            {"present": True},
        )

        self.assertEqual(report["status"], "PRESENT_UNANNOTATED_WITH_CANDIDATE")
        self.assertIsNone(report["target_match"])

    def test_summary_requires_multiple_cctv_and_negative_check(self):
        profile = ProbeProfile(
            target="tumbler",
            name="lightweight-current",
            phase="baseline",
            prompt="tumbler",
            image_size=416,
            confidence=0.1,
        )
        rows = [
            {
                "target": "tumbler",
                "profile": "lightweight-current",
                "camera_id": "rig_1_a",
                "expectation": {"present": True},
                "target_match": True,
                "candidate_survives": True,
                "matched_detection_index": 0,
                "false_positive_count": 0,
                "detections": [
                    {"label": "tumbler", "confidence": 0.8, "bbox": [1, 2, 3, 4]}
                ],
            },
            {
                "target": "tumbler",
                "profile": "lightweight-current",
                "camera_id": "rig_1_b",
                "expectation": {"present": False},
                "target_match": False,
                "candidate_survives": False,
                "matched_detection_index": None,
                "false_positive_count": 0,
                "detections": [],
            },
        ]

        report = summarize_results(rows, {"tumbler": (profile,)})

        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(
            report["recommendations"]["tumbler"]["status"], "CANDIDATE"
        )
        self.assertTrue(
            report["completion"]["tumbler"]["multiple_cctv_tested"]
        )
        self.assertEqual(
            report["recommendations"]["tumbler"]["matched_positive_confidences"],
            [0.8],
        )
        self.assertEqual(
            report["recommendations"]["tumbler"]["minimum_threshold_margin"],
            0.7,
        )

        markdown = render_markdown_report(
            {
                "tested_sample_count": 2,
                "environment": {"gpu_name": "test-gpu"},
                "results": [
                    {
                        **rows[0],
                        "image": "rig_1_a.ppm",
                        "prompt": "tumbler",
                        "image_size": 416,
                        "confidence_threshold": 0.1,
                        "status": "TARGET_DETECTED",
                        "detections": [
                            {
                                "label": "tumbler",
                                "confidence": 0.8,
                                "bbox": [1, 2, 3, 4],
                            }
                        ],
                        "latency": {"mean_inference_ms": 5.0},
                    }
                ],
                "summary": report,
            }
        )
        self.assertIn("Target별 후보", markdown)
        self.assertIn("tumbler 0.8000", markdown)


if __name__ == "__main__":
    unittest.main()
