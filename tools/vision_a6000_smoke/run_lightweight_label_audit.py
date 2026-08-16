"""Audit the exact multi-prompt Lightweight preset on annotated R02 frames."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


DEFAULT_CANDIDATE_LABELS = {
    "tumbler": ("tumbler",),
    "mug": ("mug",),
    "sunblock": ("sunscreen bottle",),
    "pencilcase": ("pencil case",),
}


def bbox_contains(bbox: Sequence[float], point: Sequence[float]) -> bool:
    x1, y1, x2, y2 = bbox
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2


def parse_candidate_labels(values: Sequence[str]) -> dict[str, tuple[str, ...]]:
    parsed: dict[str, list[str]] = defaultdict(list)
    for value in values:
        if "=" not in value:
            raise ValueError("candidate labels must use target=label syntax")
        target, label = (item.strip().lower() for item in value.split("=", 1))
        if not target or not label:
            raise ValueError("candidate target and label must not be empty")
        parsed[target].append(label)
    result = dict(DEFAULT_CANDIDATE_LABELS)
    result.update({target: tuple(labels) for target, labels in parsed.items()})
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit exact default Lightweight labels on R02 frames"
    )
    parser.add_argument("--repo", type=Path, default=Path("/workspace"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidate-label",
        action="append",
        default=[],
        help="Override accepted labels with target=label; may be repeated",
    )
    return parser.parse_args()


def _detection_payload(detection: Any) -> dict[str, Any]:
    return {
        "label": detection.label,
        "confidence": detection.confidence,
        "bbox": list(detection.bbox),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    targets = sorted(
        {target for row in rows for target in row["target_assessments"]}
    )
    summaries: dict[str, Any] = {}
    for target in targets:
        assessments = [row["target_assessments"][target] for row in rows if target in row["target_assessments"]]
        positives = [item for item in assessments if item["present"]]
        negatives = [item for item in assessments if not item["present"]]
        summaries[target] = {
            "tested_camera_count": len(assessments),
            "positive_samples": len(positives),
            "matched_positive_samples": sum(
                item["candidate_survives_at_target"] for item in positives
            ),
            "lightweight_candidate_survives": (
                None
                if not positives
                else any(item["candidate_survives_at_target"] for item in positives)
            ),
            "labels_at_positive_target": sorted(
                {
                    detection["label"]
                    for item in positives
                    for detection in item["detections_at_expected_location"]
                }
            ),
            "negative_samples": len(negatives),
            "false_positive_cameras": sum(
                bool(item["candidate_detections"]) for item in negatives
            ),
            "false_positive_detections": sum(
                len(item["candidate_detections"]) for item in negatives
            ),
        }
    return summaries


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))

    from agent.vision_detector import (
        DEFAULT_LIGHTWEIGHT_PRESET,
        YOLOEVisionDetector,
    )
    from tools.vision_a6000_smoke.run_target_stability import load_manifest

    input_root = args.input_root.resolve()
    samples = load_manifest(args.manifest.resolve())
    candidate_labels = parse_candidate_labels(args.candidate_label)
    detector = YOLOEVisionDetector(
        model_path=args.model.resolve(),
        device=args.device,
    )
    rows: list[dict[str, Any]] = []

    for sample in samples:
        image = (input_root / sample["image"]).resolve()
        try:
            image.relative_to(input_root)
        except ValueError as exc:
            raise ValueError("sample image escapes input root") from exc
        local_batch = detector.detect_local_with_preset(
            image,
            DEFAULT_LIGHTWEIGHT_PRESET,
            source_id=sample["camera_id"],
        )
        all_detections = [
            _detection_payload(detection)
            for detection in local_batch.detections
        ]
        assessments: dict[str, Any] = {}
        for target, expectation in sample["targets"].items():
            accepted = candidate_labels.get(target, (target,))
            candidates = [
                detection
                for detection in all_detections
                if detection["label"].lower() in accepted
            ]
            expected_pixel = expectation.get("expected_pixel")
            at_location = (
                []
                if expected_pixel is None
                else [
                    detection
                    for detection in all_detections
                    if bbox_contains(detection["bbox"], expected_pixel)
                ]
            )
            accepted_at_location = [
                detection
                for detection in at_location
                if detection["label"].lower() in accepted
            ]
            assessments[target] = {
                "present": expectation["present"],
                "expected_pixel": expected_pixel,
                "accepted_candidate_labels": list(accepted),
                "candidate_survives_at_target": (
                    bool(accepted_at_location)
                    if expectation["present"] and expected_pixel is not None
                    else False
                ),
                "candidate_detections": candidates,
                "detections_at_expected_location": at_location,
            }
        rows.append(
            {
                "sample_id": sample["sample_id"],
                "scenario": sample["scenario"],
                "camera_id": sample["camera_id"],
                "image": sample["image"],
                "inference_ms": local_batch.inference_ms,
                "detection_batch": asdict(local_batch.to_common()),
                "target_assessments": assessments,
            }
        )

    payload = {
        "mode": "default-multi-prompt-lightweight-audit",
        "preset": {
            "prompts": list(DEFAULT_LIGHTWEIGHT_PRESET.prompts),
            "image_size": DEFAULT_LIGHTWEIGHT_PRESET.image_size,
            "confidence": DEFAULT_LIGHTWEIGHT_PRESET.confidence,
        },
        "candidate_labels": {
            target: list(labels) for target, labels in candidate_labels.items()
        },
        "results": rows,
        "summary": summarize(rows),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
