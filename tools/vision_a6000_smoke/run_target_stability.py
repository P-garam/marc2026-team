"""Probe small Stage 1 targets across annotated R02 CCTV frames.

The runner intentionally lives outside the runtime pipeline.  It reuses the
existing Vision detector and common ``DetectionBatch`` conversion without
changing Parser, Selector, schemas, or the default Vision presets.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_REPO_PATH = Path(os.environ.get("VISION_WORKSPACE_PATH", "/workspace"))
DEFAULT_MODEL_PATH = Path(
    os.environ.get("VISION_MODEL_PATH", "/models/yoloe-26n-seg.pt")
)
DEFAULT_INPUT_ROOT = Path(os.environ.get("VISION_INPUT_ROOT", "/input"))
DEFAULT_MANIFEST_PATH = Path(
    os.environ.get(
        "VISION_TARGET_MANIFEST",
        "/input/target_stability_manifest.json",
    )
)
DEFAULT_PROFILES_PATH = Path(
    os.environ.get(
        "VISION_TARGET_PROFILES",
        str(Path(__file__).with_name("target_stability_profiles.json")),
    )
)
DEFAULT_OUTPUT_PATH = Path(
    os.environ.get(
        "VISION_TARGET_OUTPUT",
        "/output/a6000_stage1_target_stability.json",
    )
)


@dataclass(frozen=True)
class ProbeProfile:
    target: str
    name: str
    phase: str
    prompt: str
    image_size: int
    confidence: float
    strategy: str = "full-frame"
    tile_size: int | None = None
    tile_overlap: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        for field_name in ("target", "name", "phase", "prompt"):
            value = str(getattr(self, field_name)).strip()
            if not value:
                raise ValueError(f"profile {field_name} must not be empty")
            object.__setattr__(self, field_name, value)
        if int(self.image_size) <= 0:
            raise ValueError("profile image_size must be positive")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("profile confidence must be from 0 to 1")
        object.__setattr__(self, "image_size", int(self.image_size))
        object.__setattr__(self, "confidence", float(self.confidence))
        strategy = str(self.strategy).strip()
        if strategy not in {"full-frame", "tiled"}:
            raise ValueError("profile strategy must be full-frame or tiled")
        object.__setattr__(self, "strategy", strategy)
        if strategy == "tiled":
            if self.tile_size is None or int(self.tile_size) <= 0:
                raise ValueError("tiled profile requires a positive tile_size")
            tile_size = int(self.tile_size)
            tile_overlap = int(self.tile_overlap)
            if not 0 <= tile_overlap < tile_size:
                raise ValueError("tile_overlap must satisfy 0 <= overlap < tile_size")
            object.__setattr__(self, "tile_size", tile_size)
            object.__setattr__(self, "tile_overlap", tile_overlap)
        elif self.tile_size is not None or self.tile_overlap:
            raise ValueError("full-frame profile must not define tile settings")
        object.__setattr__(self, "note", str(self.note).strip())


def _finite_tuple(
    values: Iterable[float], length: int, field_name: str
) -> tuple[float, ...]:
    converted = tuple(float(value) for value in values)
    if len(converted) != length:
        raise ValueError(f"{field_name} must contain {length} values")
    if not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{field_name} must contain finite values")
    return converted


def load_profiles(path: Path) -> dict[str, tuple[ProbeProfile, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    target_payloads = payload.get("targets")
    if not isinstance(target_payloads, Mapping) or not target_payloads:
        raise ValueError("profiles must contain a non-empty targets object")

    profiles: dict[str, tuple[ProbeProfile, ...]] = {}
    for target, entries in target_payloads.items():
        target_name = str(target).strip()
        if not target_name or not isinstance(entries, list) or not entries:
            raise ValueError(f"target {target!r} must contain profile entries")
        parsed = tuple(
            ProbeProfile(
                target=target_name,
                name=entry["name"],
                phase=entry.get("phase", "diagnostic"),
                prompt=entry["prompt"],
                image_size=entry["image_size"],
                confidence=entry["confidence"],
                strategy=entry.get("strategy", "full-frame"),
                tile_size=entry.get("tile_size"),
                tile_overlap=entry.get("tile_overlap", 0),
                note=entry.get("note", ""),
            )
            for entry in entries
        )
        names = [item.name for item in parsed]
        if len(names) != len(set(names)):
            raise ValueError(f"target {target_name!r} has duplicate profile names")
        profiles[target_name] = parsed
    return profiles


def _parse_expectation(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload.get("present"), bool):
        raise ValueError("target expectation present must be true or false")
    result: dict[str, Any] = {"present": payload["present"]}
    if payload.get("expected_pixel") is not None:
        result["expected_pixel"] = list(
            _finite_tuple(payload["expected_pixel"], 2, "expected_pixel")
        )
    if payload.get("expected_bbox") is not None:
        bbox = _finite_tuple(payload["expected_bbox"], 4, "expected_bbox")
        if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            raise ValueError("expected_bbox must satisfy x1 <= x2 and y1 <= y2")
        result["expected_bbox"] = list(bbox)
    return result


def load_manifest(path: Path) -> tuple[dict[str, Any], ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("samples")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain at least one sample")

    samples: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError("sample entries must be objects")
        camera_id = str(entry.get("camera_id", "")).strip()
        image = str(entry.get("image", "")).strip()
        scenario = str(entry.get("scenario", "unknown")).strip() or "unknown"
        sample_id = str(
            entry.get("sample_id", f"{scenario}:{camera_id}:{index + 1}")
        ).strip()
        if not camera_id or not image or not sample_id:
            raise ValueError("sample_id, camera_id, and image must not be empty")
        if sample_id in sample_ids:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        image_path = Path(image)
        if image_path.is_absolute() or ".." in image_path.parts:
            raise ValueError("sample image must be a safe path relative to input root")

        raw_targets = entry.get("targets", {})
        if not isinstance(raw_targets, Mapping):
            raise ValueError("sample targets must be an object")
        targets = {
            str(target).strip(): _parse_expectation(expectation)
            for target, expectation in raw_targets.items()
        }
        if any(not target for target in targets):
            raise ValueError("target name must not be empty")

        sample_ids.add(sample_id)
        samples.append(
            {
                "sample_id": sample_id,
                "scenario": scenario,
                "camera_id": camera_id,
                "image": image,
                "targets": targets,
            }
        )
    return tuple(samples)


def bbox_iou(
    left: Sequence[float], right: Sequence[float]
) -> float:
    left_x1, left_y1, left_x2, left_y2 = left
    right_x1, right_y1, right_x2, right_y2 = right
    intersection_width = max(0.0, min(left_x2, right_x2) - max(left_x1, right_x1))
    intersection_height = max(0.0, min(left_y2, right_y2) - max(left_y1, right_y1))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(0.0, right_y2 - right_y1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def generate_tiles(
    width: int,
    height: int,
    tile_size: int,
    overlap: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Cover an image with overlapping square tiles, including all edges."""

    if width <= 0 or height <= 0 or tile_size <= 0:
        raise ValueError("image dimensions and tile_size must be positive")
    if not 0 <= overlap < tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")

    def starts(length: int) -> list[int]:
        if length <= tile_size:
            return [0]
        stride = tile_size - overlap
        values = list(range(0, length - tile_size + 1, stride))
        final = length - tile_size
        if values[-1] != final:
            values.append(final)
        return values

    tiles = []
    for y1 in starts(height):
        for x1 in starts(width):
            tiles.append(
                (x1, y1, min(width, x1 + tile_size), min(height, y1 + tile_size))
            )
    return tuple(tiles)


def deduplicate_detections(
    detections: Sequence[Mapping[str, Any]],
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Apply label-aware NMS to detections mapped from overlapping tiles."""

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be from 0 to 1")
    kept: list[dict[str, Any]] = []
    ordered = sorted(
        (dict(item) for item in detections),
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )
    for candidate in ordered:
        duplicate = any(
            candidate["label"] == existing["label"]
            and bbox_iou(candidate["bbox"], existing["bbox"]) >= iou_threshold
            for existing in kept
        )
        if not duplicate:
            kept.append(candidate)
    return kept


def assess_detections(
    detections: Sequence[Mapping[str, Any]],
    expectation: Mapping[str, Any],
    min_iou: float = 0.10,
) -> dict[str, Any]:
    """Classify one target-specific prediction set against one annotation."""

    present = bool(expectation["present"])
    if not present:
        return {
            "status": "FALSE_POSITIVE" if detections else "CORRECT_NEGATIVE",
            "target_match": False,
            "candidate_survives": bool(detections),
            "matched_detection_index": None,
            "false_positive_count": len(detections),
        }

    point = expectation.get("expected_pixel")
    expected_bbox = expectation.get("expected_bbox")
    if point is None and expected_bbox is None:
        return {
            "status": (
                "PRESENT_UNANNOTATED_WITH_CANDIDATE"
                if detections
                else "PRESENT_UNANNOTATED_NO_CANDIDATE"
            ),
            "target_match": None,
            "candidate_survives": bool(detections),
            "matched_detection_index": None,
            "false_positive_count": None,
        }

    matches: list[int] = []
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection["bbox"]
        contains_point = (
            point is not None
            and x1 <= point[0] <= x2
            and y1 <= point[1] <= y2
        )
        overlaps_bbox = (
            expected_bbox is not None
            and bbox_iou(detection["bbox"], expected_bbox) >= min_iou
        )
        if contains_point or overlaps_bbox:
            matches.append(index)

    matched_index = (
        max(matches, key=lambda index: float(detections[index]["confidence"]))
        if matches
        else None
    )
    return {
        "status": "TARGET_DETECTED" if matched_index is not None else "TARGET_NOT_DETECTED",
        "target_match": matched_index is not None,
        "candidate_survives": bool(detections),
        "matched_detection_index": matched_index,
        "false_positive_count": (
            len(detections) - 1 if matched_index is not None else len(detections)
        ),
    }


def _rounded_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def summarize_results(
    results: Sequence[Mapping[str, Any]],
    profiles: Mapping[str, Sequence[ProbeProfile]],
) -> dict[str, Any]:
    profile_summaries: list[dict[str, Any]] = []
    recommendations: dict[str, dict[str, Any]] = {}
    completion: dict[str, dict[str, Any]] = {}

    for target, target_profiles in profiles.items():
        target_rows = [row for row in results if row["target"] == target]
        target_profile_summaries: list[dict[str, Any]] = []
        for profile in target_profiles:
            rows = [row for row in target_rows if row["profile"] == profile.name]
            annotated_positive = [
                row
                for row in rows
                if row["expectation"]["present"]
                and row["target_match"] is not None
            ]
            all_positive = [row for row in rows if row["expectation"]["present"]]
            negative = [row for row in rows if not row["expectation"]["present"]]
            matched = sum(row["target_match"] is True for row in annotated_positive)
            candidate = sum(row["candidate_survives"] for row in all_positive)
            fp_cameras = sum(row["false_positive_count"] > 0 for row in negative)
            fp_detections = sum(row["false_positive_count"] for row in negative)
            matched_confidences = []
            for row in annotated_positive:
                matched_index = row.get("matched_detection_index")
                detections = row.get("detections", ())
                if (
                    row["target_match"] is True
                    and matched_index is not None
                    and 0 <= matched_index < len(detections)
                ):
                    matched_confidences.append(
                        float(detections[matched_index]["confidence"])
                    )
            minimum_confidence = (
                min(matched_confidences) if matched_confidences else None
            )
            summary = {
                "target": target,
                "profile": profile.name,
                "phase": profile.phase,
                "strategy": profile.strategy,
                "prompt": profile.prompt,
                "image_size": profile.image_size,
                "confidence_threshold": profile.confidence,
                "tile_size": profile.tile_size,
                "tile_overlap": profile.tile_overlap,
                "tested_samples": len(rows),
                "tested_cameras": sorted({row["camera_id"] for row in rows}),
                "positive_samples": len(all_positive),
                "annotated_positive_samples": len(annotated_positive),
                "matched_positive_samples": matched,
                "target_recall": _rounded_ratio(matched, len(annotated_positive)),
                "candidate_survival_fraction": _rounded_ratio(
                    candidate, len(all_positive)
                ),
                "negative_samples": len(negative),
                "false_positive_cameras": fp_cameras,
                "false_positive_detections": fp_detections,
                "false_positive_camera_fraction": _rounded_ratio(
                    fp_cameras, len(negative)
                ),
                "matched_positive_confidences": [
                    round(value, 6) for value in matched_confidences
                ],
                "matched_confidence_min": (
                    None
                    if minimum_confidence is None
                    else round(minimum_confidence, 6)
                ),
                "matched_confidence_mean": (
                    None
                    if not matched_confidences
                    else round(mean(matched_confidences), 6)
                ),
                "matched_confidence_max": (
                    None
                    if not matched_confidences
                    else round(max(matched_confidences), 6)
                ),
                "minimum_threshold_margin": (
                    None
                    if minimum_confidence is None
                    else round(minimum_confidence - profile.confidence, 6)
                ),
                "note": profile.note,
            }
            profile_summaries.append(summary)
            target_profile_summaries.append(summary)

        viable = [
            item
            for item in target_profile_summaries
            if item["matched_positive_samples"] > 0
        ]
        if viable:
            best = max(
                viable,
                key=lambda item: (
                    item["target_recall"] or 0.0,
                    -(
                        item["false_positive_camera_fraction"]
                        if item["false_positive_camera_fraction"] is not None
                        else 1.0
                    ),
                    item["candidate_survival_fraction"] or 0.0,
                    -item["image_size"],
                    item["confidence_threshold"],
                ),
            )
            recommendation_status = (
                "CANDIDATE"
                if best["negative_samples"] > 0
                else "CANDIDATE_NEEDS_FALSE_POSITIVE_CHECK"
            )
            recommendations[target] = {
                "status": recommendation_status,
                "profile": best["profile"],
                "strategy": best["strategy"],
                "prompt": best["prompt"],
                "image_size": best["image_size"],
                "confidence_threshold": best["confidence_threshold"],
                "tile_size": best["tile_size"],
                "tile_overlap": best["tile_overlap"],
                "target_recall": best["target_recall"],
                "false_positive_camera_fraction": best[
                    "false_positive_camera_fraction"
                ],
                "matched_positive_confidences": best[
                    "matched_positive_confidences"
                ],
                "matched_confidence_min": best["matched_confidence_min"],
                "matched_confidence_mean": best["matched_confidence_mean"],
                "matched_confidence_max": best["matched_confidence_max"],
                "minimum_threshold_margin": best["minimum_threshold_margin"],
                "note": "Candidate only; do not change the default preset automatically.",
            }
        else:
            recommendations[target] = {
                "status": "UNRESOLVED",
                "reason": "No annotated positive frame produced a matching detection.",
            }

        baseline = next(
            (
                item
                for item in target_profile_summaries
                if item["profile"] == "lightweight-current"
            ),
            None,
        )
        target_camera_ids = {row["camera_id"] for row in target_rows}
        negative_evaluated = any(
            item["negative_samples"] > 0 for item in target_profile_summaries
        )
        completion[target] = {
            "multiple_cctv_tested": len(target_camera_ids) >= 2,
            "tested_camera_count": len(target_camera_ids),
            "lightweight_current_candidate_survived": (
                None
                if baseline is None or baseline["positive_samples"] == 0
                else (baseline["candidate_survival_fraction"] or 0.0) > 0.0
            ),
            "false_positive_evaluated": negative_evaluated,
            "recommendation_available": recommendations[target]["status"]
            != "UNRESOLVED",
        }

    complete = bool(completion) and all(
        item["multiple_cctv_tested"]
        and item["false_positive_evaluated"]
        and item["recommendation_available"]
        for item in completion.values()
    )
    return {
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "profile_summaries": profile_summaries,
        "recommendations": recommendations,
        "completion": completion,
    }


def _markdown_cell(value: Any) -> str:
    if value is None:
        return "미확인"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown_report(payload: Mapping[str, Any]) -> str:
    """Render the Notion result-sharing table without inventing missing data."""

    summary = payload["summary"]
    lines = [
        "# MARC Stage 1 Vision 실데이터 탐지 안정화 결과",
        "",
        f"- 전체 상태: `{summary['status']}`",
        f"- 테스트 sample 수: {payload['tested_sample_count']}",
        f"- GPU: {_markdown_cell(payload['environment'].get('gpu_name'))}",
        "- 이 표의 추천값은 진단 후보이며 기본 Vision preset을 자동 변경하지 않습니다.",
        "",
        "## Target별 후보",
        "",
        "| Target | 추천 Prompt | imgsz | Threshold | Lightweight 성공 | False Positive | 비고 |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for target, recommendation in summary["recommendations"].items():
        completion = summary["completion"][target]
        lightweight = completion["lightweight_current_candidate_survived"]
        if lightweight is True:
            lightweight_text = "성공"
        elif lightweight is False:
            lightweight_text = "실패"
        else:
            lightweight_text = "미확인"
        fp_fraction = recommendation.get("false_positive_camera_fraction")
        fp_text = (
            "미확인"
            if fp_fraction is None
            else f"{fp_fraction:.3f} (camera fraction)"
        )
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    target,
                    recommendation.get("prompt"),
                    recommendation.get("image_size"),
                    recommendation.get("confidence_threshold"),
                    lightweight_text,
                    fp_text,
                    recommendation.get("status"),
                )
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 완료 조건",
            "",
            "| Target | CCTV 수 | 다중 CCTV | Lightweight 후보 | FP 확인 | 후보 있음 |",
            "| --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for target, completion in summary["completion"].items():
        lines.append(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    target,
                    completion["tested_camera_count"],
                    completion["multiple_cctv_tested"],
                    completion["lightweight_current_candidate_survived"],
                    completion["false_positive_evaluated"],
                    completion["recommendation_available"],
                )
            )
            + " |"
        )

    lines.extend(["", "## 상세 실행 결과", ""])
    for target in summary["recommendations"]:
        lines.extend(
            [
                f"### {target}",
                "",
                "| CCTV / frame | Profile | Prompt | imgsz | Threshold | 결과 | Detection | Latency |",
                "| --- | --- | --- | ---: | ---: | --- | --- | ---: |",
            ]
        )
        for row in payload["results"]:
            if row["target"] != target:
                continue
            detections = "; ".join(
                f"{item['label']} {item['confidence']:.4f} bbox={item['bbox']}"
                for item in row["detections"]
            ) or "없음"
            lines.append(
                "| "
                + " | ".join(
                    _markdown_cell(value)
                    for value in (
                        f"{row['camera_id']} / {row['image']}",
                        row["profile"],
                        row["prompt"],
                        row["image_size"],
                        row["confidence_threshold"],
                        row["status"],
                        detections,
                        f"{row['latency']['mean_inference_ms']:.3f} ms",
                    )
                )
                + " |"
            )
        recommendation = summary["recommendations"][target]
        lines.extend(
            [
                "",
                f"- Vision 판단: `{recommendation['status']}`",
                "- 양성 confidence 분포: "
                f"{_markdown_cell(recommendation.get('matched_positive_confidences'))}",
                "- 최소 threshold 여유: "
                f"{_markdown_cell(recommendation.get('minimum_threshold_margin'))}",
                "- Selector alias 판단: 실제 다중 CCTV false positive 검토 후 별도 결정",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe Stage 1 targets across annotated R02 CCTV frames."
    )
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--device", default=os.environ.get("VISION_DEVICE", "0"))
    parser.add_argument(
        "--repeats", type=int, default=int(os.environ.get("VISION_REPEATS", "1"))
    )
    parser.add_argument(
        "--warmup", type=int, default=int(os.environ.get("VISION_WARMUP", "1"))
    )
    return parser.parse_args()


def _resolve_input(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    resolved = (root / relative_path).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"input escapes input root: {relative_path}")
    return resolved


def main() -> None:
    args = parse_args()
    if args.repeats <= 0 or args.warmup < 0:
        raise ValueError("repeats must be positive and warmup must be non-negative")
    for required in (
        args.repo / "agent",
        args.model,
        args.model.with_name("mobileclip2_b.ts"),
        args.manifest,
        args.profiles,
    ):
        if not required.exists():
            raise FileNotFoundError(f"missing required input: {required}")

    profiles = load_profiles(args.profiles)
    samples = load_manifest(args.manifest)
    sys.path.insert(0, str(args.repo.resolve()))

    import cv2
    import torch
    import ultralytics

    from agent.schemas import Detection as CommonDetection
    from agent.schemas import DetectionBatch as CommonDetectionBatch
    from agent.vision_detector.detector import InferencePreset, YOLOEVisionDetector
    from agent.vision_detector.image_adapter import RGBFrame

    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the requested GPU probe")

    frames: dict[str, RGBFrame] = {}
    rgb_images: dict[str, Any] = {}
    for sample in samples:
        image_path = _resolve_input(args.input_root, sample["image"])
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"OpenCV could not decode: {image_path}")
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_images[sample["sample_id"]] = rgb
        frames[sample["sample_id"]] = RGBFrame(
            camera_id=sample["camera_id"],
            width=int(width),
            height=int(height),
            data=rgb.tobytes(),
        )

    detector = YOLOEVisionDetector(model_path=args.model, device=args.device)
    results: list[dict[str, Any]] = []
    for target, target_profiles in profiles.items():
        relevant_samples = [sample for sample in samples if target in sample["targets"]]
        for profile in target_profiles:
            preset = InferencePreset(
                name=f"{target}:{profile.name}",
                prompts=(profile.prompt,),
                confidence=profile.confidence,
                image_size=profile.image_size,
            )
            for sample in relevant_samples:
                frame = frames[sample["sample_id"]]
                inference_samples: list[float] = []
                wall_samples: list[float] = []
                tile_count = 1
                if profile.strategy == "full-frame":
                    for _ in range(args.warmup):
                        detector.detect_local_with_preset(frame, preset)
                    common = None
                    for _ in range(args.repeats):
                        started = perf_counter()
                        local_batch = detector.detect_local_with_preset(frame, preset)
                        wall_samples.append((perf_counter() - started) * 1000.0)
                        inference_samples.append(float(local_batch.inference_ms))
                        common = local_batch.to_common()
                    if common is None:
                        raise RuntimeError("probe produced no common DetectionBatch")
                else:
                    rgb = rgb_images[sample["sample_id"]]
                    tile_bounds = generate_tiles(
                        frame.width,
                        frame.height,
                        profile.tile_size,
                        profile.tile_overlap,
                    )
                    tile_count = len(tile_bounds)
                    warm_x1, warm_y1, warm_x2, warm_y2 = tile_bounds[0]
                    warm_rgb = rgb[warm_y1:warm_y2, warm_x1:warm_x2].copy()
                    warm_frame = RGBFrame(
                        camera_id=frame.camera_id,
                        width=warm_x2 - warm_x1,
                        height=warm_y2 - warm_y1,
                        data=warm_rgb.tobytes(),
                    )
                    for _ in range(args.warmup):
                        detector.detect_local_with_preset(warm_frame, preset)

                    common = None
                    for _ in range(args.repeats):
                        started = perf_counter()
                        mapped: list[dict[str, Any]] = []
                        inference_total = 0.0
                        for x1, y1, x2, y2 in tile_bounds:
                            tile_rgb = rgb[y1:y2, x1:x2].copy()
                            tile_frame = RGBFrame(
                                camera_id=frame.camera_id,
                                width=x2 - x1,
                                height=y2 - y1,
                                data=tile_rgb.tobytes(),
                            )
                            local_batch = detector.detect_local_with_preset(
                                tile_frame, preset
                            )
                            inference_total += float(local_batch.inference_ms)
                            for item in local_batch.detections:
                                mapped.append(
                                    {
                                        "label": item.label,
                                        "confidence": item.confidence,
                                        "bbox": [
                                            item.bbox[0] + x1,
                                            item.bbox[1] + y1,
                                            item.bbox[2] + x1,
                                            item.bbox[3] + y1,
                                        ],
                                    }
                                )
                        deduplicated = deduplicate_detections(mapped)
                        common = CommonDetectionBatch(
                            camera_id=frame.camera_id,
                            image_width=frame.width,
                            image_height=frame.height,
                            detections=tuple(
                                CommonDetection(
                                    label=item["label"],
                                    confidence=item["confidence"],
                                    bbox=tuple(item["bbox"]),
                                    camera_id=frame.camera_id,
                                )
                                for item in deduplicated
                            ),
                        )
                        wall_samples.append((perf_counter() - started) * 1000.0)
                        inference_samples.append(inference_total)
                    if common is None:
                        raise RuntimeError("tiled probe produced no DetectionBatch")

                detections = [
                    {
                        "label": item.label,
                        "confidence": item.confidence,
                        "bbox": list(item.bbox),
                    }
                    for item in common.detections
                ]
                expectation = sample["targets"][target]
                assessment = assess_detections(detections, expectation)
                bbox_within_frame = all(
                    0.0 <= item.bbox[0] <= item.bbox[2] <= common.image_width
                    and 0.0 <= item.bbox[1] <= item.bbox[3] <= common.image_height
                    for item in common.detections
                )
                results.append(
                    {
                        "target": target,
                        "profile": profile.name,
                        "phase": profile.phase,
                        "strategy": profile.strategy,
                        "prompt": profile.prompt,
                        "image_size": profile.image_size,
                        "confidence_threshold": profile.confidence,
                        "tile_size": profile.tile_size,
                        "tile_overlap": profile.tile_overlap,
                        "tile_count": tile_count,
                        "sample_id": sample["sample_id"],
                        "scenario": sample["scenario"],
                        "camera_id": sample["camera_id"],
                        "image": sample["image"],
                        "expectation": expectation,
                        **assessment,
                        "bbox_within_original_frame": bbox_within_frame,
                        "detection_count": len(detections),
                        "detections": detections,
                        "latency": {
                            "repeats": args.repeats,
                            "mean_inference_ms": round(mean(inference_samples), 3),
                            "mean_wall_ms": round(mean(wall_samples), 3),
                            "p95_wall_ms": round(
                                percentile(wall_samples, 0.95), 3
                            ),
                        },
                        "detection_batch": asdict(common),
                    }
                )

    report = summarize_results(results, profiles)
    payload = {
        "schema_version": "stage1-target-stability-v1",
        "environment": {
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "cuda_available": torch.cuda.is_available(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "network_mode": os.environ.get("VISION_NETWORK_MODE", "unknown"),
        },
        "manifest": args.manifest.name,
        "tested_sample_count": len(samples),
        "results": results,
        "summary": report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output.with_suffix(".md").write_text(
        render_markdown_report(payload),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
