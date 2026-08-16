"""Run tiled precise Vision on one camera selected by the upstream pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selected-camera small-object precise Vision smoke test"
    )
    parser.add_argument("--repo", type=Path, default=Path("/workspace"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--confidence", type=float, default=0.005)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--tile-overlap", type=int, default=80)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--expected-pixel", type=float, nargs=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_rgb_frame(path: Path, camera_id: str):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required to load a stored frame for this smoke test"
        ) from exc

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to decode image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    from agent.vision_detector import RGBFrame

    height, width = rgb.shape[:2]
    return RGBFrame(
        camera_id=camera_id,
        width=int(width),
        height=int(height),
        data=rgb.tobytes(),
    )


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"repository not found: {repo}")
    sys.path.insert(0, str(repo))

    from agent.vision_detector import (
        InferencePreset,
        TiledInferenceConfig,
        YOLOEVisionDetector,
    )

    frame = load_rgb_frame(args.image.resolve(), args.camera_id)
    preset = InferencePreset(
        name=f"{args.target}-selected-camera-precise",
        prompts=(args.prompt,),
        confidence=args.confidence,
        image_size=args.image_size,
        label_aliases=((args.prompt, args.target),),
    )
    config = TiledInferenceConfig(
        tile_size=args.tile_size,
        overlap=args.tile_overlap,
        nms_iou=args.nms_iou,
    )
    detector = YOLOEVisionDetector(
        model_path=args.model.resolve(),
        device=args.device,
    )

    if args.warmup < 0:
        raise ValueError("warmup must not be negative")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")

    warmup_wall_ms: list[float] = []
    for _ in range(args.warmup):
        started = perf_counter()
        detector.detect_local_tiled(frame, preset=preset, config=config)
        warmup_wall_ms.append((perf_counter() - started) * 1000.0)

    wall_samples: list[float] = []
    inference_samples: list[float] = []
    local_batch = None
    for _ in range(args.repeats):
        started = perf_counter()
        local_batch = detector.detect_local_tiled(
            frame,
            preset=preset,
            config=config,
        )
        wall_samples.append((perf_counter() - started) * 1000.0)
        inference_samples.append(local_batch.inference_ms or 0.0)

    assert local_batch is not None
    batch = local_batch.to_common()
    expected_match = None
    if args.expected_pixel is not None:
        expected_x, expected_y = args.expected_pixel
        matching = [
            detection
            for detection in batch.detections
            if detection.bbox[0] <= expected_x <= detection.bbox[2]
            and detection.bbox[1] <= expected_y <= detection.bbox[3]
        ]
        expected_match = (
            None
            if not matching
            else asdict(max(matching, key=lambda item: item.confidence))
        )
    payload = {
        "mode": "selected-camera-tiled-precise",
        "target": args.target,
        "visual_prompt": args.prompt,
        "settings": {
            "confidence": args.confidence,
            "image_size": args.image_size,
            "tile_size": args.tile_size,
            "tile_overlap": args.tile_overlap,
            "nms_iou": args.nms_iou,
        },
        "latency": {
            "warmup_runs": args.warmup,
            "repeats": args.repeats,
            "warmup_wall_ms": [round(value, 3) for value in warmup_wall_ms],
            "mean_wall_ms": round(mean(wall_samples), 3),
            "max_wall_ms": round(max(wall_samples), 3),
            "mean_inference_ms": round(mean(inference_samples), 3),
        },
        "bbox_within_original_frame": all(
            0.0 <= detection.bbox[0] <= detection.bbox[2] <= frame.width
            and 0.0 <= detection.bbox[1] <= detection.bbox[3] <= frame.height
            for detection in batch.detections
        ),
        "expected_pixel": args.expected_pixel,
        "expected_target_detected": (
            None if args.expected_pixel is None else expected_match is not None
        ),
        "expected_target_detection": expected_match,
        "detection_batch": asdict(batch),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
