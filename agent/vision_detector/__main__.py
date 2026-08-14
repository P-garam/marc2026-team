"""Command-line entry point for one stored-image inference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .detector import (
    DEFAULT_LIGHTWEIGHT_PRESET,
    DEFAULT_MODEL_PATH,
    DEFAULT_PRECISE_PRESET,
    DEFAULT_PROMPTS,
    InferencePreset,
    YOLOEVisionDetector,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline YOLOE detection on one stored image."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="repeat for each target class; defaults to the MARC prompt set",
    )
    parser.add_argument(
        "--mode", choices=("lightweight", "precise"), default="precise"
    )
    parser.add_argument("--camera-id")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_preset = (
        DEFAULT_LIGHTWEIGHT_PRESET
        if args.mode == "lightweight"
        else DEFAULT_PRECISE_PRESET
    )
    selected_preset = InferencePreset(
        name=args.mode,
        prompts=tuple(args.prompts or DEFAULT_PROMPTS),
        confidence=(
            args.confidence
            if args.confidence is not None
            else default_preset.confidence
        ),
        image_size=(
            args.image_size
            if args.image_size is not None
            else default_preset.image_size
        ),
    )
    detector = YOLOEVisionDetector(
        model_path=args.model,
        prompts=args.prompts or DEFAULT_PROMPTS,
        device=args.device,
        lightweight_preset=(
            selected_preset if args.mode == "lightweight" else None
        ),
        precise_preset=selected_preset if args.mode == "precise" else None,
    )
    detect = (
        detector.detect_lightweight
        if args.mode == "lightweight"
        else detector.detect_precise
    )
    payload = asdict(detect(args.image, source_id=args.camera_id))
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
