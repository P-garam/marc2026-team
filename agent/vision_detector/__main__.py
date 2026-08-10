"""Command-line entry point for one stored-image inference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .detector import DEFAULT_MODEL_PATH, DEFAULT_PROMPTS, YOLOEVisionDetector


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
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = YOLOEVisionDetector(
        model_path=args.model,
        prompts=args.prompts or DEFAULT_PROMPTS,
        confidence=args.confidence,
        image_size=args.image_size,
        device=args.device,
    )
    payload = asdict(detector.detect(args.image))
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
