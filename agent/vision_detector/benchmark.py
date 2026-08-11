"""Command-line latency and accuracy harness for the Vision detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .detector import (
    DEFAULT_LIGHTWEIGHT_PRESET,
    DEFAULT_MODEL_PATH,
    DEFAULT_PRECISE_PRESET,
    DEFAULT_PROMPTS,
    InferencePreset,
    YOLOEVisionDetector,
)
from .evaluation import (
    LatencyInput,
    evaluate_detections,
    load_ground_truth_batches,
    load_prediction_batches,
    measure_latency,
)


def _add_output_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, help="optional JSON report path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Vision latency or evaluate saved detections."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    latency = subparsers.add_parser(
        "latency", help="measure 1/N-camera stored-image inference"
    )
    latency.add_argument(
        "--image",
        action="append",
        required=True,
        metavar="CAMERA_ID=PATH",
        help="repeat once per camera",
    )
    latency.add_argument(
        "--mode", choices=("lightweight", "precise"), default="lightweight"
    )
    latency.add_argument("--repeats", type=int, default=5)
    latency.add_argument("--warmup", type=int, default=1)
    latency.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    latency.add_argument("--prompt", action="append", dest="prompts")
    latency.add_argument("--confidence", type=float)
    latency.add_argument("--image-size", type=int)
    latency.add_argument("--device", default="0")
    _add_output_argument(latency)

    metrics = subparsers.add_parser(
        "metrics", help="calculate recall and false-positive metrics"
    )
    metrics.add_argument("--predictions", type=Path, required=True)
    metrics.add_argument("--ground-truth", type=Path, required=True)
    metrics.add_argument("--iou-threshold", type=float, default=0.5)
    metrics.add_argument("--min-confidence", type=float, default=0.0)
    _add_output_argument(metrics)
    return parser.parse_args()


def _parse_image(value: str) -> LatencyInput:
    camera_id, separator, image_path = value.partition("=")
    if not separator or not camera_id.strip() or not image_path.strip():
        raise ValueError("--image must use CAMERA_ID=PATH")
    return LatencyInput(camera_id=camera_id, image=Path(image_path))


def _latency_report(args: argparse.Namespace) -> dict[str, Any]:
    default = (
        DEFAULT_LIGHTWEIGHT_PRESET
        if args.mode == "lightweight"
        else DEFAULT_PRECISE_PRESET
    )
    selected = InferencePreset(
        name=args.mode,
        prompts=tuple(args.prompts or DEFAULT_PROMPTS),
        confidence=(
            default.confidence
            if args.confidence is None
            else args.confidence
        ),
        image_size=(
            default.image_size if args.image_size is None else args.image_size
        ),
    )
    detector = YOLOEVisionDetector(
        model_path=args.model,
        device=args.device,
        lightweight_preset=selected if args.mode == "lightweight" else None,
        precise_preset=selected if args.mode == "precise" else None,
    )
    return measure_latency(
        detector=detector,
        inputs=tuple(_parse_image(value) for value in args.image),
        mode=args.mode,
        repeats=args.repeats,
        warmup=args.warmup,
    ).to_dict()


def _metrics_report(args: argparse.Namespace) -> dict[str, Any]:
    return evaluate_detections(
        predictions=load_prediction_batches(args.predictions),
        ground_truth=load_ground_truth_batches(args.ground_truth),
        iou_threshold=args.iou_threshold,
        min_confidence=args.min_confidence,
    ).to_dict()


def main() -> None:
    args = parse_args()
    report = (
        _latency_report(args)
        if args.command == "latency"
        else _metrics_report(args)
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
