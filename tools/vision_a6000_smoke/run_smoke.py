"""Run the stored-frame Vision smoke test in an isolated GPU container."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from platform import platform
import sys
from time import perf_counter
from typing import Any


REPO_PATH = Path("/workspace")
MODEL_PATH = Path("/models/yoloe-26n-seg.pt")
CLIP_MODEL_PATH = Path("/models/mobileclip2_b.ts")
OUTPUT_DIR = Path("/output")
INPUT_PATH = Path(os.environ.get("VISION_INPUT_PATH", "/input/vision_headless_rig_1_a.ppm"))
CAMERA_ID = os.environ.get("VISION_CAMERA_ID", "rig_1_a").strip()
REPEATS = int(os.environ.get("VISION_REPEATS", "5"))
WARMUP = int(os.environ.get("VISION_WARMUP", "1"))


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(name: str, payload: Any) -> None:
    destination = OUTPUT_DIR / name
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def validate_inputs() -> None:
    required = (REPO_PATH / "agent", MODEL_PATH, CLIP_MODEL_PATH, INPUT_PATH)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required input: {missing}")
    if not CAMERA_ID:
        raise ValueError("VISION_CAMERA_ID must not be empty")
    if REPEATS <= 0 or WARMUP < 0:
        raise ValueError("VISION_REPEATS must be positive and VISION_WARMUP non-negative")


def main() -> None:
    validate_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO_PATH))

    import clip
    import cv2
    import numpy
    import torch
    import torchvision
    import ultralytics

    from agent.vision_detector.detector import YOLOEVisionDetector
    from agent.vision_detector.evaluation import LatencyInput, measure_latency
    from agent.vision_detector.image_adapter import RGBFrame

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the Vision container")

    # Ultralytics does not accept PPM paths even though OpenCV can decode the
    # captured frame. Convert it to the same packed rgb8 type produced by the
    # ROS Image Adapter and pass the frame object to the existing detector.
    bgr_image = cv2.imread(str(INPUT_PATH), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise RuntimeError(f"OpenCV could not decode the input frame: {INPUT_PATH}")
    input_height, input_width = bgr_image.shape[:2]
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    vision_input = RGBFrame(
        camera_id=CAMERA_ID,
        width=int(input_width),
        height=int(input_height),
        data=rgb_image.tobytes(),
    )

    environment = {
        "platform": platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "ultralytics": ultralytics.__version__,
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "clip_module": str(Path(clip.__file__).resolve()),
        "network_mode": "none",
        "camera_id": CAMERA_ID,
        "input_file": INPUT_PATH.name,
        "input_width": int(input_width),
        "input_height": int(input_height),
        "input_sha256": file_hash(INPUT_PATH),
        "model_sha256": file_hash(MODEL_PATH),
        "mobileclip_sha256": file_hash(CLIP_MODEL_PATH),
    }
    write_json("a6000_environment.json", environment)

    detector = YOLOEVisionDetector(model_path=MODEL_PATH, device="0")

    # Warm both execution presets before reporting their one-shot values.
    detector.detect_local_with_preset(
        vision_input,
        detector.lightweight_preset,
        source_id=CAMERA_ID,
    )
    detector.detect_local_with_preset(
        vision_input,
        detector.precise_preset,
        source_id=CAMERA_ID,
    )

    smoke_results: dict[str, dict[str, Any]] = {}
    for mode, preset in (
        ("lightweight", detector.lightweight_preset),
        ("precise", detector.precise_preset),
    ):
        started = perf_counter()
        local_batch = detector.detect_local_with_preset(
            vision_input,
            preset,
            source_id=CAMERA_ID,
        )
        wall_ms = (perf_counter() - started) * 1000.0
        common_batch = local_batch.to_common()
        bbox_within_frame = all(
            0.0 <= detection.bbox[0] <= detection.bbox[2] <= common_batch.image_width
            and 0.0 <= detection.bbox[1] <= detection.bbox[3] <= common_batch.image_height
            for detection in common_batch.detections
        )
        payload = {
            "mode": mode,
            "model_name": local_batch.model_name,
            "inference_ms": local_batch.inference_ms,
            "wall_ms": round(wall_ms, 3),
            "detection_count": len(common_batch.detections),
            "detected_labels": sorted({item.label for item in common_batch.detections}),
            "bbox_within_original_frame": bbox_within_frame,
            "detection_batch": asdict(common_batch),
        }
        write_json(f"a6000_detection_batch_{mode}.json", payload)
        smoke_results[mode] = payload

    latency_reports: dict[str, dict[str, Any]] = {}
    latency_input = (LatencyInput(camera_id=CAMERA_ID, image=vision_input),)
    for mode in ("lightweight", "precise"):
        report = measure_latency(
            detector=detector,
            inputs=latency_input,
            mode=mode,
            repeats=REPEATS,
            warmup=WARMUP,
        ).to_dict()
        write_json(f"a6000_latency_{mode}.json", report)
        latency_reports[mode] = report

    summary = {
        "status": "PASS",
        "environment": environment,
        "smoke_results": smoke_results,
        "latency_reports": latency_reports,
    }
    write_json("a6000_smoke_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
