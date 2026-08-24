#!/usr/bin/env python3
"""Smoke: saved CCTV frame → ROSImageAdapter/RGBFrame → YOLOE → DetectionBatch.

Does not register a MARC participant. Uses default Vision presets (no retuning).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from agent.vision_detector import RGBFrame, ROSImageAdapter, YOLOEVisionDetector


FRAMES_DIR = Path(os.environ.get("VISION_FRAMES_DIR", "/data/vision-frames"))
CAMERA_ID = os.environ.get("VISION_CAMERA_ID", "rig_1_a")
MODEL_PATH = Path(os.environ.get("VISION_MODEL_PATH", "models/yoloe-26n-seg.pt"))


def _load_ppm_strict(path: Path) -> tuple[int, int, bytes]:
    with path.open("rb") as fh:
        magic = fh.readline().strip()
        if magic != b"P6":
            raise ValueError(f"unsupported PPM magic {magic!r}")
        while True:
            line = fh.readline()
            if not line:
                raise ValueError("truncated PPM")
            line = line.strip()
            if not line or line.startswith(b"#"):
                continue
            width_s, height_s = line.split()
            break
        maxval = int(fh.readline().strip())
        if maxval != 255:
            raise ValueError(f"unsupported PPM maxval {maxval}")
        width = int(width_s)
        height = int(height_s)
        data = fh.read(width * height * 3)
        if len(data) != width * height * 3:
            raise ValueError("PPM data truncated")
        return width, height, data


def _load_bin_rgb(path: Path, width: int, height: int) -> bytes:
    data = path.read_bytes()
    expected = width * height * 3
    if len(data) < expected:
        raise ValueError(f"bin shorter than {expected}: {path}")
    return data[:expected]


def _frame_from_disk() -> RGBFrame:
    meta_path = FRAMES_DIR / f"vision_{CAMERA_ID}.json"
    headless_meta = FRAMES_DIR / "headless" / f"vision_headless_{CAMERA_ID}.json"
    ppm = FRAMES_DIR / f"vision_{CAMERA_ID}.ppm"
    headless_ppm = FRAMES_DIR / "headless" / f"vision_headless_{CAMERA_ID}.ppm"
    bin_path = FRAMES_DIR / f"vision_{CAMERA_ID}.bin"
    headless_bin = FRAMES_DIR / "headless" / f"vision_headless_{CAMERA_ID}.bin"

    width = height = None
    for candidate in (meta_path, headless_meta):
        if candidate.is_file():
            meta = json.loads(candidate.read_text())
            width = int(meta.get("width") or meta.get("image_width") or 0) or None
            height = int(meta.get("height") or meta.get("image_height") or 0) or None
            break

    for candidate in (headless_ppm, ppm):
        if candidate.is_file():
            w, h, data = _load_ppm_strict(candidate)
            return RGBFrame(camera_id=CAMERA_ID, width=w, height=h, data=data)

    if width and height:
        for candidate in (headless_bin, bin_path):
            if candidate.is_file():
                data = _load_bin_rgb(candidate, width, height)
                # Wrap as a fake sensor_msgs/Image to exercise ROSImageAdapter.
                msg = SimpleNamespace(
                    encoding="rgb8",
                    width=width,
                    height=height,
                    step=width * 3,
                    data=data,
                    header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)),
                )
                return ROSImageAdapter.from_message(msg, CAMERA_ID)

    raise FileNotFoundError(
        f"no saved frame for camera_id={CAMERA_ID!r} under {FRAMES_DIR}"
    )


def main() -> None:
    if not MODEL_PATH.is_file():
        raise SystemExit(f"model weight missing: {MODEL_PATH}")

    frame = _frame_from_disk()
    print(
        json.dumps(
            {
                "camera_id": frame.camera_id,
                "width": frame.width,
                "height": frame.height,
                "bytes": len(frame.data),
            }
        )
    )

    detector = YOLOEVisionDetector(model_path=MODEL_PATH, device="0")

    t0 = time.perf_counter()
    light = detector.detect_lightweight(frame)
    light_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    precise = detector.detect_precise(frame)
    precise_ms = (time.perf_counter() - t0) * 1000.0

    def _summary(batch, wall_ms: float) -> dict:
        labels = sorted({d.label for d in batch.detections})
        return {
            "camera_id": batch.camera_id,
            "detection_count": len(batch.detections),
            "labels": labels,
            "wall_ms": round(wall_ms, 3),
            "top": [
                {
                    "label": d.label,
                    "confidence": round(float(d.confidence), 4),
                    "bbox": [round(float(x), 2) for x in d.bbox],
                }
                for d in sorted(
                    batch.detections, key=lambda x: x.confidence, reverse=True
                )[:5]
            ],
        }

    report = {
        "status": "PASS",
        "model": str(MODEL_PATH),
        "lightweight": _summary(light, light_ms),
        "precise": _summary(precise, precise_ms),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
