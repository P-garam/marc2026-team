#!/usr/bin/env bash
# Verify Runtime Participant container deps without MARC registration.
set -euo pipefail

echo "=== Python ==="
python3 --version
python3 - <<'PY'
import sys
print("executable", sys.executable)
PY

echo "=== ROS / SDK / Team imports ==="
python3 - <<'PY'
import importlib

mods = [
    "rclpy",
    "tf2_ros",
    "marc_sdk",
    "torch",
    "ultralytics",
    "clip",
    "agent.command_parser",
    "agent.vision_detector",
    "agent.target_selector",
    "agent.coordinate_transformer",
    "agent.result_builder",
    "agent.stage1_runtime",
    "agent.participant_app",
]
failed = []
for name in mods:
    try:
        mod = importlib.import_module(name)
        loc = getattr(mod, "__file__", None) or getattr(mod, "__path__", None)
        print(f"OK  {name}: {loc}")
    except Exception as exc:  # noqa: BLE001 — report all import failures
        failed.append((name, f"{type(exc).__name__}: {exc}"))
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")

from agent.coordinate_transformer import (
    make_runtime_pose_provider,
    intrinsics_from_camera_info,
    transform_selected_target,
)
print("OK  CT package-root API symbols:",
      make_runtime_pose_provider.__name__,
      intrinsics_from_camera_info.__name__,
      transform_selected_target.__name__)

if failed:
    raise SystemExit(f"import failures: {failed}")
print("ALL_IMPORTS_OK")
PY

echo "=== Torch / CUDA ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
else:
    raise SystemExit("CUDA not available in runtime container")
PY

echo "=== Model weights (mounted) ==="
ls -lh models/yoloe-26n-seg.pt models/mobileclip2_b.ts

echo "=== Unit tests ==="
python3 -m unittest discover -s tests
echo "UNITTESTS_OK"
