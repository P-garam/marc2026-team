"""Capture one normal-brightness rgb8 frame from each live R02 CCTV topic.

Run this script through standard input inside the official Agent container.  It
does not install files or alter Starter Kit configuration; it only writes
temporary capture artifacts to the requested output directory.
"""

from __future__ import annotations

import argparse
import binascii
import json
from pathlib import Path
import re
import struct
import time
from typing import Any
import zlib


TOPIC_PATTERN = re.compile(r"^/marc/env/cctv/([^/]+)/image$")
TARGETS = ("tumbler", "mug", "sunblock", "pencilcase")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture one usable frame from every discovered R02 CCTV."
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/vision-r02"))
    parser.add_argument("--topic", action="append", dest="topics")
    parser.add_argument("--discovery-timeout", type=float, default=10.0)
    parser.add_argument("--capture-timeout", type=float, default=45.0)
    parser.add_argument("--min-sample-mean", type=float, default=5.0)
    return parser.parse_args()


def packed_rgb8(message: Any) -> bytes:
    if str(message.encoding).lower() != "rgb8":
        raise ValueError(f"expected rgb8 but received {message.encoding!r}")
    raw = bytes(message.data)
    row_size = int(message.width) * 3
    if int(message.step) < row_size:
        raise ValueError("Image.step is smaller than packed rgb8 row size")
    expected_size = int(message.step) * int(message.height)
    if len(raw) < expected_size:
        raise ValueError("Image.data is shorter than step * height")
    return b"".join(
        raw[offset : offset + row_size]
        for offset in range(0, expected_size, int(message.step))
    )


def brightness_sample(packed: bytes) -> tuple[float, int]:
    if not packed:
        return 0.0, 0
    stride = max(1, len(packed) // 50_000)
    sampled = packed[::stride]
    return sum(sampled) / len(sampled), max(sampled)


def write_rgb8_png(path: Path, width: int, height: int, packed: bytes) -> None:
    """Write packed rgb8 bytes as PNG using only the Python standard library."""

    row_size = width * 3
    if width <= 0 or height <= 0 or len(packed) != row_size * height:
        raise ValueError("packed rgb8 size does not match width and height")

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = binascii.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    scanlines = b"".join(
        b"\x00" + packed[offset : offset + row_size]
        for offset in range(0, len(packed), row_size)
    )
    payload = b"\x89PNG\r\n\x1a\n"
    payload += chunk(
        b"IHDR",
        struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
    )
    payload += chunk(b"IDAT", zlib.compress(scanlines, level=6))
    payload += chunk(b"IEND", b"")
    path.write_bytes(payload)


def _discover_topics(node: Any, timeout_sec: float) -> list[str]:
    deadline = time.monotonic() + timeout_sec
    discovered: set[str] = set()
    while time.monotonic() < deadline:
        for name, types in node.get_topic_names_and_types():
            if TOPIC_PATTERN.match(name) and "sensor_msgs/msg/Image" in types:
                discovered.add(name)
        if discovered:
            return sorted(discovered)
        time.sleep(0.25)
    return []


def main() -> None:
    args = parse_args()
    scenario = args.scenario.strip()
    if not scenario:
        raise ValueError("scenario must not be empty")
    if args.discovery_timeout <= 0 or args.capture_timeout <= 0:
        raise ValueError("timeouts must be positive")

    import rclpy
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("vision_r02_multicamera_capture")
    topics = sorted(set(args.topics or _discover_topics(node, args.discovery_timeout)))
    if not topics:
        node.destroy_node()
        rclpy.shutdown()
        raise RuntimeError("no /marc/env/cctv/<camera_id>/image topics discovered")
    invalid = [topic for topic in topics if TOPIC_PATTERN.match(topic) is None]
    if invalid:
        node.destroy_node()
        rclpy.shutdown()
        raise ValueError(f"invalid CCTV topics: {invalid}")

    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )
    captures: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}
    subscriptions = []

    def callback_for(topic: str):
        camera_id = TOPIC_PATTERN.match(topic).group(1)

        def callback(message: Image) -> None:
            if camera_id in captures:
                return
            try:
                packed = packed_rgb8(message)
                sample_mean, sample_max = brightness_sample(packed)
                if sample_mean < args.min_sample_mean:
                    rejected[camera_id] = (
                        f"dark frame mean={sample_mean:.3f}, max={sample_max}"
                    )
                    return
                captures[camera_id] = {
                    "topic": topic,
                    "message": message,
                    "packed": packed,
                    "sample_mean": sample_mean,
                    "sample_max": sample_max,
                }
            except (TypeError, ValueError) as exc:
                rejected[camera_id] = str(exc)

        return callback

    for topic in topics:
        subscriptions.append(
            node.create_subscription(Image, topic, callback_for(topic), qos)
        )

    deadline = time.monotonic() + args.capture_timeout
    while len(captures) < len(topics) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=1.0)

    node.destroy_node()
    rclpy.shutdown()

    root = args.output_dir
    scenario_dir = root / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    capture_records = []
    for camera_id, capture in sorted(captures.items()):
        message = capture["message"]
        ppm_name = f"{camera_id}.ppm"
        ppm_path = scenario_dir / ppm_name
        ppm_path.write_bytes(
            f"P6\n{message.width} {message.height}\n255\n".encode("ascii")
            + capture["packed"]
        )
        image_name = f"{camera_id}.png"
        write_rgb8_png(
            scenario_dir / image_name,
            int(message.width),
            int(message.height),
            capture["packed"],
        )
        metadata = {
            "scenario": scenario,
            "camera_id": camera_id,
            "topic": capture["topic"],
            "encoding": message.encoding,
            "width": int(message.width),
            "height": int(message.height),
            "step": int(message.step),
            "data_size": len(bytes(message.data)),
            "sample_mean": round(capture["sample_mean"], 3),
            "sample_max": capture["sample_max"],
        }
        (scenario_dir / f"{camera_id}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        capture_records.append(metadata)
        samples.append(
            {
                "sample_id": f"{scenario}-{camera_id}",
                "scenario": scenario,
                "camera_id": camera_id,
                "image": f"{scenario}/{image_name}",
                "targets": {},
            }
        )

    draft_manifest = {
        "schema_version": "stage1-target-stability-manifest-v1",
        "annotation_status": "REQUIRED",
        "annotation_note": (
            "Fill targets only after visual review. Use present=false on confirmed "
            "negative cameras; use present=true plus expected_pixel or expected_bbox "
            "on confirmed positive cameras."
        ),
        "target_names": list(TARGETS),
        "samples": samples,
    }
    (root / "target_stability_manifest.draft.json").write_text(
        json.dumps(draft_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "PASS" if len(captures) == len(topics) else "PARTIAL",
        "scenario": scenario,
        "requested_topic_count": len(topics),
        "captured_camera_count": len(captures),
        "captured_cameras": sorted(captures),
        "missing_topics": [
            topic
            for topic in topics
            if TOPIC_PATTERN.match(topic).group(1) not in captures
        ],
        "last_rejections": rejected,
        "captures": capture_records,
        "manifest": str(root / "target_stability_manifest.draft.json"),
    }
    (root / "capture_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
