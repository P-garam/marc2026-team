"""Deterministic CCTV warm-up tests (no real sleep / ROS / Platform)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from agent.coordinate_transformer import CameraIntrinsics, make_mock_pose_provider
from agent.result_builder import ResultBuildError
from agent.schemas import Detection, DetectionBatch
from agent.stage1_runtime import (
    Stage1RuntimePipeline,
    collect_cctv_frames,
    wait_for_cctv_frames,
)
from agent.vision_detector import RGBFrame


def _rgb_message() -> SimpleNamespace:
    return SimpleNamespace(
        width=2,
        height=2,
        encoding="rgb8",
        step=6,
        data=bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
    )


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: List[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.now += float(seconds)


class _FakeCctvClient:
    def __init__(self) -> None:
        self._cameras: List[str] = []
        self._images: Dict[str, Optional[SimpleNamespace]] = {}
        self.list_calls = 0

    def list_cctv(self) -> List[str]:
        self.list_calls += 1
        return list(self._cameras)

    def get_cctv_image(self, camera_id: str):
        return self._images.get(camera_id)

    def set_cameras(self, camera_ids: List[str]) -> None:
        self._cameras = list(camera_ids)
        for camera_id in camera_ids:
            self._images.setdefault(camera_id, None)

    def set_image(self, camera_id: str, message: Optional[SimpleNamespace]) -> None:
        self._images[camera_id] = message


class TestWaitForCctvFrames(unittest.TestCase):
    def test_a_empty_list_then_cameras_and_images_ready(self):
        client = _FakeCctvClient()
        clock = _FakeClock()

        def sleep(seconds: float) -> None:
            clock.sleep(seconds)
            if client.list_calls >= 1 and not client._cameras:
                client.set_cameras(["rig_1_a", "rig_2_b"])
                client.set_image("rig_1_a", _rgb_message())
                client.set_image("rig_2_b", _rgb_message())

        frames = wait_for_cctv_frames(
            client,
            timeout_s=8.0,
            poll_interval_s=0.1,
            monotonic=clock.monotonic,
            sleep=sleep,
        )
        self.assertEqual([frame.camera_id for frame in frames], ["rig_1_a", "rig_2_b"])
        self.assertGreater(client.list_calls, 1)
        self.assertLess(clock.now, 8.0)

    def test_b_cameras_known_but_images_arrive_later(self):
        client = _FakeCctvClient()
        client.set_cameras(["rig_1_a"])
        clock = _FakeClock()

        def sleep(seconds: float) -> None:
            clock.sleep(seconds)
            # After the first poll sleep, first Image arrives in cache.
            if len(clock.sleeps) >= 1:
                client.set_image("rig_1_a", _rgb_message())

        frames = wait_for_cctv_frames(
            client,
            timeout_s=8.0,
            poll_interval_s=0.1,
            monotonic=clock.monotonic,
            sleep=sleep,
        )
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].camera_id, "rig_1_a")
        self.assertGreaterEqual(len(clock.sleeps), 1)

    def test_c_timeout_with_no_frames_raises_cctv_error(self):
        client = _FakeCctvClient()
        clock = _FakeClock()
        with self.assertRaises(ResultBuildError) as ctx:
            wait_for_cctv_frames(
                client,
                timeout_s=0.3,
                poll_interval_s=0.1,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )
        self.assertEqual(ctx.exception.which, "cctv")
        self.assertIn("no CCTV RGB frames", str(ctx.exception))
        self.assertGreaterEqual(clock.now, 0.3)

    def test_d_timeout_returns_partial_available_frames(self):
        client = _FakeCctvClient()
        client.set_cameras(["rig_1_a", "rig_2_b"])
        client.set_image("rig_1_a", _rgb_message())
        # rig_2_b stays None through timeout.
        clock = _FakeClock()
        frames = wait_for_cctv_frames(
            client,
            timeout_s=0.25,
            poll_interval_s=0.1,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual([frame.camera_id for frame in frames], ["rig_1_a"])
        self.assertGreaterEqual(clock.now, 0.25)

    def test_e_cold_start_frames_after_5s_before_8s_default_succeeds(self):
        """Regression: first Isaac frames can arrive after the old 5s budget."""
        client = _FakeCctvClient()
        client.set_cameras(["rig_1_a", "rig_2_b"])
        clock = _FakeClock()

        def sleep(seconds: float) -> None:
            clock.sleep(seconds)
            if clock.now >= 6.2:
                client.set_image("rig_1_a", _rgb_message())
                client.set_image("rig_2_b", _rgb_message())

        frames = wait_for_cctv_frames(
            client,
            # production default
            poll_interval_s=0.1,
            monotonic=clock.monotonic,
            sleep=sleep,
        )
        self.assertEqual([frame.camera_id for frame in frames], ["rig_1_a", "rig_2_b"])
        self.assertGreater(clock.now, 5.0)
        self.assertLess(clock.now, 8.0)

    def test_f_all_discovered_frames_return_immediately(self):
        """Ready as soon as every discovered camera has a frame (N not hardcoded)."""
        client = _FakeCctvClient()
        camera_ids = [f"cam_{i}" for i in range(4)]
        client.set_cameras(camera_ids)
        for camera_id in camera_ids:
            client.set_image(camera_id, _rgb_message())
        clock = _FakeClock()

        frames = wait_for_cctv_frames(
            client,
            timeout_s=8.0,
            poll_interval_s=0.1,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        self.assertEqual([frame.camera_id for frame in frames], camera_ids)
        self.assertEqual(clock.now, 0.0)
        self.assertEqual(clock.sleeps, [])

    def test_production_default_timeout_is_eight_seconds(self):
        import inspect

        default = inspect.signature(wait_for_cctv_frames).parameters["timeout_s"].default
        self.assertEqual(default, 8.0)

    def test_collect_cctv_frames_oneshot_unchanged(self):
        client = _FakeCctvClient()
        client.set_cameras(["rig_1_a"])
        client.set_image("rig_1_a", _rgb_message())
        frames = collect_cctv_frames(client)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].camera_id, "rig_1_a")


class TestFrameProviderInjectionUnaffected(unittest.TestCase):
    def test_production_default_uses_wait_for_cctv_frames(self):
        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=["rig_1_a"]),
        )
        self.assertIs(pipeline._frame_provider, wait_for_cctv_frames)

    def test_explicit_frame_provider_bypasses_warmup(self):
        """Existing injection path must not call wait_for_cctv_frames."""
        cam = "rig_1_a"
        intrinsics = CameraIntrinsics(
            fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, width=1280, height=720
        )
        batch = DetectionBatch(
            camera_id=cam,
            image_width=1280,
            image_height=720,
            detections=(
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(10.0, 10.0, 50.0, 80.0),
                    camera_id=cam,
                    representative_pixel=(30.0, 80.0),
                ),
            ),
        )
        provider_calls = []

        def frame_provider(_client):
            provider_calls.append("explicit")
            return [
                RGBFrame(
                    camera_id=cam,
                    width=2,
                    height=2,
                    data=bytes(2 * 2 * 3),
                )
            ]

        pipeline = Stage1RuntimePipeline(
            pose_provider=make_mock_pose_provider(camera_ids=[cam]),
            frame_provider=frame_provider,
            precise_frame_provider=lambda _c, camera_id: RGBFrame(
                camera_id=camera_id,
                width=2,
                height=2,
                data=bytes(2 * 2 * 3),
            ),
            intrinsics_provider=lambda _c, _id: intrinsics,
            lightweight_vision=lambda _frames: [batch],
            precise_vision=lambda _frame: batch,
        )
        self.assertIsNot(pipeline._frame_provider, wait_for_cctv_frames)
        # Empty client would fail if default wait_for_cctv_frames were used.
        result = pipeline.run("Find the person near the bench.", client=object())
        self.assertEqual(result.target_type, "person")
        self.assertEqual(provider_calls, ["explicit"])


if __name__ == "__main__":
    unittest.main()
