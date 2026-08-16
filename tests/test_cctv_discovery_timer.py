"""CCTV discovery timer must use steady/wall clock, not ROS sim time."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from rclpy.clock import Clock, ClockType

from marc_sdk.client import MARCClient


class _RecordingNode:
    """Minimal node double that records create_timer / create_subscription."""

    def __init__(self) -> None:
        self.timers: list[dict[str, Any]] = []
        self.subscriptions: list[Any] = []

    def create_subscription(self, *args: Any, **kwargs: Any) -> Any:
        self.subscriptions.append((args, kwargs))
        return None

    def create_timer(
        self,
        timer_period_sec: float,
        callback: Any,
        callback_group: Any = None,
        clock: Any = None,
    ) -> Any:
        self.timers.append(
            {
                "period": timer_period_sec,
                "callback": callback,
                "callback_group": callback_group,
                "clock": clock,
            }
        )
        return SimpleNamespace()

    def get_logger(self) -> Any:
        class _Logger:
            def info(self, *a: Any, **k: Any) -> None:
                pass

            def warning(self, *a: Any, **k: Any) -> None:
                pass

            def error(self, *a: Any, **k: Any) -> None:
                pass

        return _Logger()

    def get_topic_names_and_types(self) -> list:
        return []


class TestCctvDiscoverySteadyClock(unittest.TestCase):
    def test_discover_cctv_timer_uses_steady_clock(self) -> None:
        client = MARCClient(team_id="sovis", token="test-token-not-real")
        node = _RecordingNode()
        client._node = node
        client._handshake_cb_group = object()

        client._setup_subscribers()

        cctv_timers = [
            t for t in node.timers if t["callback"] == client._discover_cctv
        ]
        self.assertEqual(len(cctv_timers), 1)
        timer = cctv_timers[0]
        self.assertEqual(timer["period"], 2.0)
        self.assertIsNotNone(timer["clock"])
        self.assertIsInstance(timer["clock"], Clock)
        self.assertEqual(timer["clock"].clock_type, ClockType.STEADY_TIME)

    def test_discover_cctv_timer_not_ros_time_even_if_sim_param_true(self) -> None:
        """use_sim_time on the participant node must not drive discovery pacing."""
        client = MARCClient(team_id="sovis", token="test-token-not-real")
        node = _RecordingNode()
        # Simulate a node that would otherwise use ROS/sim clock by default.
        node.use_sim_time = True  # type: ignore[attr-defined]
        client._node = node
        client._handshake_cb_group = object()

        client._setup_subscribers()

        timer = next(t for t in node.timers if t["callback"] == client._discover_cctv)
        self.assertNotEqual(timer["clock"].clock_type, ClockType.ROS_TIME)
        self.assertEqual(timer["clock"].clock_type, ClockType.STEADY_TIME)


if __name__ == "__main__":
    unittest.main()
