"""CCTV discovery must stay responsive during Stage 1 mission callbacks."""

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

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.qos import DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String

from marc_sdk import protocol as P
from marc_sdk.client import MARCClient


class _RecordingNode:
    """Minimal node double that records create_timer / create_subscription."""

    def __init__(self) -> None:
        self.timers: list[dict[str, Any]] = []
        self.subscriptions: list[dict[str, Any]] = []
        self._topics: list[tuple[str, list[str]]] = []

    def create_subscription(self, *args: Any, **kwargs: Any) -> Any:
        msg_type = args[0] if args else None
        topic = args[1] if len(args) > 1 else None
        qos = kwargs.get("qos")
        if qos is None and len(args) > 3:
            qos = args[3]
        self.subscriptions.append(
            {
                "msg_type": msg_type,
                "topic": topic,
                "qos": qos,
                "args": args,
                "kwargs": kwargs,
                "callback_group": kwargs.get("callback_group"),
            }
        )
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
        return list(self._topics)


def _wired_client() -> tuple[MARCClient, _RecordingNode]:
    client = MARCClient(team_id="sovis", token="test-token-not-real")
    node = _RecordingNode()
    client._node = node
    client._mission_cb_group = MutuallyExclusiveCallbackGroup()
    client._handshake_cb_group = MutuallyExclusiveCallbackGroup()
    client._cctv_cb_group = MutuallyExclusiveCallbackGroup()
    return client, node


class TestCctvDiscoverySteadyClock(unittest.TestCase):
    def test_discover_cctv_timer_uses_steady_clock(self) -> None:
        client, node = _wired_client()
        client._setup_subscribers()

        timer = next(t for t in node.timers if t["callback"] == client._discover_cctv)
        self.assertEqual(timer["period"], 2.0)
        self.assertIsInstance(timer["clock"], Clock)
        self.assertEqual(timer["clock"].clock_type, ClockType.STEADY_TIME)

    def test_discover_cctv_timer_not_ros_time_even_if_sim_param_true(self) -> None:
        """use_sim_time on the participant node must not drive discovery pacing."""
        client, node = _wired_client()
        node.use_sim_time = True  # type: ignore[attr-defined]
        client._setup_subscribers()

        timer = next(t for t in node.timers if t["callback"] == client._discover_cctv)
        self.assertNotEqual(timer["clock"].clock_type, ClockType.ROS_TIME)
        self.assertEqual(timer["clock"].clock_type, ClockType.STEADY_TIME)


class TestCctvCallbackGroupIsolation(unittest.TestCase):
    def test_discovery_timer_uses_cctv_callback_group(self) -> None:
        client, node = _wired_client()
        client._setup_subscribers()

        timer = next(t for t in node.timers if t["callback"] == client._discover_cctv)
        self.assertIs(timer["callback_group"], client._cctv_cb_group)
        self.assertIsNot(timer["callback_group"], client._mission_cb_group)
        self.assertIsNot(timer["callback_group"], client._handshake_cb_group)

    def test_announce_uses_mission_callback_group_not_default(self) -> None:
        """Mission sync _dispatch must not hold the default sensor group."""
        client, node = _wired_client()
        client._setup_subscribers()

        announce = next(
            s
            for s in node.subscriptions
            if s["msg_type"] is String and s["topic"] == client.topics.ops_announce
        )
        self.assertIs(announce["callback_group"], client._mission_cb_group)
        self.assertIsNot(announce["callback_group"], client._cctv_cb_group)
        self.assertIsNot(announce["callback_group"], client._handshake_cb_group)

    def test_dynamic_cctv_subscriptions_use_cctv_callback_group(self) -> None:
        """Half-fix trap: timer alone is not enough; Image must leave mission group."""
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/image", ["sensor_msgs/msg/Image"]),
            (f"{prefix}rig_2_b/image", ["sensor_msgs/msg/Image"]),
        ]

        client._discover_cctv()

        image_subs = [
            s for s in node.subscriptions if str(s["topic"]).endswith("/image")
        ]
        info_subs = [
            s for s in node.subscriptions if str(s["topic"]).endswith("/info")
        ]
        height_subs = [
            s
            for s in node.subscriptions
            if str(s["topic"]).endswith("/ground_height")
        ]
        self.assertEqual(len(image_subs), 2)
        self.assertEqual(len(info_subs), 2)
        self.assertEqual(len(height_subs), 2)
        for sub in image_subs + info_subs + height_subs:
            self.assertIs(
                sub["callback_group"],
                client._cctv_cb_group,
                msg=f"topic={sub['topic']}",
            )
        self.assertEqual(
            {s["topic"] for s in image_subs},
            {
                client.topics.env_cctv_image("rig_1_a"),
                client.topics.env_cctv_image("rig_2_b"),
            },
        )

    def test_mission_handshake_cctv_groups_are_pairwise_distinct(self) -> None:
        """Structural guarantee: Stage 1 can run alongside session ACK and CCTV."""
        client, _node = _wired_client()
        groups = (
            client._mission_cb_group,
            client._handshake_cb_group,
            client._cctv_cb_group,
        )
        self.assertEqual(len(set(id(g) for g in groups)), 3)
        for group in groups:
            self.assertIsInstance(group, MutuallyExclusiveCallbackGroup)


class TestCctvGroundHeightPreSubscribe(unittest.TestCase):
    def test_ground_height_only_discovers_and_provisions_all_subs(self) -> None:
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
            (f"{prefix}rig_2_b/ground_height", ["std_msgs/msg/Float32"]),
        ]

        client._discover_cctv()

        self.assertEqual(client.list_cctv(), ["rig_1_a", "rig_2_b"])
        image_topics = {
            s["topic"] for s in node.subscriptions if str(s["topic"]).endswith("/image")
        }
        info_topics = {
            s["topic"] for s in node.subscriptions if str(s["topic"]).endswith("/info")
        }
        height_topics = {
            s["topic"]
            for s in node.subscriptions
            if str(s["topic"]).endswith("/ground_height")
        }
        self.assertEqual(
            image_topics,
            {
                client.topics.env_cctv_image("rig_1_a"),
                client.topics.env_cctv_image("rig_2_b"),
            },
        )
        self.assertEqual(
            info_topics,
            {
                client.topics.env_cctv_info("rig_1_a"),
                client.topics.env_cctv_info("rig_2_b"),
            },
        )
        self.assertEqual(
            height_topics,
            {
                client.topics.env_cctv_ground_height("rig_1_a"),
                client.topics.env_cctv_ground_height("rig_2_b"),
            },
        )
        for sub in node.subscriptions:
            if str(sub["topic"]).startswith(prefix):
                self.assertIs(sub["callback_group"], client._cctv_cb_group)

    def test_publisher_late_does_not_duplicate_subscriptions(self) -> None:
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
        ]
        client._discover_cctv()
        first_count = len(node.subscriptions)

        node._topics = [
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
            (f"{prefix}rig_1_a/image", ["sensor_msgs/msg/Image"]),
            (f"{prefix}rig_1_a/info", ["sensor_msgs/msg/CameraInfo"]),
        ]
        client._discover_cctv()

        self.assertEqual(len(node.subscriptions), first_count)
        self.assertEqual(client.list_cctv(), ["rig_1_a"])
        self.assertEqual(
            sum(1 for s in node.subscriptions if s["topic"] == client.topics.env_cctv_image("rig_1_a")),
            1,
        )

    def test_suffixes_canonicalize_to_same_camera_id(self) -> None:
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/image", ["sensor_msgs/msg/Image"]),
            (f"{prefix}rig_1_a/info", ["sensor_msgs/msg/CameraInfo"]),
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
            (f"{prefix}nested/bad/ground_height", ["std_msgs/msg/Float32"]),
            (f"{prefix}rig_1_a/extra_meta", ["std_msgs/msg/String"]),
            ("/other/ns/cctv/rig_9_z/ground_height", ["std_msgs/msg/Float32"]),
        ]

        client._discover_cctv()

        self.assertEqual(client.list_cctv(), ["rig_1_a"])
        self.assertEqual(
            sum(1 for s in node.subscriptions if str(s["topic"]).endswith("/image")),
            1,
        )

    def test_camera_id_parser_rejects_unrelated_remainders(self) -> None:
        client, _node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        self.assertEqual(
            client._cctv_camera_id_from_topic(f"{prefix}rig_1_a/ground_height"),
            "rig_1_a",
        )
        self.assertEqual(
            client._cctv_camera_id_from_topic(f"{prefix}rig_1_a/info"),
            "rig_1_a",
        )
        self.assertEqual(
            client._cctv_camera_id_from_topic(f"{prefix}rig_1_a/image"),
            "rig_1_a",
        )
        self.assertIsNone(
            client._cctv_camera_id_from_topic(f"{prefix}foo/bar/ground_height")
        )
        self.assertIsNone(
            client._cctv_camera_id_from_topic(f"{prefix}rig_1_a/unexpected")
        )


class TestCctvReliableQos(unittest.TestCase):
    def test_image_and_camera_info_use_reliable_volatile_cctv_qos(self) -> None:
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
        ]
        client._discover_cctv()

        image = next(
            s
            for s in node.subscriptions
            if s["topic"] == client.topics.env_cctv_image("rig_1_a")
        )
        info = next(
            s
            for s in node.subscriptions
            if s["topic"] == client.topics.env_cctv_info("rig_1_a")
        )
        for sub in (image, info):
            self.assertIs(sub["qos"], P.QOS_CCTV)
            self.assertEqual(sub["qos"].reliability, ReliabilityPolicy.RELIABLE)
            self.assertEqual(sub["qos"].durability, DurabilityPolicy.VOLATILE)
            self.assertEqual(sub["qos"].history, P.QOS_IMAGE.history)
            self.assertEqual(sub["qos"].depth, P.QOS_IMAGE.depth)

    def test_ground_height_keeps_transient_qos(self) -> None:
        client, node = _wired_client()
        prefix = client.topics.env_cctv_prefix
        node._topics = [
            (f"{prefix}rig_1_a/ground_height", ["std_msgs/msg/Float32"]),
        ]
        client._discover_cctv()

        height = next(
            s
            for s in node.subscriptions
            if s["topic"] == client.topics.env_cctv_ground_height("rig_1_a")
        )
        self.assertIs(height["qos"], P.QOS_TRANSIENT)
        self.assertIsNot(height["qos"], P.QOS_CCTV)
        self.assertIsNot(height["qos"], P.QOS_IMAGE)

    def test_global_qos_image_remains_best_effort(self) -> None:
        """Robot/sensor Image path must keep BEST_EFFORT; only CCTV uses QOS_CCTV."""
        self.assertEqual(P.QOS_IMAGE.reliability, ReliabilityPolicy.BEST_EFFORT)
        self.assertEqual(P.QOS_IMAGE.durability, DurabilityPolicy.VOLATILE)
        self.assertEqual(P.QOS_IMAGE.depth, 1)
        self.assertEqual(P.QOS_CCTV.reliability, ReliabilityPolicy.RELIABLE)
        self.assertIsNot(P.QOS_CCTV, P.QOS_IMAGE)


class TestExecutorConcurrencyFloor(unittest.TestCase):
    def test_executor_num_threads_is_exactly_four(self) -> None:
        self.assertEqual(MARCClient._executor_num_threads(), 4)


if __name__ == "__main__":
    unittest.main()
