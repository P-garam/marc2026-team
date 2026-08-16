"""Test-only ROS 2 stubs so ``marc_sdk`` can be imported without a ROS install.

``marc_sdk/__init__.py`` eagerly imports ``MARCClient``, which pulls in ``rclpy``
and ``*_msgs``. Production code must not work around that. Tests that need
``GroundingResult`` import this module first; it is never imported from ``agent/``.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any


def _module(name: str, *, is_package: bool = False) -> ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    mod = ModuleType(name)
    if is_package:
        mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(_module(parent, is_package=True), child, mod)
    return mod


class _QoSProfile:
    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Enumish:
    def __init__(self, **members: Any) -> None:
        for key, value in members.items():
            setattr(self, key, value)


class _Msg:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Node:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def create_subscription(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def create_timer(
        self,
        timer_period_sec: float,
        callback: Any,
        callback_group: Any = None,
        clock: Any = None,
    ) -> Any:
        return None

    def create_publisher(self, *args: Any, **kwargs: Any) -> Any:
        return None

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


class _ClockType:
    SYSTEM_TIME = "SYSTEM_TIME"
    STEADY_TIME = "STEADY_TIME"
    ROS_TIME = "ROS_TIME"


class _Clock:
    def __init__(self, *, clock_type: Any = None) -> None:
        self.clock_type = clock_type


class _Executor:
    def __init__(self, num_threads: Any = None, *args: Any, **kwargs: Any) -> None:
        self.num_threads = num_threads

    def add_node(self, *args: Any, **kwargs: Any) -> None:
        pass

    def spin(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


class _Parameter:
    class Type:
        BOOL = 1

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


def install_offline_ros_stubs() -> bool:
    """Install stubs only when real ``rclpy`` is missing. Idempotent.

    Returns True when stubs were (or already had been) installed.
    """
    try:
        import rclpy  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        return False

    if getattr(sys.modules.get("rclpy", None), "_marc_offline_stub", False):
        if "rclpy.callback_groups" not in sys.modules:
            cbg_mod = _module("rclpy.callback_groups")

            class _CallbackGroup:
                pass

            cbg_mod.MutuallyExclusiveCallbackGroup = _CallbackGroup
            cbg_mod.ReentrantCallbackGroup = _CallbackGroup
        if "rclpy.clock" not in sys.modules:
            clock_mod = _module("rclpy.clock")
            clock_mod.ClockType = _ClockType
            clock_mod.Clock = _Clock
        node_mod = sys.modules.get("rclpy.node")
        if node_mod is not None and not hasattr(node_mod.Node, "create_timer"):
            node_mod.Node = _Node
        return True

    rclpy = _module("rclpy", is_package=True)
    rclpy._marc_offline_stub = True
    rclpy.ok = lambda: False
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None

    qos = _module("rclpy.qos")
    qos.QoSProfile = _QoSProfile
    qos.ReliabilityPolicy = _Enumish(RELIABLE=1, BEST_EFFORT=2)
    qos.HistoryPolicy = _Enumish(KEEP_LAST=1)
    qos.DurabilityPolicy = _Enumish(VOLATILE=1, TRANSIENT_LOCAL=2)

    node_mod = _module("rclpy.node")
    node_mod.Node = _Node

    clock_mod = _module("rclpy.clock")
    clock_mod.ClockType = _ClockType
    clock_mod.Clock = _Clock

    exec_mod = _module("rclpy.executors")
    exec_mod.MultiThreadedExecutor = _Executor

    cbg_mod = _module("rclpy.callback_groups")

    class _CallbackGroup:
        pass

    cbg_mod.MutuallyExclusiveCallbackGroup = _CallbackGroup
    cbg_mod.ReentrantCallbackGroup = _CallbackGroup

    param_mod = _module("rclpy.parameter")
    param_mod.Parameter = _Parameter

    for pkg, names in (
        ("std_msgs.msg", ("String", "Bool", "Float32")),
        (
            "sensor_msgs.msg",
            ("Image", "CameraInfo", "Imu", "LaserScan", "PointCloud2", "JointState"),
        ),
        ("geometry_msgs.msg", ("Twist", "PoseStamped")),
        ("nav_msgs.msg", ("Odometry", "OccupancyGrid")),
    ):
        parent, _, _ = pkg.rpartition(".")
        _module(parent, is_package=True)
        msg_mod = _module(pkg)
        for name in names:
            setattr(msg_mod, name, _Msg)

    return True


install_offline_ros_stubs()
