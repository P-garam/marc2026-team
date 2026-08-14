"""Regression: Result Builder must not fake/replace the ``marc_sdk`` package."""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401  # test-only; must precede marc_sdk imports


class TestMarcSdkImportIsolation(unittest.TestCase):
    def test_production_builder_does_not_assign_marc_sdk_in_sys_modules(self):
        import agent.result_builder.builder as builder

        source = inspect.getsource(builder)
        self.assertNotIn("sys.modules", source)
        self.assertNotIn("importlib", source)

        agent_root = Path(builder.__file__).resolve().parents[1]
        for path in agent_root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(
                'sys.modules["marc_sdk"]',
                text,
                msg=f"{path} must not install a marc_sdk package stub",
            )
            self.assertNotIn(
                "sys.modules['marc_sdk']",
                text,
                msg=f"{path} must not install a marc_sdk package stub",
            )

    def test_builder_uses_official_grounding_result_class(self):
        from marc_sdk.types import GroundingResult

        from agent.result_builder.builder import GroundingResult as BuilderGR

        self.assertIs(BuilderGR, GroundingResult)
        self.assertEqual(GroundingResult.__module__, "marc_sdk.types")

    def test_builder_import_leaves_real_marc_sdk_package(self):
        import agent.result_builder.builder  # noqa: F401
        from marc_sdk import MARCClient
        from marc_sdk.types import GroundingResult

        pkg = sys.modules["marc_sdk"]
        self.assertTrue(hasattr(pkg, "__path__"))
        self.assertTrue(
            str(getattr(pkg, "__file__", "")).replace("\\", "/").endswith(
                "marc_sdk/__init__.py"
            ),
            msg=f"marc_sdk.__file__ was {pkg.__file__!r}",
        )
        self.assertFalse(getattr(pkg, "_marc_offline_stub", False))
        self.assertEqual(GroundingResult.__module__, "marc_sdk.types")
        self.assertEqual(MARCClient.__module__, "marc_sdk.client")


if __name__ == "__main__":
    unittest.main()
