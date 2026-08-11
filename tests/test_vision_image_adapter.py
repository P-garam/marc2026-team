"""ROS-like image adapter tests that run without ROS or NumPy."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from agent.vision_detector import RGBFrame, ROSImageAdapter


class ROSImageAdapterTests(unittest.TestCase):
    def _message(self, **overrides):
        values = {
            "width": 2,
            "height": 2,
            "encoding": "rgb8",
            "step": 8,
            # Two RGB pixels followed by two padding bytes on each row.
            "data": bytes(
                [1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 88, 88]
            ),
            "header": SimpleNamespace(
                stamp=SimpleNamespace(sec=12, nanosec=250_000_000)
            ),
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_converts_rgb8_message_and_removes_row_padding(self):
        frame = ROSImageAdapter.from_message(
            self._message(), camera_id="cctv-entrance"
        )

        self.assertIsInstance(frame, RGBFrame)
        self.assertEqual(frame.camera_id, "cctv-entrance")
        self.assertEqual((frame.width, frame.height), (2, 2))
        self.assertEqual(frame.data, bytes(range(1, 13)))
        self.assertEqual(frame.timestamp_sec, 12.25)

    def test_uses_runtime_dimensions_instead_of_a_fixed_resolution(self):
        message = self._message(
            width=1,
            height=3,
            step=3,
            data=bytes(range(9)),
        )

        frame = ROSImageAdapter.from_message(message, camera_id="portrait-camera")

        self.assertEqual((frame.width, frame.height), (1, 3))
        self.assertEqual(len(frame.data), 9)

    def test_rejects_non_rgb8_encoding(self):
        with self.assertRaises(ValueError):
            ROSImageAdapter.from_message(
                self._message(encoding="bgr8"), camera_id="camera-a"
            )

    def test_rejects_short_message_data(self):
        with self.assertRaises(ValueError):
            ROSImageAdapter.from_message(
                self._message(data=bytes(4)), camera_id="camera-a"
            )


if __name__ == "__main__":
    unittest.main()
