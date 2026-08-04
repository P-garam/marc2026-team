"""Unit tests for agent.command_parser.CommandParser (compatible with unittest & pytest)."""

import unittest
from agent.command_parser.parser import CommandParser


class TestCommandParser(unittest.TestCase):

    def test_korean_bench_right_person(self):
        cmd = "빨간 벤치 오른쪽에 있는 사람을 찾아라."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["landmark"], "bench")
        self.assertEqual(result["relation"], "right")
        self.assertEqual(result["attributes"].get("landmark_color"), "red")

    def test_korean_trashcan_left_emergency(self):
        cmd = "파란색 쓰레기통 왼쪽에 쓰러져 있는 사람을 찾으시오."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["landmark"], "trash_can")
        self.assertEqual(result["relation"], "left")
        self.assertEqual(result["situation"], "emergency")
        self.assertEqual(result["attributes"].get("landmark_color"), "blue")

    def test_korean_police_car_colacan(self):
        cmd = "경찰차 근처에 있는 콜라 캔을 찾아주세요."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "cola_can")
        self.assertEqual(result["landmark"], "police_car")
        self.assertEqual(result["relation"], "near")

    def test_english_mock_bench_taxi(self):
        cmd = "Find the person lying face-down on the bench near the taxi."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["landmark"], "bench")
        self.assertEqual(result["situation"], "abnormal")

    def test_english_mock_collapsed_parking_lot(self):
        cmd = "Find the person collapsed on the parking lot floor."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["landmark"], "parking_lot")
        self.assertEqual(result["situation"], "emergency")

    def test_english_mock_accident_immobile(self):
        cmd = "Several people are in the parking lot; one is completely face-down and immobile; find the most critical one."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["situation"], "accident")

    def test_english_mock_vending_machine(self):
        cmd = "Someone is up where people should not be; find the person who climbed on top of the drink machine."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "person")
        self.assertEqual(result["landmark"], "vending_machine")
        self.assertEqual(result["situation"], "abnormal")

    def test_stage2_tumbler(self):
        cmd = "Pick up the tumbler dropped on the parking lot floor and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "tumbler")
        self.assertEqual(result["landmark"], "parking_lot")

    def test_stage2_umbrella_beside_vending(self):
        cmd = "Pick up the umbrella beside the vending machine and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "umbrella")
        self.assertEqual(result["landmark"], "vending_machine")
        self.assertEqual(result["relation"], "beside")

    def test_stage2_pencilcase_near_picnic_table(self):
        cmd = "Pick up the pencil case near the picnic table and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result["target"], "pencilcase")
        self.assertEqual(result["landmark"], "picnic_table")
        self.assertEqual(result["relation"], "near")


if __name__ == "__main__":
    unittest.main()
