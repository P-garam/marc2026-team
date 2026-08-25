"""Unit tests for agent.command_parser.CommandParser (compatible with unittest & pytest)."""

import unittest
import dataclasses
from agent.command_parser.parser import CommandParser
from agent.schemas import ParsedCommand


class TestCommandParser(unittest.TestCase):

    def test_korean_bench_right_person(self):
        cmd = "빨간 벤치 오른쪽에 있는 사람을 찾아라."
        result = CommandParser.parse(cmd)
        self.assertIsInstance(result, ParsedCommand)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "right")
        self.assertEqual(result.attributes.get("landmark_color"), "red")

    def test_korean_trashcan_left_emergency(self):
        cmd = "파란색 쓰레기통 왼쪽에 쓰러져 있는 사람을 찾으시오."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.landmark, "trash_can")
        self.assertEqual(result.relation, "left")
        self.assertEqual(result.situation, "emergency")
        self.assertEqual(result.attributes.get("landmark_color"), "blue")

    def test_korean_police_car_colacan(self):
        cmd = "경찰차 근처에 있는 콜라 캔을 찾아주세요."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "cola_can")
        self.assertEqual(result.landmark, "police_car")
        self.assertEqual(result.relation, "near")

    def test_english_mock_bench_taxi(self):
        cmd = "Find the person lying face-down on the bench near the taxi."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.situation, "abnormal")

    def test_english_mock_collapsed_parking_lot(self):
        cmd = "Find the person collapsed on the parking lot floor."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertIsNone(result.landmark)
        self.assertEqual(result.attributes.get("area"), "parking_lot")
        self.assertEqual(result.situation, "emergency")

    def test_english_mock_accident_immobile(self):
        cmd = "Several people are in the parking lot; one is completely face-down and immobile; find the most critical one."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.situation, "accident")

    def test_english_mock_vending_machine(self):
        cmd = "Someone is up where people should not be; find the person who climbed on top of the drink machine."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.landmark, "vending_machine")
        self.assertEqual(result.situation, "abnormal")

    def test_stage2_tumbler(self):
        cmd = "Pick up the tumbler dropped on the parking lot floor and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "tumbler")
        self.assertIsNone(result.landmark)
        self.assertEqual(result.attributes.get("area"), "parking_lot")

    def test_stage2_umbrella_beside_vending(self):
        cmd = "Pick up the umbrella beside the vending machine and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "umbrella")
        self.assertEqual(result.landmark, "vending_machine")
        self.assertEqual(result.relation, "beside")

    def test_stage2_pencilcase_near_picnic_table(self):
        cmd = "Pick up the pencil case near the picnic table and bring it to the owner."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "pencilcase")
        self.assertEqual(result.landmark, "picnic_table")
        self.assertEqual(result.relation, "near")

    def test_word_boundary_trash_can_vs_cola_can(self):
        """Verify that 'trash can' is not falsely identified as 'cola can' due to substring 'can'."""
        cmd = "Find the person fallen down near the trash can."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "person")
        self.assertEqual(result.landmark, "trash_can")
        self.assertNotEqual(result.target, "cola_can")

    def test_multi_landmark_distance_scoring(self):
        """Verify syntax proximity scoring when multiple landmarks appear in a single sentence."""
        cmd = "People are relaxing at the picnic table; find the person near the vending machine who climbed on top of it."
        result = CommandParser.parse(cmd)
        # vending_machine is closer to 'near' and 'on top' than picnic_table, so it should be prioritized
        self.assertEqual(result.landmark, "vending_machine")
        self.assertEqual(result.situation, "abnormal")

    def test_dataclass_serialization(self):
        """Verify that ParsedCommand correctly serializes to dictionary for JSON/SDK compatibility."""
        cmd = "빨간 벤치 오른쪽에 있는 사람을 찾아라."
        result = CommandParser.parse(cmd)
        data_dict = dataclasses.asdict(result)
        self.assertIsInstance(data_dict, dict)
        self.assertEqual(data_dict["target"], "person")
        self.assertEqual(data_dict["landmark"], "bench")
    def test_stage2_mug(self):
        cmd = "Find the mug on the picnic table."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "mug")
        self.assertEqual(result.landmark, "picnic_table")

    def test_stage2_sunblock(self):
        cmd = "Find the sunblock beside the picnic table."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "sunblock")
        self.assertEqual(result.landmark, "picnic_table")

    def test_unknown_target_fallback(self):
        cmd = "zzzz qqqq"
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "unknown")

    def test_no_person_false_positive(self):
        """Verify that '자' in Korean words like '자판기' does not trigger 'person'."""
        cmd = "자판기 근처에 있는 콜라캔을 찾아라"
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "cola_can")
        self.assertEqual(result.landmark, "vending_machine")

    def test_around_relation_no_overlap(self):
        """Verify that '주위에' triggers 'near' but not 'on' (위에)."""
        cmd = "벤치 주위에 있는 사람"
        result = CommandParser.parse(cmd)
        self.assertEqual(result.relation, "near")

    def test_multi_color_assignment(self):
        """Verify that when multiple colors are present, they are assigned to target/landmark based on proximity."""
        cmd = "파란색 벤치 오른쪽에 있는 빨간색 텀블러"
        result = CommandParser.parse(cmd)
        self.assertEqual(result.attributes.get("target_color"), "red")
        self.assertEqual(result.attributes.get("landmark_color"), "blue")

    def test_next_to_relation(self):
        """Verify that 'next to' is mapped to 'near', not 'beside'."""
        cmd = "Find the tumbler next to the bench"
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "tumbler")
        self.assertEqual(result.landmark, "bench")
        self.assertEqual(result.relation, "near")

    def test_area_landmark_demotion(self):
        """Verify that a landmark with saliency < 1.0 is demoted to attributes['area'] and landmark becomes None."""
        cmd = "Find the umbrella dropped in the empty parking space."
        result = CommandParser.parse(cmd)
        self.assertEqual(result.target, "umbrella")
        self.assertIsNone(result.landmark)
        self.assertEqual(result.attributes.get("area"), "parking_lot")


if __name__ == "__main__":
    unittest.main()
