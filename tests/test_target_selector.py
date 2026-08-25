"""Unit tests for agent.target_selector.TargetSelector (compatible with unittest & pytest)."""

import unittest
from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget
from agent.target_selector.selector import TargetSelector, CameraSelection


class TestTargetSelector(unittest.TestCase):

    def test_select_target_basic_match(self):
        parsed = ParsedCommand(
            raw_command="빨간 벤치 오른쪽에 있는 사람을 찾아라.",
            target="person",
            landmark="bench",
            relation="right",
            situation="normal"
        )
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="bench", confidence=0.95, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.88, bbox=(100.0, 120.0, 250.0, 420.0), camera_id="cam_01", near_landmark="bench"),
                Detection(label="person", confidence=0.90, bbox=(300.0, 300.0, 350.0, 400.0), camera_id="cam_01", near_landmark="taxi")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertIsInstance(selected, SelectedTarget)
        self.assertEqual(selected.detection.label, "person")
        self.assertEqual(selected.detection.near_landmark, "bench")
        # Verify score is higher than the person near taxi due to landmark matching (+45 points)
        self.assertGreater(selected.selection_score, 90.0)
        self.assertIn("Proximity to 'bench'", selected.match_reason)

    def test_select_target_situation_priority(self):
        parsed = ParsedCommand(raw_command="응급 환자", target="person", situation="emergency")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="person", confidence=0.92, situation="normal", bbox=(50.0, 50.0, 100.0, 200.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.85, situation="emergency", bbox=(150.0, 150.0, 200.0, 250.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.situation, "emergency")
        self.assertIn("SAR match 'emergency'", selected.match_reason)

    def test_attribute_matching_bonus(self):
        parsed = ParsedCommand(
            raw_command="빨간 벤치",
            target="person",
            landmark="bench",
            attributes={"landmark_color": "red"}
        )
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="person", confidence=0.88, near_landmark="bench", bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01", attributes={"landmark_color": "blue"}),
                Detection(label="person", confidence=0.88, near_landmark="bench", bbox=(100.0, 100.0, 150.0, 150.0), camera_id="cam_01", attributes={"landmark_color": "red"})
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.attributes.get("landmark_color"), "red")
        self.assertIn("Color match", selected.match_reason)

    def test_representative_pixel_provided(self):
        target = Detection(label="person", confidence=0.9, bbox=(100.0, 120.0, 250.0, 420.0), camera_id="cam_01", representative_pixel=(175.0, 420.0))
        pix = TargetSelector.get_representative_pixel(target)
        self.assertEqual(pix, (175.0, 420.0))

    def test_representative_pixel_computed_bottom_center(self):
        target = Detection(label="person", confidence=0.9, bbox=(100.0, 100.0, 200.0, 300.0), camera_id="cam_01")
        pix = TargetSelector.get_representative_pixel(target)
        # Center X: (100+200)/2 = 150.0, Bottom Y: 300.0
        self.assertEqual(pix, (150.0, 300.0))

    def test_empty_detections(self):
        selected = TargetSelector.select_target(
            ParsedCommand(raw_command="사람", target="person"),
            DetectionBatch(camera_id="cam_01", detections=[])
        )
        self.assertIsNone(selected)

    def test_relation_scoring(self):
        # Target is at center x=50, Landmark is at center x=100 -> Target is on the left
        parsed = ParsedCommand(raw_command="왼쪽", target="person", landmark="bench", relation="left")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="bench", confidence=1.0, bbox=(90.0, 10.0, 110.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=1.0, bbox=(40.0, 10.0, 60.0, 50.0), camera_id="cam_01"), # Left (center 50)
                Detection(label="person", confidence=1.0, bbox=(140.0, 10.0, 160.0, 50.0), camera_id="cam_01"), # Right (center 150)
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        # Should pick the person on the left
        self.assertEqual(selected.detection.bbox[0], 40.0)
        self.assertIn("Relation match 'left'(+30)", selected.match_reason)

    def test_relation_near_scoring(self):
        parsed = ParsedCommand(raw_command="가까운", target="person", landmark="bench", relation="near")
        # bench is 20x40. max dimension is 40. threshold is 40 * 2 = 80.
        # bench center is (100, 30).
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="bench", confidence=1.0, bbox=(90.0, 10.0, 110.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=1.0, bbox=(90.0, 60.0, 110.0, 100.0), camera_id="cam_01"), # center (100, 80). dist = 50 <= 80 (near)
                Detection(label="person", confidence=1.0, bbox=(200.0, 10.0, 220.0, 50.0), camera_id="cam_01"), # center (210, 30). dist = 110 > 80 (not near)
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.bbox[1], 60.0)  # Near person chosen
        self.assertIn("Relation match 'near'(+30)", selected.match_reason)

    def test_relation_beside_scoring(self):
        parsed = ParsedCommand(raw_command="옆에", target="person", landmark="bench", relation="beside")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                # bench height = 40 (10 to 50), ly_max = 50. 40 * 0.4 = 16. Valid range for ty_max is 34 to 66.
                Detection(label="bench", confidence=1.0, bbox=(90.0, 10.0, 110.0, 50.0), camera_id="cam_01"),

                # ty_max = 55. diff = 5 <= 16. Valid beside.
                Detection(label="person", confidence=1.0, bbox=(90.0, 40.0, 110.0, 55.0), camera_id="cam_01"),

                # ty_max = 100. diff = 50 > 16. Invalid beside (too far down/up).
                Detection(label="person", confidence=1.0, bbox=(200.0, 60.0, 220.0, 100.0), camera_id="cam_01"),
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.bbox[3], 55.0)  # Valid beside person chosen
        self.assertIn("Relation match 'beside'(+30)", selected.match_reason)

    def test_relation_on_scoring(self):
        parsed = ParsedCommand(raw_command="위에", target="tumbler", landmark="bench", relation="on")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                # bench height = 40 (10 to 50), ly_min = 10, lx_min = 90, lx_max = 110
                Detection(label="bench", confidence=1.0, bbox=(90.0, 10.0, 110.0, 50.0), camera_id="cam_01"),
                # tumbler ty_max = 10. ly_min is 10. diff = 0. t_cx = 100. valid!
                Detection(label="tumbler", confidence=1.0, bbox=(95.0, 0.0, 105.0, 10.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.label, "tumbler")
        self.assertIn("Relation match 'on'(+30)", selected.match_reason)

    def test_implicit_anchor_grounding(self):
        parsed = ParsedCommand(raw_command="우산", target="umbrella", landmark=None, relation=None)
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="police car", confidence=1.0, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="umbrella", confidence=0.8, bbox=(200.0, 200.0, 210.0, 210.0), camera_id="cam_01"), # Far away
                Detection(label="umbrella", confidence=0.8, bbox=(60.0, 10.0, 70.0, 50.0), camera_id="cam_01", near_landmark="police car") # implicitly near
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.bbox[0], 60.0) # The one with near_landmark
        self.assertEqual(selected.landmark, "police car")
        self.assertEqual(selected.relation, "near")
        self.assertIsNotNone(selected.landmark_detection)
        self.assertEqual(selected.landmark_detection.label, "police car")
        self.assertIn("Implicit scene anchor", selected.match_reason)

    def test_select_target_no_landmark(self):
        parsed = ParsedCommand(
            raw_command="사람을 찾아라",
            target="person"
        )
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="car", confidence=0.9, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.88, bbox=(100.0, 120.0, 250.0, 420.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.label, "person")
        self.assertNotIn("Proximity", selected.match_reason)
        self.assertNotIn("Relation", selected.match_reason)

    def test_unsupported_relation_scoring(self):
        parsed = ParsedCommand(raw_command="앞에 있는", target="person", landmark="bench", relation="front")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="bench", confidence=1.0, bbox=(90.0, 10.0, 110.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=1.0, bbox=(90.0, 60.0, 110.0, 100.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        # Should not have Relation mismatch or match, no penalty applied
        self.assertNotIn("Relation mismatch", selected.match_reason)
        self.assertNotIn("Relation match", selected.match_reason)
        self.assertIn("Proximity to 'bench'(+45)", selected.match_reason)

    def test_select_camera_multi_batch(self):
        parsed = ParsedCommand(raw_command="사람", target="person", landmark="bench", relation="right")
        # Cam A: only person
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[Detection(label="person", confidence=0.9, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_A")]
        )
        # Cam B: person and bench, but left relation (mismatch)
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[
                Detection(label="bench", confidence=0.9, bbox=(100.0, 10.0, 150.0, 50.0), camera_id="cam_B"),
                Detection(label="person", confidence=0.9, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_B") # Left
            ]
        )
        # Cam C: person and bench, right relation (match)
        batch_c = DetectionBatch(
            camera_id="cam_C",
            detections=[
                Detection(label="bench", confidence=0.9, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_C"),
                Detection(label="person", confidence=0.9, bbox=(100.0, 10.0, 150.0, 50.0), camera_id="cam_C") # Right
            ]
        )

        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b, batch_c])
        self.assertIsNotNone(selected_cam)
        self.assertIsInstance(selected_cam, CameraSelection)
        self.assertEqual(selected_cam.camera_id, "cam_C")
        self.assertEqual(selected_cam.detection_batch.camera_id, "cam_C")
        self.assertIn("Relation match 'right'(+30)", selected_cam.reason)

    def test_normalization_label_match(self):
        parsed = ParsedCommand(raw_command="테이블", target="person", landmark="picnic_table")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="picnic table", confidence=1.0, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.9, bbox=(20.0, 20.0, 30.0, 30.0), camera_id="cam_01", near_landmark="picnic table")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertIsNotNone(selected.landmark_detection)
        self.assertEqual(selected.landmark_detection.label, "picnic table")

    def test_vision_label_aliases(self):
        # test red mug -> mug
        parsed_mug = ParsedCommand(raw_command="머그", target="mug")
        batch_mug = DetectionBatch(
            camera_id="cam_01",
            detections=[Detection(label="red mug", confidence=1.0, bbox=(0,0,10,10), camera_id="cam_01")]
        )
        self.assertEqual(TargetSelector.select_target(parsed_mug, batch_mug).detection.label, "red mug")

        # test small white bottle -> sunblock
        parsed_sunblock = ParsedCommand(raw_command="썬크림", target="sunblock")
        batch_sunblock = DetectionBatch(
            camera_id="cam_01",
            detections=[Detection(label="small white bottle", confidence=1.0, bbox=(0,0,10,10), camera_id="cam_01")]
        )
        self.assertEqual(TargetSelector.select_target(parsed_sunblock, batch_sunblock).detection.label, "small white bottle")

    def test_target_candidate_filtering(self):
        parsed = ParsedCommand(raw_command="사람", target="person")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="tumbler", confidence=1.0, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
                Detection(label="person", confidence=0.8, bbox=(20.0, 20.0, 30.0, 30.0), camera_id="cam_01")
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.label, "person")

    def test_unknown_target_filtering(self):
        parsed = ParsedCommand(raw_command="zzzz", target="unknown")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(label="person", confidence=1.0, bbox=(10.0, 10.0, 50.0, 50.0), camera_id="cam_01"),
            ]
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNone(selected)


    def test_select_camera_landmark_fallback(self):
        # Target 'tumbler' is missing from all cameras. Landmark 'table' is present in cam_B.
        parsed = ParsedCommand(raw_command="테이블 텀블러", target="tumbler", landmark="table")
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[Detection(label="person", confidence=0.9, bbox=(10,10,50,50), camera_id="cam_A")]
        )
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[Detection(label="table", confidence=0.8, bbox=(10,10,50,50), camera_id="cam_B")]
        )
        batch_c = DetectionBatch(
            camera_id="cam_C",
            detections=[Detection(label="chair", confidence=0.9, bbox=(10,10,50,50), camera_id="cam_C")]
        )
        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b, batch_c])
        self.assertIsNotNone(selected_cam)
        self.assertEqual(selected_cam.camera_id, "cam_B")
        self.assertIn("fallback to landmark 'table'", selected_cam.reason)

    def test_select_camera_narrowing_fallback_to_all(self):
        # Target 'tumbler' is present in cam_C. Landmark 'table' is missing from all cameras.
        # narrow_cameras should fallback to all batches, allowing cam_C to be selected.
        parsed = ParsedCommand(raw_command="테이블 텀블러", target="tumbler", landmark="table")
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[Detection(label="person", confidence=0.9, bbox=(10,10,50,50), camera_id="cam_A")]
        )
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[Detection(label="chair", confidence=0.8, bbox=(10,10,50,50), camera_id="cam_B")]
        )
        batch_c = DetectionBatch(
            camera_id="cam_C",
            detections=[Detection(label="tumbler", confidence=0.9, bbox=(10,10,50,50), camera_id="cam_C")]
        )
        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b, batch_c])
        self.assertIsNotNone(selected_cam)
        self.assertEqual(selected_cam.camera_id, "cam_C")



    def test_select_camera_landmark_narrowing_target_positive(self):
        # target O / landmark X 카메라와 target X / landmark O 카메라가 같이 있을 때
        # target 카메라가 유지되어야 함.
        parsed = ParsedCommand(raw_command="테이블 위 텀블러", target="tumbler", landmark="table")

        # Cam A: Target O / Landmark X
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[Detection(label="tumbler", confidence=0.9, bbox=(10,10,50,50), camera_id="cam_A")]
        )
        # Cam B: Target X / Landmark O
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[Detection(label="table", confidence=0.8, bbox=(10,10,50,50), camera_id="cam_B")]
        )

        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b])
        self.assertIsNotNone(selected_cam)
        self.assertEqual(selected_cam.camera_id, "cam_A")

    def test_scene_fallback_success(self):
        """target 없음 + landmark 없음 + region_hint 있음 + matching scene_attributes 있음 -> scene evidence로 camera 선택 가능"""
        parsed = ParsedCommand(
            raw_command="주차장",
            target="umbrella",
            attributes={"area": "parking_lot"}
        )
        batch1 = DetectionBatch(
            camera_id="rig_1",
            detections=[Detection(label="bench", confidence=0.9, bbox=(10,10,20,20), camera_id="rig_1")],
            scene_attributes={}
        )
        batch2 = DetectionBatch(
            camera_id="rig_2",
            detections=[],
            scene_attributes={"parking_lot": 0.9}
        )
        selected = TargetSelector.select_camera(parsed, [batch1, batch2])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.camera_id, "rig_2")
        self.assertIn("Target missing, fallback to scene region_hint 'parking lot'", selected.reason)

    def test_scene_fallback_empty_attributes_fails_safely(self):
        """target 없음 + region_hint 있음 + scene_attributes={} -> 기존 bbox를 region으로 오인하지 않고 안전하게 실패"""
        parsed = ParsedCommand(
            raw_command="주차장",
            target="umbrella",
            attributes={"area": "parking_lot"}
        )
        batch = DetectionBatch(
            camera_id="rig_1",
            # If the vision model detects 'parking_lot' as a bbox but scene_attributes is empty
            detections=[Detection(label="parking_lot", confidence=0.9, bbox=(0,0,100,100), camera_id="rig_1")],
            scene_attributes={}
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        # It shouldn't fallback to the bbox because we removed bbox area matching. Score will be -2000.
        self.assertIsNone(selected)

    def test_scene_and_target_both_present(self):
        """target 있음 + region_hint 있음 + scene_attributes 있음 -> target + scene evidence가 함께 ranking에 사용됨"""
        parsed = ParsedCommand(
            raw_command="우산",
            target="umbrella",
            attributes={"area": "parking_lot"}
        )
        batch1 = DetectionBatch(
            camera_id="cam_no_parking",
            detections=[Detection(label="umbrella", confidence=0.8, bbox=(10,10,20,20), camera_id="cam_no_parking")],
            scene_attributes={}
        )
        batch2 = DetectionBatch(
            camera_id="cam_with_parking",
            detections=[Detection(label="umbrella", confidence=0.8, bbox=(10,10,20,20), camera_id="cam_with_parking")],
            scene_attributes={"parking_lot": 0.9}
        )
        selected = TargetSelector.select_camera(parsed, [batch1, batch2])
        self.assertEqual(selected.camera_id, "cam_with_parking")
        self.assertIn("Scene context match 'parking_lot'(+10)", selected.reason)

    def test_explicit_landmark_regression(self):
        """명시적 landmark가 있는 기존 command -> 기존 landmark/relation selection regression 없음"""
        parsed = ParsedCommand(
            raw_command="벤치 위의 우산",
            target="umbrella",
            landmark="bench",
            relation="on"
        )
        batch = DetectionBatch(
            camera_id="cam",
            detections=[
                Detection(label="umbrella", confidence=0.8, bbox=(10,0,20,10), camera_id="cam"),
                Detection(label="bench", confidence=0.9, bbox=(0,10,30,20), camera_id="cam")
            ],
            scene_attributes={"parking_lot": 0.9}  # unrelated scene, shouldn't affect explicit landmark
        )
        target = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(target)
        self.assertEqual(target.landmark_detection.label, "bench")
        self.assertIn("Relation match 'on'", target.match_reason)

    def test_implicit_anchor_filters_dynamic(self):
        """implicit anchor -> target과 dynamic object 제외"""
        parsed = ParsedCommand(
            raw_command="주차장에 떨어진 텀블러",
            target="tumbler",
            attributes={"area": "parking_lot"}
        )
        target_det = Detection(label="tumbler", confidence=0.9, bbox=(10,10,20,20), camera_id="cam")
        person_det = Detection(label="person", confidence=0.9, bbox=(0,0,200,200), camera_id="cam") # large dynamic
        trash_can_det = Detection(label="trash_can", confidence=0.8, bbox=(50,50,100,100), camera_id="cam") # smaller static
        
        batch = DetectionBatch(
            camera_id="cam",
            detections=[target_det, person_det, trash_can_det],
            scene_attributes={"parking_lot": 0.9}
        )
        target = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(target)
        # Person is dynamic and should be penalized, so trash_can is selected as anchor
        self.assertEqual(target.landmark, "trash_can")
        self.assertEqual(target.landmark_detection, trash_can_det)

    def test_implicit_anchor_no_candidate(self):
        """implicit anchor 후보가 없음 -> 임의 객체 생성 없이 None"""
        parsed = ParsedCommand(
            raw_command="주차장에 떨어진 텀블러",
            target="tumbler",
            attributes={"area": "parking_lot"}
        )
        target_det = Detection(label="tumbler", confidence=0.9, bbox=(10,10,20,20), camera_id="cam")
        batch = DetectionBatch(
            camera_id="cam",
            detections=[target_det], # no other objects
            scene_attributes={"parking_lot": 0.9}
        )
        target = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(target)
        self.assertIsNone(target.landmark)
        self.assertIsNone(target.landmark_detection)

    def test_scene_attributes_unrelated_ignored(self):
        """scene_attributes에 unrelated scene만 존재 -> region match로 취급하지 않음"""
        parsed = ParsedCommand(
            raw_command="주차장",
            target="umbrella",
            attributes={"area": "parking_lot"}
        )
        batch = DetectionBatch(
            camera_id="rig_1",
            detections=[],
            scene_attributes={"lobby": 0.9}
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNone(selected)


if __name__ == "__main__":
    unittest.main()

