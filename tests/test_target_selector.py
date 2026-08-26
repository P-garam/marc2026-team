"""Unit tests for agent.target_selector.TargetSelector (compatible with unittest & pytest)."""

import unittest
from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget, normalize_label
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

    def test_small_red_mug_raw_label_matches_canonical_mug_target(self):
        parsed = ParsedCommand(raw_command="머그", target="mug")
        batch = DetectionBatch(
            camera_id="cam_01",
            detections=[
                Detection(
                    label="small red mug",
                    confidence=1.0,
                    bbox=(0, 0, 10, 10),
                    camera_id="cam_01",
                )
            ],
        )
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.detection.label, "small red mug")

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

    def test_select_camera_fire_hydrant_matches_hydrant_landmark(self):
        """Vision 'fire hydrant' must match Parser landmark 'hydrant' (lf03 contract)."""
        parsed = ParsedCommand(
            raw_command="Find the tumbler near the fire hydrant.",
            target="tumbler",
            landmark="hydrant",
            relation="near",
        )
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[
                Detection(
                    label="fire hydrant",
                    confidence=0.55,
                    bbox=(10.0, 10.0, 40.0, 80.0),
                    camera_id="cam_A",
                ),
            ],
        )
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(10.0, 10.0, 50.0, 50.0),
                    camera_id="cam_B",
                ),
            ],
        )
        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b])
        self.assertIsNotNone(selected_cam)
        self.assertEqual(selected_cam.camera_id, "cam_A")
        self.assertIn("fallback to landmark", selected_cam.reason)

    def test_select_camera_no_hydrant_evidence_still_none(self):
        parsed = ParsedCommand(
            raw_command="Find the tumbler near the fire hydrant.",
            target="tumbler",
            landmark="hydrant",
            relation="near",
        )
        batch_a = DetectionBatch(
            camera_id="cam_A",
            detections=[
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(10.0, 10.0, 50.0, 50.0),
                    camera_id="cam_A",
                ),
            ],
        )
        batch_b = DetectionBatch(
            camera_id="cam_B",
            detections=[
                Detection(
                    label="bench",
                    confidence=0.8,
                    bbox=(10.0, 10.0, 50.0, 50.0),
                    camera_id="cam_B",
                ),
            ],
        )
        selected_cam = TargetSelector.select_camera(parsed, [batch_a, batch_b])
        self.assertIsNone(selected_cam)


class SceneAttributesConsumerTests(unittest.TestCase):
    """Independent coverage for DetectionBatch.scene_attributes consumption."""

    def test_scene_fallback_when_target_and_landmark_missing(self):
        parsed = ParsedCommand(
            raw_command="object in a parking lot",
            target="umbrella",
            landmark=None,
            attributes={"area": "parking_lot"},
        )
        batch = DetectionBatch(
            camera_id="cam_scene",
            detections=[],
            scene_attributes={"parking_lot": 0.82},
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.camera_id, "cam_scene")
        self.assertIn("fallback to scene_attributes", selected.reason)
        self.assertLess(selected.score, 0.0)

    def test_no_scene_fallback_when_scene_attributes_empty(self):
        parsed = ParsedCommand(
            raw_command="object in a parking lot",
            target="umbrella",
            landmark=None,
            attributes={"area": "parking_lot"},
        )
        batch = DetectionBatch(
            camera_id="cam_empty",
            detections=[
                Detection(
                    label="person",
                    confidence=0.9,
                    bbox=(10.0, 10.0, 20.0, 20.0),
                    camera_id="cam_empty",
                )
            ],
            scene_attributes={},
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNone(selected)

    def test_no_scene_fallback_for_unrelated_scene_only(self):
        parsed = ParsedCommand(
            raw_command="object in a parking lot",
            target="umbrella",
            landmark=None,
            attributes={"area": "parking_lot"},
        )
        batch = DetectionBatch(
            camera_id="cam_road",
            detections=[],
            scene_attributes={"road": 0.91},
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNone(selected)

    def test_target_ranking_gets_scene_context_bonus(self):
        parsed = ParsedCommand(
            raw_command="umbrella in parking lot",
            target="umbrella",
            landmark=None,
            attributes={"area": "parking_lot"},
        )
        with_scene = DetectionBatch(
            camera_id="cam_match",
            detections=[
                Detection(
                    label="umbrella",
                    confidence=0.70,
                    bbox=(40.0, 40.0, 60.0, 80.0),
                    camera_id="cam_match",
                )
            ],
            scene_attributes={"parking_lot": 0.80},
        )
        without_scene = DetectionBatch(
            camera_id="cam_plain",
            detections=[
                Detection(
                    label="umbrella",
                    confidence=0.70,
                    bbox=(40.0, 40.0, 60.0, 80.0),
                    camera_id="cam_plain",
                )
            ],
            scene_attributes={},
        )
        selected = TargetSelector.select_camera(parsed, [without_scene, with_scene])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.camera_id, "cam_match")
        self.assertIn("Scene context match", selected.reason)

        target = TargetSelector.select_target(parsed, with_scene)
        self.assertIsNotNone(target)
        self.assertIn("Scene context match", target.match_reason)

    def test_detection_label_alone_is_not_scene_evidence(self):
        parsed = ParsedCommand(
            raw_command="object in a parking lot",
            target="umbrella",
            landmark=None,
            attributes={"area": "parking_lot"},
        )
        batch = DetectionBatch(
            camera_id="cam_bbox_only",
            detections=[
                Detection(
                    label="parking_lot",
                    confidence=0.95,
                    bbox=(0.0, 0.0, 100.0, 100.0),
                    camera_id="cam_bbox_only",
                )
            ],
            scene_attributes={},
        )
        self.assertEqual(TargetSelector._get_scene_score(parsed, batch), 0.0)
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNone(selected)

    def test_explicit_landmark_fallback_unchanged_with_scene_attrs(self):
        parsed = ParsedCommand(
            raw_command="tumbler on table",
            target="tumbler",
            landmark="table",
            attributes={"area": "parking_lot"},
        )
        batch = DetectionBatch(
            camera_id="cam_landmark",
            detections=[
                Detection(
                    label="table",
                    confidence=0.80,
                    bbox=(10.0, 10.0, 50.0, 50.0),
                    camera_id="cam_landmark",
                )
            ],
            scene_attributes={"parking_lot": 0.99},
        )
        selected = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNotNone(selected)
        self.assertEqual(selected.camera_id, "cam_landmark")
        self.assertIn("fallback to landmark 'table'", selected.reason)
        self.assertNotIn("scene_attributes", selected.reason)

    def test_explicit_landmark_and_target_still_select(self):
        parsed = ParsedCommand(
            raw_command="tumbler near table",
            target="tumbler",
            landmark="table",
            relation="near",
        )
        batch = DetectionBatch(
            camera_id="cam_pair",
            detections=[
                Detection(
                    label="tumbler",
                    confidence=0.85,
                    bbox=(20.0, 20.0, 40.0, 40.0),
                    camera_id="cam_pair",
                ),
                Detection(
                    label="table",
                    confidence=0.90,
                    bbox=(10.0, 10.0, 80.0, 80.0),
                    camera_id="cam_pair",
                ),
            ],
            scene_attributes={"parking_lot": 0.5},
        )
        selected_cam = TargetSelector.select_camera(parsed, [batch])
        self.assertIsNotNone(selected_cam)
        self.assertEqual(selected_cam.camera_id, "cam_pair")
        selected = TargetSelector.select_target(parsed, batch)
        self.assertIsNotNone(selected)
        self.assertEqual(normalize_label(selected.detection.label), "tumbler")

    def test_scene_attributes_default_empty_dict(self):
        batch = DetectionBatch(camera_id="cam_default", detections=[])
        self.assertEqual(batch.scene_attributes, {})


class TestRankCameras(unittest.TestCase):
    """Top-K ranking must reuse legacy select_camera scores (no new weights)."""

    def _det(self, camera_id, label, conf, bbox=(10, 10, 50, 50)):
        return Detection(
            label=label,
            confidence=conf,
            bbox=bbox,
            camera_id=camera_id,
        )

    def _batch(self, camera_id, detections, scene_attributes=None):
        return DetectionBatch(
            camera_id=camera_id,
            detections=tuple(detections),
            scene_attributes=dict(scene_attributes or {}),
        )

    def test_rank_top1_equals_select_camera(self):
        parsed = ParsedCommand(
            raw_command="x",
            target="mug",
            landmark="bench",
            relation="near",
        )
        batches = [
            self._batch(
                "cam_a",
                [
                    self._det("cam_a", "mug", 0.40),
                    self._det("cam_a", "bench", 0.50),
                ],
            ),
            self._batch(
                "cam_b",
                [
                    self._det("cam_b", "mug", 0.90),
                    self._det("cam_b", "bench", 0.50),
                ],
            ),
            self._batch("cam_c", [self._det("cam_c", "bench", 0.99)]),
        ]
        selected = TargetSelector.select_camera(parsed, batches)
        ranked = TargetSelector.rank_cameras(parsed, batches)
        self.assertIsNotNone(selected)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0].camera_id, selected.camera_id)
        self.assertEqual(ranked[0].score, selected.score)
        self.assertEqual(ranked[0].reason, selected.reason)
        self.assertEqual(
            ranked[0].detection_batch.camera_id,
            selected.detection_batch.camera_id,
        )

    def test_score_ordering_two_valid_cameras(self):
        parsed = ParsedCommand(raw_command="x", target="mug")
        batches = [
            self._batch("cam_low", [self._det("cam_low", "mug", 0.20)]),
            self._batch("cam_high", [self._det("cam_high", "mug", 0.80)]),
        ]
        ranked = TargetSelector.rank_cameras(parsed, batches)
        self.assertEqual([c.camera_id for c in ranked], ["cam_high", "cam_low"])
        self.assertGreater(ranked[0].score, ranked[1].score)

    def test_stable_tie_keeps_first_seen(self):
        parsed = ParsedCommand(raw_command="x", target="mug")
        batches = [
            self._batch("cam_first", [self._det("cam_first", "mug", 0.50)]),
            self._batch("cam_second", [self._det("cam_second", "mug", 0.50)]),
        ]
        selected = TargetSelector.select_camera(parsed, batches)
        ranked = TargetSelector.rank_cameras(parsed, batches)
        self.assertEqual(selected.camera_id, "cam_first")
        self.assertEqual(ranked[0].camera_id, "cam_first")
        self.assertEqual(ranked[1].camera_id, "cam_second")
        self.assertEqual(ranked[0].score, ranked[1].score)

    def test_limit_1_and_2(self):
        parsed = ParsedCommand(raw_command="x", target="mug")
        batches = [
            self._batch("cam_a", [self._det("cam_a", "mug", 0.30)]),
            self._batch("cam_b", [self._det("cam_b", "mug", 0.60)]),
            self._batch("cam_c", [self._det("cam_c", "mug", 0.90)]),
        ]
        self.assertEqual(
            [c.camera_id for c in TargetSelector.rank_cameras(parsed, batches, limit=1)],
            ["cam_c"],
        )
        self.assertEqual(
            [c.camera_id for c in TargetSelector.rank_cameras(parsed, batches, limit=2)],
            ["cam_c", "cam_b"],
        )

    def test_limit_clamped_by_candidate_count(self):
        parsed = ParsedCommand(raw_command="x", target="mug")
        batches = [
            self._batch("cam_a", [self._det("cam_a", "mug", 0.40)]),
            self._batch("cam_b", [self._det("cam_b", "mug", 0.70)]),
        ]
        ranked = TargetSelector.rank_cameras(parsed, batches, limit=99)
        self.assertEqual(len(ranked), 2)

    def test_no_valid_candidates_empty(self):
        parsed = ParsedCommand(raw_command="x", target="mug")
        batches = [
            self._batch("cam_empty", []),
            self._batch("cam_other", [self._det("cam_other", "bench", 0.90)]),
        ]
        self.assertEqual(TargetSelector.rank_cameras(parsed, batches), [])
        self.assertIsNone(TargetSelector.select_camera(parsed, batches))

    def test_landmark_fallback_ranking_preserved(self):
        parsed = ParsedCommand(
            raw_command="x",
            target="mug",
            landmark="bench",
            relation="near",
        )
        batches = [
            self._batch("cam_empty", []),
            self._batch("cam_lm", [self._det("cam_lm", "bench", 0.80)]),
        ]
        ranked = TargetSelector.rank_cameras(parsed, batches)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0].camera_id, "cam_lm")
        self.assertIn("fallback to landmark", ranked[0].reason)
        selected = TargetSelector.select_camera(parsed, batches)
        self.assertEqual(selected.camera_id, ranked[0].camera_id)

    def test_scene_attributes_ranking_preserved(self):
        parsed = ParsedCommand(
            raw_command="x",
            target="mug",
            attributes={"area": "parking_lot"},
        )
        batches = [
            self._batch("cam_empty", []),
            self._batch(
                "cam_scene",
                [],
                scene_attributes={"parking_lot": 0.82},
            ),
        ]
        ranked = TargetSelector.rank_cameras(parsed, batches)
        self.assertEqual(ranked[0].camera_id, "cam_scene")
        self.assertIn("scene_attributes", ranked[0].reason)

    def test_on_near_relation_regression(self):
        for relation in ("on", "near"):
            parsed = ParsedCommand(
                raw_command="x",
                target="mug",
                landmark="bench",
                relation=relation,
            )
            good = self._batch(
                "cam_good",
                [
                    self._det("cam_good", "mug", 0.50, bbox=(40, 10, 60, 30)),
                    self._det("cam_good", "bench", 0.70, bbox=(30, 30, 70, 80)),
                ],
            )
            weak = self._batch(
                "cam_weak",
                [
                    self._det("cam_weak", "mug", 0.50, bbox=(200, 200, 220, 220)),
                    self._det("cam_weak", "bench", 0.70, bbox=(30, 30, 70, 80)),
                ],
            )
            ranked = TargetSelector.rank_cameras(parsed, [weak, good])
            selected = TargetSelector.select_camera(parsed, [weak, good])
            self.assertEqual(ranked[0].camera_id, selected.camera_id)
            self.assertEqual(ranked[0].score, selected.score)


class SceneMagnitudeRankingTests(unittest.TestCase):
    """P1.1: preserve positive scene magnitude (scene_score * 100) across ranking paths."""

    AREA = "parking_lot"

    def _parsed(self, *, landmark=None, relation=None):
        return ParsedCommand(
            raw_command="x",
            target="umbrella",
            landmark=landmark,
            relation=relation,
            attributes={"area": self.AREA},
        )

    def _det(self, camera_id, label, conf, bbox=(20.0, 20.0, 40.0, 40.0)):
        return Detection(
            label=label,
            confidence=conf,
            bbox=bbox,
            camera_id=camera_id,
        )

    def _batch(self, camera_id, detections, scene_score=None, scene_key=None):
        attrs = {}
        if scene_score is not None:
            attrs[scene_key or self.AREA] = scene_score
        return DetectionBatch(
            camera_id=camera_id,
            detections=tuple(detections),
            scene_attributes=attrs,
        )

    def _raw_score(self, parsed, batch):
        scored = TargetSelector._score_camera_batch(parsed, batch)
        self.assertIsNotNone(scored)
        return scored[0]

    def test_target_no_landmark_preserves_scene_magnitude(self):
        parsed = self._parsed()
        dets = [self._det("cam", "umbrella", 0.50)]
        score_a = self._raw_score(parsed, self._batch("cam_a", dets, 0.30))
        score_b = self._raw_score(parsed, self._batch("cam_b", dets, 0.15))
        # base: 50 + 50 = 100; bonus: scene * 100
        self.assertEqual(score_a, 130.0)
        self.assertEqual(score_b, 115.0)
        self.assertGreater(score_a, score_b)

    def test_target_and_landmark_preserves_scene_magnitude(self):
        parsed = self._parsed(landmark="bench", relation="near")
        dets = [
            self._det("cam", "umbrella", 0.50, bbox=(20.0, 20.0, 40.0, 40.0)),
            self._det("cam", "bench", 0.70, bbox=(10.0, 10.0, 80.0, 80.0)),
        ]
        score_a = self._raw_score(parsed, self._batch("cam_a", dets, 0.30))
        score_b = self._raw_score(parsed, self._batch("cam_b", dets, 0.15))
        # base: 50+50+45+30 = 175; bonus: scene * 100
        self.assertEqual(score_a, 205.0)
        self.assertEqual(score_b, 190.0)
        self.assertGreater(score_a, score_b)

    def test_landmark_only_preserves_scene_magnitude(self):
        parsed = self._parsed(landmark="bench")
        dets = [self._det("cam", "bench", 0.70)]
        score_a = self._raw_score(parsed, self._batch("cam_a", dets, 0.30))
        score_b = self._raw_score(parsed, self._batch("cam_b", dets, 0.15))
        # base: 70 - 1000 = -930; bonus: scene * 100
        self.assertEqual(score_a, -900.0)
        self.assertEqual(score_b, -915.0)
        self.assertGreater(score_a, score_b)

    def test_scene_only_fallback_unchanged_magnitude(self):
        parsed = self._parsed()
        score_a = self._raw_score(parsed, self._batch("cam_a", [], 0.30))
        score_b = self._raw_score(parsed, self._batch("cam_b", [], 0.15))
        self.assertEqual(score_a, -970.0)
        self.assertEqual(score_b, -985.0)
        self.assertGreater(score_a, score_b)

    def test_equal_scene_keeps_visual_evidence_order(self):
        parsed = self._parsed()
        weak = self._batch("cam_weak", [self._det("cam_weak", "umbrella", 0.40)], 0.25)
        strong = self._batch("cam_strong", [self._det("cam_strong", "umbrella", 0.80)], 0.25)
        ranked = TargetSelector.rank_cameras(parsed, [weak, strong])
        self.assertEqual([c.camera_id for c in ranked], ["cam_strong", "cam_weak"])
        self.assertEqual(ranked[0].score, 155.0)  # 80+50+25
        self.assertEqual(ranked[1].score, 115.0)  # 40+50+25

    def test_scene_absent_matches_pre_magnitude_ranking(self):
        parsed = self._parsed()
        weak = self._batch("cam_weak", [self._det("cam_weak", "umbrella", 0.40)])
        strong = self._batch("cam_strong", [self._det("cam_strong", "umbrella", 0.80)])
        ranked = TargetSelector.rank_cameras(parsed, [weak, strong])
        self.assertEqual([c.camera_id for c in ranked], ["cam_strong", "cam_weak"])
        self.assertEqual(ranked[0].score, 130.0)  # 80+50, no scene bonus
        self.assertEqual(ranked[1].score, 90.0)

    def test_scene_zero_no_bonus(self):
        parsed = self._parsed()
        batch = self._batch("cam", [self._det("cam", "umbrella", 0.50)], 0.0)
        self.assertEqual(self._raw_score(parsed, batch), 100.0)

    def test_scene_negative_no_penalty_on_target_path(self):
        parsed = self._parsed()
        # _get_scene_score never promotes negatives above 0; consumer must also
        # refuse to invent a penalty if a negative magnitude is passed through.
        self.assertEqual(TargetSelector._scene_evidence_bonus(-0.20), 0.0)
        det = self._det("cam", "umbrella", 0.50)
        score, _ = TargetSelector.score_pair(det, None, parsed, scene_score=-0.20)
        self.assertEqual(score, 100.0)
        batch = self._batch("cam", [det], -0.20)
        self.assertEqual(self._raw_score(parsed, batch), 100.0)

    def test_unrelated_scene_key_no_bonus(self):
        parsed = self._parsed()
        batch = self._batch(
            "cam",
            [self._det("cam", "umbrella", 0.50)],
            scene_score=0.90,
            scene_key="road",
        )
        self.assertEqual(TargetSelector._get_scene_score(parsed, batch), 0.0)
        self.assertEqual(self._raw_score(parsed, batch), 100.0)


if __name__ == "__main__":
    unittest.main()

