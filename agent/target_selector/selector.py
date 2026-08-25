"""Target selection logic for MARC 2026 Stage 1.

Takes structured `ParsedCommand` and candidate `Detection` lists from VisionDetector,
applies multi-criteria scoring (label confidence, landmark proximity, situation severity, color matching),
and computes ground-contact representative pixels for high-precision 3D back-projection.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple, Sequence

from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget, normalize_label

logger = logging.getLogger(__name__)


@dataclass
class CameraSelection:
    """Target Selector output for Camera Selection: the chosen camera and its batch."""
    camera_id: str
    score: float
    reason: str
    detection_batch: DetectionBatch


class TargetSelector:
    """Advanced scoring and selection algorithm for Stage 1 grounding."""

    @classmethod
    def check_relation(cls, target_bbox: Tuple[float, float, float, float], landmark_bbox: Tuple[float, float, float, float], relation: str) -> Optional[bool]:
        """Check if target and landmark satisfy the given relation based on 2D bounding boxes. Returns None if relation is unsupported."""
        tx_min, ty_min, tx_max, ty_max = target_bbox
        lx_min, ly_min, lx_max, ly_max = landmark_bbox

        t_cx = (tx_min + tx_max) / 2.0
        t_cy = (ty_min + ty_max) / 2.0
        l_cx = (lx_min + lx_max) / 2.0
        l_cy = (ly_min + ly_max) / 2.0

        t_width = tx_max - tx_min
        t_height = ty_max - ty_min
        l_width = lx_max - lx_min
        l_height = ly_max - ly_min

        relation = relation.lower()
        if relation == "left":
            return t_cx < l_cx
        elif relation == "right":
            return t_cx > l_cx
        elif relation in ("near", "beside"):
            import math
            dist = math.hypot(t_cx - l_cx, t_cy - l_cy)
            # Threshold: max dimension of the landmark * 2.0 as heuristic
            threshold = max(l_width, l_height) * 2.0
            is_close = dist <= threshold

            if is_close and relation == "beside":
                bottom_diff = abs(ty_max - ly_max)
                if bottom_diff > l_height * 0.4:
                    return False

            return is_close
        elif relation in ("on", "above"):
            # Target's bottom should be near the landmark's top.
            # We allow target's bottom to be within the upper half of the landmark bounding box
            # to account for 3D projection/overlapping.
            y_match = abs(ty_max - ly_min) <= (l_height * 0.5)
            # Horizontally, target center should be within landmark bounds (with some margin)
            x_match = (t_cx >= lx_min - t_width) and (t_cx <= lx_max + t_width)
            return y_match and x_match

        return None

    @classmethod
    def score_pair(
        cls,
        target_cand: Detection,
        landmark_cand: Optional[Detection],
        parsed_command: ParsedCommand,
        has_region_hint: bool = False
    ) -> Tuple[float, List[str]]:
        """Score a specific (target, landmark) pair."""
        score = target_cand.confidence * 100.0
        reasons = [f"Base conf({round(target_cand.confidence, 2)})"]

        target_type = normalize_label(parsed_command.target)
        desired_landmark = normalize_label(parsed_command.landmark) if parsed_command.landmark else None
        desired_situation = (parsed_command.situation or "normal").lower()
        attributes = parsed_command.attributes or {}

        # 1. Label match (Primary weight)
        cand_label = normalize_label(target_cand.label)
        if cand_label == target_type:
            score += 50.0
            reasons.append("Label match(+50)")
        else:
            score -= 60.0
            reasons.append("Label mismatch(-60)")

        # 2. Situation matching for human targets
        cand_situation = (target_cand.situation or "").lower()
        if cand_situation and cand_situation == desired_situation and desired_situation != "normal":
            score += 35.0
            reasons.append(f"SAR match '{desired_situation}'(+35)")
        elif cand_situation and desired_situation != "normal":
            score -= 15.0

        # 3. Landmark proximity & relation verification
        if desired_landmark:
            if landmark_cand:
                # We have a specific landmark detection to pair with
                score += 45.0
                reasons.append(f"Proximity to '{desired_landmark}'(+45)")

                if parsed_command.relation:
                    rel_match = cls.check_relation(target_cand.bbox, landmark_cand.bbox, parsed_command.relation)
                    if rel_match is True:
                        score += 30.0
                        reasons.append(f"Relation match '{parsed_command.relation}'(+30)")
                    elif rel_match is False:
                        score -= 20.0
                        reasons.append(f"Relation mismatch '{parsed_command.relation}'(-20)")

                # Add vision's near_landmark hint if available to disambiguate multiple targets
                cand_landmark = normalize_label(target_cand.near_landmark)
                if cand_landmark == desired_landmark:
                    score += 15.0
                    reasons.append("Vision near_landmark match(+15)")

            else:
                # Fallback to Vision's near_landmark if no explicit landmark_cand is paired
                cand_landmark = normalize_label(target_cand.near_landmark)
                if desired_landmark == cand_landmark:
                    score += 45.0
                    reasons.append(f"Proximity to '{desired_landmark}' (Vision)(+45)")
                else:
                    score -= 10.0
        else:
            # 3-1. Implicit Anchor Grounding
            # If no explicit landmark was given (e.g. area-only), we can use the target's near_landmark as an implicit anchor.
            if target_cand.near_landmark:
                score += 20.0
                reasons.append(f"Implicit scene anchor '{target_cand.near_landmark}'(+20)")

            # 3-2. Scene Context (Region Hint)
            # If the vision model detected the region_hint anywhere in the scene, boost this target slightly.
            if has_region_hint:
                score += 10.0
                region_name = attributes.get("area", "region")
                reasons.append(f"Scene context match '{region_name}'(+10)")

        # 4. Attribute matching
        cand_attr = target_cand.attributes or {}
        if "landmark_color" in attributes and "landmark_color" in cand_attr:
            if attributes["landmark_color"] == cand_attr["landmark_color"]:
                score += 20.0
                reasons.append("Color match(+20)")

        return score, reasons

    @classmethod
    def discover_salient_anchor(
        cls,
        detection_batch: DetectionBatch,
        target_cand: Optional[Detection] = None
    ) -> Optional[Detection]:
        """Discover the most salient background/structural object to act as a scene anchor.
        
        Evaluates detections based on their bounding box area and confidence, 
        penalizing dynamic objects like 'person' to prefer structural landmarks.
        """
        best_anchor = None
        best_salience = -1.0
        
        dynamic_labels = {"person", "dog", "cat", "bicycle", "car"}  # 'car' might be static but often moves. Let's penalize person/animals first.
        # Wait, the user mentioned police_car as a good anchor. We shouldn't penalize all cars.
        dynamic_labels = {"person", "dog", "cat", "bird"}

        for det in detection_batch.detections:
            if target_cand and det is target_cand:
                continue
            
            # Area calculation
            w = max(0, det.bbox[2] - det.bbox[0])
            h = max(0, det.bbox[3] - det.bbox[1])
            area = w * h
            if area <= 0:
                continue

            salience = area * det.confidence
            
            # Penalize or exclude dynamic objects
            if normalize_label(det.label) in dynamic_labels:
                continue
                
            if salience > best_salience:
                best_salience = salience
                best_anchor = det
                
        return best_anchor

    @classmethod
    def select_target(
        cls,
        parsed_command: ParsedCommand,
        detection_batch: DetectionBatch
    ) -> Optional[SelectedTarget]:
        """Select the best matching target candidate from detections."""
        if not detection_batch.detections:
            return None

        desired_landmark = normalize_label(parsed_command.landmark) if parsed_command.landmark else None
        target_type = normalize_label(parsed_command.target)

        det_labels = [det.label for det in detection_batch.detections]
        logger.info(f"[TargetSelection Debug] camera_id={detection_batch.camera_id} received {len(det_labels)} detections: {det_labels}")

        target_cands = []
        landmark_cands = []

        for det in detection_batch.detections:
            cand_label = normalize_label(det.label)
            if cand_label == target_type:
                target_cands.append(det)
            if desired_landmark and cand_label == desired_landmark:
                landmark_cands.append(det)

        # If no explicit landmark candidates found, add a None so we still evaluate targets
        if not landmark_cands:
            landmark_cands = [None]

        best_target = None
        best_landmark = None
        highest_score = -1000.0
        best_reason = ""

        region_hint = parsed_command.attributes.get("area") if parsed_command.attributes else None
        has_region_hint = False
        if region_hint:
            norm_region = normalize_label(region_hint)
            for k, v in detection_batch.scene_attributes.items():
                if normalize_label(k) == norm_region and v > 0.0:
                    has_region_hint = True
                    break

        for t_cand in target_cands:
            for l_cand in landmark_cands:
                score, reasons = cls.score_pair(t_cand, l_cand, parsed_command, has_region_hint=has_region_hint)
                if score > highest_score:
                    highest_score = score
                    best_target = t_cand
                    best_landmark = l_cand
                    best_reason = ", ".join(reasons)

        logger.info(
            f"[TargetSelection Debug] camera_id={detection_batch.camera_id} | target={target_type} | "
            f"region_hint={region_hint} | has_region_hint={has_region_hint} | "
            f"final_score={round(highest_score, 2)} | reason={best_reason}"
        )

        if best_target is None:
            return None

        # 앵커 동적 발굴: 명시적 랜드마크가 없지만 region_hint로 인해 씬 컨텍스트가 활성화되었을 경우
        final_landmark = parsed_command.landmark
        final_relation = parsed_command.relation

        if not final_landmark and has_region_hint:
            salient_anchor = cls.discover_salient_anchor(detection_batch, target_cand=best_target)
            if salient_anchor:
                best_landmark = salient_anchor
                final_landmark = salient_anchor.label
                final_relation = "in"  # 'parking_lot' 등의 area 안에 있는 가장 눈에 띄는 객체를 앵커로 삼음
                logger.info(f"[TargetSelection Debug] Discovered salient anchor: {final_landmark}")

        # Implicit scene anchor dynamic promotion (Vision fallback)
        if not final_landmark and best_target.near_landmark:
            final_landmark = best_target.near_landmark
            final_relation = "near"

            # Try to resolve landmark_detection for this implicit anchor
            if best_landmark is None:
                implicit_l = normalize_label(final_landmark)
                for det in detection_batch.detections:
                    if normalize_label(det.label) == implicit_l:
                        best_landmark = det
                        break

        rep_pixel = cls.get_representative_pixel(best_target)

        return SelectedTarget(
            detection=best_target,
            representative_pixel=rep_pixel,
            selection_score=round(highest_score, 2),
            landmark_detection=best_landmark,
            match_reason=best_reason,
            landmark=final_landmark,
            relation=final_relation,
            situation=parsed_command.situation
        )

    @classmethod
    def narrow_cameras(
        cls,
        parsed_command: ParsedCommand,
        batches: Sequence[DetectionBatch]
    ) -> Sequence[DetectionBatch]:
        """Narrow down camera candidates based on the parsed landmark.

        If a landmark is specified, filters the candidate cameras to only those
        that detect the landmark in the lightweight vision pass. If the landmark
        is not detected in any camera, falls back to the original full batches.
        """
        desired_landmark = normalize_label(parsed_command.landmark) if parsed_command.landmark else None
        target_type = normalize_label(parsed_command.target) if parsed_command.target else None

        if not desired_landmark:
            return batches

        # target-positive 카메라가 하나라도 있으면 기존 target 기반 selection을 그대로 사용
        if target_type:
            has_target = False
            for batch in batches:
                if batch.detections and any(normalize_label(det.label) == target_type for det in batch.detections):
                    has_target = True
                    break
            if has_target:
                return batches

        narrowed = []
        for batch in batches:
            if not batch.detections:
                continue
            has_landmark = any(
                normalize_label(det.label) == desired_landmark
                for det in batch.detections
            )
            if has_landmark:
                narrowed.append(batch)

        if not narrowed:
            # Fallback to original batches if landmark is not found to avoid losing the target
            return batches

        return narrowed

    @classmethod
    def select_camera(
        cls,
        parsed_command: ParsedCommand,
        batches: Sequence[DetectionBatch]
    ) -> Optional[CameraSelection]:
        """Select the best camera among multiple DetectionBatches."""
        best_batch = None
        best_score = -2000.0
        best_reason = ""
        best_camera_id = ""

        # 1. Landmark 기반 카메라 후보 축소 (Camera Narrowing)
        narrowed_batches = cls.narrow_cameras(parsed_command, batches)

        for batch in narrowed_batches:
            if not batch.detections and not batch.scene_attributes:
                continue

            desired_landmark = normalize_label(parsed_command.landmark) if parsed_command.landmark else None
            target_type = normalize_label(parsed_command.target)

            det_labels = [det.label for det in batch.detections]
            logger.info(f"[CameraSelection Debug] camera_id={batch.camera_id} received {len(det_labels)} detections: {det_labels}")

            target_cands = []
            landmark_cands = []
            for det in batch.detections:
                cand_label = normalize_label(det.label)
                if cand_label == target_type:
                    target_cands.append(det)
                if desired_landmark and cand_label == desired_landmark:
                    landmark_cands.append(det)

            if not landmark_cands:
                landmark_cands = [None]

            region_hint = parsed_command.attributes.get("area") if parsed_command.attributes else None
            has_region_hint = False
            scene_score = 0.0
            if region_hint:
                norm_region = normalize_label(region_hint)
                for k, v in batch.scene_attributes.items():
                    if normalize_label(k) == norm_region:
                        if v > scene_score:
                            scene_score = v
                if scene_score > 0.0:
                    has_region_hint = True

            batch_highest_score = -2000.0
            batch_best_reason = ""

            if not target_cands and desired_landmark and landmark_cands and landmark_cands[0] is not None:
                # 타겟이 Lightweight에서 누락되었지만 랜드마크는 탐지된 경우의 Fallback 스코어 부여
                # 실제 타겟 탐지 스코어보다는 낮지만, 아무것도 없는(-2000.0) 상태보다는 높게 설정
                for l_cand in landmark_cands:
                    score = (l_cand.confidence * 100.0) - 1000.0
                    if score > batch_highest_score:
                        batch_highest_score = score
                        batch_best_reason = f"Target missing, fallback to landmark '{l_cand.label}' conf({round(l_cand.confidence, 2)})"
            elif not target_cands and not desired_landmark and has_region_hint:
                # 타겟도 명시적 랜드마크도 없지만 region_hint가 scene_attributes에서 탐지된 경우 Fallback 스코어 부여
                score = (scene_score * 100.0) - 1000.0
                if score > batch_highest_score:
                    batch_highest_score = score
                    batch_best_reason = f"Target missing, fallback to scene region_hint '{norm_region}' conf({round(scene_score, 2)})"
            else:
                for t_cand in target_cands:
                    for l_cand in landmark_cands:
                        score, reasons = cls.score_pair(t_cand, l_cand, parsed_command, has_region_hint=has_region_hint)
                        if score > batch_highest_score:
                            batch_highest_score = score
                            batch_best_reason = ", ".join(reasons)

            logger.info(
                f"[CameraSelection Debug] camera_id={batch.camera_id} | region_hint={region_hint} | "
                f"has_scene_hint={has_region_hint} (score={round(scene_score, 2)}) | "
                f"final_score={round(batch_highest_score, 2)} | reason={batch_best_reason}"
            )

            if batch_highest_score > best_score:
                best_score = batch_highest_score
                best_batch = batch
                best_reason = batch_best_reason
                best_camera_id = batch.camera_id
            elif batch_highest_score == best_score and batch_highest_score > -2000.0:
                # Tie bias 로깅: 동일 점수 발생 시 기존대로 첫 번째 카메라가 유지됨을 명시
                logger.debug(
                    "CameraSelector tie bias: camera_id=%s has same score %.2f as best_camera_id=%s. "
                    "Keeping %s as deterministic fallback.",
                    batch.camera_id, batch_highest_score, best_camera_id, best_camera_id
                )

        if best_batch is None:
            return None

        return CameraSelection(
            camera_id=best_camera_id,
            score=round(best_score, 2),
            reason=best_reason,
            detection_batch=best_batch
        )

    @classmethod
    def get_representative_pixel(cls, target: Detection) -> Tuple[float, float]:
        """Compute ground-level contact coordinate in image pixel space.

        To overcome ground-level Z-variance, we avoid box center points
        and instead compute the bottom-center coordinate of the bounding box.
        """
        if target.representative_pixel and len(target.representative_pixel) >= 2:
            return (float(target.representative_pixel[0]), float(target.representative_pixel[1]))

        if target.bbox and len(target.bbox) == 4:
            x_min, y_min, x_max, y_max = target.bbox
            center_x = (float(x_min) + float(x_max)) / 2.0
            bottom_y = float(y_max)  # Lowest edge representing contact with ground plane
            return (round(center_x, 2), round(bottom_y, 2))

        return (0.0, 0.0)

    def __call__(self, parsed_command: ParsedCommand, detection_batch: DetectionBatch) -> Optional[SelectedTarget]:
        return self.select_target(parsed_command, detection_batch)
