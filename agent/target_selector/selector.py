"""Target selection logic for MARC 2026 Stage 1.

Takes structured `ParsedCommand` and candidate `Detection` lists from VisionDetector,
applies multi-criteria scoring (label confidence, landmark proximity, situation severity, color matching),
and computes ground-contact representative pixels for high-precision 3D back-projection.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Sequence

from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget, normalize_label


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
        elif relation == "near":
            import math
            dist = math.hypot(t_cx - l_cx, t_cy - l_cy)
            # Threshold: max dimension of the landmark * 2.0 as heuristic
            threshold = max(l_width, l_height) * 2.0
            return dist <= threshold
            
        return None

    @classmethod
    def score_pair(
        cls,
        target_cand: Detection,
        landmark_cand: Optional[Detection],
        parsed_command: ParsedCommand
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

        # 4. Attribute matching
        cand_attr = target_cand.attributes or {}
        if "landmark_color" in attributes and "landmark_color" in cand_attr:
            if attributes["landmark_color"] == cand_attr["landmark_color"]:
                score += 20.0
                reasons.append("Color match(+20)")

        return score, reasons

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

        for t_cand in target_cands:
            for l_cand in landmark_cands:
                score, reasons = cls.score_pair(t_cand, l_cand, parsed_command)
                if score > highest_score:
                    highest_score = score
                    best_target = t_cand
                    best_landmark = l_cand
                    best_reason = ", ".join(reasons)

        if best_target is None:
            return None

        rep_pixel = cls.get_representative_pixel(best_target)

        return SelectedTarget(
            detection=best_target,
            representative_pixel=rep_pixel,
            selection_score=round(highest_score, 2),
            landmark_detection=best_landmark,
            match_reason=best_reason,
            landmark=parsed_command.landmark,
            relation=parsed_command.relation,
            situation=parsed_command.situation
        )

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
        
        for batch in batches:
            if not batch.detections:
                continue
                
            desired_landmark = normalize_label(parsed_command.landmark) if parsed_command.landmark else None
            target_type = normalize_label(parsed_command.target)
            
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
                
            batch_highest_score = -2000.0
            batch_best_reason = ""
            
            for t_cand in target_cands:
                for l_cand in landmark_cands:
                    score, reasons = cls.score_pair(t_cand, l_cand, parsed_command)
                    if score > batch_highest_score:
                        batch_highest_score = score
                        batch_best_reason = ", ".join(reasons)
            
            if batch_highest_score > best_score:
                best_score = batch_highest_score
                best_batch = batch
                best_reason = batch_best_reason
                best_camera_id = batch.camera_id
                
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
