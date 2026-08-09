"""Target selection logic for MARC 2026 Stage 1.

Takes structured `ParsedCommand` and candidate `Detection` lists from VisionDetector,
applies multi-criteria scoring (label confidence, landmark proximity, situation severity, color matching),
and computes ground-contact representative pixels for high-precision 3D back-projection.
"""

from typing import List, Optional, Tuple

from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget


class TargetSelector:
    """Advanced scoring and selection algorithm for Stage 1 grounding."""

    @classmethod
    def select_target(
        cls,
        parsed_command: ParsedCommand,
        detection_batch: DetectionBatch
    ) -> Optional[SelectedTarget]:
        """Select the best matching target candidate from detections."""
        if not detection_batch.detections:
            return None

        target_type = parsed_command.target.lower()
        desired_landmark = parsed_command.landmark
        desired_situation = (parsed_command.situation or "normal").lower()
        attributes = parsed_command.attributes or {}

        best_cand: Optional[Detection] = None
        highest_score = -1000.0
        best_reason = ""

        landmark_candidates = []
        if desired_landmark:
            for det in detection_batch.detections:
                if det.label.lower() == desired_landmark.lower():
                    landmark_candidates.append(det)

        for cand in detection_batch.detections:
            score = cand.confidence * 100.0
            reasons = [f"Base conf({round(cand.confidence, 2)})"]

            # 1. Label match (Primary weight)
            cand_label = cand.label.lower()
            if cand_label == target_type:
                score += 50.0
                reasons.append("Label match(+50)")
            else:
                score -= 60.0
                reasons.append("Label mismatch(-60)")

            # 2. Situation matching for human targets
            cand_situation = (cand.situation or "").lower()
            if cand_situation and cand_situation == desired_situation and desired_situation != "normal":
                score += 35.0
                reasons.append(f"SAR match '{desired_situation}'(+35)")
            elif cand_situation and desired_situation != "normal":
                score -= 15.0

            # 3. Landmark proximity verification
            cand_landmark = (cand.near_landmark or "").lower()
            if desired_landmark and cand_landmark:
                if desired_landmark.lower() == cand_landmark:
                    score += 45.0
                    reasons.append(f"Proximity to '{desired_landmark}'(+45)")
                else:
                    score -= 10.0

            # 4. Attribute matching
            cand_attr = cand.attributes or {}
            if "landmark_color" in attributes and "landmark_color" in cand_attr:
                if attributes["landmark_color"] == cand_attr["landmark_color"]:
                    score += 20.0
                    reasons.append("Color match(+20)")

            if score > highest_score:
                highest_score = score
                best_cand = cand
                best_reason = ", ".join(reasons)

        if best_cand is None:
            return None

        best_landmark_det = None
        if desired_landmark and landmark_candidates:
            # simple fallback: take highest conf landmark
            best_landmark_det = max(landmark_candidates, key=lambda x: x.confidence)

        rep_pixel = cls.get_representative_pixel(best_cand)

        return SelectedTarget(
            detection=best_cand,
            representative_pixel=rep_pixel,
            selection_score=round(highest_score, 2),
            landmark_detection=best_landmark_det,
            match_reason=best_reason,
            landmark=parsed_command.landmark,
            relation=parsed_command.relation,
            situation=parsed_command.situation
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
