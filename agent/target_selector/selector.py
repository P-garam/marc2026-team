"""Target selection logic for MARC 2026 Stage 1.

Intended responsibility: take a parsed command structure from CommandParser
and a list of detection candidates from VisionDetector, score each candidate
based on matching criteria (label, proximity to landmark, situation, confidence),
and return the optimal selected target along with its representative pixel coordinate.
"""

from typing import Any, Dict, List, Optional, Tuple


class TargetSelector:
    """Rule-based target scoring and selection algorithm."""

    @classmethod
    def select_target(
        cls,
        parsed_command: Dict[str, Any],
        detections: List[Dict[str, Any]],
        landmarks: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[Dict[str, Any]]:
        """Select the best matching target from a list of detections.
        
        Args:
            parsed_command: Output dict from CommandParser.
            detections: List of candidate detections (dicts containing 'label', 'confidence', 'bbox', etc.).
            landmarks: Optional list of detected landmark objects in the scene.
            
        Returns:
            The selected target dict with an added 'selection_score' field, or None if detections is empty.
        """
        if not detections:
            return None

        target_type = parsed_command.get("target", "person")
        desired_landmark = parsed_command.get("landmark")
        desired_situation = parsed_command.get("situation", "normal")

        best_candidate = None
        highest_score = -1000.0

        for cand in detections:
            score = float(cand.get("confidence", 0.5)) * 100.0

            # 1. Label match (Primary priority)
            cand_label = str(cand.get("label", "")).lower()
            if cand_label == str(target_type).lower():
                score += 50.0
            else:
                # Heavy penalty if target label does not match
                score -= 50.0

            # 2. Situation matching (if vision detector supplies condition estimations)
            cand_situation = str(cand.get("situation", "")).lower()
            if cand_situation and cand_situation == str(desired_situation).lower():
                score += 30.0
            elif cand_situation and desired_situation != "normal":
                score -= 15.0

            # 3. Landmark proximity matching
            cand_landmark = str(cand.get("near_landmark", "")).lower()
            if desired_landmark and cand_landmark:
                if str(desired_landmark).lower() == cand_landmark:
                    score += 40.0

            cand_with_score = dict(cand)
            cand_with_score["selection_score"] = round(score, 2)

            if score > highest_score:
                highest_score = score
                best_candidate = cand_with_score

        return best_candidate

    @classmethod
    def get_representative_pixel(cls, target: Dict[str, Any]) -> Tuple[float, float]:
        """Extract or compute the representative 2D image coordinate (pixel) for grounding.
        
        If 'representative_pixel' is already provided by VisionDetector, return it.
        Otherwise, compute the bottom-center point of the bounding box [x_min, y_min, x_max, y_max],
        which best represents ground-level contact in CCTV imagery.
        """
        if "representative_pixel" in target and target["representative_pixel"]:
            pix = target["representative_pixel"]
            return (float(pix[0]), float(pix[1]))

        bbox = target.get("bbox")
        if bbox and len(bbox) == 4:
            x_min, y_min, x_max, y_max = bbox
            center_x = (x_min + x_max) / 2.0
            bottom_y = float(y_max)  # Bottom of the bounding box represents ground contact
            return (center_x, bottom_y)

        return (0.0, 0.0)

    def __call__(self, parsed_command: Dict[str, Any], detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return self.select_target(parsed_command, detections)
