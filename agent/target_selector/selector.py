"""Target selection logic for MARC 2026 Stage 1.

Takes structured `ParsedCommand` and candidate `Detection` lists from VisionDetector,
applies multi-criteria scoring (label confidence, landmark proximity, situation severity, color matching),
and computes ground-contact representative pixels for high-precision 3D back-projection.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

from agent.schemas import Detection, ParsedCommand, SelectedTarget


class TargetSelector:
    """Advanced scoring and selection algorithm for Stage 1 grounding."""

    @classmethod
    def select_target(
        cls,
        parsed_command: Union[ParsedCommand, Dict[str, Any]],
        detections: List[Union[Detection, Dict[str, Any]]],
        landmarks: Optional[List[Any]] = None
    ) -> Optional[SelectedTarget]:
        """Select the best matching target candidate from detections."""
        if not detections:
            return None

        # Convert to standard dict/object access
        target_type = str(parsed_command.get("target", "person")).lower()
        desired_landmark = parsed_command.get("landmark")
        desired_situation = str(parsed_command.get("situation", "normal")).lower()
        attributes = parsed_command.get("attributes", {})

        best_cand = None
        highest_score = -1000.0
        best_reason = ""

        for raw_cand in detections:
            # Ensure candidate is accessible as a dict/Detection
            cand = raw_cand if isinstance(raw_cand, dict) else raw_cand.to_dict()
            score = float(cand.get("confidence", 0.5)) * 100.0
            reasons = [f"Base conf({round(cand.get('confidence',0.5),2)})"]

            # 1. Label match (Primary weight)
            cand_label = str(cand.get("label", "")).lower()
            if cand_label == target_type:
                score += 50.0
                reasons.append(f"Label match(+50)")
            else:
                score -= 60.0
                reasons.append(f"Label mismatch(-60)")

            # 2. Situation matching for human targets
            cand_situation = str(cand.get("situation", "")).lower()
            if cand_situation and cand_situation == desired_situation and desired_situation != "normal":
                score += 35.0
                reasons.append(f"SAR match '{desired_situation}'(+35)")
            elif cand_situation and desired_situation != "normal":
                score -= 15.0

            # 3. Landmark proximity verification
            cand_landmark = str(cand.get("near_landmark", "")).lower()
            if desired_landmark and cand_landmark:
                if str(desired_landmark).lower() == cand_landmark:
                    score += 45.0
                    reasons.append(f"Proximity to '{desired_landmark}'(+45)")
                else:
                    score -= 10.0

            # 4. Attribute matching (e.g. landmark color or target color)
            cand_attr = cand.get("attributes", {})
            if "landmark_color" in attributes and "landmark_color" in cand_attr:
                if attributes["landmark_color"] == cand_attr["landmark_color"]:
                    score += 20.0
                    reasons.append(f"Color match(+20)")

            if score > highest_score:
                highest_score = score
                best_cand = cand
                best_reason = ", ".join(reasons)

        if best_cand is None:
            return None

        # Ensure we package into formal Detection and SelectedTarget objects
        det_obj = Detection.from_dict(best_cand) if isinstance(best_cand, dict) else best_cand
        rep_pixel = cls.get_representative_pixel(det_obj)

        return SelectedTarget(
            detection=det_obj,
            representative_pixel=rep_pixel,
            selection_score=round(highest_score, 2),
            match_reason=best_reason
        )

    @classmethod
    def get_representative_pixel(cls, target: Union[Detection, Dict[str, Any]]) -> Tuple[float, float]:
        """Compute ground-level contact coordinate in image pixel space.
        
        To overcome ground-level Z-variance (e.g. 10cm step between grass and road mentioned in SDK docs),
        we avoid box center points and instead compute the bottom-center coordinate of the bounding box.
        """
        if isinstance(target, dict):
            rep = target.get("representative_pixel")
            bbox = target.get("bbox")
        else:
            rep = target.representative_pixel
            bbox = target.bbox

        if rep and len(rep) >= 2:
            return (float(rep[0]), float(rep[1]))

        if bbox and len(bbox) == 4:
            x_min, y_min, x_max, y_max = bbox
            center_x = (float(x_min) + float(x_max)) / 2.0
            bottom_y = float(y_max)  # Lowest edge representing contact with ground plane
            return (round(center_x, 2), round(bottom_y, 2))

        return (0.0, 0.0)

    def __call__(self, parsed_command: Any, detections: List[Any]) -> Optional[SelectedTarget]:
        return self.select_target(parsed_command, detections)
