"""Target selection logic for MARC 2026 Stage 1.

Takes structured `ParsedCommand` and candidate `Detection` lists from VisionDetector,
applies multi-criteria scoring (label confidence, landmark proximity, situation severity, color matching),
and computes ground-contact representative pixels for high-precision 3D back-projection.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

from agent.schemas import Detection, DetectionBatch, ParsedCommand, SelectedTarget


class TargetSelector:
    """Advanced scoring and selection algorithm for Stage 1 grounding."""

    @classmethod
    def select_target(
        cls,
        parsed_command: Union[ParsedCommand, Dict[str, Any]],
        detection_batch: Union[DetectionBatch, Dict[str, Any]]
    ) -> Optional[SelectedTarget]:
        """Select the best matching target candidate from detections."""
        if isinstance(detection_batch, dict):
            detections = detection_batch.get("detections", [])
        else:
            detections = getattr(detection_batch, "detections", [])

        if not detections:
            return None

        # Convert to standard dict/object access
        if isinstance(parsed_command, dict):
            target_type = str(parsed_command.get("target", "person")).lower()
            desired_landmark = parsed_command.get("landmark")
            situation_raw = parsed_command.get("situation")
            desired_situation = str(situation_raw or "normal").lower()
            attributes = parsed_command.get("attributes", {})
            relation = parsed_command.get("relation")
        else:
            target_type = str(getattr(parsed_command, "target", "person")).lower()
            desired_landmark = getattr(parsed_command, "landmark", None)
            situation_raw = getattr(parsed_command, "situation", None)
            desired_situation = str(situation_raw or "normal").lower()
            attributes = getattr(parsed_command, "attributes", {})
            relation = getattr(parsed_command, "relation", None)

        best_cand = None
        highest_score = -1000.0
        best_reason = ""
        
        best_landmark_cand = None
        highest_landmark_conf = -1.0

        for raw_cand in detections:
            # Ensure candidate is accessible as a dict/Detection
            cand = raw_cand if isinstance(raw_cand, dict) else raw_cand.to_dict()
            conf = float(cand.get("confidence", 0.5))
            
            # Identify the best landmark detection if a landmark is requested
            cand_label = str(cand.get("label", "")).lower()
            if desired_landmark and cand_label == str(desired_landmark).lower():
                if conf > highest_landmark_conf:
                    highest_landmark_conf = conf
                    best_landmark_cand = raw_cand

            score = conf * 100.0
            reasons = [f"Base conf({round(conf, 2)})"]

            # 1. Label match (Primary weight)
            if cand_label == target_type:
                score += 50.0
                reasons.append(f"Label match(+50)")
            else:
                score -= 60.0
                reasons.append(f"Label mismatch(-60)")

            # 2. Situation matching for human targets
            cand_situation = str(cand.get("situation") or "").lower()
            if cand_situation and cand_situation == desired_situation and desired_situation != "normal":
                score += 35.0
                reasons.append(f"SAR match '{desired_situation}'(+35)")
            elif cand_situation and desired_situation != "normal":
                score -= 15.0

            # 3. Landmark proximity verification
            cand_landmark = str(cand.get("near_landmark") or "").lower()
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
        
        landmark_det_obj = None
        if best_landmark_cand is not None:
            landmark_det_obj = Detection.from_dict(best_landmark_cand) if isinstance(best_landmark_cand, dict) else best_landmark_cand

        return SelectedTarget(
            detection=det_obj,
            landmark_detection=landmark_det_obj,
            representative_pixel=rep_pixel,
            selection_score=round(highest_score, 2),
            match_reason=best_reason,
            landmark=desired_landmark,
            relation=relation,
            situation=situation_raw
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

    def __call__(self, parsed_command: Any, detection_batch: Any) -> Optional[SelectedTarget]:
        return self.select_target(parsed_command, detection_batch)
