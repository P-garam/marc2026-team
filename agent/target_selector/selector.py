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
    def _region_hint(cls, parsed_command: ParsedCommand) -> Optional[str]:
        """Return Parser area/region hint from ``attributes['area']``, if any."""
        attributes = parsed_command.attributes or {}
        hint = attributes.get("area")
        if hint is None:
            return None
        text = str(hint).strip()
        return text or None

    @classmethod
    def _get_scene_score(
        cls,
        parsed_command: ParsedCommand,
        detection_batch: DetectionBatch,
    ) -> float:
        """Max matching score from ``DetectionBatch.scene_attributes`` only.

        Does not consult object ``detections`` labels. Returns 0.0 when the
        command has no region hint or when no normalized scene key matches.
        """
        region_hint = cls._region_hint(parsed_command)
        if not region_hint:
            return 0.0
        scene_attributes = detection_batch.scene_attributes or {}
        if not scene_attributes:
            return 0.0
        desired = normalize_label(region_hint)
        if not desired:
            return 0.0
        best = 0.0
        for key, value in scene_attributes.items():
            if normalize_label(key) != desired:
                continue
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if score > best:
                best = score
        return best

    @classmethod
    def _scene_evidence_bonus(cls, scene_score: float) -> float:
        """Positive scene magnitude bonus sharing the scene-only fallback scale.

        Reuses ``scene_score * 100`` from the target-missing scene-only path.
        Non-positive scores contribute no bonus (no new penalty on evidence paths).
        """
        if scene_score > 0.0:
            return scene_score * 100.0
        return 0.0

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
        scene_score: float = 0.0,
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

        # 3-2. Scene Context magnitude (same scale as scene-only fallback: *100)
        scene_bonus = cls._scene_evidence_bonus(scene_score)
        if scene_bonus > 0.0:
            score += scene_bonus
            region_name = attributes.get("area", "region")
            reasons.append(f"Scene context match '{region_name}'(+{round(scene_bonus, 2)})")

        # 4. Attribute matching
        cand_attr = target_cand.attributes or {}
        if "landmark_color" in attributes and "landmark_color" in cand_attr:
            if attributes["landmark_color"] == cand_attr["landmark_color"]:
                score += 20.0
                reasons.append("Color match(+20)")

        return score, reasons

    @classmethod
    def relation_evidence_accepted(
        cls,
        selected: SelectedTarget,
        parsed_command: ParsedCommand,
    ) -> bool:
        """Return whether target/landmark geometry satisfies the parsed relation.

        When no landmark or relation is requested, any selected target is accepted.
        When both are requested, the target and landmark detections must exist,
        the relation type must be supported by ``check_relation``, and the
        geometric test must be positive.
        """
        desired_landmark = (
            normalize_label(parsed_command.landmark)
            if parsed_command.landmark
            else None
        )
        relation = (parsed_command.relation or "").strip().lower()
        if not desired_landmark or not relation:
            return True

        target_type = normalize_label(parsed_command.target)
        if not target_type:
            return False
        if normalize_label(selected.detection.label) != target_type:
            return False

        landmark_det = selected.landmark_detection
        if landmark_det is None:
            return False
        if normalize_label(landmark_det.label) != desired_landmark:
            return False

        rel_match = cls.check_relation(
            selected.detection.bbox,
            landmark_det.bbox,
            parsed_command.relation,
        )
        if rel_match is None:
            return False
        return rel_match is True

    @classmethod
    def landmark_only_lightweight_batch(
        cls,
        batch: DetectionBatch,
        parsed_command: ParsedCommand,
    ) -> bool:
        """True when lightweight saw the landmark but not the requested target."""
        desired_landmark = (
            normalize_label(parsed_command.landmark)
            if parsed_command.landmark
            else None
        )
        target_type = normalize_label(parsed_command.target)
        if not desired_landmark or not target_type:
            return False
        if not batch.detections:
            return False
        has_target = any(
            normalize_label(det.label) == target_type for det in batch.detections
        )
        if has_target:
            return False
        return any(
            normalize_label(det.label) == desired_landmark for det in batch.detections
        )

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

        region_hint = cls._region_hint(parsed_command)
        scene_score = cls._get_scene_score(parsed_command, detection_batch)
        has_region_hint = scene_score > 0.0

        for t_cand in target_cands:
            for l_cand in landmark_cands:
                score, reasons = cls.score_pair(t_cand, l_cand, parsed_command, scene_score=scene_score)
                if score > highest_score:
                    highest_score = score
                    best_target = t_cand
                    best_landmark = l_cand
                    best_reason = ", ".join(reasons)

        if best_target is None:
            logger.debug(
                "select_target miss camera_id=%s target=%s region_hint=%s "
                "scene_score=%.4f has_scene_hint=%s",
                detection_batch.camera_id,
                target_type,
                region_hint,
                scene_score,
                has_region_hint,
            )
            return None

        final_landmark = parsed_command.landmark
        final_relation = parsed_command.relation

        # Implicit scene anchor dynamic promotion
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

        logger.debug(
            "select_target camera_id=%s target=%s region_hint=%s "
            "scene_score=%.4f has_scene_hint=%s score=%.2f reason=%s",
            detection_batch.camera_id,
            best_target.label,
            region_hint,
            scene_score,
            has_region_hint,
            highest_score,
            best_reason,
        )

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
    def _score_camera_batch(
        cls,
        parsed_command: ParsedCommand,
        batch: DetectionBatch,
    ) -> Optional[Tuple[float, str]]:
        """Score one camera batch with the same logic as legacy ``select_camera``.

        Returns ``None`` when the batch has no usable evidence (score stays at
        the sentinel ``-2000.0``), matching cameras that never became best.
        """
        if not batch.detections and not (batch.scene_attributes or {}):
            return None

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

        region_hint = cls._region_hint(parsed_command)
        scene_score = cls._get_scene_score(parsed_command, batch)
        has_region_hint = scene_score > 0.0

        batch_highest_score = -2000.0
        batch_best_reason = ""

        if not target_cands and desired_landmark and landmark_cands and landmark_cands[0] is not None:
            # 타겟이 Lightweight에서 누락되었지만 랜드마크는 탐지된 경우의 Fallback 스코어 부여
            # 실제 타겟 탐지 스코어보다는 낮지만, 아무것도 없는(-2000.0) 상태보다는 높게 설정
            for l_cand in landmark_cands:
                score = (l_cand.confidence * 100.0) - 1000.0
                score += cls._scene_evidence_bonus(scene_score)
                if score > batch_highest_score:
                    batch_highest_score = score
                    batch_best_reason = f"Target missing, fallback to landmark '{l_cand.label}' conf({round(l_cand.confidence, 2)})"
        elif not target_cands and not desired_landmark and has_region_hint:
            # Target and explicit landmark missing; Vision scene_attributes match region hint.
            # Keep legacy semantics: scene_score * 100 - 1000 (do not double-apply bonus).
            score = (scene_score * 100.0) - 1000.0
            if score > batch_highest_score:
                batch_highest_score = score
                batch_best_reason = (
                    f"Target missing, fallback to scene_attributes "
                    f"'{region_hint}' score({round(scene_score, 2)})"
                )
        else:
            for t_cand in target_cands:
                for l_cand in landmark_cands:
                    score, reasons = cls.score_pair(t_cand, l_cand, parsed_command, scene_score=scene_score)
                    if score > batch_highest_score:
                        batch_highest_score = score
                        batch_best_reason = ", ".join(reasons)

        detection_labels = [normalize_label(det.label) for det in batch.detections]
        logger.debug(
            "select_camera candidate camera_id=%s labels=%s region_hint=%s "
            "scene_score=%.4f has_scene_hint=%s score=%.2f reason=%s",
            batch.camera_id,
            detection_labels,
            region_hint,
            scene_score,
            has_region_hint,
            batch_highest_score,
            batch_best_reason,
        )

        if batch_highest_score <= -2000.0:
            return None
        return batch_highest_score, batch_best_reason

    @classmethod
    def rank_cameras(
        cls,
        parsed_command: ParsedCommand,
        batches: Sequence[DetectionBatch],
        limit: Optional[int] = None,
    ) -> List[CameraSelection]:
        """Rank valid cameras by the same scores as ``select_camera``.

        Ordering is score descending. Ties keep the first-seen batch order from
        ``narrow_cameras`` (stable sort), matching legacy top-1 tie bias.
        Candidates with no usable evidence (sentinel ``-2000``) are omitted.
        """
        narrowed_batches = cls.narrow_cameras(parsed_command, batches)

        # (raw_score, CameraSelection) in narrow_cameras iteration order.
        # Sort by unrounded score so ranking matches legacy select_camera comparisons.
        scored_rows: List[Tuple[float, CameraSelection]] = []
        for batch in narrowed_batches:
            scored = cls._score_camera_batch(parsed_command, batch)
            if scored is None:
                continue
            batch_highest_score, batch_best_reason = scored
            scored_rows.append(
                (
                    batch_highest_score,
                    CameraSelection(
                        camera_id=batch.camera_id,
                        score=round(batch_highest_score, 2),
                        reason=batch_best_reason,
                        detection_batch=batch,
                    ),
                )
            )

        # Stable sort: equal raw scores keep first-seen order (legacy tie bias).
        scored_rows.sort(key=lambda row: row[0], reverse=True)
        ranked = [selection for _, selection in scored_rows]

        if ranked:
            best_id = ranked[0].camera_id
            best_score = ranked[0].score
            for selection in ranked[1:]:
                if selection.score == best_score:
                    logger.debug(
                        "CameraSelector tie bias: camera_id=%s has same score %.2f as best_camera_id=%s. "
                        "Keeping %s as deterministic fallback.",
                        selection.camera_id,
                        selection.score,
                        best_id,
                        best_id,
                    )

        if limit is None:
            return ranked
        if limit <= 0:
            return []
        return ranked[:limit]

    @classmethod
    def select_camera(
        cls,
        parsed_command: ParsedCommand,
        batches: Sequence[DetectionBatch]
    ) -> Optional[CameraSelection]:
        """Select the best camera among multiple DetectionBatches."""
        ranked = cls.rank_cameras(parsed_command, batches, limit=1)
        return ranked[0] if ranked else None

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
