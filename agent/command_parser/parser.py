"""Natural language command parser for MARC 2026 Stage 1 & 2.

Upgraded features:
    - Word boundary regex matching to eliminate substring false positives (e.g., 'trash can' vs 'cola can').
    - Spatial-relational syntax distance algorithm to resolve multi-landmark ambiguity.
    - Full integration with structured `ParsedCommand` dataclass from `agent.schemas`.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from agent.schemas import ParsedCommand


class CommandParser:
    """Advanced rule-based natural language parser with spatial proximity analysis."""

    # Official target types with strict regex phrases
    TARGET_MAP = {
        "tumbler": ["tumbler", "water bottle", "bottle", "텀블러", "물통", "음료병", "보틀"],
        "umbrella": ["umbrella", "parasol", "우산", "양산"],
        "pencilcase": ["pencil case", "pencilcase", "pen case", "필통", "펜케이스"],
        "cola_can": ["cola can", "soda can", "drink can", "beverage can", "cola", "soda", "콜라", "콜라캔", "음료캔", "캔"],
        "person": ["person", "people", "someone", "one", "who", "them", "man", "woman", "human", "사람", "인간", "남성", "여성"],
        "mug": ["mug", "cup", "머그", "컵", "머그컵"],
        "sunblock": ["sunblock", "sunscreen", "sunscreen bottle", "suncream", "선블록", "썬블록", "선크림", "썬크림", "자외선 차단제"]
    }

    # Official landmarks with saliency weighting (specific objects > background floors)
    LANDMARK_MAP = {
        "bench": {"keywords": ["bench", "벤치", "의자", "좌석"], "saliency": 1.5},
        "picnic_table": {"keywords": ["picnic table", "table", "피크닉 테이블", "야외 테이블", "식탁", "테이블"], "saliency": 1.5},
        "vending_machine": {"keywords": ["vending machine", "drink machine", "machine", "자판기", "음료 자판기"], "saliency": 1.5},
        "trash_can": {"keywords": ["trash can", "garbage can", "trash bin", "trash", "bin", "garbage", "쓰레기통", "휴지통", "휴지함"], "saliency": 1.4},
        "bicycle": {"keywords": ["bicycle", "bike", "cycle", "자전거", "바이크", "이륜차"], "saliency": 1.3},
        "hydrant": {"keywords": ["fire hydrant", "hydrant", "소화전"], "saliency": 1.4},
        "police_car": {"keywords": ["police car", "patrol car", "police vehicle", "police", "경찰차", "순찰차"], "saliency": 1.2},
        "taxi": {"keywords": ["taxi", "cab", "taxicab", "택시"], "saliency": 1.2},
        "parking_lot": {"keywords": ["parking lot", "parking space", "floor", "ground", "grass", "pavement", "주차장", "바닥", "공간", "잔디"], "saliency": 0.8}
    }

    # Official relations (8 types allowed in GroundingResult)
    RELATION_MAP = {
        "right": ["right side", "to the right of", "right", "오른쪽", "우측", "오른편"],
        "left": ["left side", "to the left of", "left", "왼쪽", "좌측", "왼편"],
        "front": ["in front of", "in the front", "ahead of", "front", "앞", "앞에", "앞쪽", "전면"],
        "behind": ["behind", "at the back of", "rear of", "back", "rear", "뒤", "뒤에", "뒤쪽", "후면"],
        "on": ["on top of", "sitting on", "climbed on", "lying on top of", "lying down on top of", "on the", "above on", "on", "위에", "위에서", "상단에", "위쪽"],
        "beside": ["beside", "aside", "right beside", "옆", "옆에", "바로 옆", "측면"],
        "above": ["above", "overhead", "suspended above", "공중에", "상공에"],
        "near": ["near", "next to", "around", "close to", "nearby", "in the vicinity of", "근처", "주변", "가까이", "부근", "주위"]
    }

    # Official SAR situations for 'person' (4 categories)
    SITUATION_MAP = {
        "accident": ["accident", "critical", "immobile", "hit", "crash", "unconscious", "down next to", "사고", "충돌", "치명", "의식불명", "중상"],
        "emergency": ["emergency", "collapsed", "fallen", "toppled", "bent over", "needs help", "fallen on the ground", "쓰러짐", "쓰러져", "기절", "전도", "응급", "구조"],
        "abnormal": ["abnormal", "climbed", "where people should not be", "sitting on top", "lying face-down on", "lying on top of", "lying down on top", "이상", "비정상", "올라간", "올라가", "배회", "노숙"],
        "normal": ["normal", "relaxing", "standing", "sitting", "walking", "정상", "휴식", "앉아", "걷는", "있는", "대기"]
    }

    # Color attributes
    COLOR_MAP = {
        "red": ["red", "빨간", "빨간색", "붉은", "레드"],
        "blue": ["blue", "파란", "파란색", "푸른", "블루"],
        "green": ["green", "초록", "초록색", "녹색", "그린"],
        "yellow": ["yellow", "노란", "노란색", "옐로우"],
        "white": ["white", "하얀", "하얀색", "흰색", "화이트"],
        "black": ["black", "검은", "검정", "검정색", "흑색", "블랙"]
    }

    @classmethod
    def _match_keyword(cls, text: str, keyword: str) -> List[int]:
        """Find all starting character indices where keyword appears as a standalone token or word in text."""
        # If English alphanumeric keyword, enforce regex word boundary to prevent substring matches (e.g. 'can' in 'trash can')
        if re.match(r"^[A-Za-z0-9\s_]+$", keyword):
            pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        else:
            pattern = re.escape(keyword.lower())

        matches = []
        for m in re.finditer(pattern, text.lower()):
            idx = m.start()
            # Suppress false positive 'can' when part of 'trash can', 'garbage can', or 'picnic can'
            if keyword == "can" and any(prefix in text.lower() for prefix in ("trash can", "garbage can", "trash bin")):
                continue
            # Suppress false positive '위에' etc when part of '주위에'
            if keyword.startswith("위") and idx > 0 and text[idx-1] == "주":
                continue
            matches.append(idx)
        return matches

    @classmethod
    def parse(cls, voice_command: str) -> ParsedCommand:
        """Parse a natural language voice command into a structured ParsedCommand object."""
        attributes = {}
        text = voice_command.strip()
        text_lower = text.lower()

        # 1. Target Detection
        target = "unknown"  # default stage 1 target fallback
        target_indices: List[int] = []
        for t_key, keywords in cls.TARGET_MAP.items():
            found = False
            for kw in keywords:
                idxs = cls._match_keyword(text, kw)
                if idxs:
                    target = t_key
                    target_indices.extend(idxs)
                    found = True
                    break
            if found:
                break

        # 2. Relation Detection & indexing for distance evaluation
        found_relations: List[Tuple[str, int]] = []
        for r_key, keywords in cls.RELATION_MAP.items():
            for kw in keywords:
                idxs = cls._match_keyword(text, kw)
                for idx in idxs:
                    found_relations.append((r_key, idx))

        relation_indices = [idx for _, idx in found_relations]

        # 3. Advanced Landmark Detection with Preposition Proximity Scoring
        landmark = None
        best_l_score = -1.0
        best_l_idxs: List[int] = []
        best_l_saliency = 1.0

        for l_key, config in cls.LANDMARK_MAP.items():
            keywords = config["keywords"]
            saliency = float(config["saliency"])
            l_idxs: List[int] = []
            for kw in keywords:
                idxs = cls._match_keyword(text, kw)
                if idxs:
                    l_idxs.extend(idxs)

            if l_idxs:
                # Calculate proximity score: shorter char distance to spatial relations or target increases score
                min_dist = 999
                for l_pos in l_idxs:
                    for r_pos in relation_indices:
                        dist = abs(l_pos - r_pos)
                        if dist < min_dist:
                            min_dist = dist
                    for t_pos in target_indices:
                        dist = abs(l_pos - t_pos)
                        if dist < min_dist:
                            min_dist = dist

                # Proximity booster: decay penalty as distance shrinks
                proximity_bonus = max(0.0, 50.0 - (min_dist * 0.4))
                score = (saliency * 30.0) + proximity_bonus

                if score > best_l_score:
                    best_l_score = score
                    landmark = l_key
                    best_l_idxs = l_idxs
                    best_l_saliency = saliency

        # If the best landmark is an area (saliency < 1.0), demote it to an attribute
        if landmark and best_l_saliency < 1.0:
            attributes["area"] = landmark
            landmark = None

        # 3.5 Select Relation closest to the chosen landmark
        relation = None
        if landmark and found_relations:
            best_rel = None
            min_rel_dist = 999
            for r_key, r_idx in found_relations:
                for l_idx in best_l_idxs:
                    dist = abs(l_idx - r_idx)
                    if dist < min_rel_dist:
                        min_rel_dist = dist
                        best_rel = r_key
            relation = best_rel
        elif found_relations:
            # If no landmark is found, fallback to the first relation found from left to right
            found_relations.sort(key=lambda x: x[1])
            relation = found_relations[0][0]

        # 4. Situation Detection (Relevant for humans in SAR context)
        situation = "normal"
        if target == "person":
            for s_key, keywords in cls.SITUATION_MAP.items():
                if any(kw in text_lower for kw in keywords):
                    situation = s_key
                    break

        # 5. Attributes Extraction (colors, etc.)
        found_colors = []
        for color, keywords in cls.COLOR_MAP.items():
            for kw in keywords:
                idxs = cls._match_keyword(text, kw)
                for idx in idxs:
                    found_colors.append((color, idx))

        best_t_color_dist = 999
        best_l_color_dist = 999

        for color, c_idx in found_colors:
            min_t_dist = min([abs(c_idx - t_idx) for t_idx in target_indices]) if target_indices else 999
            min_l_dist = min([abs(c_idx - l_idx) for l_idx in best_l_idxs]) if best_l_idxs else 999

            if min_t_dist <= min_l_dist and min_t_dist != 999:
                if min_t_dist < best_t_color_dist:
                    attributes["target_color"] = color
                    best_t_color_dist = min_t_dist
            elif min_l_dist != 999:
                if min_l_dist < best_l_color_dist:
                    attributes["landmark_color"] = color
                    best_l_color_dist = min_l_dist
            else:
                if "target_color" not in attributes:
                    attributes["target_color"] = color

        return ParsedCommand(
            raw_command=voice_command,
            target=target,
            landmark=landmark,
            relation=relation,
            situation=situation,
            attributes=attributes
        )

    def __call__(self, voice_command: str) -> ParsedCommand:
        return self.parse(voice_command)
