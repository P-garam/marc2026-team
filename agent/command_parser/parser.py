"""Natural language command parser for MARC 2026 Stage 1.

Takes raw `voice_command` strings from Stage 1 missions and extracts:
    - target: Target entity type (e.g. 'person', 'tumbler', etc.)
    - landmark: Reference object (e.g. 'bench', 'taxi', 'vending_machine')
    - relation: Spatial relation (near, beside, behind, front, left, right, on, above)
    - situation: SAR condition for humans (accident, emergency, abnormal, normal)
    - attributes: Optional characteristics (e.g. landmark_color)
"""

import re
from typing import Any, Dict, Optional


class CommandParser:
    """Rule-based natural language parser for MARC 2026 missions."""

    # Official target types
    TARGET_MAP = {
        "tumbler": ["tumbler", "bottle", "텀블러", "물통", "음료병"],
        "umbrella": ["umbrella", "우산", "양산"],
        "pencilcase": ["pencil case", "pencilcase", "필통", "펜케이스"],
        "cola_can": ["cola can", "cola", "can", "soda", "콜라", "캔", "음료캔"],
        "person": ["person", "people", "someone", "one", "who", "them", "사람", "인간", "남성", "여성", "자"]
    }

    # Official landmarks
    LANDMARK_MAP = {
        "bench": ["bench", "벤치", "의자"],
        "picnic_table": ["picnic table", "table", "피크닉 테이블", "야외 테이블", "식탁", "테이블"],
        "vending_machine": ["vending machine", "drink machine", "machine", "자판기", "음료 자판기"],
        "trash_can": ["trash can", "trash", "bin", "garbage", "쓰레기통", "휴지통"],
        "bicycle": ["bicycle", "bike", "cycle", "자전거", "바이크"],
        "hydrant": ["hydrant", "fire hydrant", "소화전"],
        "police_car": ["police car", "police", "patrol car", "경찰차", "순찰차"],
        "taxi": ["taxi", "cab", "택시"],
        "parking_lot": ["parking lot", "parking space", "floor", "ground", "주차장", "바닥", "공간"]
    }

    # Official relations (8 types allowed in GroundingResult)
    RELATION_MAP = {
        "right": ["right", "오른쪽", "우측", "오른편"],
        "left": ["left", "왼쪽", "좌측", "왼편"],
        "front": ["in front of", "front", "ahead", "앞", "앞에", "앞쪽"],
        "behind": ["behind", "back", "rear", "뒤", "뒤에", "뒤쪽"],
        "on": ["on top of", "sitting on", "climbed on", "lying on top", "on the bench", "on top", "위에", "위에서", "상단에"],
        "beside": ["beside", "next to", "aside", "옆", "옆에", "바로 옆"],
        "above": ["above", "overhead", "공중에", "상공에"],
        "near": ["near", "around", "close to", "근처", "주변", "가까이", "부근"]
    }

    # Official SAR situations for 'person' (4 categories)
    SITUATION_MAP = {
        "accident": ["accident", "critical", "immobile", "hit", "crash", "사고", "충돌", "치명", "의식불명"],
        "emergency": ["emergency", "collapsed", "fallen", "toppled", "bent over", "needs help", "down next to", "쓰러짐", "쓰러져", "기절", "전도", "응급"],
        "abnormal": ["abnormal", "climbed", "where people should not be", "lying face-down on the bench", "lying down on top of the bench", "sitting on top of the trash can", "이상", "비정상", "올라간", "올라가", "배회"],
        "normal": ["normal", "relaxing", "standing", "sitting", "walking", "정상", "휴식", "앉아", "걷는", "있는"]
    }

    # Color attributes
    COLOR_MAP = {
        "red": ["red", "빨간", "빨간색", "붉은"],
        "blue": ["blue", "파란", "파란색", "푸른"],
        "green": ["green", "초록", "초록색", "녹색"],
        "yellow": ["yellow", "노란", "노란색"],
        "white": ["white", "하얀", "흰색"],
        "black": ["black", "검은", "검정", "흑색"]
    }

    @classmethod
    def parse(cls, voice_command: str) -> Dict[str, Any]:
        """Parse a voice command into structured representation."""
        cmd_lower = voice_command.lower()

        # 1. Target detection (default to 'person' if unspecified in Stage 1 context)
        target = "person"  # default fallback
        for t_key, keywords in cls.TARGET_MAP.items():
            if any(kw in cmd_lower for kw in keywords):
                target = t_key
                break

        # 2. Landmark detection (prioritize specific furniture/objects over vehicles or floor)
        landmark = None
        for l_key, keywords in cls.LANDMARK_MAP.items():
            if any(kw in cmd_lower for kw in keywords):
                landmark = l_key
                break

        # 3. Relation detection
        relation = None
        for r_key, keywords in cls.RELATION_MAP.items():
            if any(kw in cmd_lower for kw in keywords):
                relation = r_key
                break

        # 4. Situation detection (only relevant for people or safety context)
        situation = "normal"
        if target == "person":
            for s_key, keywords in cls.SITUATION_MAP.items():
                if any(kw in cmd_lower for kw in keywords):
                    situation = s_key
                    break

        # 5. Attributes extraction
        attributes = {}
        for color, keywords in cls.COLOR_MAP.items():
            if any(kw in cmd_lower for kw in keywords):
                attributes["landmark_color"] = color
                break

        return {
            "target": target,
            "landmark": landmark,
            "relation": relation,
            "situation": situation,
            "attributes": attributes
        }

    def __call__(self, voice_command: str) -> Dict[str, Any]:
        return self.parse(voice_command)
