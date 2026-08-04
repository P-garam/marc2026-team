# Module Interfaces & Data Schema Specifications (MARC 2026 Stage 1)

이 문서는 우리 팀이 1~2주차 개발 및 통합 과정에서 사용할 모듈 간 입출력(I/O) 인터페이스와 `agent/schemas.py`의 데이터 타입 명정을 정의합니다. 
모든 모듈 개발자(비전 탐지, 자연어 파싱, 좌표 변환, 플랫폼 연계)는 아래 규약을 준수하여 개발합니다.

---

## 1. 파이프라인 전체 데이터 흐름

```mermaid
sequenceDiagram
    participant App as participant_app (SDK 연동)
    participant Parser as CommandParser
    participant Vision as VisionDetector
    participant Selector as TargetSelector
    participant TF as CoordinateTransformer

    App->>Parser: voice_command (str)
    Parser-->>App: ParsedCommand
    App->>Vision: CCTV images / CameraInfo
    Vision-->>App: List[Detection]
    App->>Selector: select_target(ParsedCommand, List[Detection])
    Selector-->>App: SelectedTarget (대표 픽셀 & 스코어 포함)
    App->>TF: pixel_to_world(SelectedTarget, CameraParameters)
    TF-->>App: WorldPoint (3D 좌표 [X, Y, Z])
    App->>App: GroundingResult 변환 및 SDK 제출
```

---

## 2. 핵심 데이터 구조 (`agent/schemas.py`)

### 2.1 `ParsedCommand` (Command Parser 출력)
자연어 명령(`voice_command`)을 분석하여 5대 요소로 구조화한 객체입니다. 딕셔너리와 객체 속성 접근(`cmd["target"]` 및 `cmd.target`)을 모두 지원합니다.

| 필드명 | 타입 | 기본값 | 허용 값 및 설명 |
| :--- | :--- | :--- | :--- |
| `target` | `str` | `"person"` | `person`, `tumbler`, `umbrella`, `pencilcase`, `cola_can` (5종) |
| `landmark` | `Optional[str]` | `None` | `bench`, `picnic_table`, `vending_machine`, `trash_can`, `bicycle`, `hydrant`, `police_car`, `taxi`, `parking_lot` |
| `relation` | `Optional[str]` | `None` | `near`, `beside`, `behind`, `front`, `left`, `right`, `on`, `above` (공식 8종) |
| `situation` | `str` | `"normal"` | `accident`, `emergency`, `abnormal`, `normal` (공식 SAR 4종) |
| `attributes` | `Dict[str, Any]` | `{}` | 예: `{"landmark_color": "red"}` 등 부가 속성 |

---

### 2.2 `Detection` (Vision Detector 출력)
CCTV 영상에서 감지된 개별 객체의 메타정보와 바운딩 박스를 담습니다.

| 필드명 | 타입 | 설명 |
| :--- | :--- | :--- |
| `label` | `str` | 감지된 객체 클래스명 |
| `confidence` | `float` | 탐지 신뢰도 (0.0 ~ 1.0) |
| `bbox` | `List[float]` | 바운딩 박스 픽셀 좌표 `[x_min, y_min, x_max, y_max]` |
| `representative_pixel`| `Optional[List[float]]` | 지면 역투영을 위한 접촉 픽셀 (미제공 시 Selector가 bbox 바닥 중점으로 계산) |
| `situation` | `Optional[str]` | 사람의 경우 자세/위급도 추정 (`normal`, `emergency` 등) |
| `near_landmark` | `Optional[str]` | 주변에 인접해 있는 랜드마크 객체명 (있을 경우) |
| `attributes` | `Dict[str, Any]` | 색상 등 식별 속성 |

---

### 2.3 `SelectedTarget` (Target Selector 출력)
후보 `Detection` 목록 중에서 파싱된 미션 조건과 가장 일치하는 최적의 최종 타겟입니다.

| 필드명 | 타입 | 설명 |
| :--- | :--- | :--- |
| `detection` | `Detection` | 선정된 감지 객체 원본 |
| `representative_pixel`| `Tuple[float, float]` | 3D 좌표 변환을 위해 바운딩 박스 최하단 중앙(Bottom-Center)으로 계산된 최종 2D 좌표 |
| `selection_score` | `float` | 라벨 일치, 랜드마크 인계, 위급도 일치 가중치를 더한 총 가중치 점수 |
| `match_reason` | `str` | 왜 이 객체가 선택되었는가에 대한 근거 추적 로그 (예: `Label match(+50), Proximity to 'bench'(+45)`) |

---

### 2.4 `WorldPoint` (Coordinate Transformer 출력)
카메라 픽셀 좌표를 월드 공간으로 변환한 최종 3D 위치입니다.
- **`x`, `y`, `z` (`float`)**: 미터(meter) 단위 절대 좌표 (잔디/도로 간 10cm Z단차 주의)
- **`frame_id` (`str`)**: 기본값 `"map"`
