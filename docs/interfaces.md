# Stage 1 공통 인터페이스 v0.1

파이프라인 모듈 간에는 `agent/schemas.py`에 정의된 공통 데이터 클래스를
사용합니다. 각 모듈 내부에서만 사용하는 전용 타입은 유지할 수 있지만,
다른 모듈로 결과를 전달하기 전에는 반드시 공통 타입으로 변환합니다.

## ParsedCommand

| 필드 | 타입 | 설명 |
|---|---|---|
| `raw_command` | `str` | 원본 명령문 |
| `target` | `str` | 사용자가 요청한 대상 |
| `landmark` | `Optional[str]` | 참조 지형지물 |
| `relation` | `Optional[str]` | 지형지물과의 공간 관계 |
| `situation` | `Optional[str]` | 상황 조건 |
| `attributes` | `dict[str, Any]` | 파서의 추가 속성 |

Parser에서는 대상 필드명으로 `target`을 사용합니다. Result Builder에서 이를
최종 `target_type` 필드로 변환합니다.

## Detection

| 필드 | 타입 | 설명 |
|---|---|---|
| `label` | `str` | 탐지된 클래스 |
| `confidence` | `float` | 0부터 1 사이의 신뢰도 |
| `bbox` | `(x1, y1, x2, y2)` | 픽셀 단위 경계 상자 |
| `representative_pixel` | `Optional[(x, y)]` | 대표 이미지 픽셀 |
| `camera_id` | `str` | 카메라 또는 영상 출처 식별자 |
| `near_landmark` | `Optional[str]` | 다른 모듈에서 제공한 인접 지형지물 |
| `situation` | `Optional[str]` | 다른 모듈에서 제공한 상황 정보 |
| `attributes` | `dict[str, Any]` | 모듈 간 사용이 확정된 추가 속성 |

`representative_pixel`이 없으면 경계 상자의 아래쪽 중앙점을 사용합니다.

```python
x = (x1 + x2) / 2
y = y2
```

## DetectionBatch

| 필드 | 타입 | 설명 |
|---|---|---|
| `camera_id` | `str` | 카메라 또는 영상 출처 식별자 |
| `image_width` | `Optional[int]` | 원본 이미지 너비 |
| `image_height` | `Optional[int]` | 원본 이미지 높이 |
| `detections` | `Sequence[Detection]` | 0개 이상의 공통 탐지 결과 |

Vision Detector의 외부 출력은 이 공통 타입을 사용합니다. Target Selector에는
`DetectionBatch.detections`를 전달합니다. 배치에 포함된 모든 Detection의
`camera_id`는 해당 배치의 `camera_id`와 같아야 합니다.

## SelectedTarget

| 필드 | 타입 | 설명 |
|---|---|---|
| `detection` | `Detection` | 원본 공통 탐지 결과 |
| `representative_pixel` | `(x, y)` | Coordinate Transformer에서 사용할 픽셀 |
| `selection_score` | `float` | 대상 선택 점수 |
| `match_reason` | `str` | 사람이 이해할 수 있는 선택 이유 |
| `landmark` | `Optional[str]` | 일치한 지형지물 |
| `relation` | `Optional[str]` | 일치한 공간 관계 |
| `situation` | `Optional[str]` | 일치한 상황 정보 |

Coordinate Transformer는 우선 `camera_id`와 `representative_pixel`을
입력으로 받습니다. 카메라 파라미터, 월드 좌표 출력, `anchor_coord` 계산 및
실패 처리 방식은 v0.2에서 확정합니다.

## Vision Detector 변환 어댑터

`YOLOEVisionDetector.detect(image_path, source_id=None, timestamp_sec=None)`는
공통 타입인 `agent.schemas.DetectionBatch`를 반환합니다. Vision 내부의
`source_id`는 공통 `camera_id`로 매핑합니다.

Vision 진단이 필요한 경우 `YOLOEVisionDetector.detect_local(...)`을 사용하여
`agent.vision_detector.types.DetectionBatch`를 반환받을 수 있습니다. 탐지별
선택 정보인 `prompt`와 `mask_rle`은 공통 `Detection.attributes`에 보존합니다.
배치 단위 정보인 `model_name`, `inference_ms`, `timestamp_sec`는 v0.1에서
Vision 내부 타입에만 유지합니다.

Detector는 외부 API를 호출하지 않으며, 실행에 필요한 모든 모델 파일은
`models/` 아래에 준비되어 있어야 합니다.
