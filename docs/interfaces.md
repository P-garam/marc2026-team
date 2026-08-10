# Stage 1 공통 인터페이스 v0.1

이 문서는 팀의 Stage 1 모듈들이 서로 주고받는 공통 데이터 규격과 연결 규칙을 정의한다.
근거는 Issue #7의 "공통 스키마 v0.1 확정" 합의이며, 타입 정의의 실체는 `agent/schemas.py`에 있다.

공식 제출 타입인 `marc_sdk.types.GroundingResult`는 여기서 재정의하지 않는다.
내부 결과를 `GroundingResult`로 변환하는 책임은 `result_builder` 한 곳에만 둔다.

---

## 1. 공통 타입

모듈 사이에서 주고받는 타입은 `agent/schemas.py`에서만 관리한다.
각 모듈이 내부 전용 타입을 따로 유지하는 것은 허용하되, 다른 모듈로 결과를 넘길 때는
반드시 아래 공통 타입으로 변환한다.

```
BBox  = Tuple[float, float, float, float]   # (x1, y1, x2, y2)
Pixel = Tuple[float, float]                 # (x, y)
```

### ParsedCommand

| 필드 | 타입 | 비고 |
| --- | --- | --- |
| `raw_command` | `str` | 원본 `voice_command` |
| `target` | `str` | 대상 종류 |
| `landmark` | `Optional[str]` | 기준 랜드마크 이름 |
| `relation` | `Optional[str]` | 공간 관계 |
| `situation` | `Optional[str]` | SAR 상황 분류 |
| `attributes` | `Dict[str, Any]` | 부가 속성 |

### Detection

| 필드 | 타입 | 비고 |
| --- | --- | --- |
| `label` | `str` | 클래스 라벨 |
| `confidence` | `float` | 신뢰도 |
| `bbox` | `BBox` | `(x1, y1, x2, y2)` |
| `camera_id` | `str` | 이 검출이 나온 CCTV id |
| `representative_pixel` | `Optional[Pixel]` | `(x, y)` |
| `near_landmark` | `Optional[str]` | 인접 랜드마크 이름 |
| `situation` | `Optional[str]` | 사람 대상의 추정 상황 |
| `attributes` | `Dict[str, Any]` | 모듈별 부가 정보 |

### DetectionBatch

| 필드 | 타입 | 비고 |
| --- | --- | --- |
| `camera_id` | `str` | 프레임을 제공한 CCTV id |
| `image_width` | `Optional[int]` | 원본 프레임 폭 |
| `image_height` | `Optional[int]` | 원본 프레임 높이 |
| `detections` | `Sequence[Detection]` | 해당 프레임의 검출 전체 |

### SelectedTarget

| 필드 | 타입 | 비고 |
| --- | --- | --- |
| `detection` | `Detection` | 선택된 대상 |
| `representative_pixel` | `Pixel` | 대상의 대표 픽셀 |
| `selection_score` | `float` | 선택 점수 |
| `landmark_detection` | `Optional[Detection]` | 기준 랜드마크. 없으면 `None` |
| `match_reason` | `str` | 선택 사유 |
| `landmark` | `Optional[str]` | 랜드마크 이름 |
| `relation` | `Optional[str]` | 공간 관계 |
| `situation` | `Optional[str]` | 상황 분류 |

### 필드 선언 순서에 대한 주의

`Detection`과 `SelectedTarget`의 선언 순서는 Issue #7에 나열된 순서와 다르다.
Python dataclass는 기본값 없는 필드가 기본값 있는 필드보다 앞에 와야 하므로,
기본값이 없는 `camera_id`, `representative_pixel`, `selection_score`를 앞으로 옮겼다.
필드 이름, 타입, nullable 여부는 Issue #7 합의와 동일하다.

이 때문에 위치 인자로 생성하면 모듈마다 해석이 갈릴 수 있으므로 **키워드 인자로 생성한다.**

---

## 2. 모듈 연결 규칙

```
Command Parser    → ParsedCommand
Vision Detector   → DetectionBatch
Target Selector   ← ParsedCommand + DetectionBatch
Target Selector   → SelectedTarget
Coord Transformer ← SelectedTarget + DetectionBatch
Result Builder    → marc_sdk.types.GroundingResult
```

- Vision Detector의 외부 출력은 `DetectionBatch`로 통일한다.
- Vision 내부의 `source_id`는 외부 공통 출력으로 나갈 때 `camera_id`로 매핑한다.
- Target Selector는 `DetectionBatch`를 통째로 받는다. 대상 Detection을 선택하고,
  랜드마크가 필요한 문항에서는 랜드마크 Detection을 함께 선택해 `landmark_detection`에 담는다.
- 랜드마크가 없는 문항에서는 `landmark_detection`을 `None`으로 둔다.
- Coordinate Transformer는 `SelectedTarget`과 함께 `DetectionBatch`를 받는다.
  `camera_id`, `image_width`, `image_height` 등 이미지 메타데이터는 `DetectionBatch`가 보유하며,
  Selector 단계에서 유실되지 않아야 한다.
- `near_landmark`, `situation`, `landmark`, `relation`은 `None`을 허용한다.
- `target`에서 `target_type`으로의 변환은 Result Builder에서 수행한다.

### 픽셀 좌표계 규칙

- `bbox`와 모든 픽셀 좌표는 **CCTV 원본 프레임 좌표계** 기준으로 전달한다.
- 리사이즈된 이미지에서 추론한 경우, 원본 좌표계로 환산한 뒤 전달한다.
- 원본 프레임 크기는 런타임 `CameraInfo`가 보고하는 값을 기준으로 한다.
  특정 해상도 값을 코드나 규칙에 고정하지 않는다.

---

## 3. v0.1에서 고정하지 않는 항목

아래는 공통 스키마의 책임이 아니며, Coordinate Transformer의 구현 및 검증 범위에서 결정한다.
v0.1 확정 이후에도 이 문서를 근거로 특정 방식을 가정하지 않는다.

- 대표 픽셀 선정 알고리즘
- intrinsic / extrinsic 적용 방식
- ground plane 및 지면 높이 처리
- `on` / `above` 관계의 좌표 계산 방식
- `anchor_coord` 계산 알고리즘
- 좌표 변환 실패 처리 방식
- `CameraParameters`, `WorldPoint` 구조 (v0.2)

---

## 4. 변경 절차

이 문서와 `agent/schemas.py`는 함께 변경한다.
공통 타입이나 연결 규칙을 바꿀 때는 Issue #7 또는 후속 인터페이스 이슈에서 합의한 뒤 반영한다.

---

## 5. Vision Detector 구현 메모

`YOLOEVisionDetector.detect(image_path, source_id=None, timestamp_sec=None)`는
공통 `agent.schemas.DetectionBatch`를 반환한다. Vision 내부의 `source_id`는
공통 출력에서 `camera_id`로 매핑하며, 원본 `image_width`와 `image_height`를 유지한다.

Vision 진단이 필요한 경우 `YOLOEVisionDetector.detect_local(...)`을 사용해
`agent.vision_detector.types.DetectionBatch`를 반환받을 수 있다. 탐지별
`prompt`와 `mask_rle`은 값이 있을 때 공통 `Detection.attributes`에 보존한다.
배치 단위 `model_name`, `inference_ms`, `timestamp_sec`는 v0.1에서 Vision 내부
타입에만 유지한다.

Detector는 외부 API를 호출하지 않으며, 실행에 필요한 모델 파일은 `models/`
아래에 별도로 준비한다.
