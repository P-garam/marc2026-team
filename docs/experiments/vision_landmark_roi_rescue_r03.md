# Vision Landmark Discovery + ROI Rescue 계약

## 범위

- 기준 commit: `33dee03`
- Vision은 landmark 관계 판단, camera 선택, call budget, merge를 수행하지 않는다.
- Runtime, Parser, Selector, Coordinate Transformer, 공통 스키마와 `marc_sdk`는 변경하지 않는다.
- 기본 Lightweight `416 / 0.10`과 Precise preset은 변경하지 않는다.
- 결과는 기존 공통 `DetectionBatch`로 반환한다.

## 1. Landmark discovery preset

기본 호출은 기존처럼 canonical prompt 하나만 사용한다.

```python
from agent.vision_detector import landmark_rescue_preset

canonical_preset = landmark_rescue_preset("picnic_table")
```

`picnic_table`의 canonical prompt는 `picnic table`이고 기존 설정은
`imgsz=1280`, `confidence=0.15`다. `33dee03`에 이미 이 canonical preset이
구현되어 있어 해당 계약은 변경하지 않았다.

### Visual prompt 실모델 검증

로컬 RTX 4070 SUPER에서 실제 R02 `lf07_pencilcase_table` 6-camera frame과
YOLOE-26N-Seg를 사용했다. `rig_1_a`, `rig_3_b`에는 실제 picnic table이 있고,
`rig_2_b`, `rig_2_c`, `rig_3_c`, `rig_7_a`에는 없다.

검토한 후보는 다음과 같다.

- `outdoor picnic table`
- `wooden picnic table`
- `picnic table with attached benches`
- `outdoor table with attached benches`
- 위 후보와 `bench`를 함께 둔 contrast prompt 구성

| 구성 | 실제 `rig_3_b` 탐지 | 음성 frame 오탐 | 판정 |
| --- | --- | --- | --- |
| canonical `picnic table`, conf `0.15` | 실패 | 없음 | recall 부족 |
| visual 후보 묶음, conf `0.15` | 성공 | `rig_2_b`, `rig_3_c` | 적용 불가 |
| visual + `bench` contrast, conf `0.10` | 성공 | `rig_3_c` | 적용 불가 |

`wooden picnic table`의 실제 `rig_3_b` confidence는 `0.200076`이었지만,
picnic table이 없는 `rig_3_c`의 taxi 영역 오탐 confidence가 `0.200665`였다.
따라서 threshold 조정만으로 양성과 음성을 분리할 수 없다.

**판정: `DO NOT APPLY`**

검증한 visual prompt와 `bench`를 배포용 `landmark_rescue_preset`에 추가하지
않는다. `bench → picnic table` alias도 추가하지 않는다. lf04 실제 frame을
확보한 뒤 landmark/bench proposal ROI와 추가 문맥 검증을 별도로 진행한다.

## 2. ROI inference 계약

```python
batch = detector.detect_region(
    frame=selected_frame,
    roi_bbox=landmark_detection.bbox,
    preset=target_rescue_preset(parsed.target),
    padding_ratio=0.25,
)
```

### 입력

- `frame`: 원본 CCTV `RGBFrame` 한 개
- `roi_bbox`: 원본 CCTV 좌표계 `(x1, y1, x2, y2)`
- `preset`: Runtime이 선택한 target 또는 landmark 전용 `InferencePreset`
- `padding_ratio`: bbox 가로·세로 길이에 대한 각 방향 확장 비율

ROI는 padding 적용 후 원본 frame 범위로 clamp한다. 원본 frame과 겹치지 않거나
면적이 없는 bbox, 음수 padding은 `ValueError`로 거부한다.

### 출력

- 타입: 공통 `DetectionBatch`
- `camera_id`: 입력 `RGBFrame.camera_id`
- `image_width / image_height`: crop 크기가 아닌 원본 CCTV 크기
- `Detection.bbox`: crop 좌표가 아닌 원본 CCTV 좌표로 복원
- confidence, canonical label과 visual prompt attributes 유지
- 동일 canonical label의 중복 결과는 label-aware IoU NMS로 정리

Vision은 target-only filtering과 기존 batch merge를 수행하지 않는다. Runtime이
요청 target만 남긴 뒤 같은 camera의 기존 batch와 합치고 Camera Selection을
다시 실행한다.

### 실제 YOLOE smoke

실제 R02 `lf07_pencilcase_table/rig_1_a` 1280×720 frame에서 확인했다.
picnic-table bbox를 ROI로 전달하고 `small white bottle`, `imgsz=1600`,
`confidence=0.05`로 실행한 결과, 알려진 sunblock 위치가 다음 원본 좌표로
복원됐다.

- canonical label: `sunblock`
- confidence: `0.477717`
- bbox: `(580.1646, 375.5777, 588.5161, 389.6478)`
- output camera/size: `rig_1_a`, `1280×720`

같은 ROI에서 추가 후보 2개도 반환됐으므로 이 결과만으로 precision을 확정하지
않는다. Runtime의 target-only merge와 Selector 판단은 계속 필요하다.

## 3. Runtime 권장 호출 순서

```text
Refreshed Lightweight
  ├─ landmark 있음
  │    → landmark bbox 기반 target detect_region
  │
  └─ landmark 없음
       → canonical full-frame landmark rescue
       → visual full-frame rescue는 현재 사용하지 않음
       → 필요 시 bench detection을 proposal로만 사용해 추가 검증
       → landmark가 확인된 경우 target detect_region
       → target-only merge → camera re-select
```

`bench` proposal은 ROI 위치를 제안하는 용도로만 사용한다. 해당 detection을
landmark 정답으로 채택하거나 `picnic table`로 relabel하지 않는다.

## 4. 실제 frame 검증 요청

lf02와 lf04에 대해 가능하면 같은 round의 다음 자료를 보존한다.

- 6-camera 원본 RGB frame
- problem/scenario ID와 capture 시각
- GT camera, target, landmark
- Refreshed Lightweight camera별 `DetectionBatch`
- 감지된 landmark/bench bbox

검증 시 canonical prompt, confidence, imgsz, ROI padding 조합별로 target과
landmark recall, negative-camera false positive와 latency를 기록한다. 현재
`DO NOT APPLY`로 판정한 visual prompt는 비교 실험에만 사용한다. 모델 가중치,
원본 이미지와 전체 실험 로그는 일반 Git commit에 포함하지 않는다.
