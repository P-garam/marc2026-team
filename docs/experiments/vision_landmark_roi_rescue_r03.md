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
from agent.vision_detector import target_roi_rescue_preset

roi_config = target_roi_rescue_preset(parsed.target)
if roi_config is None:
    # 검증된 ROI rescue preset이 없는 target은 실행하지 않는다.
    return

batch = detector.detect_region(
    frame=selected_frame,
    roi_bbox=landmark_detection.bbox,
    preset=roi_config.inference_preset,
    padding_ratio=roi_config.padding_ratio,
)
```

### 입력

- `frame`: 원본 CCTV `RGBFrame` 한 개
- `roi_bbox`: 원본 CCTV 좌표계 `(x1, y1, x2, y2)`
- `preset`: Vision의 ROI rescue registry가 제공한 target 전용 `InferencePreset`
- `padding_ratio`: 같은 ROI rescue registry가 제공한 bbox 확장 비율

Runtime은 canonical target만 `target_roi_rescue_preset()`에 전달한다. visual prompt,
alias, `imgsz`, confidence와 padding은 Vision이 함께 관리한다. 반환값이 `None`이면
해당 target에는 배포가 검증된 ROI rescue 설정이 없다는 뜻이므로 호출하지 않는다.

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

## 5. lf02 / lf04 실제 Practice frame 추가 검증

R03 Practice에서 캡처한 다음 두 시나리오의 6-camera PNG를 사용했다.

- `lf02_tumbler_bench`
- `lf04_sunblock_table`
- camera: `rig_1_a`, `rig_2_b`, `rig_2_c`, `rig_3_b`, `rig_3_c`, `rig_7_a`
- 모든 frame: 1280×720, capture summary `PASS (6/6)`
- 모델: YOLOE-26N-Seg
- 로컬 검증 GPU: NVIDIA GeForce RTX 4070 SUPER

평가 위치는 화면과 문제 관계를 수동 검토해 원본 frame에 주석했다. 공식 scorer의
내부 GT pixel annotation을 받은 것은 아니므로, 아래 수치는 모델 후보 비교와 Runtime
연결 결정을 위한 실험 결과로 사용한다.

### lf04 picnic-table landmark discovery

`picnic table`, `imgsz=1280`의 camera별 최고 confidence는 다음과 같았다.

| camera | 실제 picnic table | 최고 confidence |
| --- | --- | ---: |
| `rig_1_a` | 있음 | `0.187661` |
| `rig_2_b` | 없음 | `0.024726` |
| `rig_2_c` | 없음 | detection 없음 |
| `rig_3_b` | 있음 | `0.034428` |
| `rig_3_c` | 없음 | `0.018010` |
| `rig_7_a` | 없음 | detection 없음 |

기존 `landmark_rescue_preset("picnic_table")`의 `confidence=0.15`에서는 target과
같은 `rig_1_a` landmark를 복구했고 음성 camera FP는 없었다. 다른 실제 picnic
table이 있는 `rig_3_b`까지 포함한 multi-view recall은 `1/2`다.

이 frame만 보면 threshold `0.03`에서 두 positive camera를 모두 복구하고 FP가
없지만, 음성 `rig_2_b` 최고값 `0.024726`과의 간격이 작다. 전역 threshold를
`0.03`으로 낮추지 않고 기존 `0.15`를 유지한다.

`wooden picnic table`, `confidence=0.15`는 이 frame에서 positive `2/2`, 음성
camera FP `0`이었지만 이전 R02 frame의 taxi 오탐 결과가 있으므로 배포 preset에는
추가하지 않는다.

**판정: canonical landmark rescue 유지**

### lf02 bench proposal → tumbler ROI

canonical `bench`, `imgsz=1280`, `confidence=0.15`로 만든 proposal은 다음과
같았다.

| camera | proposal 수 |
| --- | ---: |
| `rig_1_a` | 5 |
| `rig_2_b` | 2 |
| `rig_2_c` | 0 |
| `rig_3_b` | 2 |
| `rig_3_c` | 1 |
| `rig_7_a` | 0 |

target을 포함한 `rig_1_a` proposal에 `detect_region()`을 적용한 결과, 가장 잘
분리된 설정은 다음과 같았다.

```text
prompt: small black tumbler
canonical label: tumbler
imgsz: 1600
ROI padding: 0.25
confidence threshold: 0.09
```

- target confidence: `0.100135`
- target bbox: `(778.7902, 156.7329, 791.2864, 169.5163)`
- 음성 camera proposal의 최고 confidence: `0.018307`
- 최종 `DetectionBatch` detection: target 1개
- 원본 `camera_id / width / height`: `rig_1_a / 1280 / 720`
- warm-state 단일 ROI 평균 wall latency: `23.688 ms` (10회)

현재 frame에서는 target과 음성 후보를 분리했지만 threshold 대비 target margin이
약 `0.0101`이고 positive frame이 한 장뿐이다. 전역 preset 또는 무조건 실행하는
rescue로 등록하지 않는다.

또한 target을 포함한 큰 bench proposal은 `rig_1_a`에서 confidence 순위 5번째였다.
단순 confidence top-3만 사용하면 target ROI를 누락한다. Runtime call budget을 정할
때는 confidence top-K만 사용하지 말고 큰 면적 proposal 보존 등의 전략을 별도로
검증해야 한다.

**판정: `MORE DATA REQUIRED`**

### lf04 picnic-table/bench proposal → sunblock ROI

canonical picnic-table `confidence=0.15`에서는 `rig_1_a` proposal 한 개만 남았다.
해당 ROI에서 다음 설정이 안정적으로 target을 반환했다.

```text
prompt: white sunscreen bottle
canonical label: sunblock
imgsz: 1600
ROI padding: 0.10
confidence threshold: 0.10
```

- target confidence: `0.274064`
- target bbox: `(580.0220, 375.4945, 588.3813, 389.4461)`
- canonical picnic-table 경로의 음성 camera ROI 호출: 없음
- bench fallback proposal 10개를 강제로 검사한 경우에도 음성 camera FP: `0`
- 최종 `DetectionBatch` detection: target 1개
- 원본 `camera_id / width / height`: `rig_1_a / 1280 / 720`
- warm-state 단일 ROI 평균 wall latency: `19.703 ms` (10회)

`small white bottle`은 같은 ROI에서 더 높은 `0.337114`를 반환했지만, broad
`bottle → sunblock` alias로 일반화하지 않는다. `white sunscreen bottle`은 target
의미가 포함된 실험용 visual prompt로만 사용한다.

**판정: `RESCUE CANDIDATE`**

### Runtime 전달 결론

- 새 inference 실행 경로는 만들지 않고 현재 `detect_region()` 계약을 그대로 사용한다.
- Runtime은 `target_roi_rescue_preset(canonical_target)`으로 Vision 소유 설정을
  조회하고 `inference_preset`과 `padding_ratio`를 그대로 `detect_region()`에 전달한다.
- production ROI rescue registry에는 lf04에서 검증한 `sunblock`만 등록한다.
  visual prompt는 `white sunscreen bottle + green drink bottle`, `imgsz=1600`,
  confidence와 ROI padding은 각각 `0.10`이다. `white sunscreen bottle`만
  `sunblock`으로 변환하고 방해 클래스는 target으로 변환하지 않는다.
- lf02는 동일 구조가 동작했지만 추가 positive frame 검증 전에는 기본 Runtime에
  고정 적용하거나 production registry에 등록하지 않는다.
- Vision은 camera 선택, relation 판단, proposal call budget, target-only merge와
  camera re-selection을 수행하지 않는다.
- 기본 Lightweight `416 / 0.10`, Precise preset, 공통 스키마는 변경하지 않는다.
- 원본 Practice frame, 모델 가중치와 전체 실험 로그는 Git에 포함하지 않는다.

### lf04 persistent FP 후속 검증

2026-08-24 동일 코드와 환경에서 확보한 성공/실패 exact ROI 2장과 별도 lf04
6-camera capture를 사용해 테이블 위 녹색 병 모양 방해 객체를 재검증했다.

- 기존 단일 prompt 성공 frame: 정답 `0.187597`, 방해 객체 `0.178492`
- 기존 단일 prompt 실패 frame: 정답 `0.120480`, 방해 객체 `0.307879`
- 방해 클래스 추가 후 두 frame 모두 정답은 `sunblock` 1개로 유지
- 방해 객체는 각각 `green drink bottle` `0.425365`, `0.500667`로 분리
- 별도 lf04 `rig_1_a` ROI: 정답 `sunblock` `0.274065`; 테이블 위 후보
  3개는 모두 `green drink bottle`로 분리
- 다른 5개 camera에서는 canonical picnic-table 후보가 없어 target ROI 호출 없음
- 보수적인 6-camera full-frame 검사에서 새 `sunblock` FP는 증가하지 않았지만,
  `rig_3_c`의 기존 별도 FP `0.191385`는 남아 있음

따라서 이 설정은 landmark ROI 전용 preset에만 적용한다. generic full-frame
sunblock rescue로 확대하거나 `green drink bottle`을 `sunblock`으로 alias하지 않는다.

## 6. Prompt embedding cache와 latency 계측

실제 lf04 E2E에서 prompt 전환마다 MobileCLIP class embedding 생성이 반복되어
약 22초가 소요됐다. Vision detector는 prompt tuple을 key로 text embedding을
캐시하고, 같은 prompt로 다시 전환할 때 Ultralytics의
`set_classes(classes, embeddings=...)`에 캐시 값을 전달한다.

- 최초 prompt: embedding 생성 후 CPU cache 보관
- 기존 prompt 재전환: cache hit, embedding 재생성 없음
- 동일 prompt 연속 호출: `set_classes()`도 다시 호출하지 않음
- 모델 head는 active class-state가 하나이므로 서로 다른 prompt 전환 시
  `set_classes()` 호출 자체는 유지
- cache는 detector instance 단위이며 첫 사용 cold-start 비용은 제거하지 않음

호출 직후 `detector.last_timing`에서 다음 값을 확인할 수 있다.

```python
timing = detector.last_timing
print(timing.to_dict())
```

- `prompt_changed`
- `embedding_cache_hit`
- `embedding_ms`
- `set_classes_ms`
- `predict_ms`
- `total_ms`: 위 세 구간의 합

prompt가 바뀐 호출은 같은 값을 INFO log로 남긴다. 기존
`VisionDetectionBatch.inference_ms`는 호환성을 위해 계속 `predict_ms`만 의미한다.
따라서 기존 offline ROI 약 20ms와 prompt cold-start 시간을 구분할 수 있다.

로컬 RTX 4070 SUPER, Ultralytics `8.4.115`, 실제 lf04 `rig_1_a` frame에서
`lightweight → picnic table → white sunscreen bottle → lightweight → picnic table`
순서로 확인한 결과는 다음과 같다.

- 첫 `picnic table`: embedding `1037.502ms`, set-classes `0.098ms`, predict `93.260ms`
- 재전환 `lightweight`: cache hit, embedding `0ms`, set-classes `0.034ms`
- 재전환 `picnic table`: cache hit, embedding `0ms`, set-classes `0.030ms`, predict `24.760ms`

서버의 절대 시간은 다를 수 있지만, 실제 YOLOE에서도 cache hit 시 MobileCLIP
embedding 재생성이 생략되는 것을 확인했다.

## 7. lf02 실제 E2E 후속 검증

2026-08-24 공유된 실제 lf02 E2E에서는 Runtime control flow regression이 없었고,
기존과 같이 full-frame tumbler detection에서 target을 찾지 못했다. production ROI
preset이 등록되지 않은 상태이므로 이 결과는 ROI preset의 성공 또는 실패 재현으로
계산하지 않는다. 현재 로컬에 보존된 독립 lf02 positive frame은 2026-08-23에
캡처한 6-camera 세트 한 개뿐이다.

해당 세트의 canonical bench proposal 전체를 다시 검사했다. 이번 실행에서는
13개 ROI가 반환됐으며 `small black tumbler`, `imgsz=1600`, padding `0.25` 결과는
다음과 같았다.

- target confidence: `0.100135`
- 다른 ROI 최고 confidence: `0.080764`
- 분리 폭: `0.019372`
- 두 값을 분리하는 중간 threshold: 약 `0.09045`

9개 visual prompt를 비교했지만 더 안정적인 후보는 없었다. `small dark tumbler`는
target `0.114521`, 오탐 `0.099300`으로 분리 폭이 더 작았고, 나머지 주요 후보는
오탐 confidence가 target confidence보다 높았다.

독립 frame을 대신할 수는 없지만 민감도를 확인하기 위해 동일 positive frame에서
밝기 5개, padding 5개, ROI shift 6개를 적용했다. threshold `0.09`를 통과한 경우는
16개 중 6개였고 target confidence 최솟값은 `0.033491`이었다. 특히 padding과 ROI
위치가 조금만 달라져도 confidence가 threshold 아래로 내려갔다.

**판정: `MORE DATA REQUIRED — DO NOT REGISTER`**

현재 값을 production `target_roi_rescue_preset("tumbler")`로 등록하지 않는다.
Runtime 변경 없이 preset만 추가할 수 있는 계약은 준비돼 있지만, 잘못 등록하면
음성 ROI의 `0.080764` 후보가 camera selection에 섞이거나 실제 target이 작은 ROI
변화만으로 누락될 수 있다. 다음 등록 검토에는 서로 다른 Practice round에서 캡처한
독립 positive frame과 전체 6-camera bench ROI가 필요하다. 합성 변형 결과는 독립
positive 표본으로 계산하지 않는다.

## 8. Stage 1 전체 LF 후속 감사

2026-08-24에 추가 확보한 umbrella 4개, tumbler 4개, pencilcase 1개 problem의
6-camera frame을 사용한 후속 결과는
[`vision_stage1_lf_failure_audit_r03.md`](vision_stage1_lf_failure_audit_r03.md)에
정리했다. 여러 독립 scene에서도 안전한 공통 threshold가 확인되지 않아 umbrella,
tumbler, pencilcase production preset은 추가하지 않는다.
