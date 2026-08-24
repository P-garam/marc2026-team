# Stage 1 LF Vision 실패 패턴 감사 — R03

## 1. 목적과 범위

Stage 1 전체 LF를 동일 baseline으로 실행했을 때 반복된 Vision 실패를 실제
6-camera 캡처로 재검증했다. 우선순위는 `umbrella → tumbler → pencilcase`이며,
새 preset을 등록하기 전에 GT camera recall과 다른 camera의 false positive를 함께
확인하는 것이 목적이다.

- 기준 branch: `integration/stage1-ct-e2e`
- 기준 commit: `758faf9705195f823afd1c6d55eaea1408b2be54`
- 모델: `YOLOE-26N-Seg`
- Ultralytics: `8.4.115`
- 로컬 검증 GPU: NVIDIA RTX 4070 SUPER
- 기본 Lightweight: `imgsz=416`, `confidence=0.10` 유지
- Common Schema, Runtime, Parser, Selector, `marc_sdk` 변경 없음

현재 Vision branch의 detector/rescue production 동작은 기준 commit과 동일하다.
실제 frame, 모델 가중치와 전체 raw 실험 로그는 Git에 포함하지 않는다.

## 2. 입력 데이터

2026-08-24에 전달된 다음 실제 Practice 캡처를 사용했다. 각 폴더에는 6개 camera의
PNG와 frame metadata가 있고, 이 파일들은 로컬 `outputs/`에서만 사용했다.

### Umbrella

- `lf05_umbrella_vending_r02`
- `lf06_umbrella_fallenbike_r01`
- `lf08_umbrella_parking_r01`
- `lf11_umbrella_taxi_r01`

### Tumbler

- `lf02_tumbler_bench`
- `lf03_tumbler_hydrant_r01`
- `lf09_tumbler_parking_r01`
- `lf10_tumbler_taxi_r01`

### Pencilcase

- `lf07_pencilcase_table_r01`

검증은 full-frame prompt sweep과, landmark 또는 수동으로 확인한 target 주변 ROI
inference로 나눠 수행했다. 낮은 confidence까지 관찰하기 위해 진단 실행에서는
`0.001`을 사용했지만, 이는 production threshold 제안이 아니다.

## 3. Umbrella — `rig_2_b` 반복 false positive

### 3.1 원인 확인

네 problem의 `rig_2_b`는 동일한 고정 CCTV 구도이며 화면 왼쪽 아래에 청록색 차량의
지붕/보닛이 크게 잘려서 들어온다. 기본 Lightweight가 이 영역을 umbrella로
반복 분류했다.

| Problem | confidence | bbox `(x1, y1, x2, y2)` | 대표 픽셀 |
| --- | ---: | --- | --- |
| lf05 | `0.243267` | `(0.0, 498.7, 558.2, 718.8)` | 약 `(279, 719)` |
| lf06 | `0.207676` | `(0.0, 498.9, 558.2, 718.8)` | 약 `(279, 719)` |
| lf08 | `0.161833` | `(0.0, 501.2, 557.9, 718.7)` | 약 `(279, 719)` |
| lf11 | `0.175179` | `(0.0, 496.3, 557.3, 718.9)` | 약 `(279, 719)` |

Runtime에서 기록된 `(x≈281, y≈719)`와 일치한다. bbox가 원본 frame의 왼쪽과
아래쪽 경계에 동시에 붙고, 폭이 frame의 약 44%이므로 실제 접힌 umbrella와
크기·형상이 다르다.

### 3.2 Prompt 변경 결과

단일 prompt, `imgsz=1600`으로 다시 실행해도 차량 FP는 유지됐다.

| Prompt | 네 scene의 `rig_2_b` 차량 FP confidence 범위 |
| --- | ---: |
| `umbrella` | `0.094331 ~ 0.235507` |
| `folded umbrella` | `0.037588 ~ 0.081615` |
| `closed umbrella` | `0.059439 ~ 0.126227` |
| `compact umbrella` | `0.070120 ~ 0.131875` |
| `small umbrella` | `0.056101 ~ 0.119526` |
| `white umbrella` | `0.019655 ~ 0.047299` |
| `red umbrella` | `0.007490 ~ 0.016377` |
| `black umbrella` | `0.006953 ~ 0.017135` |

색상 prompt는 FP confidence를 낮췄지만 GT recall도 함께 사라져 production 해법이
되지 못했다. `umbrella on ground` 같은 prompt는 차량 FP를 오히려 최대 약
`0.458`까지 높였다.

### 3.3 GT recall

- lf05의 흰색 접힌 target은 작은 target ROI에서도 최고 약 `0.012`였다.
- lf11의 흰색 접힌 target은 full-frame `small umbrella`에서 약 `0.0189`였다.
- lf06에서 `(x≈342, y≈350)`의 빨강/흰색 물체는 umbrella가 아니라 lf07에서도
  동일하게 보이는 pencilcase다. 이 물체가 tight ROI에서 umbrella로 높게 나온
  결과는 umbrella true positive가 아니라 false positive로 처리해야 한다.
- lf06의 trash-can 주변과 lf08 GT frame에서는 production threshold로 분리 가능한
  umbrella target을 확인하지 못했다.

즉, FP만 제거하더라도 나머지 GT camera에서 target recall이 확보되지 않는다.

### 3.4 판정

**`DO NOT REGISTER`**

- 단일 prompt/confidence로 GT recall과 `rig_2_b` FP 제거를 동시에 만족하지 못한다.
- `(두 frame 경계 접촉 + 매우 큰 bbox)` 조건은 차량 FP를 제거할 수 있는 일반적
  geometry guard 후보지만, 현재 GT recall이 없으므로 이것만 production에 넣어도
  Stage 1 성공으로 이어지지 않는다.
- camera ID나 문제 ID 기반 예외는 추가하지 않는다.
- 후속 검증에는 scorer 또는 Dataset Generator가 제공한 실제 umbrella bbox/마스크가
  필요하다. 수동 추정 pixel만으로 낮은 confidence 후보를 true positive로 확정하지
  않는다.

## 4. Tumbler — 네 독립 problem recall 검증

### 4.1 Full-frame 결과

`tumbler`, `black tumbler`, `small black tumbler`, `dark tumbler`,
`small dark tumbler`, `travel mug`, `black thermos`, `black cup`,
`insulated cup`을 `imgsz=1600`에서 비교했다.

실제 target 후보는 대부분 `0.00 ~ 0.04`였지만 다른 camera의 차량/대형 객체가
`0.45 ~ 0.78`까지 검출됐다. 따라서 full-frame prompt 또는 threshold 조정만으로는
camera selection에 사용할 수 없다.

### 4.2 Landmark/target ROI 결과

가장 재현성이 높았던 `small dark tumbler`, `imgsz=1600` 결과는 다음과 같다.

| Problem | ROI | target confidence | 결과 |
| --- | --- | ---: | --- |
| lf02 | bench, padding `0.25` | `0.114521` | 검출 |
| lf03 | fire hydrant | 분리 가능한 target 없음 | 실패 |
| lf09 | 수동 확인 target ROI | `0.028275` | 진단 threshold에서만 검출 |
| lf10 | taxi, padding `0.25` | `0.033000` | 진단 threshold에서만 검출 |

lf03 hydrant ROI에서 최대 `0.129376`이 나온 box는 tumbler가 아니라 fire hydrant
본체를 따라간 box다. 이를 target confidence로 계산하면 안 된다. 실제 frame에서는
hydrant 주변 target이 가려졌거나 식별할 수 없었고, ROI 확대만으로 복구되지 않았다.

lf02에서 이전에 확인한 다른 ROI 최고 false positive는 `0.099300`이며, target과의
간격은 약 `0.0152`다. lf02 target과 이 FP를 분리하는 threshold는 lf09와 lf10의
target confidence보다 높다. 따라서 네 problem에 공통으로 적용할 threshold가 없다.

기존 lf02 동일 frame 민감도 검사에서도 밝기·padding·ROI shift 16개 중 threshold
`0.09`를 통과한 경우가 6개뿐이었다. 새 세 scene은 이 불안정성이 단일 frame에만
국한되지 않음을 보여준다.

### 4.3 판정

**`MORE DATA REQUIRED — DO NOT REGISTER`**

- `target_roi_rescue_preset("tumbler")`는 계속 `None`으로 유지한다.
- broad alias인 `cup → tumbler`, `bottle → tumbler`, `thermos → tumbler`는 추가하지
  않는다.
- lf02 전용 값은 lf09/lf10을 누락하고 lf03 hydrant 오탐을 통과시킬 수 있으므로
  production preset으로 일반화할 수 없다.
- 특히 lf03은 실제 target annotation 또는 다른 시점의 비가림 frame이 필요하다.

## 5. Pencilcase — lf07 recall/FP

GT `rig_3_b`의 빨강/흰색 pencilcase bbox는 약
`(325.2, 339.3, 359.5, 361.2)`였다. `imgsz=1600` full-frame 결과는 다음과 같다.

| Prompt | GT confidence | 다른 camera 최대 FP |
| --- | ---: | ---: |
| `pencilcase` | `0.007596` | `0.530369` |
| `pencil case` | `0.006866` | `0.538263` |
| `pencil pouch` | `0.008508` | `0.301140` |
| `red pencil case` | `0.095956` | `0.828424` |
| `small red and white pouch` | `0.203471` | `0.436393` |

`small red and white pouch`는 target recall을 개선하지만, 다른 camera의 table 위 mug를
더 높은 confidence로 오탐한다. exact visual prompt를 canonical pencilcase로 매핑해도
camera selection에는 안전하지 않다.

### 판정

**`DO NOT REGISTER`**

추가 positive/negative frame과 landmark ROI에서 target/FP가 분리되기 전에는 별도
production preset을 만들지 않는다.

## 6. Prompt embedding latency

기존 detector 단위 cache는 정상 동작한다. 같은 prompt tuple 재사용 시
`embedding_ms=0`과 cache hit가 확인됐으므로, 이번 correctness 실패의 직접 원인은
embedding cache가 아니다. 첫 사용 prompt의 cold embedding 편차는 별도 성능 문제로
유지한다.

## 7. Runtime 전달 결론

| Target | Production 판단 | Vision production 변경 |
| --- | --- | --- |
| Umbrella | `DO NOT REGISTER` | 없음 |
| Tumbler | `MORE DATA REQUIRED — DO NOT REGISTER` | 없음 |
| Pencilcase | `DO NOT REGISTER` | 없음 |

- 기본 Lightweight `416 / 0.10`, Precise, 공통 `DetectionBatch` 계약은 유지한다.
- 기존 `sunblock` ROI preset과 mug rescue 계약은 변경하지 않는다.
- 현재 증거로는 세 target 중 어떤 것도 Runtime에서 canonical target만 넘겨 안전하게
  호출할 새 preset이 없다.
- Umbrella의 대형 border FP는 별도 geometry guard 후보지만 GT recall 해결과 함께
  재검증한 뒤 적용해야 한다.
- 추가 annotation을 확보하기 전까지 problem별/camera별 hardcode나 broad alias를
  넣지 않는다.

## 8. Small-object search 후속 feasibility

현재 preset을 바로 포기하지 않고 landmark/scene 영역을 overlapping sub-crop으로
분할해 고해상도 추론하는 후속 실험을 수행했다. 상세 결과는
[`vision_small_object_search_feasibility_r03.md`](vision_small_object_search_feasibility_r03.md)에
정리했다.

- lf02 Tumbler: `FEASIBLE`
- Umbrella: `MARGINAL`
- Pencilcase: `MARGINAL` (`selected-camera` 조건에서는 recall 개선)

이 결과는 production preset 등록이 아니라 search 방식의 가능성 판정이다.
