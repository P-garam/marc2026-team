# Stage 1 Small-object Search Feasibility — R03

## 1. 목적

기존 full-frame inference와 단일 landmark ROI에서 실패한 `tumbler`, `umbrella`,
`pencilcase`가 multi-scale sub-crop search로 복구 가능한지 실제 Practice frame에서
확인했다. 이번 단계는 feasibility 검증이며 production preset이나 Runtime 동작은
변경하지 않는다.

다음 원칙을 유지했다.

- problem ID와 camera ID별 예외를 사용하지 않는다.
- 특정 frame에서만 통과하는 threshold를 production에 등록하지 않는다.
- broad alias를 추가하지 않는다.
- 기본 Lightweight `416 / 0.10`, mug rescue, sunblock ROI rescue를 변경하지 않는다.
- 기존 `DetectionBatch`와 원본 CCTV 좌표계 계약을 유지한다.
- 실제 frame, 모델 가중치와 raw 실험 로그를 Git에 포함하지 않는다.

## 2. 실험 방법

- 모델: `YOLOE-26N-Seg`
- Ultralytics: `8.4.115`
- 로컬 GPU: NVIDIA RTX 4070 SUPER
- crop inference: `imgsz=1600`
- window overlap: `50%`
- 진단 confidence: `0.001`

진단 confidence는 낮은 signal을 관찰하기 위한 값이며 production 제안이 아니다.
각 crop은 기존 `detect_local_region()`에 전달했다. 따라서 bbox와
`representative_pixel`은 기존 구현으로 원본 frame 좌표에 복원됐다.

각 target에 대해 다음을 비교했다.

1. target을 포함한 crop의 최대 confidence
2. 다른 camera 또는 다른 crop의 최대 false positive
3. 같은 원본 bbox가 겹치는 window에서 반복 검출되는 횟수와 window별 최대값
4. crop 위치를 조금 이동했을 때의 confidence 분포

겹치는 crop에서 같은 원본 bbox를 찾을 때는 동일 camera에서 detection 중심이
20px 이내인 경우를 하나의 진단 cluster로 묶었다. 이는 feasibility 집계를 위한
조건이며 production 알고리즘으로 확정한 값이 아니다.

## 3. Tumbler — lf02 bench

### 3.1 Search 구성

- 입력: 6-camera frame
- landmark prompt: `bench`
- landmark confidence / imgsz: `0.15 / 1280`
- proposal padding: `0.10`
- target prompt: `small dark tumbler`
- window size 비교: `96`, `128`, `160`, `192`, `256`

canonical bench proposal은 총 13개였다.

| Camera | Proposal 수 |
| --- | ---: |
| `rig_1_a` | 6 |
| `rig_2_b` | 3 |
| `rig_2_c` | 0 |
| `rig_3_b` | 2 |
| `rig_3_c` | 2 |
| `rig_7_a` | 0 |

confidence top-K를 사용하지 않고 13개 proposal을 모두 검사했다. 실제 target을
포함한 큰 bench proposal이 confidence 순위 5번째였기 때문이다.

### 3.2 결과

160px window가 가장 유리했다. 전체 13개 proposal에서 79개 window가 생성됐다.

- target bbox: 약 `(778.79, 156.73, 791.29, 169.52)`
- target 반복 window: 3개
- target confidence: `0.087415`, `0.106462`, `0.154354`
- target window별 최대 confidence 중앙값: `0.106462`
- 전체 negative cluster 최대 confidence: `0.084590`
- 가장 강한 negative cluster의 window별 최대 confidence 중앙값: `0.057126`
- target max 기준 보수적 margin: `+0.069764`
- cluster 중앙값 기준 margin: `+0.049336`

최적 160px crop 주변을 x/y 각각 최대 24px 이동한 49개 crop에서도 target signal이
유지됐다.

| 항목 | 결과 |
| --- | ---: |
| confidence 최소 | `0.072357` |
| confidence 중앙값 | `0.114836` |
| confidence 최대 | `0.159056` |
| `>= 0.075` | `48 / 49` |
| `>= 0.09` | `46 / 49` |
| detection miss | `0 / 49` |

단일 큰 ROI의 기존 target confidence `0.114521`과 비교하면 최고값 상승보다
중요한 변화는 overlapping crop에서 반복되는 target cluster와 negative cluster
사이에 분리 폭이 생긴 점이다.

### 3.3 판정

**`FEASIBLE`**

lf02에서는 landmark proposal 전체를 유지한 160px overlapping search가 target
signal을 안정적으로 살렸다. 다만 이 결과만으로 tumbler production preset을
등록하지 않는다. 다른 tumbler scene에서도 같은 window 크기와 cluster scoring이
재현되는지 추가 검증해야 한다.

## 4. Umbrella — lf05 / lf11

### 4.1 lf05 vending

canonical `small umbrella` prompt로 crop 크기만 줄였을 때는 개선이 부족했다.

- 192px crop target 최고: `0.032273`
- 같은 vending ROI의 FP 최고: `0.120531`

실제 자산 형태를 좁혀 표현한 exact visual prompt `small white folded umbrella`를
사용했을 때 192px crop에서 signal이 상승했다.

- target 반복 window: 3개
- target confidence: `0.063142`, `0.071016`, `0.191686`
- target window별 최대 confidence 중앙값: `0.071016`
- negative cluster 최대 confidence: `0.047946`
- 가장 강한 negative cluster의 window별 최대 confidence 중앙값: `0.032247`
- target max 기준 margin: `+0.143740`

하지만 최적 crop 주변 위치 변화에는 민감했다.

| 항목 | 결과 |
| --- | ---: |
| 이동 crop 수 | `25` |
| detection miss | `5` |
| confidence 중앙값 | `0.060312` |
| confidence 최대 | `0.191686` |
| `>= 0.05` | `14 / 25` |

### 4.2 lf11 taxi

동일한 `small white folded umbrella` prompt와 multi-scale crop을 lf11에 적용했을 때
재현되지 않았다.

| Window | target 최고 | 같은 scene-region FP 최고 |
| ---: | ---: | ---: |
| `128` | `0.004648` | `0.050605` |
| `160` | `0.012619` | `0.026852` |
| `192` | `0.028560` | `0.014723` |
| `256` | `0.018452` | `0.017102` |

192px crop에서 작은 양의 margin은 있었지만 absolute confidence가 낮고 다른
camera negative search를 통과했다고 볼 수 없다. 또한 현재 canonical taxi
landmark rescue `0.15`에서는 이 frame의 taxi proposal이 생성되지 않아 landmark
search를 시작하기 위한 조건도 부족하다.

### 4.3 판정

**`MARGINAL`**

lf05 한 scene에서는 meaningful signal이 생겼지만 crop 위치 안정성과 lf11
교차-scene 재현성이 부족하다. `small white folded umbrella`를 production에 바로
등록하지 않는다.

현재 YOLOE 구조 안에서 다음 단계는 additional umbrella frame과 정확한 GT bbox를
사용한 재검증이다. 그 결과도 lf11 수준이면 class-agnostic proposal 후 후보 분류,
또는 R03 Dataset Generator 기반 small-object fine-tuning이 더 현실적이다.

## 5. Pencilcase — lf07 picnic table

### 5.1 Landmark search 제약

canonical `picnic table`, `confidence=0.15`에서는 GT `rig_3_b` proposal이 0개였고
`rig_1_a` proposal만 1개였다. 따라서 현재 landmark ROI 경로로는 target search가
시작되지 않는다.

`wooden picnic table`은 GT `rig_3_b`에서 `0.405254`로 landmark를 복구했지만,
`rig_1_a`에서도 `0.672006`이므로 이것만으로 target camera를 선택할 수 없다.

### 5.2 Selected-camera scene tile

Runtime의 camera recovery로 GT camera가 후보에 포함됐다고 가정하고 `rig_3_b`
전체를 `small red and white pouch` prompt로 탐색했다.

| Window | target 최고 | 같은 GT frame FP 최고 | margin |
| ---: | ---: | ---: | ---: |
| `96` | `0.187872` | `0.099007` | `+0.088865` |
| `128` | `0.169772` | `0.130668` | `+0.039104` |
| `160` | `0.321255` | `0.327111` | `-0.005856` |
| `192` | `0.496263` | `0.220312` | `+0.275951` |
| `256` | `0.650054` | `0.261861` | `+0.388192` |

256px crop 주변을 ±24px 이동한 결과 target signal은 안정적이었다.

| 항목 | 결과 |
| --- | ---: |
| confidence 최소 | `0.400164` |
| confidence 중앙값 | `0.561750` |
| confidence 최대 | `0.734282` |
| `>= 0.40` | `49 / 49` |
| detection miss | `0 / 49` |

### 5.3 Cross-camera FP와 후보 검증

같은 256px search를 다른 camera에도 적용하면 차량 후미등이 pencilcase보다 더
높게 검출됐다.

- target cluster window 수 / max / 중앙값: `4 / 0.650054 / 0.611925`
- `rig_7_a` 차량 후미등 FP 1: `4 / 0.710402 / 0.621364`
- `rig_7_a` 차량 후미등 FP 2: `4 / 0.660996 / 0.643655`

겹치는 window 반복 횟수와 confidence 중앙값 모두 target과 분리되지 않는다.
`red mug`, `car tail light`를 함께 제공하는 distractor-aware prompt도 첫 번째 차량
후미등을 계속 `small red and white pouch` `0.710402`로 분류했다.

따라서 raw tile max, overlapping-window consensus, 간단한 distractor prompt만으로는
camera 간 separation이 생기지 않는다. 반면 Runtime이 올바른 camera를 먼저 좁힌
후의 selected-camera target recall에는 효과가 크다.

### 5.4 판정

**`MARGINAL`**

- selected-camera target rescue만 보면 `FEASIBLE`에 가깝다.
- 6-camera camera selection까지 포함하면 차량 FP 때문에 아직 안전하지 않다.
- target 후보와 landmark가 같은 camera에 있다는 조건만으로도 `rig_1_a`의
  table/mug 조합이 남을 수 있으므로 단순 landmark co-occurrence도 충분하지 않다.

후속 후보는 R03 데이터로 학습한 후보 검증기 또는 small-object detector다. 현재
YOLOE를 유지한다면 Runtime이 좁힌 소수 camera에서만 tile search를 실행하고,
결과를 바로 camera score로 사용하지 않는 조건이 필요하다.

## 6. 기존 Vision 구조에서의 구현 가능성

원본 좌표 복원과 공통 출력 계약은 기존 `detect_local_region()`과
`detect_region()`으로 이미 해결돼 있다. `detect_region()`의 인자나 반환 타입을
변경할 필요는 없다.

필요한 기능은 별도의 search orchestration이다.

```text
RGBFrame + search_bbox + InferencePreset + SearchConfig
    → overlapping sub-crop 생성
    → crop별 detect_local_region()
    → 원본 좌표 detection cluster
    → window별 최대 confidence / 반복 횟수 집계
    → dedup된 DetectionBatch
```

권장 방향은 기존 단일 crop API를 확장해 복잡하게 만드는 것보다 별도 helper를
추가하는 것이다.

```text
detect_region_search(
    frame,
    search_bbox,
    preset,
    window_sizes,
    overlap,
    call_budget,
) -> DetectionBatch
```

- 내부에서 기존 `detect_local_region()`과 `deduplicate_detections()`를 재사용한다.
- Camera Selection과 landmark reasoning은 Runtime에 남긴다.
- search는 선택된 camera 또는 Runtime이 좁힌 소수 camera에만 적용한다.
- confidence top-K proposal만 사용하지 않고 큰 면적 proposal 보존 규칙을 둔다.
- Common Schema는 변경하지 않는다.
- 구현 전 window 크기와 consensus score는 추가 independent frame으로 확정한다.

### 6.1 Generic helper 구현

위 구조를 기존 API와 분리된 다음 Vision helper로 구현했다.

```python
config = RegionSearchConfig(
    window_sizes=(160,),
    overlap_ratio=0.50,
    padding_ratio=0.10,
    nms_iou=0.50,
    max_windows=128,
)

batch = detector.detect_region_search(
    frame=frame,
    search_bbox=search_bbox,
    preset=preset,
    config=config,
)
```

- `detect_local_region()`으로 각 crop을 추론한다.
- 기존 `deduplicate_detections()`로 원본 좌표 detection을 병합한다.
- 반환값은 기존 공통 `DetectionBatch`이며 `camera_id`, 원본 width/height와 원본
  좌표 bbox를 유지한다.
- `max_windows`를 넘으면 첫 inference 전에 실패하므로 일부 영역만 검색한 결과를
  정상 결과처럼 반환하지 않는다.
- `max_windows`는 helper 한 번의 제한이다. 여러 camera와 여러 proposal을 합친 전체
  call budget은 계속 Runtime이 관리한다.
- camera selection, landmark proposal 생성과 target 판정은 Vision helper에 포함하지
  않는다.

Common Schema, 기존 `detect_region()`, Lightweight/Precise preset, mug와 sunblock
rescue는 변경하지 않았다.

### 6.2 Tumbler independent scene 검증

helper 구현 후 먼저 lf02의 기존 bench-proposal 실험을 다시 실행했다.

| 항목 | 결과 |
| --- | ---: |
| bench proposal | `13` |
| 160px search window | `79` |
| target 최고 confidence | `0.154354` |
| 다른 proposal/camera 최고 후보 | `0.071527` |
| target margin | `+0.082827` |
| predict 합계 | `2057.585ms` |
| search wall time | `3090.698ms` |

기존 target bbox와 같은 위치의 `(778.84, 156.66, 791.26, 169.62)`가 복구되어 lf02
결과는 재현됐다.

같은 target 설정 `small dark tumbler / imgsz=1600 / conf=0.001`과 같은 search
설정 `160px / overlap 50% / padding 0.10`을 lf02, lf03, lf09, lf10의 모든 CCTV
전체 frame에도 적용했다. 이는 helper 자체의 scene 간 signal과 cross-camera 후보를
같은 grid에서 비교하기 위한 진단이며, 모든 camera에 production search를 적용하자는
제안이 아니다. camera당 120개, scene당 720개 window를 사용했다.

| Scene | GT camera target 신호 | 비-target/cross-camera 최고 | margin | 판정 |
| --- | ---: | ---: | ---: | --- |
| lf02 | `0.041923` | `0.175631` | `-0.133708` | bench proposal 제한 시에만 복구 |
| lf03 | 확인 가능한 target 없음 | `0.253770` | 계산 불가 | 실패 |
| lf09 | `0.020534` | `0.162306` | `-0.141772` | 진단 threshold에서만 검출 |
| lf10 | `0.189708` | `0.248446` | `-0.058737` | selected-camera 후보이나 camera 분리 실패 |

lf02, lf09, lf10 target 위치는 기존 audit에서 수동 확인한 bbox를 사용했다. lf03은
정확한 target annotation이 없어 target confidence를 추정하지 않았다. 대신 canonical
fire-hydrant proposal 한 개에 같은 search를 적용했으며 최고 `0.024877` 후보도
hydrant 본체와 겹쳤다. 실제 tumbler signal로 볼 수 없다.

전체-frame 6-camera wall time은 scene당 약 `15.8~19.3s`였다. warm 상태의 camera
한 개는 약 `2.54~2.84s`였으며, 첫 lf02 camera는 model/prompt 준비를 포함해 약
`6.08s`였다. 따라서 이 방식은 Runtime이 고른 region 또는 소수 camera에 제한해야
한다.

네 scene에 공통으로 적용할 수 있는 confidence threshold는 생기지 않았다. lf02의
bench-proposal search와 lf10의 selected-camera search에서는 signal이 살아났지만,
lf03은 실패했고 lf09 signal은 cross-camera 후보보다 크게 낮았다. 따라서 generic
helper 구현은 유지하되 `target_roi_rescue_preset("tumbler")` 등록과 Runtime production
연결은 계속 보류한다.

## 7. 최종 판단

| Target | 판정 | 현실적인 현재 방법 |
| --- | --- | --- |
| Tumbler helper | `FEASIBLE` | lf02 bench proposal과 lf10 selected-camera에서 target signal 복구 |
| Tumbler production preset | `MORE DATA REQUIRED` | lf03 실패, lf09 저신뢰와 cross-camera FP로 등록 보류 |
| Umbrella | `MARGINAL` | exact visual prompt + 192px crop은 lf05에서만 유효, 추가 데이터 필요 |
| Pencilcase | `MARGINAL` | selected-camera 256px search는 유효, cross-camera 후보 검증 필요 |

### 우선순위 제안

1. generic region-search helper는 독립 API로 유지한다.
2. Tumbler preset과 Runtime production 연결은 추가 target annotation 또는 개선된
   candidate verifier가 준비될 때까지 보류한다.
3. Pencilcase는 Runtime camera recovery 이후 selected-camera rescue로만 검증한다.
4. Umbrella는 추가 GT annotation에서 재현되기 전 production 연결을 보류한다.
5. Umbrella/Pencilcase cross-camera 문제가 유지되면 R03 Dataset Generator 기반
   fine-tuning 또는 별도 candidate verifier를 검토한다.
