# [Vision] Target-specific Rescue + Sunblock 추가 검증 3

## 범위

- 기준: `feature/runtime-integration`의 `42ee2f8`
- 기본 Lightweight preset `416 / 0.10`은 변경하지 않았다.
- Runtime, CameraSelector, Parser, TargetSelector, 공통 스키마는 변경하지 않았다.
- Vision은 카메라를 선택하거나 landmark 관계를 판단하지 않는다.
- `bottle`, `cup`, `thermos` 같은 broad alias는 추가하지 않았다.

## 1. Mug rescue

새 Detector 메서드를 추가하지 않고 기존 명시적 preset 실행 경로를 재사용한다.
공개 상수 `MUG_RESCUE_PRESET`의 계약은 다음과 같다.

| 항목 | 값 |
| --- | --- |
| Prompt | `red mug` |
| imgsz | `1280` |
| confidence | `0.25` |
| Canonical label | `red mug → mug` |
| 출력 | 기존 공통 `DetectionBatch` |

기존 R02 실데이터 확인 결과는 양성 CCTV 1개에서 target confidence
`0.321748`, bbox `[695.7393, 180.9534, 714.0262, 200.0118]`이었고,
검토된 음성 CCTV 4개에서 false positive는 0개였다.

Runtime 담당은 target과 적용할 카메라를 결정한 뒤 아래처럼 명시적으로 호출한다.

```python
from agent.vision_detector import MUG_RESCUE_PRESET

local_batch = detector.detect_local_with_preset(
    selected_frame,
    MUG_RESCUE_PRESET,
)
batch = local_batch.to_common()
```

입력은 선택된 카메라의 `RGBFrame` 한 개이고, 출력은 동일 카메라의 공통
`DetectionBatch` 한 개다. `camera_id`, 원본 CCTV 좌표계 bbox, confidence가
유지된다. 이 호출은 `ParsedCommand.target == "mug"`인 경우에만 Runtime이
선택적으로 사용해야 하며, Vision이 전체 CCTV에 자동 적용하지 않는다.

## 2. Selected-camera Tiled Precise

PR #21의 기존 `detect_precise_tiled`와 `detect_local_tiled`를 그대로 사용한다.
새 API는 추가하지 않았다.

```python
batch = detector.detect_precise_tiled(
    selected_frame,
    preset=target_preset,
    config=tiled_config,
)
```

- 입력: CameraSelector가 선택한 단일 `RGBFrame`
- 출력: 해당 카메라의 공통 `DetectionBatch`
- `camera_id`: 입력 frame과 동일
- bbox: tile offset 복원 후 원본 CCTV frame 좌표계
- 중복 detection: 기존 IoU dedup 적용
- alias: target 전용 preset에 명시된 정확한 alias만 canonical label로 변환

전체 CCTV에 tiled inference를 실행하는 경로는 만들지 않았다. 여러 후보가
필요하면 Runtime이 좁힌 소수 카메라 각각에 단일-frame API를 호출하고 결과를
카메라별 `DetectionBatch`로 유지해야 한다.

## 3. Sunblock 추가 양성 frame 검증

로컬 RTX 4070 SUPER에서 실제 R02 CCTV 캡처 5개를 사용했다. 양성은 서로
다른 캡처 2개, 음성은 `rig_2_c`, `rig_3_c`, `rig_7_a`의 3개다.

| 항목 | 결과 |
| --- | --- |
| Prompt | `small white bottle` |
| imgsz / confidence | `1600 / 0.05` |
| 양성 탐지 | `2 / 2` |
| 양성 confidence | `0.061131`, `0.145188` |
| confidence 최소 / 평균 / 최대 | `0.061131 / 0.103160 / 0.145188` |
| 최소 threshold margin | `+0.011131` |
| 음성 CCTV false positive | `0 / 3` |
| bbox 원본 frame 범위 | 전부 정상 |

### 판정

**`RESCUE CANDIDATE`**

추가 양성 frame에서 재현됐고 검토된 음성 CCTV에서 false positive가 없었다.
다만 최저 confidence의 절대 여유가 `0.011131`로 작고 양성 두 장 모두 같은
카메라의 유사 장면이므로, 기본 preset이나 Runtime 전역 동작에는 적용하지
않는다. Runtime 적용 전 다른 시점·카메라의 양성 데이터로 추가 확인하는 것이
안전하다.

원본 이미지, 모델 가중치와 전체 실험 로그는 Git에 포함하지 않는다.

## 4. 테스트

```powershell
python -m unittest discover -s tests -p 'test_vision_detector.py' -v
python -m unittest discover -s tests -p 'test_vision_target_stability.py' -v
python -m unittest discover -s tests -p 'test*.py' -v
```

검증 항목은 다음과 같다.

- Mug rescue의 prompt, imgsz, confidence 및 `red mug → mug` 변환
- 공통 `DetectionBatch`에서 `camera_id`, bbox, confidence 보존
- 기본 Lightweight `416 / 0.10` 회귀 방지
- 선택 카메라 Tiled Precise의 공통 출력, 원본 bbox와 exact alias 보존
- Sunblock 양성 confidence 분포와 threshold margin 자동 요약

## 5. 변경 파일

- `agent/vision_detector/rescue.py`
- `agent/vision_detector/__init__.py`
- `tools/vision_a6000_smoke/run_target_stability.py`
- `tests/test_vision_detector.py`
- `tests/test_vision_target_stability.py`
- `docs/experiments/vision_target_rescue_r03.md`
