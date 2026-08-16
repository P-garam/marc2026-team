# RTX A6000 저장 프레임 Vision Smoke Test

공식 Demo, Starter Kit, Platform 컨테이너를 수정하지 않고 저장된 실제 MARC CCTV
프레임을 별도 GPU 컨테이너에서 실행합니다.

## 격리 범위

- 팀 Vision 코드는 읽기 전용 마운트
- 모델 파일은 읽기 전용 마운트
- 실제 CCTV 프레임은 읽기 전용 마운트
- 결과 폴더만 쓰기 허용
- 실행 중 네트워크 차단 (`network_mode: none`)
- 서버 GPU 그룹 기본값 `65537`

## 고정 환경

- `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime`
- `torch==2.9.1`
- `torchvision==0.24.1`
- `ultralytics==8.4.115`
- Ultralytics CLIP commit `488e81a6711eea7346872b46ea928b367da8889d`

빌드 중에만 외부 패키지를 받습니다. 실행 단계에서는 네트워크를 차단하고 누락
의존성의 자동 설치도 비활성화합니다.

## 필수 마운트

실행 전에 다음 환경 변수를 절대 경로로 지정합니다.

```bash
export VISION_REPO_PATH="$HOME/marc2026-team-vision-a6000"
export VISION_MODEL_DIR="$HOME/vision-a6000-smoke/models"
export VISION_INPUT_DIR="$HOME/vision-smoke-yeongjun/headless"
export VISION_OUTPUT_DIR="$HOME/vision-a6000-smoke/results"
```

`VISION_MODEL_DIR`에는 아래 두 파일이 필요합니다.

```text
yoloe-26n-seg.pt
mobileclip2_b.ts
```

## 실행

```bash
docker compose build
docker compose run --rm vision-smoke
```

생성 결과:

```text
a6000_environment.json
a6000_detection_batch_lightweight.json
a6000_detection_batch_precise.json
a6000_latency_lightweight.json
a6000_latency_precise.json
a6000_smoke_summary.json
```

공유 서버에서는 빌드 전후 `quota -s`를 실행해 사용량을 기록합니다.

## R02 소형 target 다중 CCTV 안정성 검증

Notion의 `Vision 실데이터 탐지 안정화 2` 작업은 기본 Vision preset을 바로
변경하는 작업이 아닙니다. `tumbler`, `mug`, `sunblock`, `pencilcase`를 실제 R02
여러 CCTV에서 진단하고, 안정적인 preset 후보와 false positive를 기록합니다.

### 1. R02 CCTV 프레임 수집

Platform과 Agent가 정상 실행 중이고 Practice 시나리오가 시작된 상태에서, 저장소의
수집 스크립트를 Agent 컨테이너 표준 입력으로 실행합니다. 컨테이너 이미지나 설정은
수정하지 않고 `/tmp`에 캡처 결과만 만듭니다.

```bash
cd ~/marc2026-team

docker exec -i demo-agent-1 bash -lc \
  'source /opt/ros/humble/setup.bash && python3 - --scenario rt01_parking_tumbler --output-dir /tmp/vision-r02' \
  < tools/vision_a6000_smoke/capture_r02_cctv_frames.py

mkdir -p "$HOME/vision-r02-input"
docker cp demo-agent-1:/tmp/vision-r02/. "$HOME/vision-r02-input/"
```

각 CCTV의 PNG/PPM/JSON과 `target_stability_manifest.draft.json`이 생성됩니다. PNG는
Windows에서 바로 열어 target 위치를 확인할 수 있습니다. 수집 전에
기존 Platform/Agent를 내리지 않습니다. 같은 시나리오의 live CCTV가 발행되는 동안
실행해야 합니다.

### 2. 실제 화면을 보고 manifest 주석 작성

`target_stability_manifest.draft.json`을
`target_stability_manifest.json`으로 복사한 뒤 각 카메라 화면을 직접 확인합니다.

- target이 실제로 보이면 `present: true`와 `expected_pixel` 또는 `expected_bbox` 기록
- target이 없음을 확인했으면 `present: false` 기록
- 가려짐 등으로 판단할 수 없으면 해당 target 자체를 `targets`에서 생략

확인하지 않은 카메라를 임의로 음성(`present: false`) 처리하면 false positive 수치가
왜곡되므로 금지합니다. 형식은 `target_stability_manifest.example.json`을 따릅니다.

### 3. 격리된 A6000 환경에서 matrix 실행

수집 폴더와 작성한 manifest가 `VISION_INPUT_DIR` 아래에 있어야 합니다.

```bash
export VISION_INPUT_DIR="$HOME/vision-r02-input"
export VISION_REPEATS=3
export VISION_WARMUP=1

docker compose build
docker compose run --rm --entrypoint python vision-smoke \
  /opt/vision-smoke/run_target_stability.py \
  --manifest /input/target_stability_manifest.json \
  --input-root /input \
  --output /output/a6000_stage1_target_stability.json
```

기본 matrix는 Notion의 비교 순서를 그대로 사용합니다.

1. 현재 Lightweight (`imgsz=416`, `confidence=0.10`)
2. 이미지 크기 증가
3. confidence 감소
4. prompt 변경

Tumbler의 `cup`/`bottle`은 진단용일 뿐 Selector alias로 자동 확정하지 않습니다.
결과 JSON은 실제 label, confidence, bbox, 전체 `DetectionBatch`, latency, target match,
negative CCTV false positive, target별 추천 후보와 미완료 조건을 포함합니다. 같은 이름의
Markdown 파일도 함께 생성되어 Notion 결과 표에 복사할 수 있습니다. 추천값은 기본
preset을 자동으로 변경하지 않습니다.

### 완료 판정

결과의 `summary.status`가 `COMPLETE`이려면 각 target마다 다음 조건이 필요합니다.

- 서로 다른 CCTV 2개 이상에서 실행
- 위치가 주석된 positive CCTV에서 target match 성공
- target이 없다고 확인한 negative CCTV에서 false positive 평가
- 추천 후보 생성

프레임이나 주석이 부족하면 `INCOMPLETE`로 남습니다. 이는 실행 실패가 아니라 실제
R02 검증 데이터가 더 필요하다는 뜻입니다.

## 선택된 CCTV 소형 객체 Precise 진단

전체 CCTV 타일링은 지연과 오탐이 크므로 기본 Lightweight scan에는 적용하지 않습니다.
Camera Selection이 선택한 CCTV 한 장에서만 아래 진단 경로를 실행합니다. 시각 프롬프트
(`black thermos`)는 외부 공통 출력에서 원래 target 라벨(`tumbler`)로 명시적으로
복원되며, bbox는 원본 CCTV 좌표를 유지합니다.

```bash
docker compose run --rm --entrypoint python vision-smoke \
  /opt/vision-smoke/run_selected_camera_precise.py \
  --repo /workspace \
  --model /models/yoloe-26n-seg.pt \
  --image /input/rt01_parking_tumbler/rig_7_a.png \
  --camera-id rig_7_a \
  --target tumbler \
  --prompt "black thermos" \
  --confidence 0.005 \
  --image-size 960 \
  --tile-size 320 \
  --tile-overlap 80 \
  --warmup 1 \
  --repeats 3 \
  --expected-pixel 500 290 \
  --device 0 \
  --output /output/rig_7_a_tumbler_precise.json
```

이 경로는 후보 생성용입니다. 단일 R02 장면에서 성공했다는 이유만으로 기본 preset이나
target alias를 변경하지 않으며, 후보 선택과 `near` 관계 판단은 Selector/Integration의
별도 검증 범위로 둡니다.
