# Vision CCTV 입력 및 다중 카메라 테스트

이 문서는 공통 스키마 v0.1을 변경하지 않고 실제 MARC CCTV 이미지 입력을
Vision Detector에 연결하는 방법을 설명합니다. 저장 이미지, lightweight scan,
selected-camera precise detection은 모두 공통 `DetectionBatch`를 반환합니다.

## 입력 변환

`ROSImageAdapter`는 `sensor_msgs/Image`와 같은 속성을 가진 객체를 받습니다.
ROS 패키지를 직접 import하지 않으므로 같은 형태의 mock 메시지로 단위 테스트할 수
있습니다. 현재 지원하는 encoding은 `rgb8`입니다.

```python
from agent.vision_detector import ROSImageAdapter, YOLOEVisionDetector

frame = ROSImageAdapter.from_message(
    image_message,
    camera_id="camera-a",
)

detector = YOLOEVisionDetector(device=0)
scan_batch = detector.detect_lightweight(frame)
precise_batch = detector.detect_precise(frame)
```

`width`, `height`, `step`, `data`와 header timestamp는 입력 메시지에서 읽습니다.
행 padding은 제거하며, 추론 직전에 `rgb8`을 Ultralytics 입력용 BGR 배열로
변환합니다. `cv_bridge`는 사용하지 않습니다.

## 실행 preset

기본 preset은 다음과 같습니다.

| 모드 | confidence | image size | 출력 |
| --- | ---: | ---: | --- |
| lightweight | 0.10 | 416 | `DetectionBatch` |
| precise | 0.15 | 640 | `DetectionBatch` |

두 preset의 prompt, confidence, image size는 `InferencePreset`으로 각각 변경할
수 있습니다. 실제 Dataset으로 성능을 측정하기 전의 값이므로 확정 tuning 값으로
간주하지 않습니다.

저장 이미지에서는 CLI로 두 경로를 확인할 수 있습니다.

```bash
python -m agent.vision_detector tests/fixtures/vision/bus.jpg --mode lightweight --camera-id camera-a --device 0
python -m agent.vision_detector tests/fixtures/vision/bus.jpg --mode precise --camera-id camera-a --device 0
```

## 다중 CCTV

한 번의 scan에 카메라별 최신 frame 하나를 전달합니다. 결과는 입력 순서와 같은
`tuple[DetectionBatch, ...]`이며 batch를 합치지 않습니다.

```python
batches = detector.detect_many(
    (camera_a_frame, camera_b_frame, camera_c_frame),
    mode="lightweight",
)

selected_batch = detector.detect_precise(selected_camera_frame)
```

한 scan에 같은 `camera_id`가 중복되면 잘못된 카메라 연결을 막기 위해
`ValueError`가 발생합니다. 각 Detection의 `camera_id`는 자신이 속한 batch와
동일하게 유지됩니다.

## 좌표와 metadata

공통 `DetectionBatch.image_width`와 `image_height`에는 원본 CCTV frame 크기가
들어갑니다. 모델 결과 좌표계가 resize된 크기로 보고되면 bbox를 원본 frame 비율로
복원하고 원본 경계 안으로 제한합니다. `representative_pixel`은 Vision에서
결정하지 않으며 `None`을 유지합니다.

## ROS 없는 자동 테스트

GPU, ROS, 모델 가중치 없이 다음 명령으로 adapter, resize 복원, preset,
multi-camera 분리와 synthetic Selector fixture를 확인할 수 있습니다.

```bash
python -m unittest discover -s tests -p "test_vision*.py" -v
```

재사용 가능한 target/landmark fixture는
`tests/fixtures/vision/multi_camera_detection_batches.json`에 있습니다. target과
landmark 동시 존재, 동일 target 클래스 여러 개, camera별 target 존재 여부가 다른
경우를 포함합니다.

## 오프라인 실행 의존성

실제 YOLOE 추론 환경에는 다음 항목이 필요합니다.

- 환경의 CUDA와 맞는 PyTorch
- `ultralytics==8.4.115`
- NumPy: ROS frame byte buffer를 모델 입력 배열로 변환할 때 사용
- OpenCV: Ultralytics가 설치하는 런타임 의존성으로 사용되며 adapter가 직접
  import하지 않음
- `clip==1.0`: Ultralytics YOLOE가 prompt 처리를 위해 사용하는 Python 패키지.
  `models/mobileclip2_b.ts` 모델 파일과는 별도로 설치해야 함
- `sensor_msgs`: Integration의 ROS 수신부에서만 필요
- `cv_bridge`: 현재 `rgb8` adapter 경로에서는 필요하지 않음

가중치와 MobileCLIP 파일 준비 방법은 `models/README.md`를 따릅니다. 의존 패키지와
가중치는 네트워크가 차단되기 전에 GPU 서버에 준비해야 합니다.

### 완전 오프라인 환경 준비

Vision 모듈은 `YOLO_AUTOINSTALL=false`를 강제로 적용합니다. 실행 중 누락된 패키지를
GitHub나 PyPI에서 자동 설치하지 않으며, Python `clip` 패키지가 없으면 모델을 열기
전에 오류를 반환합니다.

인터넷에 연결된 준비 환경에서 다음 wheelhouse를 만듭니다. 준비 환경은 실제 GPU
서버와 같은 운영체제, CPU architecture, Python 버전을 사용해야 합니다. Windows에서
만든 wheelhouse를 Ubuntu 서버에 그대로 사용할 수 없습니다.

```bash
python -m pip wheel torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 --wheel-dir offline_wheels
python -m pip wheel ultralytics==8.4.115 --wheel-dir offline_wheels
python -m pip wheel "git+https://github.com/ultralytics/CLIP.git@488e81a6711eea7346872b46ea928b367da8889d" --wheel-dir offline_wheels
```

`offline_wheels/`를 GPU 서버로 복사한 뒤 네트워크 없이 설치합니다.

```bash
python -m pip install --no-index --find-links offline_wheels torch==2.9.1 torchvision==0.24.1 ultralytics==8.4.115 clip==1.0
```

모델 파일 두 개도 별도로 `models/`에 복사합니다.

```text
models/yoloe-26n-seg.pt
models/mobileclip2_b.ts
```

네트워크를 끊기 전에 다음 검사를 통과해야 합니다.

```bash
python -m pip check
python -c "import clip, cv2, numpy, torch, ultralytics; print(torch.cuda.is_available())"
```

마지막 출력은 GPU 서버에서 `True`여야 합니다. 그다음 네트워크가 차단된 상태에서
저장 이미지 smoke test를 한 번 실행해 자동 다운로드 메시지가 나타나지 않는지
확인합니다. `offline_wheels/`는 대용량 바이너리이므로 Git에 commit하지 않습니다.

## Dataset Generator 실행 전 업데이트

주최 측 패치로 `mug`, `cracker_box`, `umbrella`, `pencilcase`, `sunblock` 5개 객체의
GT 라벨 및 랜덤 회전 문제가 수정되었습니다. GPU 서버에서 Dataset Generator를
실행하기 전에 `marc-starter-kit` 저장소를 최신 버전으로 업데이트합니다.

```bash
cd marc-starter-kit
git status
git pull
```

- 아직 데이터를 생성하지 않았다면 별도의 재수집 작업은 필요하지 않습니다.
- 패치 전 버전으로 생성한 데이터가 있다면 위 5개 객체만 다시 수집합니다.
- 현재 팀은 데이터 생성 전이므로, 서버에서 최초 실행하기 전에 최신 버전으로
  업데이트하면 됩니다.

## 2026.R02 scorer 업데이트

주최 측의 2026.R02 업데이트에서 Stage 1의 동일한 이름을 가진 landmark가 여러
CCTV에 존재할 때 잘못된 카메라 좌표를 정답으로 선택하던 scorer 오류가
수정되었습니다.

- 이 변경으로 재학습하거나 Vision 코드를 수정할 필요는 없습니다.
- 서버 사용 전에 실행 환경을 2026.R02로 업데이트합니다.
- 업데이트 후 기존 Stage 1 제출물로 practice score를 다시 확인합니다.
- R02 적용 전후 점수가 달라질 수 있으므로, 재확인한 서버 버전과 practice score를
  실험 기록에 함께 남깁니다.

## Dataset Generator 수신 후 smoke test

1. 할당된 GPU와 기존 offline 모델 파일을 확인합니다.
2. Dataset Generator의 실제 CCTV message 하나를 Integration 수신부에서 받습니다.
3. 수신한 camera id와 message를 `ROSImageAdapter.from_message`에 전달합니다.
4. `detect_lightweight`를 실행하고 batch의 camera id, width, height를 원본 message와
   비교합니다.
5. bbox 네 값이 원본 width/height 범위 안에 있는지 확인합니다.
6. 선택된 camera frame에 `detect_precise`를 실행하고 출력 타입이 같은지 확인합니다.
7. 여러 camera frame을 `detect_many`에 전달하고 batch 수와 camera id 순서를
   확인합니다.

실제 ROS topic 이름, 카메라 해상도, extrinsic 값은 이 문서나 Vision 코드에서
추측해 고정하지 않습니다.

## latency 확인

공통 스키마에는 latency를 넣지 않습니다. 전용 측정 도구는 카메라별 wall time과
Vision 내부 batch의 `inference_ms`를 별도로 기록합니다. 한 번의 N-camera scan에
대한 평균, p95, 최댓값과 전체 처리량도 계산합니다.

1-camera 측정은 `--image`를 한 번 사용합니다.

```bash
python -m agent.vision_detector.benchmark latency --mode lightweight --image camera-a=tests/fixtures/vision/bus.jpg --repeats 5 --warmup 1 --model models/yoloe-26n-seg.pt --device 0
```

N-camera 측정은 `--image CAMERA_ID=PATH`를 카메라 수만큼 반복합니다. 같은 테스트
이미지를 사용해도 camera id는 서로 달라야 합니다.

```bash
python -m agent.vision_detector.benchmark latency --mode lightweight --image camera-a=tests/fixtures/vision/bus.jpg --image camera-b=tests/fixtures/vision/bus.jpg --image camera-c=tests/fixtures/vision/bus.jpg --repeats 5 --warmup 1 --model models/yoloe-26n-seg.pt --device 0
```

`--mode precise`로 바꾸면 같은 입력에 precise preset을 적용합니다. `--output`에
경로를 지정하면 JSON report를 저장합니다. 첫 실행에는 모델 초기화 비용이 포함될
수 있으므로 기본 warm-up을 유지하고, 실제 비교에서는 동일한 repeats와 camera 수를
사용합니다.

## recall 및 false-positive 평가

평가 도구는 다음 기준으로 prediction과 ground truth를 매칭합니다.

- 같은 `camera_id`
- 완전히 같은 label
- 설정한 IoU 이상
- confidence가 높은 prediction부터 하나의 ground truth와 한 번만 매칭

synthetic fixture로 GPU 없이 평가 도구를 확인할 수 있습니다.

```bash
python -m agent.vision_detector.benchmark metrics --predictions tests/fixtures/vision/multi_camera_detection_batches.json --ground-truth tests/fixtures/vision/multi_camera_ground_truth.json --iou-threshold 0.5
```

report는 전체, 클래스별, 카메라별로 다음 값을 제공합니다.

- true positives, false positives, false negatives
- precision, recall
- `false_positive_fraction`: 전체 prediction 중 false positive 비율
- `false_positives_per_image`: camera frame 한 장당 false positive 개수

객체 탐지 ground truth에는 true negative 개수가 정의되지 않으므로 일반적인
`FP / (FP + TN)` 형태의 false-positive rate는 출력하지 않습니다.
`--min-confidence`로 평가에 포함할 최소 confidence를 지정할 수 있습니다.

prediction JSON은 단일 공통 `DetectionBatch` 객체 또는 다음 형태를 허용합니다.

```json
{
  "batches": [
    {
      "camera_id": "camera-a",
      "image_width": 1280,
      "image_height": 720,
      "detections": [
        {
          "label": "person",
          "confidence": 0.91,
          "bbox": [100, 120, 250, 420],
          "camera_id": "camera-a"
        }
      ]
    }
  ]
}
```

ground-truth JSON은 같은 batch 구조를 사용하되 각 detection에는 `label`과 `bbox`만
필요합니다. 실제 MARC Dataset 결과를 평가할 때는 resize 전 원본 CCTV frame
좌표로 annotation과 prediction을 모두 맞춰야 합니다.
