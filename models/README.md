# YOLOE 오프라인 모델 파일

객체 탐지기를 실행하려면 다음 파일을 로컬에 준비해야 합니다.

```text
models/
├── yoloe-26n-seg.pt
└── mobileclip2_b.ts
```

- `yoloe-26n-seg.pt`: YOLOE 기본 체크포인트이며, 실험 환경에서 약 11.17 MiB였습니다.
- `mobileclip2_b.ts`: 텍스트 프롬프트 처리를 위한 MobileCLIP 인코더이며, 약 242 MiB였습니다.
- 전체 오프라인 실행 파일 크기: 약 253 MiB

위 바이너리 파일은 Git에 올리지 않도록 설정되어 있습니다. 팀에서 승인한 모델 저장소나
Ultralytics의 모델 준비 절차를 통해 한 번 내려받은 다음, 파일 해시를 확인하고 이 폴더에
배치하십시오. 오프라인 재실험에서는 두 파일을 모두 로컬에 둔 상태로 정상 실행했습니다.
실제 추론 과정에서는 인터넷 다운로드에 의존하지 않아야 합니다.

현재 탐지 코드는 `ultralytics==8.4.115`로 검증했습니다. 현재 `requirements.txt`에는
모델 추론용 PyTorch와 Ultralytics가 포함되어 있지 않습니다. 검증된 기존 환경을
재사용하거나, 대상 PC의 CUDA 버전에 맞는 PyTorch를 먼저 설치한 다음 같은 버전의
Ultralytics를 준비하십시오.

YOLOE에는 `models/mobileclip2_b.ts` 외에도 Python `clip==1.0` 패키지가 필요합니다.
둘은 서로 다른 의존성입니다. Vision 코드는 실행 중 Ultralytics의 자동 설치를
비활성화하므로, `clip`이 빠진 환경에서는 GitHub에서 자동으로 내려받지 않고 즉시
오류를 반환합니다. 검증한 CLIP commit과 wheelhouse 생성·오프라인 설치 절차는
`docs/vision_cctv_input.md`의 "완전 오프라인 환경 준비"를 따릅니다.

## 모델 테스트

아래 명령은 저장소 루트에서 실행합니다.

### 1. 단위 테스트

모델 파일이나 GPU 없이 탐지 결과 변환 형식을 확인할 수 있습니다.

```bash
python -m unittest discover -s tests -p "test_vision_detector.py" -v
```

정상이면 6개 테스트가 모두 `ok`로 끝나고 마지막에 `OK`가 출력됩니다.

### 2. 저장 이미지 실추론

CUDA를 사용할 수 있고 PyTorch와 `ultralytics==8.4.115`가 설치된 Python 환경에서
다음 명령을 실행합니다.

```bash
python -m agent.vision_detector tests/fixtures/vision/bus.jpg --model models/yoloe-26n-seg.pt --device 0
```

정상 실행되면 표준 출력에 JSON이 표시됩니다. 샘플 이미지에서는 사람 5개와 버스 1개가
탐지되는 것을 확인했으며, 버스 신뢰도는 약 `0.8698`이었습니다. 실행 환경에 따라 신뢰도와
추론 시간에는 작은 차이가 생길 수 있습니다. 공통 출력에는 `camera_id`, `image_width`,
`image_height`, `detections`가 포함되며, 각 Detection에는 `label`, `confidence`, `bbox`,
`representative_pixel` 등이 포함됩니다. Vision에서 대표 픽셀을 별도로 제공하지 않으면
`representative_pixel`은 `null`로 출력됩니다. `model_name`, `inference_ms`,
`timestamp_sec`는 Vision 내부 타입에만 유지합니다.

GPU를 사용할 수 없으면 `--device 0`을 `--device cpu`로 바꿉니다. CPU 결과는 확인용으로
사용할 수 있지만 GPU 성능 수치와 직접 비교하지 않습니다. 처음 실행은 모델 초기화 때문에
반복 실행보다 오래 걸릴 수 있습니다.

다른 저장 이미지를 검사하려면 `tests/fixtures/vision/bus.jpg`를 해당 이미지 경로로
바꿉니다. 탐지 대상을 제한하려면 `--prompt`를 반복해서 지정합니다.

```bash
python -m agent.vision_detector path/to/image.jpg --model models/yoloe-26n-seg.pt --device 0 --prompt person --prompt bus
```

실험에 사용한 Ultralytics 기반 YOLOE에는 기본적으로 AGPL-3.0 라이선스가 적용됩니다.
팀의 배포 방식과 호환되는지 반드시 확인해야 합니다. 라이선스 또는 재현율 문제가 있을
경우를 대비한 대체 후보는 Apache-2.0 라이선스의 Grounding DINO-Tiny입니다.
