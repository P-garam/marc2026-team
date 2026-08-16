# Week 1 — 저장 이미지 기반 객체 탐지 최소 구현

작성일: 2026-08-04

## 결론

1차 구현 모델은 **YOLOE-26N-Seg**로 선택했습니다. 저장 이미지 한 장을
입력받아 사람/일반 사물의 박스와 신뢰도를 공통 형식으로 반환합니다.

## 후보 비교

COCO128 128장, 공통 프롬프트 17개, IoU 0.5 기준으로 측정했습니다. 정량
평가는 COCO 라벨과 직접 대응되는 8개 클래스에만 적용했습니다. 306개 정답
객체 중 254개가 사람이므로 실제 MARC 분포를 대표하는 결과는 아닙니다.

| 모델 | 중앙값 | 환산 FPS | 정밀도 | 재현율 | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Grounding DINO-Tiny | 144.78 ms | 6.91 | 56.80% | 76.47% | 65.18% | 54.89% |
| YOLOE-26N-Seg | **14.47 ms** | **69.10** | **69.20%** | 62.42% | **65.64%** | 47.42% |
| OWLv2 Base Ensemble | 117.03 ms | 8.54 | 33.67% | **86.93%** | 48.54% | 34.02% |

장비는 RTX 4070 SUPER 12GB, PyTorch 2.9.1+cu128, CUDA 12.8이었습니다.
모델별 워밍업 후 128장을 한 번씩 처리했으며 이미지 읽기 시간은 제외했습니다.
YOLOE 임계값은 0.15, 입력 크기는 640이었습니다.

선택 이유는 (1) 가장 빠른 추론, (2) 가장 높은 정밀도, (3) 가장 적은
오검출, (4) 다른 두 모델과 비슷하거나 높은 micro F1입니다. 다만 희소
클래스의 균형 성능은 Grounding DINO가 좋았으므로 향후 2차 확인 모델로
남겨 둡니다.

## 저장 이미지 실제 추론 결과

- 입력: `tests/fixtures/vision/bus.jpg` (810×1080)
- 모델: YOLOE-26N-Seg
- 프롬프트: MARC 후보 17개
- 워밍업 후 5회 중앙값: 21.54 ms
- 검출: 사람 5개와 버스 1개
- 초기 Vision 내부 형식 결과: `docs/experiments/week1_yoloe_bus_result.json`

초기 실험 결과에서는 `representative_pixel`을 박스의 아래쪽 중앙
`((x1+x2)/2, y2)`으로 계산했습니다. 확정된 공통 스키마 v0.1 구현에서는
대표 픽셀 선정 방식을 Vision에서 고정하지 않으며, 값이 제공되지 않으면
`None`을 그대로 전달합니다.

## 설치와 실행

1. 검증된 기존 Python 환경을 재사용하거나 별도 가상환경을 준비합니다.
2. CUDA 환경에 맞는 PyTorch와 `ultralytics==8.4.115`를 설치합니다. 현재
   `requirements.txt`에는 이 모델 추론 의존성이 포함되어 있지 않습니다.
3. `models/README.md`에 적힌 두 모델 자산을 `models/`에 준비합니다.
4. 저장 이미지 한 장을 실행합니다.

```bash
python -m agent.vision_detector tests/fixtures/vision/bus.jpg \
  --model models/yoloe-26n-seg.pt \
  --device 0 \
  --output outputs/yoloe_bus.json
```

CPU 점검은 `--device cpu`로 바꿀 수 있지만 속도 수치는 GPU 결과와 직접
비교할 수 없습니다. 가중치와 프롬프트 인코더가 로컬에 있으면 추론 중
인터넷 연결은 필요하지 않습니다.

단위 테스트는 모델 파일이나 GPU 없이 실행됩니다.

```bash
python -m unittest discover -s tests -p "test_vision_detector.py" -v
```

## 발생한 문제와 해결

- YOLOE의 텍스트 프롬프트 인코더가 별도 자산으로 필요했습니다. 체크포인트와
  `mobileclip2_b.ts`를 같은 `models/` 폴더에 두고 그 위치에서 모델을
  초기화하도록 했습니다.
- 모델별 출력 필드 이름이 달랐습니다. `Detection`과 `DetectionBatch`로 즉시
  변환해 후속 모듈에서 특정 라이브러리 객체에 의존하지 않도록 했습니다.
- Windows/WSL의 CCTV SDK에서는 카메라가 발견되지 않아 실시간 프레임을
  얻을 수 없었습니다. 이번 이슈는 저장 이미지 입력으로 분리해 구현했습니다.

## 아직 해결되지 않은 문제

- 실제 학습 데이터 생성은 아직 시작하지 않았습니다. GPU 서버에서 Dataset Generator를
  실행하기 전에 `marc-starter-kit`에서 `git pull`하여 주최 측의 최신 패치를 반영해야
  합니다.
- 주최 측 공지에 따르면 `mug`, `cracker_box`, `umbrella`, `pencilcase`, `sunblock`의
  GT 라벨 및 랜덤 회전 문제가 수정되었습니다. 현재는 데이터 생성 전이므로 재수집할
  데이터가 없으며, 추후 기존 버전으로 생성한 데이터가 생긴 경우 이 5개 객체만 다시
  수집합니다.
- 실제 MARC CCTV 프레임과 핵심 클래스 라벨로 재평가해야 합니다. 서버 환경을
  2026.R02로 업데이트한 뒤, 동일한 이름의 landmark가 여러 CCTV에 존재하는
  Stage 1 scorer 수정 사항이 반영된 practice score도 다시 확인해야 합니다.
- YOLOE/Ultralytics의 AGPL-3.0 적용 범위를 팀 배포 방식에 맞게 검토해야 합니다.
- 카메라 내부·외부 파라미터가 확정되기 전에는 대표 픽셀을 세계 좌표로
  변환할 수 없습니다.
- YOLOE가 놓친 저신뢰 프레임에 Grounding DINO를 적용하는 2단계 방식은
  후속 이슈에서 검증해야 합니다.

## 테스트 이미지 출처

Ultralytics 공개 예제 이미지: <https://ultralytics.com/images/bus.jpg>
