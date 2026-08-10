# 팀 결정 기록

## 2026-08-04 - Stage 1 공통 인터페이스 v0.1

- 모듈 간에 사용하는 `ParsedCommand`, `Detection`, `DetectionBatch`,
  `SelectedTarget`은 `agent/schemas.py`에서 관리합니다.
- Vision 내부의 `source_id`는 다른 모듈로 결과를 전달하기 전에 공통
  `camera_id`로 변환합니다.
- 선택 정보인 `prompt`와 `mask_rle`은 값이 있을 때 공통
  `Detection.attributes`에 보존합니다.
- `model_name`, `inference_ms`, `timestamp_sec`는 v0.1에서 Vision 내부 배치
  타입에만 유지합니다.
- 최초 Vision 출력에서는 `near_landmark`와 `situation`에 `None`을 허용합니다.

## 2026-08-04 - 최초 저장 이미지 탐지기

- Stage 1 최초 탐지 모델로 **YOLOE-26N-Seg**를 사용합니다.
- COCO128 평가에서 세 후보 중 정밀도(69.20%)와 micro F1(65.64%)이 가장
  높았고, Grounding DINO-Tiny의 micro F1(65.18%)과는 사실상 동률이었습니다.
  또한 중앙값 지연 시간이 14.47ms(69.10 FPS)로 가장 짧았습니다.
- 낮은 신뢰도 또는 미탐지 프레임을 다시 처리해야 할 때는 재현율과 macro
  F1이 더 높은 Grounding DINO-Tiny를 대체 후보로 사용합니다.
- 평가 임계값에서 OWLv2는 재현율이 높았지만 거짓 양성이 524개이고 정밀도가
  33.67%였으므로 주 탐지 모델로 선택하지 않습니다.
- Ultralytics 결과를 즉시 `Detection`/`DetectionBatch`로 변환하여 탐지기
  출력을 Ultralytics 구현과 분리합니다.
- 처음에는 해당 타입을 `agent.vision_detector.types` 내부에 유지했지만,
  이 임시 결정은 위의 공통 인터페이스 v0.1 결정으로 대체되었습니다.
- 모든 모델 가중치는 Git에 포함하지 않으며, 실행 환경에 별도로 준비합니다.
- 대회에 사용하기 전 Ultralytics/YOLOE의 AGPL-3.0 라이선스 적합성을 검토하고
  실제 MARC CCTV 대표 프레임으로 모델 비교를 다시 수행합니다.
