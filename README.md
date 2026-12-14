<div align="center">

# SOVIS · MARC 2026

**관계 인지 좌표 추정 기반 신뢰성 중심 다중 카메라 Vision-Language Grounding**

MetaSejong AI Robotics Challenge 2026 · IEEE MetaCom 2026 · Dongguk University

`Python` · `ROS 2 Humble` · `YOLOE` · `MobileCLIP2` · `3D Geometry` · `Docker`

</div>

---

## 프로젝트 소개

SOVIS는 동국대학교 5인 팀이 MARC 2026에 참가하여 개발한 Stage 1 AI 에이전트입니다. 자연어 명령에 등장하는 목표 대상과 주변 기준물, 공간 관계를 파악하고 여러 CCTV 영상에서 해당 대상을 찾아 시뮬레이션 공간의 3D 월드 좌표를 추정합니다.

단순히 객체 탐지 신뢰도를 높이는 것보다 다중 카메라에서 얻은 증거의 일관성을 유지하고, 불확실한 결과의 제출을 줄이는 데 중점을 두었습니다.

- 대회: [MetaSejong AI Robot Challenge 2026](https://marc-challenge.github.io/ko/)
- 과제: Stage 1 — 자연어 기반 객체 탐색 및 위치 추정
- 개발 환경: Ubuntu 22.04, ROS 2 Humble, NVIDIA Isaac Sim 기반 디지털 트윈
- 진행 결과: 예선 제출 완료

## 시스템 아키텍처

```mermaid
flowchart TD
    A["자연어 명령"] --> B["명령 파싱: 대상 · 기준물 · 관계"]
    B --> C["다중 CCTV YOLOE 탐지"]
    C --> D["탐지 증거 + MobileCLIP2 장면 유사도"]
    D --> E["상위 2개 카메라 선정"]
    E --> F["정밀 탐지 및 조건부 보완 탐지"]
    F --> G["기존 탐지 증거 보존 및 관계 재검증"]
    G --> H["목표 대상 · 기준물 선택"]
    H --> I["관계 인지 3D 좌표 추정"]
    I --> J["ROS 2 결과 제출 / 불확실한 결과 보류"]
```

## 주요 구현

| 모듈 | 구현 내용 |
| --- | --- |
| Command Parser | 자연어 명령에서 목표 대상, 기준물, 공간 관계 추출 |
| Vision Detector | YOLOE 기반 객체 탐지, 다중 CCTV 입력 처리 및 소형 객체 보완 탐지 |
| Camera Selection | 객체 탐지 증거와 MobileCLIP2 장면 유사도를 결합한 후보 카메라 선정 |
| Target Selector | 대상–기준물 쌍의 점수화, 공간 관계 검증 및 후보 선택 |
| Coordinate Transformer | 카메라 기하 기반 픽셀–월드 좌표 변환, 높이가 있는 물체의 지지 구조 활용 |
| Result Builder & Runtime | 결과 스키마 구성, ROS 2 연동, 오프라인 실행 및 회귀 검증 |

정밀 탐지 과정에서 기존의 유효한 탐지 증거를 보존하고, 기준물이 갱신될 때 대상과의 공간 관계를 다시 검증하도록 설계했습니다. 높이가 있는 물체는 지지 구조를 활용해 좌표를 추정하고, 필요한 경우 지면 기반 추정으로 전환합니다.

## 실험 결과

아래 수치는 공개 연습 환경에서 수행한 로컬 실험 결과이며, 공식 예선 점수나 비공개 평가 환경의 성능을 의미하지 않습니다.

| 지표 | 결과 |
| --- | ---: |
| 공개 분실물(LF) 미션 | 11개 |
| 반복 실행 | 3회 |
| 평균 점수 ± 표본 표준편차 | 47.37 ± 2.31 |
| 중앙값 지연시간 (33개 실행) | 1.08초 |
| 평균 지연시간 | 1.73초 |
| P90 지연시간 | 4.80초 |
| LF04 관계 재검증 비교 | 54.73 → 94.73 |

지지 구조 기반 좌표 추정의 기하 변환 비교에서는 테이블 위 머그컵의 오차가 3.157m에서 0.474m로, 벤치 위 텀블러의 오차가 2.211m에서 0.216m로 감소했습니다. 이 비교에는 정답 대표 픽셀을 사용했으며, 전체 탐지 파이프라인의 성능 향상 수치와는 구분됩니다.

## 팀원 및 담당 역할

**Team SOVIS · Dongguk University**

| 팀원 | 담당 역할 |
| --- | --- |
| [Garam Park (@P-garam)](https://github.com/P-garam) | 팀장 · 공통 스키마 설계, 시스템 통합, Result Builder, 런타임 검증 및 최종 제출 |
| [@LLUPINUS](https://github.com/LLUPINUS) | Coordinate Transformer · 카메라 기하, 픽셀–월드 좌표 변환, 런타임 좌표 추정 및 fallback |
| [@amophi](https://github.com/amophi) | Command Parser & Target Selector · 자연어 명령 파싱, 관계 점수화, 대상 및 카메라 선택 |
| [@ckdudwns](https://github.com/ckdudwns) | Vision Detector · YOLOE 탐지, ROS 이미지 처리, 다중 CCTV 및 소형 객체 탐지 개선 |
| 팀원 5 | 자료 조사 및 문서 작성 |

팀원별 구현 과정은 이 저장소의 커밋, Issues 및 Pull Requests에서 확인할 수 있습니다. 실험 결과와 구현은 팀의 공동 성과입니다.

## 저장소 구조

```text
agent/
├── command_parser/          자연어 명령 파싱
├── coordinate_transformer/  카메라 기하 및 좌표 변환
├── result_builder/          결과 생성
├── target_selector/          목표 대상 및 기준물 선택
├── vision_detector/          객체 탐지 및 보완 탐지
├── stage1_pipeline.py       파이프라인 구성
├── stage1_runtime.py        대회 런타임
└── participant_app.py       참가자 앱 진입점

tests/                       단위 및 회귀 테스트
runtime/                     Docker 및 런타임 의존성
docs/                        개발 및 실험 기록
marc_sdk/                    참가자 SDK
models/                      모델 관련 자료
demo/                        공식 스타터킷 데모 기반 참고 코드
tools/                       실험 및 검증 도구
```

## 연구 및 대회 결과

**Reliability-Oriented Multi-Camera Vision-Language Grounding with Relation-Aware Coordinate Estimation**

MARC 2026 / IEEE MetaCom 2026에 논문과 시스템을 제출했습니다. 제출 논문은 발표·출판 대상으로 채택되지 않았으며, 본 프로젝트는 예선 단계에서 구현하고 검증한 연구 개발 결과입니다. 비공개 환경에서의 일반화, 카메라 선택 및 좌표 추정 정확도는 향후 개선 과제로 남아 있습니다.

## 실행 환경 및 라이선스

대회 시스템은 ROS 2와 Docker 기반의 오프라인 실행 환경을 사용합니다. 공식 플랫폼 연동 및 재실험에는 별도로 허가된 인증정보와 모델 파일이 필요합니다. 기존 대회 인증정보를 재사용하지 마십시오.

- [MARC 공식 개발자 가이드](https://marc-challenge.github.io/marc-dev-guide/ko/)
- [MARC Starter Kit](https://github.com/marc-challenge/marc-starter-kit)
- [외부 소프트웨어 및 자료 고지](NOTICES.md)

팀은 팀 작성 소스의 AGPL-3.0 공개에 동의했습니다. 외부 SDK, 모델 가중치, 데이터와 기타 자료는 각각의 라이선스 및 이용 조건을 따르며, 전체 제출 패키지의 재배포 범위는 별도로 확인해야 합니다.
