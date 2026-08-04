# 1주차 작업 기록 (Command Parser / Target Selector — 김도환)

## 담당 역할
- **Command Parser (자연어 명령 파싱):** Stage 1 미션의 자연어 명령(`voice_command`)을 분석하여 대상 객체(Target), 참조 랜드마크(Landmark), 공간 관계(Relation), SAR 상황(Situation), 속성(Attributes)을 구조화된 딕셔너리로 추출하는 모듈 구현.
- **Target Selector (대상 선택):** 파싱된 명령과 Vision Detector의 후보 탐지 목록(`DetectionBatch`)을 비교 및 스코어링하여 최적의 타겟을 선정하고, 역투영을 위한 대표 픽셀 좌표(`representative_pixel`)를 결정하는 모듈 구현.

## 확인한 공식 코드
- `demo/mock_agent_vla.py` 및 `demo/mock_demo_data.yaml`: 실제 플랫폼에서 전달될 Stage 1 및 Stage 2 샘플 영문 명령(`stage1_answers`) 및 랜드마크 데이터 구조 확인.
- `marc_sdk/types.py` (`GroundingResult`): 결과 제출 시 허용되는 공간 관계(`near`, `beside`, `behind`, `front`, `left`, `right`, `on`, `above` 8종) 및 SAR 카테고리(`accident`, `emergency`, `abnormal`, `normal` 4종) 규격 확인.

## 이번 주 구현 내용
1. **`agent/command_parser/parser.py` (`CommandParser`) 구현**
   - 오프라인 단독 실행 가능한 규칙 및 키워드 매칭 기반 파서 작성.
   - 영문(`mock_demo_data.yaml` 기준) 및 한글(노션 예시 "빨간 벤치 오른쪽에 있는 사람을 찾아라" 등) 양국어 키워드 지원.
   - 5대 공식 타겟(`person`, `tumbler`, `umbrella`, `pencilcase`, `cola_can`), 8대 공간 관계, 4대 SAR 상황 파싱 구현.
2. **`agent/target_selector/selector.py` (`TargetSelector`) 구현**
   - 라벨 일치 여부(+50점), 랜드마크 근접성(+40점), SAR 상황 고도화 매칭(+30점) 및 신뢰도(`confidence`) 가중치를 통한 점수제 알고리즘 설계.
   - 바운딩 박스(`bbox`)만 주어졌을 때 지면 접촉점인 바닥 중점(`[center_x, bottom_y]`)을 대표 픽셀로 변환하는 `get_representative_pixel()` 함수 구현.
3. **단위 테스트 통과 (`tests/test_command_parser.py`, `tests/test_target_selector.py`)**
   - 총 15개의 자가 검증 단위 테스트 작성 및 통과 (외부 패키지 없이 Python 내장 `unittest`로 즉시 동작하도록 구성).

## 실행 방법
외부 환경 의존 없이 저장소 루트 디렉토리에서 아래 명령어로 15개 단위 테스트 전체를 검증합니다.
```bash
python -m unittest discover tests -v
```
(※ Python 3.x 환경에 따라 `py -3.13 -m unittest discover tests -v` 등으로 실행 가능)

## 테스트 결과
- 15개 단위 테스트 전량 성공 (`OK`, 소요시간 약 0.001s).
- 한글 및 영문 복합 문장(예: "파란색 쓰레기통 왼쪽에 쓰러져 있는 사람을 찾으시오." 및 "Find the person lying face-down on the bench near the taxi.")에서 모두 설계한 `target`, `landmark`, `relation`, `situation`, `attributes`를 정확히 반환함.

## 발생한 오류 및 시도한 해결 방법
- **환경 의존성 문제 (`pytest` 미설치):** 파이썬 실행 환경에 따라 `pytest` 패키지가 설치되어 있지 않을 때 오류가 발생하는 현상 확인. 팀 원칙 4번(오프라인 실행 가능 및 외부 의존성 고립)에 맞춰 파이썬 기본 내장 모듈인 `unittest` 기반 구조로 테스트 코드를 설계하여, 어떤 런타임에서나 추가 설치 없이 즉시 실행 가능하도록 고도화함.
- **단차 및 BBox 대표 픽셀 문제:** 킥오프 OT 문서에서 언급된 "대표 픽셀은 중심인가 바닥인가" 이슈를 반영하여, 단순 바운딩 박스 정중앙이 아닌 **바운딩 박스 최하단 중앙(Bottom-Center)**을 반환하도록 구현하여 지면 좌표계 역투영 시의 Z-단차 오차를 줄이도록 대비함.

## 아직 모르는 점 (미해결 및 추가 확인 필요)
- **복합 랜드마크 관계 처리:** "택시 근처에 있는 벤치 위에서..." 와 같이 다중 랜드마크가 연속으로 등장할 때 의도된 Primary 랜드마크와 Secondary 랜드마크를 구별하는 더 정교한 자연어 파이프라인(예: 소형 NL 모델 또는 문맥 구조 분석기) 도입 여부 검토 필요.
- **extrinsic 및 실제 TF 연계:** Target Selector에서 결정된 픽셀 좌표가 좌표 변환 모듈(`Coordinate Transformer`)로 전달될 때, 론치 파라미터나 환경변수에 따른 카메라 좌표계 변환을 어떻게 모듈 간 규약(`schemas.py`)으로 연계할지 팀원(김도엽)과 지속 협의 필요.

## 다음 주 진행 예정
- 2주차부터 진행될 모듈 통합을 위해 `agent/schemas.py`의 공식 인터페이스(`ParsedCommand`, `DetectionBatch`, `SelectedTarget`)가 확정되는 대로 해당 스키마와 완벽 연동되도록 보완.
- 처리하기 어려운 비전형적 복합 자연어 명령(예: 중의적 문장) 샘플셋을 추가 구축하고 파싱 규칙 고도화.
