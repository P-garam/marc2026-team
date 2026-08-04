# 1주차 작업 기록 (Command Parser / Target Selector — 김도환)

## 담당 역할
- **Command Parser (자연어 명령 파싱):** Stage 1 미션의 자연어 명령(`voice_command`)을 분석하여 대상 객체(Target), 참조 랜드마크(Landmark), 공간 관계(Relation), SAR 상황(Situation), 속성(Attributes)을 `ParsedCommand` 구조체로 추출하는 모듈 구현.
- **Target Selector (대상 선택):** 파싱된 명령과 Vision Detector의 후보 탐지 목록(`Detection`)을 비교 및 스코어링하여 최적의 타겟을 선정(`SelectedTarget`)하고, 역투영을 위한 대표 픽셀 좌표(`representative_pixel`)를 결정하는 모듈 구현.

## 확인한 공식 코드 & 팀 인터페이스
- `demo/mock_agent_vla.py` 및 `demo/mock_demo_data.yaml`: 실제 플랫폼에서 전달될 Stage 1 및 Stage 2 샘플 영문 명령(`stage1_answers`) 및 랜드마크 데이터 구조 확인.
- `marc_sdk/types.py` (`GroundingResult`): 공식 제출 규격(8종 공간 관계, 4종 SAR 카테고리) 완벽 일치 반영.
- `agent/schemas.py` 및 `docs/interfaces.md`: 2주차 모듈 통합을 위한 `ParsedCommand`, `Detection`, `SelectedTarget`, `WorldPoint` 스키마 및 I/O 규약 정의 완수.

## 이번 주 고도화 및 구현 내용
1. **`agent/schemas.py` 공통 데이터셋 클래스 구축**
   - 모듈 간 타입 안전성과 명명 규약을 보장하는 `@dataclass` 기반 구조체 선언. (딕셔너리 하향 호환 지원)
2. **`agent/command_parser/parser.py` (`CommandParser`) 고도화 구현**
   - 단어 경계 정규식(`\b`) 매칭을 도입하여 `trash can`을 `cola can`으로 오판정하는 등의 문자열 부분일치 문제를 완벽 차단.
   - **전치사-랜드마크 공간 문맥 거리 점수 알고리즘 도입:** "벤치와 택시 근처의..." 처럼 여러 랜드마크가 함께 나오는 복합 문장에서 전치사(위치 관계 단어)나 타겟 단어와 **가장 가까운 거리에 위치한 진짜 기준 랜드마크(Primary Landmark)**를 우선 선정하도록 고능률 수학적 가공 알고리즘 적용.
3. **`agent/target_selector/selector.py` (`TargetSelector`) 고도화 구현**
   - 라벨 일치(+50), 랜드마크 근접도(+45), SAR 상황(+35), 색상 속성 일치(+20) 가중치를 부여하는 점수제 매칭 및 선정 이유(`match_reason`) 자동 트래킹.
   - 지면 단차 오차(잔디/도로 10cm 단차 등) 극복을 위해 바운딩 박스 최하단 바닥 중점(`[center_x, bottom_y]`)을 대표 픽셀로 변환.
4. **단위 테스트 및 스키마 검증 (`tests/`)**
   - 복합 문장 거리 파싱, 단어 경계 예외 처리, 스키마 객체 직렬화 테스트를 포함하여 **총 19개의 단위 테스트 작성 및 100% 통과**.
   - 외부 의존성(pytest) 없이 Python 내장 `unittest`로 어떤 오프라인 환경에서도 즉시 동작하도록 런타임 최적화.

## 실행 방법
외부 패키지 설치 없이 저장소 루트 디렉토리에서 아래 명령어로 19개 전체 단위 테스트 및 스키마 연계성을 검증합니다.
```bash
python -m unittest discover tests -v
```
(※ Python 3.x 환경에 따라 `py -3.13 -m unittest discover tests -v` 또는 `python3 -m unittest discover tests -v` 로 실행)

## 테스트 결과
- 19개 단위 테스트 전량 성공 (`OK`, 소요시간 약 0.001s).
- 랜드마크가 다중으로 얽힌 어려운 영문 문장("People are relaxing at the picnic table; find the person near the vending machine who climbed on top of it.")에서도 정확하게 대상 랜드마크(`vending_machine`)와 위급 상황(`abnormal`)을 정교하게 발라냄을 입증.

## 발생한 오류 및 시도한 해결 방법
- **부분 문자열 오매칭 이슈:** 영문 단어 `can`(조동사 및 캔)이 `trash can`이나 일반 조동사에 쓰일 때 오작동하는 현상을 인지하고, 정규식 기반의 독립 토큰 경계 검사와 예외 구절 처리로 해결함.
- **다중 랜드마크 우선순위 충돌:** 여러 사물이 언급되는 자연어 명령에서 전치사와의 인베스트먼트 거리(Syntax Distance)를 차감 계산하는 가중치 알고리즘을 도입하여 정확도 극대화.
- **환경 의존성 문제:** pytest가 설치되지 않은 베이스라인 환경에서 실행 불능 문제를 극복하기 위해 `unittest` 구조로 100% 네이티브 호환시킴.

## 아직 모르는 점 (미해결 및 2주차 준비 사항)
- **extrinsic 및 실제 TF 연계:** `SelectedTarget`에서 계산된 최하단 중점 바닥 좌표가 `Coordinate Transformer`(김도엽님) 모듈로 전달되어 역투영될 때, 카메라 오버헤드 각도에 따른 시야각 왜곡 보정을 어떻게 연계할지 2주차 초기에 조율 필요.

## 다음 주 진행 예정
- 2주차에 비전 탐지(차영준님) 및 좌표 변환(김도엽님) 모듈과 이번에 정의한 `agent/schemas.py` 구조체를 이용해 E2E(End-to-End) 통합 테스트 파이프라인 개설.
