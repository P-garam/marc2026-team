# 1주차 작업 기록 — 역할 C (Coordinate Transformer)

- 담당: 김도엽
- 기간: 2026-08-04 ~ 2026-08-09
- 브랜치: `feature/coordinate-transformer`
- 관련 이슈: #6 (1주차 과제), #7 (공통 스키마 v0.1)

---

## 담당 역할

CCTV 이미지의 픽셀 좌표를 캠퍼스 3D world 좌표로 변환한다.

파이프라인에서 Target Selector 다음, Result Builder 앞에 위치한다. 앞 단계의 결과는
"몇 번 카메라의 몇 번 픽셀"까지이고, 제출 형식 `GroundingResult`가 요구하는 것은
미터 단위 3D 좌표 두 개(`anchor_coord`, `target_coord`)이므로, 그 간극을 메우는 것이
이 모듈의 책임이다.

Stage 1 채점 항목 네 가지(카메라 선택 / 객체·상황 해석 / 랜드마크와 공간 관계 /
좌표 정확도) 중 마지막 항목을 직접 담당한다.

---

## 확인한 공식 코드

### `marc_sdk/client.py`

| 함수 | 확인 내용 |
| --- | --- |
| `list_cctv()` | 탐색된 CCTV id 목록 |
| `get_cctv_image(camera_id)` | `sensor_msgs/Image` (`rgb8`) 또는 `None` |
| `get_cctv_info(camera_id)` | `sensor_msgs/CameraInfo` 또는 `None`. **intrinsic만 제공하며 extrinsic은 없다** |
| `get_world_pose()` | **`(x, y, yaw)` 3개만 반환하고 z를 버린다** (`client.py:483`). 로봇 높이로 지면 높이를 얻으려던 경로가 막혔다 |
| `subscribe(topic, msg_type, callback, qos)` | 임의 토픽 직접 구독용 escape hatch. `/tf_static` 확인에 쓸 수 있다 |

CCTV 정보는 `_discover_cctv()`가 2초 주기로 `/marc/env/cctv/` 하위 토픽을 탐색해
자동 구독한 뒤 캐싱하는 구조다. 따라서 **프로그램 시작 직후에는 `None`이 반환되는 것이
정상이며, 오류가 아니다.**

### `marc_sdk/types.py`

`GroundingResult`가 3D 좌표를 두 개 요구한다(`types.py:137-138`).

```
target_type:  str            # 대상 종류
anchor_coord: List[float]    # [x, y, z] 기준 랜드마크
target_coord: List[float]    # [x, y, z] 대상
```

좌표 하나는 픽셀 하나에서 나오므로 **좌표 두 개를 만들려면 픽셀도 두 개**가 필요하다.
이 사실을 근거로 이슈 #7에 `SelectedTarget`의 랜드마크 Detection 필드 추가를 요청했고
`landmark_detection: Optional[Detection]`으로 반영되었다.

### `marc_sdk/protocol.py`

CCTV 토픽 이름 규칙 확인: `/marc/env/cctv/{camera_id}/image` 와
`/marc/env/cctv/{camera_id}/info`.

### 공식 개발자 가이드

| 문서 | 확인 내용 |
| --- | --- |
| API 레퍼런스 | 좌표계 ROS REP-103(X앞/Y왼쪽/Z위), 단위 meter. CCTV 해상도 1280×720, `frame_id` = `{camera_id}` |
| API 레퍼런스 | 미션area는 카메라 레이를 **카메라별 지면 평면(`z = ground_height`)에 투영**해 계산한다. 도로와 잔디 사이 약 10cm 단차가 있다 |
| API 레퍼런스 | TF 규격에 명시된 것은 `/tf`의 parent `world` → **로봇 prim**뿐이다. CCTV 프레임 발행 여부는 문서에 없다 |
| API 레퍼런스 | payload 예시 좌표가 `[-62.3, 151.2, 16.5]`로 **지면 z가 0이 아니다** |
| 기술 가이드 | 데이터셋 생성기는 `/tf_static`으로 **각 카메라의 extrinsic을 발행**한다 |
| FAQ 공지 3 | 실제 대회는 다른 배경일 수 있으므로 **연습 씬 레이아웃에 종속된 가정을 하드코딩하지 말 것** |

### ROS 2 표준 `sensor_msgs/CameraInfo`

MARC 문서는 타입 이름만 알려주므로, 필드 구조는 ROS 2 Humble의 메시지 정의 원문
(`ros2/common_interfaces`)을 직접 확인했다.

```
uint32 height / uint32 width
string distortion_model      # "plumb_bob"이면 d는 (k1,k2,t1,t2,k3) 5개
float64[]   d                # 길이 가변
float64[9]  k                # 3x3 row-major → fx=k[0], cx=k[2], fy=k[4], cy=k[5]
float64[9]  r / float64[12] p
uint32 binning_x / binning_y / RegionOfInterest roi
```

원문에서 얻은 실사용 규칙 두 가지:

- **`K[0](=fx) == 0`이면 보정되지 않은 카메라**로 봐도 된다고 규격에 명시되어 있다.
  변환 실패 판정 조건으로 그대로 사용했다.
- `CameraInfo`의 `header.frame_id`는 **광학 프레임**이어야 하며, 그 규약은
  `+x 오른쪽 / +y 아래 / +z 이미지 안쪽`이다. 로봇 좌표계(REP-103)와 다르다.

---

## 이번 주 구현 내용

### 파일 구성

```
agent/coordinate_transformer/
├── types.py                  타입 정의 + CameraInfo 어댑터   (신규)
├── transformer.py            좌표 변환 계산                  (ROS·SDK 무의존)
└── camera_pose_provider.py   extrinsic·지면높이 공급부        (미해결 항목 격리)

tests/test_coordinate_transformer.py   Mock 기반 테스트 30개
```

**공통 파일은 수정하지 않았다.** `agent/schemas.py`는 import만 하며,
`docs/interfaces.md` 3절이 `CameraParameters`·`WorldPoint`를 v0.2로 미루고 이 모듈의
구현 범위로 지정했으므로 좌표 변환용 타입은 `types.py`에 두었다.

### 계산 흐름

```
1. x = (u - cx - skew*y) / fx,  y = (v - cy) / fy    K 뒤집기 → 정규화 좌표
2. d_cam = (x, y, 1)                                 카메라 기준 방향벡터
3. d_world = R · d_cam                               world 기준으로 회전
4. P(t) = C + t · d_world                            광선
5. t = (ground_height - C_z) / d_world_z             지면 평면과 교차
6. 답 = C + t · d_world
```

픽셀 하나는 3D 점 하나가 아니라 광선 하나에 대응한다(투영 과정의 나눗셈에서 깊이가
사라진다). 답을 하나로 확정하려면 조건이 하나 더 필요하고, 그것이 "대상은 지면에 있다"는
가정이다. 주최 측이 미션area를 계산하는 방식과 동일하다.

### 주요 함수

| 함수 | 역할 |
| --- | --- |
| `pixel_to_ray()` | 픽셀 → world 기준 광선 (시작점, 방향). 지면 가정 없음 |
| `intersect_ray_with_plane()` | 광선 → 평면 교차점 |
| `pixel_to_world()` | 위 둘 + 사전 검사 |
| `world_to_pixel()` | 정방향 투영. 왕복 검증과 Mock 데이터 생성용 |
| `representative_pixel_of()` | 대표 픽셀. 없으면 bbox 아래쪽 중앙 |
| `transform_selected_target()` | 파이프라인 연결부. target·anchor 좌표 반환 |

### 설계상 결정한 것

**① 미확정 값을 함수 파라미터로 노출했다.**
extrinsic과 지면 높이를 아직 못 구했지만, 값을 밖에서 주입받는 구조로 만들어
값을 모르는 상태에서도 계산 함수를 완성하고 검증할 수 있게 했다.
확인되지 않은 값은 어디에도 하드코딩하지 않았다.

**② 계산 함수가 ROS에 의존하지 않는다.**
개발 환경(Windows)에 ROS 2가 없어 `sensor_msgs`를 import할 수 없다. 계산 함수는
순수 숫자(dataclass)만 받고, ROS 메시지에서 숫자를 꺼내는 일은
`intrinsics_from_camera_info()` 하나로 분리했다. 덕분에 시뮬레이터 없이 전체 검증이
가능하다.

**③ 평면 교차를 별도 함수로 분리했다.**
`relation`이 `on`/`above`인 문항(예: 테이블 위의 컵)은 대상이 지면에 없어 ray-ground
가정이 깨진다. 평면 높이를 인자로 받게 해 두면 나중에 지면 대신 다른 높이를 넣어
같은 함수를 재사용할 수 있다.

**④ 실패를 `TransformResult`로 반환한다.**
좌표를 못 내는 경우가 9가지 있고, 실패 이유에 따라 Result Builder의 대응이 달라져야
한다(예: `CameraInfo` 미수신은 재시도 가능, 하늘을 가리키는 픽셀은 재시도 무의미).
`(0,0,0)`이나 `None` 대신 이유를 함께 반환한다.
`docs/interfaces.md` 3절이 실패 처리 방식을 이 모듈의 결정 범위로 지정했다.

**⑤ `ground_height`에 기본값을 두지 않았다.**
공식 payload 예시의 지면이 `z = 16.5`다. 기본값을 `0.0`으로 두면 호출자가 값을 빠뜨렸을
때 오류 없이 16m 넘게 틀린 좌표가 나온다. 인자를 필수로 두면 즉시 `TypeError`가 난다.

### 변환 실패 조건 9가지

| 조건 | 근거 |
| --- | --- |
| `NO_INTRINSICS` | `get_cctv_info()`가 아직 `None` |
| `UNCALIBRATED` | `k[0] == 0`. ROS 표준 규약 |
| `DISTORTION_UNSUPPORTED` | `d != 0`인데 왜곡 보정 미구현 |
| `NO_EXTRINSIC` | 카메라 위치·방향 미확보 (**현재 최대 블로커**) |
| `NO_GROUND_HEIGHT` | 지면 높이 미확보 |
| `FRAME_SIZE_MISMATCH` | 픽셀이 측정된 프레임 크기와 K의 기준 크기가 다름 |
| `RAY_PARALLEL_TO_GROUND` | `d_z == 0`, 광선이 수평 |
| `INTERSECTION_BEHIND_CAMERA` | `t < 0`, 픽셀이 수평선 위(하늘)를 가리킴 |
| `NO_LANDMARK` | `landmark_detection`이 `None`이라 anchor 산출 불가 |

### 좌표 변환에 필요한 입력값 목록

| # | 입력값 | 단위 | 출처 | 상태 |
| --- | --- | --- | --- | --- |
| 1 | 대상 픽셀 `(u,v)` | 픽셀 | `SelectedTarget.representative_pixel` | 확보 |
| 2 | 랜드마크 픽셀 | 픽셀 | `SelectedTarget.landmark_detection` | 확보 |
| 3 | `camera_id` | — | `DetectionBatch.camera_id` | 확보 |
| 4 | 프레임 크기 | 픽셀 | `DetectionBatch.image_width/height` + `CameraInfo.width/height` | 확보 |
| 5 | `fx, fy` | 픽셀 | `CameraInfo.k[0], k[4]` | 확보 |
| 6 | `cx, cy` | 픽셀 | `CameraInfo.k[2], k[5]` | 확보 |
| 7 | 왜곡 `d` | — | `CameraInfo.d` | **값 미확인** |
| 8 | 카메라 위치 `C` | 미터 | 미확보 | **블로커** |
| 9 | 카메라 방향 `R` | — | 미확보 | **블로커** |
| 10 | `ground_height` | 미터 | 미확보 | **블로커** |

1~4는 파이프라인이 `SelectedTarget`과 `DetectionBatch`로 넘겨주는 값이다.
5~7은 `camera_id`로 `get_cctv_info()`를 호출해 얻으며, 4는 그 결과의
`width`/`height`와 교차 검증해 픽셀의 기준 프레임이 맞는지 확인하는 데 쓴다.

8~10은 상류 모듈이 애초에 가지고 있지 않은 정보다. 공통 스키마의 문제가 아니라
`camera_pose_provider.py`에서 해결해야 할 항목이다.

### 커밋

```
476ae79  feat: add coordinate transformer internal types
116c38a  feat: add camera pose provider interface and static mock
5008ba8  feat: implement pixel-to-world transform via ray-ground intersection
54fea19  test: add mock-based tests for the coordinate transformer
```

---

## 실행 방법

시뮬레이터도 ROS 2도 필요 없다. Python 3.13.1에서 확인했다.

```powershell
cd C:\Users\doyeo\Projects\MARC2026\marc2026-team
$env:PYTHONPATH = "."
python tests\test_coordinate_transformer.py
```

테스트 이름과 설명까지 보려면 `-v`를 붙인다. 이때 한글 docstring이 깨지지 않도록
출력 인코딩을 지정한다.

```powershell
$env:PYTHONIOENCODING = "utf-8"
python tests\test_coordinate_transformer.py -v
```

**주의**: `tests/`에 `__init__.py`가 없어 `python -m unittest discover`는 동작하지 않는다.
위와 같이 파일을 직접 실행해야 한다.

---

## 테스트 결과

```
Ran 30 tests in 0.002s

OK
```

기존 `tests/test_schemas.py` 12개도 그대로 통과하여 회귀가 없음을 확인했다.

| 테스트 그룹 | 개수 | 검증 내용 |
| --- | --- | --- |
| `TestPixelToWorld` | 3 | 손계산 정답 일치, 중심 픽셀, z 정확성 |
| `TestRay` | 3 | 광선 시작점·방향, 미보정 카메라 차단 |
| `TestDepthIsLost` | 1 | 같은 광선 위 두 점이 같은 픽셀에 찍힘 |
| `TestRoundTrip` | 3 | 정방향↔역방향 왕복, skew, 카메라 뒤 |
| `TestFailures` | 8 | 실패 조건 전체 |
| `TestGroundHeightError` | 2 | 지면 높이 오차 전파 |
| `TestRepresentativePixel` | 3 | bbox 아래 중앙 대체 |
| `TestTransformSelectedTarget` | 7 | 파이프라인 연결부 |

### 대표 검증 1 — 손계산과의 일치

카메라 파라미터를 정해 놓고 손으로 먼저 답을 구한 뒤 코드와 대조했다.

```
입력   fx = fy = 1000,  cx = 640,  cy = 360
       카메라 위치 (-60.0, 150.0, 24.5), 똑바로 아래를 봄
       ground_height = 16.5
       픽셀 (740, 510)

손계산 x = (740-640)/1000 = 0.1,   y = (510-360)/1000 = 0.15
       d_world = (0.1, -0.15, -1)
       t = (16.5 - 24.5) / (-1) = 8
       X = -60 + 0.8 = -59.2,  Y = 150 - 1.2 = 148.8

결과   (-59.2, 148.8, 16.5)   일치
```

### 대표 검증 2 — 왕복

world 점을 정방향으로 투영해 픽셀을 만들고, 그 픽셀을 다시 역투영해 원래 점이
돌아오는지 확인했다. 실제 카메라 없이 구현의 정합성을 확인할 수 있다.
`skew`가 0이 아닌 경우에도 왕복이 성립함을 확인했다.

### 대표 검증 3 — 지면 높이 오차 전파

`ground_height`를 10cm 틀렸을 때 결과가 얼마나 틀어지는지 측정했다.

| 시야 | 광선 기울기 | 10cm 오차 → 결과 오차 |
| --- | --- | --- |
| 가파름(거의 수직) | 수평 0.18 : 수직 1 | 약 **1.8cm** |
| 완만함 | 수평 1 : 수직 0.1 | **1m** |

```
수평 오차 ≈ 지면높이 오차 × (수평거리 / 카메라 높이)
```

**같은 오차가 시야각에 따라 55배까지 증폭된다.** 이미지 위쪽(먼 곳)에 찍힌 대상일수록
좌표 신뢰도가 낮다는 뜻이며, 도로와 잔디의 10cm 단차가 위험한 이유이기도 하다.

### 현재 상태 재현 테스트

`test_provider_without_extrinsic_reports_the_blocker`는 extrinsic을 확보하지 못한
현재 상황을 그대로 재현하고 `NO_EXTRINSIC`이 반환되는지 확인한다. 값이 확보되면
이 테스트만 실제 값으로 바꾸면 된다.

---

## 발생한 오류 및 시도한 해결 방법

### 1. `python -m unittest discover`가 실패

```
ImportError: Start directory is not importable: '...\tests'
```

`tests/`에 `__init__.py`가 없어 unittest가 패키지로 인식하지 못했다.
`PYTHONPATH`를 저장소 루트로 지정하고 테스트 파일을 직접 실행하는 방식으로 우회했다.

> 팀 공통 사항이라 공유가 필요하다. `tests/__init__.py`를 추가하거나 `pytest`를
> 도입하면 해결되지만, 다른 파트 테스트에도 영향이 있으므로 임의로 바꾸지 않았다.

### 2. 로봇 위치로 지면 높이를 얻으려 했으나 불가능

`ground_height`를 얻을 방법을 찾던 중, 로봇은 땅 위를 주행하므로 로봇 좌표의 z를
그 지점의 지면 높이로 쓸 수 있겠다고 판단했다. `get_world_pose()`가
`target_coord`와 같은 좌표계를 쓴다는 점도 근거가 되었다.

SDK 코드를 확인한 결과 **z를 저장하지 않는다.**

```python
# marc_sdk/client.py:483
self._world_pose = (float(p.x), float(p.y), float(yaw))
#                                    z가 빠져 있음
```

공식 API 레퍼런스도 반환값을 `(x, y, yaw_rad)`로 명시하고 있어, 문서와 코드가
일치한다. 즉 SDK 차원에서 로봇의 높이는 노출되지 않는다.

**이 경로는 닫혔다.** 지면 높이 확보 후보에서 제외했으며, 남은 후보는
`nav_msgs/MapMetaData`의 `origin`에 z가 포함되는지 확인하는 것과 데이터셋 생성기의
정답 좌표에서 역산하는 것뿐이다. 둘 다 아직 확인하지 못했다.

### 3. `CameraInfo`의 필드 구조가 공식 문서에 없어 조사가 막힘

`get_cctv_info()`로 intrinsic을 얻는다는 것까지는 공식 문서에 있으나, 문서의 설명은
아래가 전부다.

> 반환: 해당 카메라의 내부 파라미터(투영 행렬 K 등). 픽셀↔3D 변환에 사용.

**어떤 필드가 있는지, `fx`와 `cx`를 어디서 꺼내는지가 없어 구현을 시작할 수 없었다.**

`marc_sdk/README.md`에서 다음 문장을 찾아 해결의 실마리를 얻었다.

> `rclpy`, `std_msgs`, `sensor_msgs`, `geometry_msgs`, `nav_msgs` — provided by ROS 2 Humble.

즉 `CameraInfo`는 MARC이 정의한 타입이 아니라 **ROS 2 표준 메시지**이며, 정본은
ROS 2 쪽에 있다. `ros2/common_interfaces`의 `sensor_msgs/msg/CameraInfo.msg` 원문을
확인해 필드 구조와 `k` 배열의 인덱스 순서를 확정했고, 추가로 `K[0] == 0`이 보정되지
않은 카메라를 뜻한다는 규약과 광학 프레임 축 규약도 함께 얻었다.

**팀 공유 사항**: 이 구조는 CCTV에 국한되지 않는다. 센서 데이터를 다루는 파트는
동일한 상황을 만나므로, 참조 순서를 아래로 정리해 두면 조사 시간을 줄일 수 있다.

| 알고 싶은 것 | 어디를 보나 |
| --- | --- |
| 어떤 함수가 **어떤 타입**을 주는가 | MARC 공식 문서 |
| 그 타입이 어디서 온 것인가 | `marc_sdk/` 코드 (정본) |
| 그 타입의 **내부 필드 구조** | ROS 2 표준 `.msg` 정의 |
| 각 필드의 **실제 값** | 플랫폼 실행 (미확인) |

---

## 아직 모르는 점

**이번 주에 확정하지 않고 남긴 항목이다. 임의로 값을 정하지 않았다.**

### 최우선 — 경연 런타임에서 CCTV extrinsic을 얻는 방법

`get_cctv_info()`는 intrinsic(K)만 제공한다. API 레퍼런스의 TF 규격에는 `/tf`의
parent `world` → 로봇 prim만 명시되어 있고 CCTV 프레임은 언급이 없다. 반면 기술
가이드의 데이터셋 생성기 절에는 `/tf_static`으로 각 카메라의 extrinsic이 발행된다고
되어 있다. **경연 런타임에서도 동일한지 확인되지 않았다.**

확인·해결 후보(우선순위 순):

1. 플랫폼을 실행해 SDK의 `subscribe()`로 `/tf_static`을 직접 구독하고
   `{camera_id}` 프레임이 올라오는지 확인한다. Ubuntu 22.04 + RTX GPU가 필요하다.
2. **주최 측에 문의한다.** 비용이 가장 낮으므로 팀 차원의 질의를 요청드린다.
3. 데이터셋 생성기로 추출해 설정 파일로 보관한다. 단 FAQ 공지 3번("연습 씬 레이아웃에
   종속된 가정을 하드코딩하지 말 것")과 충돌하므로 주 방식으로 삼을 수 없고 백업에
   그친다.
4. 이미지 기반 자세 추정. 최후 수단.

### 카메라별 `ground_height`의 출처

참가자에게 제공하는 API가 없다. `get_world_pose()`는 z를 버리므로 로봇 위치로는
얻을 수 없음을 SDK 코드에서 확인했다. `nav_msgs/MapMetaData`의 `origin`에 z가 있을
가능성을 후보로 남겨 두었으나 실제 데이터를 확인하지 못했다. 지면은 단일 평면이 아니며
도로와 잔디 사이에 약 10cm 단차가 있다.

### extrinsic을 받았을 때 즉시 확인해야 하는 두 가지

값을 확보하더라도 아래를 잘못 해석하면 **숫자만 봐서는 틀린 것을 알 수 없다.**

1. **변환 방향** — world→camera인지 camera→world인지. 필요한 것은 후자다.
   컴퓨터비전 관례는 전자, ROS TF는 보통 후자다.
2. **프레임 규약** — `{camera_id}` 프레임이 광학 규약(+x 오른쪽/+y 아래/+z 앞)인지
   REP-103(+x 앞/+y 왼쪽/+z 위)인지. 잘못 잡으면 축이 통째로 어긋난다.

### 왜곡 계수 `d`의 실제 값

`d`가 0이 아니면 핀홀 공식만으로는 부정확하다. `plumb_bob` 모델의 역변환은 닫힌 해가
없어 반복 근사가 필요하고, 통상 OpenCV `undistortPoints()`에 의존한다.
**심사 런타임은 인터넷이 차단되므로 이 경우 의존성을 Docker 이미지에 미리 포함해야
한다.** 통합 담당자와 공유가 필요한 사항이다.

크기 감을 위해 `fx=1000`, `k1=-0.3`을 가정해 계산해 보면 이미지 모서리에서 약 104픽셀,
20m 거리 기준 약 2m 오차에 해당한다.

### 그 밖의 미확인 항목

- `fx`와 `fy`가 실제로 같은지. 코드는 다를 수 있다고 가정하고 작성했다.
- `binning_x/y`, `roi`가 설정되어 있는지. 설정되면 픽셀 좌표 기준이 달라진다.
- ROS 2 필드명이 소문자 `k`·`d`인지. 규격상 그렇지만 실제 메시지를 받아보지 못해
  대문자 대체 경로를 함께 두었다.
- `direction_z`가 0에 아주 가까울 때 `t`가 극단적으로 커지는 문제. 걸러낼 임계값의
  근거가 없어 두지 않았다.

### 설계 판단이 필요한 항목

**`relation`이 `on` / `above`인 경우 ray-ground 가정이 성립하지 않는다.**
공통 스키마 테스트에 실제 예시가 있다(target=`mug`, landmark=`picnic_table`,
relation=`on`). 컵은 테이블 위에 있으므로 지면 평면과 교차시키면 테이블 높이만큼
어긋난다. 지면 대신 랜드마크 윗면 높이의 평면과 교차시키는 방향을 검토 중이나,
랜드마크별 높이 값의 출처가 없다는 점에서 `ground_height`와 같은 성격의 문제다.

**Coordinate Transformer의 출력 규격이 v0.1에 없다.**
`docs/interfaces.md`의 연결 규칙은 이 모듈의 입력만 정의하고 출력은 비어 있다.
`WorldPoint` 구조가 v0.2로 미뤄졌기 때문이며, 현재는 모듈 내부 타입이 그 자리를
임시로 채우고 있다. Result Builder와 맞물리는 지점이므로 v0.2에서 논의가 필요하다.

---

## 다음 주 진행 예정

1. **extrinsic 확보 방법 확정** — 주최 측 문의를 우선 진행하고, 병행해서 플랫폼 실행
   환경(Ubuntu 22.04 + RTX)을 확보해 `/tf_static`을 직접 확인한다.
2. **`camera_pose_provider.py`의 실제 구현** — 방법이 정해지면 이 파일만 교체하면
   되도록 구조를 잡아 두었다.
3. **`CameraInfo` 실측값 확인** — `d`, `fx`/`fy`, `binning`, `roi`, 필드명을 한 번에
   확인하고 `intrinsics_from_camera_info()`를 검증한다.
4. **왜곡 보정** — `d`가 0이 아닌 경우 왜곡 제거 단계를 추가한다. 의존성 추가가
   필요하면 통합 담당자와 공유한다.
5. **`on`/`above` 관계 처리 방식 결정** — 랜드마크 높이 확보 방법과 함께 검토한다.
6. **v0.2 인터페이스 논의 참여** — `CameraParameters`·`WorldPoint` 구조, `anchor_coord`
   계산 방식, 실패 시 Result Builder의 fallback 정책.
7. **정확도 검증** — 연습 시나리오 `marc2026_chungmu`에는 정답이 포함되어 자체 채점이
   가능하다. 이를 이용해 대표 픽셀을 bbox 아래쪽 중앙으로 잡는 것이 적절한지 실험으로
   확인한다.
