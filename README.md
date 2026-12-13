# K-City 교차로 랜덤 시나리오 생성기 (1~5단계 Dry-run + 6단계 MORAI 실행)

AIMDrive 코드를 **수정 없이 import 해서 재사용**하는 신규 패키지 `kcity_intersection/`.
`plan/visualize/sweep` 은 MORAI 없이 지도·Spawn 위치·경로를 검증하고, `live` 는 계획을 MORAI gRPC 로 실제 실행해
관측 결과(`outputs/live_<type>_seed<N>.json`)를 남긴다. 반복 실행/초기화 자동화(7단계)는 미구현.

## 실행

```powershell
pip install -r requirements.txt
python -m kcity_intersection.main report                       # 교차로 식별 결과 + 지도 (outputs/)
python -m kcity_intersection.main plan --scenario compound --seed 3
python -m kcity_intersection.main visualize --scenario compound --seed 3 [--show]
python -m kcity_intersection.main sweep --seeds 0-49           # 반복 생성 + 독립 검증 통계
python -m kcity_intersection.main live --scenario compound --seed 3 [--duration 25] [--keep]   # 6단계: MORAI 실행 (서버 필요)
python -m pytest tests -q                                      # Fake 클라이언트 사용 — 서버 불필요
```

산출물: `outputs/intersection_report.{json,md}`, `outputs/intersection_map.png`,
`outputs/plan_<type>_seed<N>.json`, `outputs/intersection_<type>_seed<N>.png`.

## 사용한 지도 (중요)

| 경로 | 결과 |
|---|---|
| `AIMDrive/.../data/R_KR_PR_K-city_2025` (= `Expert/map_data/R_KR_PG_KATRI_2025`) | 대회 코스, Y ≤ 571. **지정 좌표(Y≈1200)와 674 m 떨어져 있어 사용 불가** |
| `morai_scenario_runner/third_party/GT_BEV/R_KR_PG_KATRI` | K-City. 지정 좌표 1 m 이내에 링크 존재. crosswalk / traffic_light / stoplane / road_mesh 포함 → **사용** |

경로는 `kcity_intersection/config/intersection_config.yaml` 의 `paths` 에서 바꾼다.

## 구조

| 파일 | 역할 |
|---|---|
| `config/intersection_config.yaml` | 좌표, 모델 풀, 간격/마진, 시나리오 프리셋, seed |
| `aimdrive_bridge.py` | AIMDrive 의 `MGeoMapLoader`, `LinkGraph`, `transform_utils`, `profiles.json` import |
| `intersection_map.py` | 교차로 식별, arm/기동/정지선/신호/횡단보도 매칭, 주행가능 폴리곤 검증 |
| `vehicle_spawner.py` | Link 중심선 기반 차량 spawn + 경로 |
| `pedestrian_spawner.py` | 정상 횡단 / 무단횡단 (차량 로직과 분리) |
| `intersection_scenario.py` | 시나리오 계획 생성, seed 재현, 독립 검증기, `run_live`(미구현) |
| `morai_runner.py` | 6단계: 계획 → MORAI 실행(AIMDrive `MoraiGrpcClient` 재사용), 관측/판정/보고서 |
| `visualize_intersection.py` | matplotlib 검증 시각화 |
| `main.py` | CLI |

## 재사용한 AIMDrive 코드

- `MGeoMapLoader` (링크/노드/횡단보도 로드, 횡단보도 양쪽 변 중점 계산식 `_crosswalk_spawn_info_from_points`)
- `LinkGraph` 를 상속한 `StrictLinkGraph` — 원본은 `lane_change_dst` 를 인접에 넣어 교차로 링크끼리 이어지므로
  차로변경 링크를 빼고 `to_node == from_node` 로만 연결하도록 `_build_graph` 만 오버라이드
- `interpolate_on_polyline`(x,y,z,yaw), `polyline_length`
- `profiles.json` 의 모델별 `size_lwh_m` / `center_offset_flu_m` (차량 외곽 검증)
- 모델 풀(`dynamic_obstacle_models`)과 신호 색 상수(RED=1, STRAIGHT_GREEN=16, LEFT_GREEN=32)

## 알려진 한계

- **Road ID 는 MGeo 에 없다.** 모든 링크/표지/신호의 `road_id` 가 빈 문자열이고 `road_set.json` 도 없다.
  값을 만들지 않았고 `link_id` + 교차로 링크 묶음으로 식별한다.
- 진입 링크가 17.8~20.1 m 라 차량은 링크당 약 2대, 교차로 전체 약 8대가 상한이다. 더 필요하면
  `spawn.upstream_hops` / `upstream_allow_junction_links` 로 인접 교차로 쪽 상류 링크까지 확장한다.
- 보행자 시작/끝점은 횡단보도 변 또는 주행가능 폴리곤 경계에서 도로면 안쪽 inset 한 점이다. 인도 영역은 MGeo 에 없다.
- 위반 행동은 NPC 가 신호를 지키므로 속도/거리로 만든다 (아래 "위반 재현과 라벨"). 신호·속도위반은 실측으로 재현을 확인했고,
  `no_yield_to_pedestrian` 은 보행자가 걸어야 성립하는데 보행이 불안정해 live 재현은 미확인이다.

## 위반 재현과 라벨 (관측 기반)

학습 라벨은 계획 필드가 아니라 **실제 궤적에서 판정**한다 (`violation_labels.py`, 보고서 `violations`). 계획과 관측이 같았는지는
`planned_vs_observed[].reproduced` 로 따로 기록한다 — 못 만든 위반을 만든 척하지 않는다.

| 위반 | 판정(관측) | 만드는 방법 |
|---|---|---|
| 신호위반 `red_light` | 적색 접근로 차량의 **앞 범퍼**가 정지선(진입 링크 끝)을 넘음 | MORAI NPC 는 신호를 지키므로 **정지선까지 거리 d 가 제동거리보다 짧게** 만든다: 속도 ≥ √(2·12·d) |
| 속도위반 `speeding` | 진입/교차로/진출 링크에서 속도 > `speed_zone.limit_kph`(30) | 녹색 접근로 차량에 60~80 kph 목표 속도 |
| 보행자 양보 위반 `ped_yield_violation` | **차량 외곽(OBB)이 횡단보도 줄무늬에 겹치는 순간**, 같은 횡단보도 위(줄무늬 + 1 m)에 걷는 보행자(≥0.5 km/h)가 있고 차량이 ≥5 km/h | `no_yield_to_pedestrian` 차량 전용 횡단 보행자 (아래) |
| 보행자 충돌 `ped_collision` | 차량 충돌 목록에 보행자 actor | — |

- **정지 가능성 실측** (적색 전 접근로, 정지선까지 4/8/12 m × 30/40/50/60 kph, 표본 12개 — 근사치): 필요 감속도 v²/(2d) 가
  약 8 m/s² 이하면 멈추고 12 m/s² 이상이면 정지선을 넘었다 (그 사이는 모호). 같은 조건(40 kph, 4 m)에서 한 접근로는 통과,
  다른 접근로는 4 m 넘어 정지 → 경계는 확률적이다. `stoppability:` 설정으로 비위반 차량은 7 m/s² 로 속도를 제한하고,
  신호위반 차량은 12 m/s² 이상이 되도록 속도를 올린다(최대 75 kph, 도달 불가 차량은 후보에서 제외).
- 일반 차량은 `speed_zone.limit_kph - margin`(28) 이하로 맞춘다 (우연한 속도위반 라벨 방지). 신호위반 차량은 정지 불가 속도 때문에 한도를 넘을 수 있고, 이는 `unplanned_events` 로 기록된다.
- **`no_yield_to_pedestrian` (횡단보도 기준):** 녹색 접근로 차량 중 경로가 횡단보도 줄무늬를 지나가는 차량마다 그 차량 전용 보행자를 *추가*로 만든다
  (`target_vehicle`, 요청한 crosswalk 보행자 수와 별개). 횡단선이 차량 경로 중심선과 교차하도록 줄무늬 폭 방향 위치를 맞추고, 시작 지연 =
  차량 앞 범퍼 도착시각 − `pedestrians.yield_conflict.lead_s`(1.5 s) − 보행시간. 최종 차량 속도(정지 가능/보호구역 제한 적용 후)로 계산한다.
  실측(seed 1~4, compound 3): 계획한 6대 모두 재현, 충돌 0. 단 좌/우회전 차량은 회전 중 감속해 계획 도착시각보다 약 2 s 늦게 도착했다 —
  보행자가 아직 횡단보도 위라 위반 판정에는 문제없지만 시각은 근사다.
- **좌회전은 직진 녹색만으로는 출발하지 않는다 (실측: 좌회전 NPC 정지).** 그래서 `signal_green_includes_left: true` — 녹색 접근로는 직진+좌회전 녹색(16|32=48).
- **적색 우회전:** MORAI NPC 는 적색에서도 서지 않고 우회전한다. 라벨은 정지선 앞에서 1 km/h 미만으로 선 적이 있으면 위반이 아니고(`stopped_first`),
  서지 않았으면 `red_light` 로 기록한다. 계획 생성기는 아직 적색 접근로의 우회전 차량을 따로 다루지 않아 `unplanned_events` 로 나올 수 있다.
- **적색 우회전 `right_turn_red_no_stop`:** MORAI NPC 는 적색에서도 서지 않고 우회전한다(실측 6/6). 그래서 (1) 위반으로 *지정한* 적색 접근로 우회전 차량만 우회전을 유지하고
  (2) 지정되지 않은 적색 접근로 우회전 차량은 같은 링크의 직진(없으면 좌회전) 경로로 바꾼다 — 안 그러면 '정상' 차량이 위반이 된다.
  판정: 정지선 앞에서 1 km/h 미만으로 선 적이 없이 정지선을 넘으면 `right_turn_red_no_stop` (직진/좌회전은 `red_light`). 시나리오 유형 `right_turn_violation`.
- **불법주정차 `illegal_parking`:** 주정차 차량은 이동 차량과 분리된 `plan.parked` 목록이다 (경로 없음, MORAI 에 pause 상태로 spawn 해서 끝까지 출발시키지 않음).
  이동 차량 경로에 쓰이지 않은 링크 위, 가능한 한 오른쪽 가장자리(링크 중심선에서 최대 1 m)에 세운다. **금지구역 = 설정 가정** (`parking.zone`):
  횡단보도 줄무늬 이내(0 m) 또는 교차로 가장자리(교차로 내부 링크 볼록 껍질) 5 m 이내 — 실제 단속 기준과 맞는지는 확인이 필요하다.
  금지구역 안이면 `illegal`(양성), 밖이면 `legal`(음성 샘플). 관측 판정은 관측 위치로 구역을 다시 계산하고 `park_min_stationary_s`(10 s, 시뮬 25 s 에 맞춘 가정) 이상 정지했을 때 `illegal_parking`.
  실측: 불법 3/3 라벨, 합법 주차 1대는 라벨 없음(교차로 가장자리 7.65 m). 시각화(`visualize`)에는 주정차 차량이 아직 그려지지 않는다.
- Ego(CCTV) 는 `live.ego.fixed_pose` 에 고정한다. Camera_1 은 Ego 기준 상대 위치(`camera_offset`)에 붙어 있어 Ego pose 가 곧 카메라 위치다.

## 6단계 (MORAI 실행) 실측 규약 — 모두 원본 소스/서버 실측으로 확인

| 항목 | 규약 | 근거 |
|---|---|---|
| map_name | `R_KR_PG_K-City` | morai_scenario_runner global.yaml + 서버 `get_available_maps` |
| 차량 spawn/set_velocity | km/h | AIMDrive roundabout.py 주석 |
| 차량 speed limit | m/s | actor_set.proto `VehicleDynamicsSpeedLimit` |
| 보행자 속도 | km/h | actor_spawn.proto `PedestrianWaypoint.speed` "보행 속도 kph", AIMDrive tunnel_dynamic.py |
| 보행자 control 방향 | XY 벡터가 아니라 **Euler 회전(z=yaw)** | actor_control.proto, AIMDrive tunnel_dynamic.py |
| 신호 반영 | 설정 후 **즉시 readback 은 이전 값** (0.25 s 내 반영) → 지연 폴링으로 검증 | seed 7 실측 |
| 차량 시작 | **전부 pause 로 spawn → 동시 출발** (순차 출발은 간격이 줄어 `NOT_CREATE_OBJECT`) | seed 7 실측 |
| 정리 | `destroy_all_actors(client_key)` — 이 도구의 client_key(`kcity_intersection`) 액터만 | morai_grpc.py |

- waypoint 계열 보행자 API(`spawn_pedestrian_with_waypoints`, `SetPedestrianWaypoint`)는 걷게 하지 않고 **종점으로 즉시 이동**시킨다
  (실측 + AIMDrive tunnel_dynamic.py 주석). 사용하지 않는다.
- `set_vehicle_ai(True)` 는 NPC 에서 항상 False 를 돌려주지만 경로 추종·신호 정지는 정상 동작한다(AIMDrive 도 필수로 보지 않음).
- **보행자 자체 보행이 막혀 있다 (원인 미확정) → `set_transform` 이동으로 대체.** 속도 명령은 받고(`velocity` 에코, 걷는 모션도 나옴)
  `global_velocity` 는 0 이며 위치가 변하지 않는다. 방향 지정(Euler/XY/없음), start_action, Ego 거리(6~79 m), 차량 유무, `set_pause`/`set_physics`/`set_velocity`
  를 바꿔도 전부 이동 0 m 이었고, MORAI 재시작 후 두 번 실행해도 같았다 (사용자가 직접 실행한 2026-12-12 15:39 한 번만 3/3 걸었음 — 조건 불명).
  `Actor.set_transform` 으로 조금씩 옮기면 10회 모두 성공해 정확히 1.00 m 이동했다. 그래서 `live.ped_locomotion: auto` — spawn 후 1 s 안에 자체 보행이
  계획 진행량의 25% 도 못 가면 계획 속도로 직선 경로 위를 20 Hz 로 직접 이동시킨다. 보고서 `pedestrians[].locomotion` 에 `native` /
  `kinematic_set_transform` 이 기록된다. 걷는 모션은 control 명령으로 유지되지만 발걸음과 이동 속도가 맞지 않을 수 있다(영상 품질 한계).
- 같은 실행에서 veh_01, veh_03 이 보행자(actor 13, ped_02 무단횡단)와 충돌로 기록됐다. 차량·보행자 경로가 겹치는
  compound 계획에서 나온 결과이며, 계획 단계에서 시간적 충돌을 배제하지는 않는다.
