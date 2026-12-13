# K-City 교차로: 시나리오 생성 + CCTV 기반 Rule-Based 교통위반 탐지

두 모듈은 서로 독립적으로 실행된다.

| 모듈 | 역할 | 입력 |
|---|---|---|
| `scenario_generation/` | MORAI SIM 에서 정상·위반 상황을 계획하고 실행한다. `violation_labels.py` 는 MORAI gRPC 로 읽은 NPC 실제 상태로 위반을 판정하는 **Ground Truth / 검증용**이다 | MGeo, AIMDrive, MORAI gRPC |
| `rule_based/` | CCTV 영상에서 차량·보행자를 검출(YOLO)·추적(ByteTrack)하고, 지면 좌표 궤적과 교통 규칙으로 위반을 판단한다 | 영상 프레임, 카메라 보정, MGeo 지도 기하, 실제 신호 상태 |

```text
 MORAI SIM ──┬── scenario_generation ── 위반 상황 연출 / Ground Truth 라벨 (NPC 실제 상태)
             └── CCTV Camera ── Frame ── YOLO26(검출) ── ByteTrack(ID·궤적) ── Homography(MGeo ENU)
                                                                   └── Rule Engine ── 신호위반 / 속도위반 / 무단횡단 / 우회전 위반
```

**원칙:** YOLO 는 검출만 한다. 위반은 학습하지 않고 규칙으로 판단한다. `rule_based` 는 시나리오 계획(위반 유형, 계획 신호)이나
NPC 실제 위치·속도를 입력으로 쓰지 않는다 (`tests/test_package_layout.py` 가 `violation_labels` import 를 막는다).
보정값·신호 상태·가중치처럼 확인되지 않은 값은 만들어 넣지 않고, 없으면 그 값이 필요한 기능을 끄고 경고한다.

## 설치

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt            # 시나리오 생성 + rule_based(추적/보정/규칙/영상) + 테스트
pip install -r requirements-vision.txt     # + YOLO 추론(ultralytics). GPU 는 파일 안 설명대로 CUDA PyTorch 먼저
python -m pytest tests -q                  # MORAI/YOLO 없이 실행. AIMDrive·MGeo 경로가 없으면 그 테스트만 skip
```

## 실행

```powershell
# 시나리오 생성 / MORAI 실행 (기존 기능, 경로만 이동)
python -m scenario_generation.main report
python -m scenario_generation.main plan --scenario compound --seed 3
python -m scenario_generation.main live --scenario compound --seed 3      # MORAI 서버 필요

# CCTV 영상 기반 검출·추적·위반 탐지
python -m rule_based.main --source input.mp4 --config rule_based/config/rule_based.yaml
python -m rule_based.main --source input.mp4 --weights path/to/best.pt
python -m rule_based.main --source input.mp4 --detections outputs/rule_based/input/tracks.jsonl   # YOLO 없이 저장된 검출 재생
python -m rule_based.main --source input.mp4 --signal-log signal_log.json                          # 실제 신호 관측 로그
python -m rule_based.main --source morai:9095 --save-raw                                             # MORAI 카메라 센서(UDP) 실시간 입력
python -m rule_based.main --source morai:9095 --snapshot outputs/rule_based/calib_frame.png         # 보정 점 찍을 화면 1장 저장

# MORAI 카메라를 UDP 설정 없이 바로 (gRPC SaveSensorData, 약 16 fps) + 공식 사전학습 가중치(자동 다운로드 → models/)
python -m rule_based.main --source morai-grpc --weights yolo26s.pt --show                 # 실시간 창 (q/ESC 종료)
python -m rule_based.main --source morai-grpc --weights yolo26s.pt --print-detections --no-video

# 카메라 보정 점 찍기 → rule_based/config/calibration_points.yaml
python -m rule_based.calibration.pick_points --source morai-grpc
python -m rule_based.calibration.pick_points --check

# GT 채점 (평가 전용): 기록기를 따로 띄워 둔 채 rule_based 실행 → 비교
python -m evaluation.morai_gt_recorder --out outputs/eval/gt.jsonl
python -m evaluation.track_eval --run outputs/rule_based/live_morai_grpc --gt outputs/eval/gt.jsonl
```

기존 `python -m kcity_intersection.main ...` 과 `import kcity_intersection.*` 도 그대로 동작한다 (`kcity_intersection/` 은
`scenario_generation` 모듈을 가리키는 호환 별칭). plan 스키마 이름 `kcity_intersection_plan_v1` 과 MORAI `client_key: kcity_intersection`
은 plan sha256 재현성과 액터 정리 범위를 위해 바꾸지 않았다.

## 폴더 구조

```text
scenario_generation/   기존 kcity_intersection/ (내용 변경 없음, git mv)
kcity_intersection/    호환 별칭
rule_based/
  main.py, pipeline.py, visualization.py, config/rule_based.yaml
  sources/      frame_source.py (FrameSource 인터페이스), video_source.py (파일/장치/URL), morai_camera_source.py (MORAI 카메라 UDP),
                morai_grpc_snapshot_source.py (MORAI 카메라 gRPC SaveSensorData)
  detection/    yolo_detector.py (YoloDetector, ReplayDetector)
  tracking/     tracker.py (ByteTrack), track_manager.py (궤적·거리·속도·방향·생존)
  calibration/  homography.py (영상↔ENU), map_geometry.py (정지선/횡단보도/차로/교차로),
                points_file.py + pick_points.py (보정 점 파일과 클릭 도구)
  adapters/     scenario_context.py (MGeo 지도·제한속도만), morai_signal_provider.py (실제 신호)
  rules/        base_rule.py, stop_line.py (정지선 통과 공용 분석), red_light.py, speeding.py, jaywalking.py, right_turn.py, rule_engine.py (+ EventManager)
evaluation/     morai_gt_recorder.py (MORAI 액터 실제 상태 기록), track_eval.py (추적 결과 채점) — 평가 전용, rule_based 는 import 안 함
tests/          test_intersection.py (기존), test_package_layout.py, test_rule_based.py, test_tracking_hard_cases.py,
                test_calibration_points.py, test_track_eval.py, test_morai_camera_source.py, _synthetic_scene.py
```

## rule_based 상세

### 1. 검출 — `detection/yolo_detector.py`
- `detector.weights`(또는 `--weights`)의 학습된 YOLO26 가중치를 ultralytics 로 불러온다. N/S/M 등 크기는 가중치 파일만 바꾸면 된다.
- 모델 클래스 → `vehicle`/`pedestrian` 매핑은 `detector.class_map` (이름 또는 정수 ID). 매핑 안 된 모델 클래스는 경고 후 제외.
- `device: auto` 면 CUDA 가 보일 때 `cuda:0` + FP16. 가중치 파일이 없으면: ultralytics 공식 배포 이름(`yolo26s.pt` 등)은 `models/` 로
  자동 다운로드(COCO 사전학습 — car/bus/truck → vehicle, person → pedestrian), 그 밖의 이름은 종료 코드 2 로 이유를 출력한다. 학습은 하지 않는다.
- `conf` 는 0.10 으로 낮게 둔다 — ByteTrack 이 저신뢰 검출로 가려진 객체의 ID 를 이어 붙인다 (새 트랙 기준은 `tracker.new_track_thresh`).

### 2. 추적 — `tracking/`
- **ByteTrack** (Zhang et al. 2022) 을 numpy+scipy 로 구현: Kalman(cx,cy,a,h) 예측 → 고신뢰 검출 연관 → 남은 트랙과 저신뢰 검출 재연관 →
  미확정 트랙 처리 → 새 트랙 → `track_buffer_s` 넘게 잃은 트랙 제거. 차량·보행자는 같은 추적기를 쓰되 `class_aware` 로 클래스 간 연관을 막는다.
- 확인된 동작 (`tests/test_tracking_hard_cases.py`, 16 fps·`track_buffer_s` 1.0): X 자 교차, 나란히 주행, 0.6 초 가림, 박스 흔들림 + 15% 누락,
  다가오며 커지는 차에서 ID 유지. **한계**: 프레임 사이 이동이 박스 폭의 약 0.8 배를 넘으면(16 fps 에서 폭 60 px 차가 약 770 px/s 이상)
  두 박스가 안 겹쳐 추적이 끊긴다. 새 트랙은 점수 > `new_track_thresh`(0.6) 부터 시작하므로 멀고 흐릿한 물체는 늦게 잡힌다.
- `TrackManager` 가 ID 별로 bbox·중심점·지면점(bbox 하단 중앙)·지면 좌표·이동 거리를 쌓고, 최근 `speed_window_s` 의 지면 좌표를 시간에 대해
  최소제곱으로 맞춰 속도(km/h)·방향(ENU deg)을 낸다. 보정이 없으면 px/s·영상 방향만 낸다.
- Track 출력: `track_id, class_name, bbox, centroid, timestamp, trajectory, world_position, speed_kph, heading` (+ 거리, 상태 등).

### 3. 카메라 보정 — `calibration/homography.py`
1. `python -m rule_based.calibration.pick_points --source morai-grpc` (또는 `--image <파일>`) 로 화면에서 **지면 위** 특징점
   (정지선 끝, 횡단보도 줄무늬 모서리 등)을 클릭한다 (6점 이상 권장, 화면에 고르게). 왼쪽 클릭 추가, 오른쪽 클릭 삭제, z 취소, q 저장 후 종료.
   → `rule_based/config/calibration_points.yaml` (화면 사본 `.png` 도 같이 저장).
2. 그 파일의 각 점 `world: null` 을 실제 지도 좌표 `[x, y]` 로 바꾼다 — `outputs/intersection_report.json`
   (`arms[].stop_line.points`, `crosswalks[].polygons`) 이나 MORAI 에서 읽은 좌표. **모르는 점은 null 로 둔다** (보정에서 제외).
3. 다시 `pick_points` 를 열면 보정 결과(점별 오차, 지도 좌표 → 화면 재투영 ×, 5 m 격자)가 보인다. `--check` 는 창 없이 결과만 출력.

`calibration.image_points` / `world_points` 에 직접 넣어도 된다 (그때는 points_file 을 무시).

정규화 DLT 로 H 를 구하고 점 개수·공선·수평선·재투영 오차(RMSE ≤ `max_rmse_m`, 점별 ≤ `max_point_error_m`)를 검사한다. 실패하면 이유와 함께 중단.
**현재 대응점이 비어 있다** → 검출·추적만 수행하고, 거리·속도가 필요한 4개 규칙은 비활성화되며 `summary.json`·영상에 경고가 남는다.

### 4. 지도·신호 — `adapters/`
- 지도 기하(`map.source: auto`): AIMDrive+MGeo 가 있으면 `IntersectionScenario` 로 직접 읽고(중심선 전체 + road_mesh 주행가능 영역),
  없으면 `outputs/intersection_report.json`(MGeo 에서 뽑아 둔 정지선·횡단보도·링크 끝점)으로 차로를 직선 근사한다.
- 제한속도: `rules.speeding.limit_kph` → 없으면 `intersection_config.yaml` `speed_zone.limit_kph` (30).
- 신호(`signal.provider`): `none`(기본, 신호 규칙 비활성) / `log`(시각이 찍힌 실제 관측 로그) / `morai`(AIMDrive `MoraiGrpcClient.get_traffic_light_state_by_id`
  실시간 조회 — 실시간 영상 소스에서만, 조회 결과를 log 형식으로 저장). 계획 신호는 쓰지 않는다. `max_age_s` 보다 오래된 관측은 '모름'.
- 색 해석: 확인된 비트(red=1, straight_green=16, left_green=32)만 쓴다. 그 외 비트(황색 등)가 섞이거나 적색 비트가 없으면 `unknown` → 판단 안 함.
  예: 16(직진 녹색만)에서 좌회전은 적색이 아니라 `unknown` (비보호일 수 있음).

### 4-1. MORAI 카메라 센서 입력 — `sources/morai_camera_source.py`
- **gRPC 로는 영상을 받을 수 없다.** SDK `sensor_data.proto` 의 `GetSensorData` 는 Ground Truth(NPC 실제 상태)만 준다 — 그 값은 탐지 입력으로 쓰면 안 되기도 한다.
- 영상은 MORAI 카메라 센서의 **Network 를 UDP** 로 두면 지정한 IP:Port 로 JPEG 조각(`MOR` 헤더 + sec/nsec/index/size, 마지막 조각 꼬리 `EI`)으로 온다.
  이 형식은 AIMDrive 대회 코드 `AIM2026/UDP/Camera.py` 의 `CameraReceiver` 가 실제로 받는 형식이며, 이 수신기를 **수정 없이 import** 해서 쓴다
  (AIMDrive 경로: 환경변수 `AIMDRIVE_ROOT` → `morai_camera.aimdrive_root` → `intersection_config.yaml paths.aimdrive_root`).
- 프레임 시각은 **MORAI 시뮬레이션 시각**이다 (시뮬레이터가 느려져도 속도가 맞고, 신호 조회와 같은 시간축). 시뮬레이터가 재시작되면 스트림을 끝낸다.
- MORAI 설정: CCTV 카메라 센서 → Network: **UDP**, Destination IP: 이 PC(같은 PC 면 `127.0.0.1`), Destination Port: 아무 빈 포트(예 9095 —
  AIMDrive 카메라가 쓰는 9090/9291/9293/9295 와 겹치지 않게). 그 포트를 `--source morai:<포트>` 또는 `morai_camera.port` 에 넣는다.
- 보정 점 찍기: `--snapshot calib_frame.png` 로 화면 1장을 저장해 픽셀 좌표를 읽는다. `--save-raw` 는 원본 영상을 `raw.mp4` 로 남겨 나중에 다시 돌릴 수 있게 한다.
- **이 PC 실측: MORAI SIM 이 127.0.0.1:9090~9132 등을 스스로 열어 두므로** 9090 으로 받으면 `PermissionError (WinError 10013)` — 그 범위 밖 포트를 쓴다.

### 4-2. MORAI 카메라 gRPC 스냅샷 입력 — `sources/morai_grpc_snapshot_source.py` (`--source morai-grpc`)
- UDP 설정 없이 MORAI gRPC `SaveSensorData` 를 반복 호출한다. SDK 주석은 "센서 설정 저장" 이지만 실측으로는 호출 시점 카메라 화면을
  `<save_dir>/CAMERA_1/<이름>_Intensity.png` (640×480) 로 저장한다. 호출당 0.05~0.08 s → 약 16 fps. 읽은 PNG 는 지운다.
- 읽기 전용 (spawn/start/destroy 없음). 프레임 시각 = 서버 `GetTimestamp`(µs) — 첫 프레임 기준 상대 시각, 기준값은 `summary.json`
  `run.source.time_origin_s` 에 남겨 GT 채점 때 시간을 맞춘다. `save_dir` 은 한글 없는 경로 (MORAI 가 직접 쓴다).
- 이 화면에는 MORAI 창에 보이는 GT 박스 오버레이가 들어가지 않는다 (저장 영상으로 확인) — YOLO 는 깨끗한 화면만 본다.

### 4-3. GT 채점 — `evaluation/` (평가 전용)
- `morai_gt_recorder`: `GetAllActorsState` 로 액터(vehicle/pedestrian/obstacle)의 bounding box 중심·크기·방향을 서버 시각과 함께 JSONL 로 기록.
  rule_based 와 **별도 프로세스**로 띄운다. rule_based 는 이 패키지를 import 하지 않고 액터 상태도 조회하지 않는다 (`test_package_layout.py` 가 확인).
- `track_eval`: 같은 클래스끼리 `max(0, |추적 지면점 − GT 중심| − GT 반지름)` 로 헝가리안 매칭(문턱 `--gate` 2 m) →
  TP/FP/FN/ID 전환/MOTA/재현율/정밀도/위치·속도 오차, GT 별 사용된 track id. GT 속도는 위치 변화로 계산(velocity 필드 단위를 가정하지 않음).
  화면 안 판정은 보정(Homography 역변환)으로 GT 중심을 투영해서 한다 (가려짐은 모름). obstacle 은 기본 '무시 영역', `Ego` 는 기본 제외.
- **보정이 있어야 한다** (track 의 world_position 필요). 보정 점의 world 좌표는 MORAI 액터 좌표와 같은 좌표계여야 한다.
- MORAI 카메라 내부/외부 파라미터는 gRPC 로 받을 수 없어(센서 설정 proto 에 카메라 항목 없음) 화면 좌표 박스 채점은 하지 않는다.

### 5. 위반 규칙 — `rules/`

| 위반 (`violation_type`) | 필요 입력 | 판정 |
|---|---|---|
| 신호위반 `red_light` | 보정·지도·신호 | 접근로 통로(정지선 앞 `approach_length_m`, 진행 방향 ±45°)에 있던 차량의 **앞부분**(지면점 + 진입 방향 × `front_offset_m`)이 정지선을 넘은 시각(프레임 간 보간)의 실제 신호가 그 기동(직진/좌회전) 기준 적색 |
| 우회전 위반 `right_turn_red_no_stop` | 보정·지도·신호 | 통과 시각 적색 + 통과 후 궤적이 우회전 + 정지선 앞 `stop_check_distance_m` 안에서 `stop_speed_kph` 이하가 `stop_min_duration_s` 이상 이어진 적 없음. 신호위반과 별도 이벤트. 접근을 `min_approach_observed_s` 미만 봤으면 판단 안 함 |
| 속도위반 `speeding` | 보정·지도·제한속도 | 진입·교차로·진출 차로 안에서 추적 속도 > 제한 + `tolerance_kph` 가 `min_duration_s` 이상 연속 (순간 좌표 튐 방지). 최고 속도 갱신 |
| 무단횡단 `jaywalking` | 보정·지도 | 도로 영역 안·횡단보도(+`crosswalk_margin_m`) 밖 구간에서 `min_duration_s` 이상, 차로 방향에 수직으로 `min_cross_distance_m` 이상, 평균 `min_speed_mps` 이상 이동. 서 있거나 차로를 따라 걷는 보행자는 제외 |

기동(직진/좌/우)은 정지선 통과 뒤 진행 방향 변화(≥45° 회전, 8 m 진행 동안 ≤20° 직진)로 정한다. 끝내 못 정하면 `unresolved` 로 두고 기본적으로 보고하지 않는다.
`EventManager` 는 (track_id, 위반 유형) 당 1건만 기록한다. 새 규칙은 `BaseRule` 을 상속해 `RULE_REGISTRY` 와 YAML 에 등록한다 (보행자 양보 위반, 불법주정차 등).

### 6. 출력 — `outputs/rule_based/<영상 이름>/`

| 파일 | 내용 |
|---|---|
| `tracking.mp4` | 박스, Tracking ID, 궤적, 속도 |
| `violations.mp4` | + 정지선/횡단보도/교차로 영역(보정 시 투영), 접근로별 실제 신호, 위반 객체 강조와 이벤트 목록 |
| `events.json` | 이벤트: track_id, 유형, 시각·프레임, 지면/영상 위치, 속도, 신호(raw·출처·관측 시각·기동별 phase), 판정 근거(`evidence.reason` 포함) |
| `tracks.jsonl` | 프레임별 검출 + 추적 정보. `--detections` 로 다시 넣으면 YOLO 없이 보정·규칙만 바꿔 재실행 가능 |
| `summary.json` | 검출기/보정 오차/지도/신호/규칙(비활성 사유, 진단, 정지선 통과 목록), 트랙 요약, 경고, 사용 설정 |
| `eval.json` | (`evaluation.track_eval` 실행 시) GT 채점 결과 |

`--show` 는 YOLO 원본 검출(얇은 박스 + 모델 클래스:점수)과 추적(굵은 박스 + ID·궤적)을 실시간 창으로 보여준다.

### 7. 설정 가정 (실영상으로 조정 필요)
- `stop_line.front_offset_m: 2.0` — bbox 하단 중앙(지면점)에서 차량 앞부분까지의 거리. 카메라 시점에 따라 지면점이 차량 중심/후미 쪽에 잡히므로 보정 후 실제 영상으로 맞춘다.
- `right_turn.stop_speed_kph: 3.0`, `stop_min_duration_s: 0.3` — 영상 속도 잡음을 고려한 '정지' 기준.
- report 기반 지도는 링크를 직선으로 근사하고 주행가능 폴리곤이 없다 (차로 폴리곤 ∪ 교차로 볼록 껍질). MGeo 가 있으면 `map.source: mgeo` 가 더 정확하다.

---

# scenario_generation (기존 기능)

AIMDrive 코드를 **수정 없이 import 해서 재사용**한다. `plan/visualize/sweep` 은 MORAI 없이 지도·Spawn 위치·경로를 검증하고, `live` 는 계획을 MORAI gRPC 로 실제 실행해 관측 결과(`outputs/live_<type>_seed<N>.json`)를 남긴다. 반복 실행/초기화 자동화(7단계)는 미구현.

```powershell
python -m scenario_generation.main report                       # 교차로 식별 결과 + 지도 (outputs/)
python -m scenario_generation.main plan --scenario compound --seed 3
python -m scenario_generation.main visualize --scenario compound --seed 3 [--show]
python -m scenario_generation.main sweep --seeds 0-49           # 반복 생성 + 독립 검증 통계
python -m scenario_generation.main live --scenario compound --seed 3 [--duration 25] [--keep]   # 6단계: MORAI 실행 (서버 필요)
```

산출물: `outputs/intersection_report.{json,md}`, `outputs/intersection_map.png`, `outputs/plan_<type>_seed<N>.json`, `outputs/intersection_<type>_seed<N>.png`.

## 사용한 지도 (중요)

| 경로 | 결과 |
|---|---|
| `AIMDrive/.../data/R_KR_PR_K-city_2025` (= `Expert/map_data/R_KR_PG_KATRI_2025`) | 대회 코스, Y ≤ 571. **지정 좌표(Y≈1200)와 674 m 떨어져 있어 사용 불가** |
| `morai_scenario_runner/third_party/GT_BEV/R_KR_PG_KATRI` | K-City. 지정 좌표 1 m 이내에 링크 존재. crosswalk / traffic_light / stoplane / road_mesh 포함 → **사용** |

경로는 `scenario_generation/config/intersection_config.yaml` 의 `paths` 에서 바꾼다.

## 구조

| 파일 | 역할 |
|---|---|
| `config/intersection_config.yaml` | 좌표, 모델 풀, 간격/마진, 시나리오 프리셋, seed |
| `aimdrive_bridge.py` | AIMDrive 의 `MGeoMapLoader`, `LinkGraph`, `transform_utils`, `profiles.json` import |
| `intersection_map.py` | 교차로 식별, arm/기동/정지선/신호/횡단보도 매칭, 주행가능 폴리곤 검증 |
| `vehicle_spawner.py` | Link 중심선 기반 차량 spawn + 경로 |
| `pedestrian_spawner.py` | 정상 횡단 / 무단횡단 (차량 로직과 분리) |
| `intersection_scenario.py` | 시나리오 계획 생성, seed 재현, 독립 검증기, `run_live`(미구현) |
| `parking_spawner.py` | 주정차 차량 배치 (불법/합법 구역 분류) |
| `morai_runner.py` | 6단계: 계획 → MORAI 실행(AIMDrive `MoraiGrpcClient` 재사용), 관측/판정/보고서 |
| `violation_labels.py` | MORAI 가 준 NPC 실제 위치·속도·링크로 위반 판정 — **Ground Truth / 검증용** (CCTV 탐지 `rule_based` 와 섞지 않는다) |
| `geometry.py` | 2D 기하 유틸, 주행가능 영역 (rule_based 지도 기하도 재사용) |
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
