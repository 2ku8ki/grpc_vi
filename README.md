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

`scenario_generation/` 의 `plan/visualize/sweep` 은 MORAI 없이 지도·Spawn 위치·경로를 검증하고, `live` 는 계획을 MORAI gRPC 로 실제 실행해
관측 결과(`outputs/live_<type>_seed<N>.json`)를 남긴다. `batch` 는 여러 (유형, seed) 를 연속 실행하며 초기화·재시도·이어하기·집계를 한다(7단계).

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
python -m scenario_generation.main visualize --scenario compound --seed 3 [--show]
python -m scenario_generation.main sweep --seeds 0-49           # 반복 생성 + 독립 검증 통계
python -m scenario_generation.main live --scenario compound --seed 3      # MORAI 서버 필요
python -m scenario_generation.main batch --scenarios compound,illegal_parking --seeds 0-9 --name a [--resume]   # 7단계: 반복 실행
./run_scenarios.sh                                              # batch 를 seed 구간씩 계속 실행 (Git Bash/WSL)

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

## 반복 실행 (7단계) `batch`

`outputs/batch_<name>/` 에 에피소드별 `live_<type>_seed<N>.json`, 한 줄씩 즉시 기록되는 `manifest.jsonl`, 집계 `summary.json` 을 쓴다.
- **월드는 첫 에피소드에서만 시작한다.** 이후는 내 `client_key` 액터 삭제 → 잔여 액터 확인(남으면 재삭제, 그래도 남으면 리포트 `ego.leftover_after_reset` 에 기록)
  → Ego 위치 확인(1 m 이상 벗어나면 고정 위치로 복귀) → 신호 재설정. `start_world` 는 시뮬레이터를 재시작해 카메라가 사라질 수 있어 쓰지 않는다.
  `--restart-every N` 이면 N 개마다 월드를 다시 시작한다(그때는 카메라를 다시 달아야 할 수 있다).
- **실패 복구:** 에피소드에 오류가 있으면 클라이언트를 새로 만들고 월드를 다시 시작해 `--retries`(기본 1)번 재시도, 그래도 실패면 `failed` 로 기록하고 다음으로 넘어간다(`--stop-on-error` 면 중단).
- **검증 실패 계획**은 서버에 아무것도 보내지 않고 `invalid` 로 기록한다.
- **이어하기 `--resume`:** 오류 없이 끝났고 `plan_sha256` 이 같은 리포트는 건너뛴다(`skipped`). 계획 생성 코드/설정을 바꾸면 해시가 달라져 다시 실행된다.
- **집계(`summary.json`)**: 유형별 에피소드 수, 관측 위반 건수, *계획 대비 재현율*(`planned.<type>.reproduced/planned`), 계획에 없던 위반(`unplanned_events`), 충돌, 초기화 잔여 액터 에피소드 수, 보행자 teleport 에피소드 수.
- 에피소드 순서는 seed 우선(seed 별로 유형을 번갈아)이라 중간에 멈춰도 유형이 고르게 쌓인다. 설정은 `live.batch`.

## 보행자 높이(z) 규약 — 실측

`Actor.set_transform` 의 z 는 절대 ENU 높이가 아니라 **지면 기준 높이**다(9개 지점에서 z=0 → 읽은 z 가 안착한 지면 z 와 일치, +0.3 → 지면 +0.3, -0.5 → 지면 -0.5). spawn 은 절대 z 를 쓰고 중력으로 안착한다.
계획 z(≈ -0.5 m)를 set_transform 에 넣으면 보행자가 지면 아래 0.5 m+ 묻힌다 → kinematic 이동은 `live.ped_kinematic_z_m`(0.0)을 쓴다. 리포트의 보행자별 `z_first/z_min/z_drop_m` 과
`summary.pedestrians_buried_suspect`(z 가 첫 샘플보다 `ped_buried_drop_m` 이상 내려간 보행자)로 확인한다.

## 도착한 보행자 처리 (`live.ped_after_arrival`)

실측(seed 2): 보행자가 도착 5~10 s 후 시나리오 끝(25 s)까지 종점에 서 있어서 CCTV 영상에서 '횡단 대기' 같은 모호한 정지 보행자가 됐다.
기본값 `despawn`: 종점에서 정지시킨 뒤 `ped_despawn_dwell_s`(1.0 s) 뒤 제거한다(`Actor.destroy` 는 반환값이 없어 이후 폴링에서 사라졌는지로 `despawn_confirmed` 확인). 라벨은 제거 전 궤적으로 계산하므로 변하지 않는다.
계획 끝점은 횡단보도 줄무늬의 끝 가장자리(= 도로 가장자리)라 거기서 멈추고 사라지면 영상에서 횡단보도 *위*에서 사라진다(사용자 확인) → `ped_exit_extension_m`(횡단보도 3.0 m, 무단횡단 1.5 m)만큼 같은 방향으로 더 걸어 도로 밖에서 멈추고 제거한다.
지도 확인: 횡단보도 보행자 61명 전원 +3.0 m 면 drivable 밖(+2.0 m 는 8명이 아직 도로 안). 도착 판정은 계획 끝점 이상 진행했는지로 한다. 연장 구간 지형(연석/인도/풀밭)은 확인하지 못했다 — 영상으로 확인 필요.
`stand` 로 두면 종점에 계속 세워 둔다. '횡단하려는(대기) 보행자'는 아래 `pedestrian_waiting` 시나리오로 따로 만든다.

## 보행자 신호 준수 + 정상(깨끗한) 보행자

횡단보도 보행자(`crosswalk`/`waiting`)는 **보행자 신호가 '보행'인 횡단보도에서만** 건너고, 의도한 충돌 대상이 아니면 **지나가는 차량과 시간이 겹치지 않게** 건넌다. (`pedestrians.signal_compliance`, `pedestrians.clean`)
- **보행 판정(MGeo 데이터 기반):** 횡단보도의 보행자 신호등이 `synced_traffic_light_set` 그룹으로 묶인 차량 접근로(`phase_arm`)가 녹색이면 '보행'. K-City 는 S 횡단보도=W 그룹, E=S, N=E, W=N (= 횡단보도가 건너는 도로의 직각 방향). 신호는 에피소드 동안 고정이라 보행 상태도 고정이다.
  결과: 녹색 축을 **직진**하는 차량은 '정지' 횡단보도만 지나므로 보행자와 만나지 않고, **회전 차량의 진출 횡단보도**가 '보행' 횡단보도다. 그래서 양보 위반 시나리오는 회전 차량 중심(maneuver_weights 조정)이다.
- **깨끗한 보행자:** 보행자가 횡단보도를 점유하는 구간 `[출발, 출발+횡단시간]` 이 그 줄무늬를 지나는 차량의 점유 구간 `[앞 범퍼 도착-3 s, 뒤 범퍼 이탈(+회전 보정 2.5 s)+3 s]` 과 겹치지 않게 출발 시각을 고른다(적색 접근로의 일반 차량은 정지선에서 서므로 제외, 적색 무시 차량은 포함). 차량의 *최종* 속도·경로를 써야 하므로 보행자는 차량/신호/속도 제한이 확정된 뒤에 생성한다.
  **실행 중 게이팅:** 계획상 보행자보다 먼저 지나가는 차량(`gate_vehicles`)은 NPC 가 서거나 늦을 수 있으므로, runner 가 그 차량이 실제로 횡단보도 위(`gate_on_m`)에 갔다가 `gate_clear_m` 밖으로 벗어나고 `gate_after_s` 가 지난 것을 *관측한 뒤에* 보행자를 spawn 한다(`live.ped_gating`). 관측 시간 안에 못 지나가면 그 보행자는 내보내지 않고 `gated_out` 으로 기록한다. 의도한 충돌 보행자(양보 위반/대기 보행자 미양보)에는 적용하지 않는다. 독립 대기 보행자는 등장 시각부터 횡단 종료까지를 점유 구간으로 본다(대기 중 통과 = 미양보 라벨이므로).
  못 찾으면 그 보행자는 만들지 않는다(진단 `crosswalk_vehicle_overlap`). 검증기는 스포너와 별개로 다시 계산한다(보행 신호 '정지' 횡단, 차량 점유 겹침 → 실패).
- **한계:** (1) **MORAI 화면의 보행자 신호등 색은 제어/검증하지 못한다.** 이 서버는 보행자 신호등(C119BS0100xx)을 ID 로 조회하지 못하고(`id -1, color -2`) 교차로 컨트롤러 정보에도 차량 신호 4개만 나온다 → 색을 설정하지 않았다(`ped_signal_colors: null`). 보행자 *행동*만 신호를 지킨다. (2) 차량 점유 시간은 모델 근사라 NPC 가 앞차 때문에 서는 등 계획과 달라지면 겹칠 수 있다(live 로 확인). (3) 신호는 에피소드 동안 고정이라 신호가 바뀌는 순간(보행 → 정지, 점멸)은 만들지 않는다. 보행자 신호 위반(적색 보행자 신호에서 건너기) 시나리오/라벨은 없다.

**정상 주행 오탐 방지(실측 normal 20개):** `stoppability.stop_margin_m`(1 m) — 적색 접근로의 비위반 차량은 제동 한계 속도로 서면 정지선을 살짝 넘으므로 정지선 앞 여유를 둔다. `live.violations.speed_ignore_first_s`(0.5 s) — 출발 직후 목표 속도보다 0.2 km/h 튀는 transient 는 과속으로 보지 않는다.

## 차량 간 충돌/도로 이탈 방지 (실측 기반)

NPC 를 늘리면서 실측으로 확인한 문제와 대책. 서버가 기록하는 `collisions` 는 차량끼리 겹쳐도 비어 있었으므로 **외곽 상자(OBB) 겹침을 궤적에서 직접 계산**해 확인했다.
- **같은 차로 추돌(`following`):** 정지 간격(3 m)만 보고 spawn 하면 빠른 뒤차가 느린 앞차/적신호 대기열에 붙는다(normal 20개 중 3개). 같은 진입 링크(상류 포함)의 뒤차는 앞차 속도까지 줄일 수 있는 속도(`decel_mps2`), 적신호 대기열이면 앞차들이 서는 길이만큼 짧아진 정지 거리로 제한한다. 신호위반/과속/적색 우회전 차량은 속도를 낮출 수 없으므로 같은 차로 맨 앞 차량에서만 고른다. 검증기가 같은 규칙을 다시 계산한다.
- **교차로 안 경로 교차(`junction_conflicts`):** 좌회전 대 반대편 직진, 우회전 대 직진 등이 같은 시각에 같은 공간을 지나면 겹친다(20개 중 10개, 최대 1.66 m). 계획 단계에서 일정 속도 모델로 시뮬레이션해 겹치면 늦게 도착하는 비위반 차량을 감속(최저 5 kph)하고, 그래도 안 되면 제거한다(평균 차량 수 약 10 → 8.9대). 위반 차량의 계획된 행동은 건드리지 않는다. **한계:** 실제 NPC 는 서로를 보고 급제동하는 등 일정 속도 모델과 달라서, live 에서도 교차로 안 겹침(대부분 0.1~0.5 m, 최대 1.4 m)이 일부 남는다. 서버 기록 충돌은 0건.
- **도로(잔디) 이탈:** (1) 경로가 끝난 NPC 가 제멋대로 돌아다니다 도로 밖으로 나가거나 U턴해 교차로로 돌아온다 → 마지막 링크 끝 `live.vehicle_retire_before_end_m`(10 m) 전에 차량을 제거한다. (2) 고속 회전은 차로를 벗어난다 → 과속/신호위반 차량은 직진만. 적용 후 live 241대 중 도로 이탈 0대(이전 704대 중 14대).
- **서버 actor id 중복:** 서버가 SUCCESS 로 답하면서 이미 있는 차량의 id 를 돌려주는 경우(normal seed 6) 경로/기록이 섞이므로 spawn 실패로 처리한다(`spawn_error: duplicate_actor_id`).
- **불법/합법 주차:** 주행 가능 영역이 허용하는 만큼 오른쪽 가장자리로 붙인다(`parking.lateral_offsets_m`, 최대 3.0 m). 어떤 이동 차량 경로와도 `min_route_clearance_m` 이상 떨어져야 하고(검증기 포함) 그 차로에는 이동 차량이 지나가지 않는다.
- **차량 모델 풀:** MORAI 기본 모델(DEFAULT_SEDAN/SUV/WAGON/MPV)은 제외했다.

## 대기 보행자 시나리오 `pedestrian_waiting`

횡단하려고 횡단보도 앞(연석 쪽)에 *서 있다가* 건너기 시작하는 보행자(`kind="waiting"`). 사용자 지적: 멈춰 있는 보행자는 "건너려는 느낌 + 횡단보도 앞"이어야 한다.
- **위치:** 횡단보도 줄무늬 한쪽 끝(횡단 시작점)에서 횡단 반대 방향으로 가서 *주행가능 영역 경계를 벗어난 뒤* `curb_margin_m`(0.4 m) 더 나간 점. 도로 위가 아니고(검증), 줄무늬에서 `max_dist_to_crosswalk_m`(5 m) 이내, 차량/다른 보행자와 간격 유지. 경로 = 대기 위치 → 횡단 시작점 → 횡단 끝 → (+3 m 연장) → 제거.
- **타이밍:** 등장 후 `wait_s` 동안 제자리(MORAI 에는 속도 0 / `start_action=False` 로 spawn, 걷기 명령은 대기가 끝난 뒤), 그 뒤 걷는다. kinematic 이동도 대기 중에는 하지 않는다.
  - `independent`: 대기 3~8 s 랜덤 (`pedestrians.waiting.wait_s`). 별도 난수열이라 다른 유형의 계획은 달라지지 않는다.
  - `vehicle_conflict` (`no_yield_to_waiting_pedestrian`): 녹색 접근로 차량의 경로가 지나가는 횡단보도에 보행자를 세우고, 차량이 횡단보도를 **완전히 벗어난 뒤**(+`post_clear_s` 1.5 s, 좌/우회전은 +`turn_extra_s` 2.5 s — 실측상 회전 차량이 ~2 s 늦게 도착) 건너기 시작한다. 보행자는 차량이 닿기 3 s 전(`pre_visible_s`)에 이미 서 있다. 즉 *차량이 서지 않고 지나가는 동안 보행자가 계속 기다림*.
  - **우회전 차량은 회전 후 나오는(진출) 횡단보도**에 대기 보행자를 둔다(`right_turn_prefer_exit_crosswalk`, 불가능하면 가장 빨리 지나는 횡단보도로 대체). 이 설정 전에는 우회전 차량의 대기 보행자가 전부 진입 쪽 횡단보도였다. 예: seed 3(veh_03 E→N ↔ N 횡단보도 ped_01, veh_02 W→S ↔ S 횡단보도 ped_02), seed 6(veh_04 E→N ↔ N 횡단보도 ped_02).
  - **MORAI spawn 거부:** 다른 보행자가 2.1 m 안에 있거나(seed 4) 차량이 지나가는 중이면(seed 11) `spawn_pedestrian` 이 'Unknown error' 로 실패한다. 대기 보행자 간격을 4 m(`waiting.min_separation_m`)로 넓히고, 거부되면 `ped_spawn_retry_s`(3 s) 동안 0.3 s 간격으로 재시도한다(리포트 `spawn_attempts`, `spawn_delayed_s`).
  - **타이밍 한계:** NPC 가 앞차 때문에 서면 계획 도착 시각이 밀린다(seed 11 veh_01: 4 s 정지) → 보행자가 먼저 건너기 시작해 `reproduced=X`, 대신 `ped_yield_violation` 이 관측된다. 계획 시각은 NPC 간 상호작용을 모델링하지 않은 근사다.
- **라벨 `ped_waiting_not_yielded`:** 차량 외곽(OBB)이 그 횡단보도 줄무늬에 겹치는 순간(차량 ≥5 km/h), 횡단보도 `waiting_zone_m`(4 m, **설정 가정**) 이내 대기 위치에서 `waiting_max_move_m`(0.5 m) 이상 벗어나지 않은 대기 보행자가 있으면 위반. '서 있음'은 속도 readback 이 아니라 위치 변위로 본다. 카메라 판정 가능 여부는 차량·보행자가 동시에 보이는 카메라만 `judgeable_cameras` 로 센다.
- **실측(MORAI, seed 1~5):** 보행자 15명 전원 대기 위치에서 `wait_s` 동안 정지 후 걷기 시작·도착·제거, 계획한 `no_yield_to_waiting_pedestrian` 차량 6/6 라벨 재현(seed 1 + batch 2~5, 충돌 0). 대기 보행자가 서 있는 동안 다른(지정 안 된) 차량이 지나가도 같은 라벨이 붙어 `unplanned_events` 로 나온다 — 관측 기준으론 올바른 위반이다.
- 한계: 대기 위치의 연석 단차 때문에 z 낙차가 0.2~0.3 m 로 나온다(`ped_buried_drop_waiting_m` 0.45 로 보정, 눈으로 확인 필요). 인도 지형은 MGeo 에 없어 '연석 바깥 0.4 m' 가 실제 인도 위인지는 영상 확인이 필요하다. 대기 보행자 수와 차량 충돌형은 `scenarios.pedestrian_waiting`.

## Ego 정지 제어 (`live.ego.hold`)

CCTV 카메라가 Ego 에 붙어 있어 Ego 가 움직이면 화면이 흔들린다. 시나리오 시작 시(신호·NPC 생성 전) 순서대로 적용한다(전부 AIMDrive 클라이언트의 기존 메서드):
`set_ego_control_mode_auto`(AUTO 모드로 바꾸고 실제 모드 확인) → `reset_ego_motion`(cruise 끄기 + steer 0 / speed 0 / **brake 1.0** / throttle 0 + 속도 0) → 기어 **P**(`GEAR_MODE_P`).
실행 중에는 `refresh_s`(1 s)마다 정지 명령을 다시 보내고, Ego 가 `drift_tol_m`(0.5 m) 이상 밀리면 고정 위치로 되돌린다. 리포트 `ego_hold`: 단계별 성공 여부, 최대 이동량/속도, 복귀 횟수, `held`.
`batch` 의 `summary.json` 은 유형별 `ego_not_held` 로 Ego 가 안 잡힌 에피소드 수를 센다. 정지 제어를 끄려면 `hold.enabled: false`. 주의: AUTO 모드 + 기어 P 이므로 이후 MORAI 에서 키보드로 Ego 를 몰려면 모드를 바꿔야 한다.

## 카메라 가시성 라벨 (`camera_rig.py`)

Ego(고정) 에 붙은 CCTV 5대(센서셋 `scenario_generation/config/sensor_set_vi2_ports.json`, 카메라 k 의 UDP 포트 = 9090+k)의 월드 pose 를 계산해
이벤트마다 *어느 카메라에 보이는지* 와 전역 차량 ID 를 리포트에 기록한다. 카메라 2~5 = 학습/판정용(primary), 1 = 보조(궤적 연결·횡단보도 대기 구역 확인).
- 이벤트 필드: `global_id`(= 계획의 vehicle_id, 카메라 간 같은 차량의 정답 ID), `cameras`(이벤트 시각에 보이는 카메라), `cameras_primary`,
  `cameras_window`(이벤트 -2 s~+1 s 사이 한 번이라도 보인 카메라), `judgeable_cameras`(보행자 양보는 차량·보행자가 *동시에* 보이는 카메라, 그 외는 차량이 보이는 카메라; primary 우선),
  `vehicle_px`(차량 중심 픽셀·깊이·차폭 픽셀), `y_ambiguous`.
- 리포트 `cameras.tracks[<id>]`: 객체(차량/보행자/주정차)별 카메라 가시 구간 `intervals{카메라:[[t0,t1]..]}`, 처음 보인 순서 `first_seen_order`(우회전 등의 카메라 간 인계 순서), `primary_coverage`.
- 규약(`live.ego.camera_rig`): 카메라 yaw = Ego yaw + yaw_sign*카메라 yaw (**yaw_sign=+1**, 카메라 3 화면에서 30 km/h 표지 위치로 확정), pitch 양수 = 아래,
  카메라 2/3/4/5 가 보는 접근로 = S/E/W/N. Y 축 부호도 확정(+Y = Ego 좌측; 카메라 4 화면의 W 횡단보도 위치로 확인). `y_sign_confirmed: false` 로 두면 반대 부호에서 결과가 달라지는 이벤트를 `y_ambiguous` 로 표시한다.
- 한계: 가림(차량/건물)은 모델링하지 않고, 차량/보행자 *중심점* 이 화면 안인지만 본다. `batch` 의 `summary.json` 은 유형별로 `events_seen_by_primary`, `events_by_judgeable_camera`, `events_y_ambiguous` 를 집계한다.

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
| `intersection_scenario.py` | 시나리오 계획 생성, seed 재현, 독립 검증기, `run_live` |
| `parking_spawner.py` | 주정차 차량 배치 (불법/합법 구역 분류) |
| `batch.py` | 7단계: 반복 실행(초기화/재시도/이어하기/집계) |
| `camera_rig.py` | Ego 고정 CCTV 5대의 월드 pose, 카메라 가시성 라벨 |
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
- 진입 링크가 17.8~20.1 m 라 진입 링크만 쓰면 교차로 전체 약 8대가 상한이었다. 지금은 `spawn.upstream_hops: 1` +
  `upstream_allow_junction_links` 로 인접 교차로 쪽 상류 링크 하나(직진에 가장 가까운 것, `upstream_single_straight`)까지 spawn 에 써서
  약 14대까지 들어간다. 고정 Ego(= 카메라) 근처를 지나는 상류 링크(0670)는 제외한다. 유형별 차량 수는 `scenarios.*.vehicles.count`
  (불법주차만 3~5대: 많으면 주차 가능한 링크가 이동 경로에 막힌다).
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
| 대기 보행자 미양보 `ped_waiting_not_yielded` | 차량 외곽이 횡단보도에 겹칠 때 그 횡단보도 4 m 이내 대기 위치에 서 있는(0.5 m 이상 안 벗어남) 보행자가 있고 차량 ≥5 km/h | `no_yield_to_waiting_pedestrian` / 독립 대기 보행자 (위 `pedestrian_waiting`) |
| 무단횡단 `jaywalking` (주체 = 보행자, `vehicle_id: null`) | 관측 궤적이 **도로(주행가능 영역) 위**이면서 횡단보도 줄무늬에서 1 m(`jaywalk_crosswalk_margin_m`) 넘게 떨어진 채 누적 2 m(`jaywalk_min_on_road_m`) 이상 걸음. 계획 kind 가 아니라 관측으로 판정(횡단보도·대기 보행자 오탐 0, 서 있기만 한 보행자는 제외). 법규상 '횡단보도 부근' 거리 기준은 반영하지 않은 설정 가정 | `jaywalking` 유형의 `jaywalk` 보행자 |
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

## 연속 실행 스크립트 `run_scenarios.sh`

seed 구간(chunk)씩 `batch` 를 반복 실행한다 (Git Bash/WSL: `./run_scenarios.sh`). 기본: 전체 유형, seed 0부터 10개씩 Ctrl+C 까지.
`-s 유형,...` `-f 시작seed` `-n chunk당 seed 수` `-c chunk 개수(0=무한)` `-d 에피소드 초` `-r N(에피소드마다 월드 재시작)` `-t 재시도` `-p 폴더 접두어` `-D(dry-run)`. 자세한 설명은 `./run_scenarios.sh -h`.
- **무작위 N 개:** `./run_scenarios.sh -20` 처럼 숫자만 붙이면 (유형, seed) 를 무작위로 20개 뽑아 한 번에 실행한다(유형은 `-s` 범위에서 균등, seed 는 0~99999, 월드는 한 번만 시작). `-S 정수` 로 추첨을 재현, 뽑힌 목록은 시작할 때 출력된다. 내부적으로 `batch --random N [--pick-seed S]`.
- chunk 폴더 = `outputs/batch_<접두어>_s<시작>-<끝>`, 항상 `--resume` 이라 같은 명령을 다시 실행하면 끝난 에피소드는 건너뛰고 이어간다.
- chunk 하나 = batch 한 번 = 월드 시작 한 번이다(카메라를 다시 달아야 할 수 있음) → 월드 재시작을 줄이려면 `-n` 을 크게 잡는다.
- chunk 가 연속 3번 실패하면 서버 문제로 보고 중단한다(종료 코드 1). python 은 `py`/`python3`/`python` 중 실제로 실행되는 것을 자동으로 찾는다.

## 주의: MORAI 서버 하나에 실행은 한 번에 하나만

같은 `client_key`(`kcity_intersection`)로 두 실행(`live`/`batch`/`run_scenarios.sh`)을 동시에 돌리면 한쪽의 액터 초기화(`destroy_all_actors`)가 다른 쪽 액터를 지운다.
증상: 보행자 `kinematic_set_transform_failures` 급증, `pedestrians_arrived` 0, 샘플 공백. (2026-12-13 실측: 두 실행이 겹친 구간에서만 발생, 혼자 돌리면 0건.) 겹쳐 돌린 결과는 버리고 다시 실행한다.
