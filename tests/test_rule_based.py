"""rule_based 테스트 — MORAI 서버·YOLO 가중치·AIMDrive 없이 실행된다.

합성 장면(tests/_synthetic_scene.py)에서 월드 궤적 → 영상 박스(가짜 검출) → ByteTrack → Homography → 규칙.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from _synthetic_scene import (FPS, IMAGE_SIZE, ROOT, calibration, calibration_points, detections_at,
                              make_pipeline, polyline_path, right_turn_path, signal_log, simulate, straight,
                              synthetic_map, world_to_px)
from rule_based.adapters.morai_signal_provider import SignalState
from rule_based.calibration.homography import CalibrationError, HomographyCalibration
from rule_based.detection.yolo_detector import (Detection, DetectorUnavailable, ReplayDetector, YoloDetector,
                                                build_class_lookup)
from rule_based.rules.base_rule import ViolationCandidate
from rule_based.rules.rule_engine import EventManager
from rule_based.tracking.tracker import ByteTracker


def _types(pipe):
    return sorted(e["violation_type"] for e in pipe.events)


# =========================================================================== 1. tracking
def _box(cx, cy, w=50, h=35):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_bytetrack_keeps_ids_through_occlusion_and_low_scores():
    trk = ByteTracker(frame_rate=30, track_buffer=30)
    ids = {"a": set(), "b": set()}
    for f in range(90):
        dets = []
        # a: 오른쪽으로 이동, 30~39 프레임 동안 완전히 가려짐(검출 없음)
        if not 30 <= f < 40:
            dets.append(Detection(_box(100 + 4 * f, 200), 0.9, "vehicle", "a"))
        # b: 왼쪽으로 이동, 50~64 프레임은 저신뢰(0.3) 검출만 — ByteTrack 2단계 연관으로 유지돼야 한다
        dets.append(Detection(_box(700 - 4 * f, 400), 0.3 if 50 <= f < 65 else 0.85, "vehicle", "b"))
        for t in trk.update(dets):
            ids[t.last_detection.source_class].add(t.track_id)
    assert len(ids["a"]) == 1 and len(ids["b"]) == 1
    assert ids["a"] != ids["b"]


def test_bytetrack_low_score_only_does_not_create_tracks():
    trk = ByteTracker()
    for _ in range(10):
        assert trk.update([Detection(_box(300, 300), 0.3, "vehicle")]) == []


def test_bytetrack_is_class_aware():
    trk = ByteTracker()
    out = None
    for f in range(20):
        # 보행자 박스가 차량 박스와 거의 겹쳐 있어도 다른 클래스끼리는 연관하지 않는다
        out = trk.update([Detection(_box(300 + f, 300), 0.9, "vehicle"),
                          Detection(_box(302 + f, 301, 48, 34), 0.9, "pedestrian")])
    assert sorted(t.class_name for t in out) == ["pedestrian", "vehicle"]
    assert len({t.track_id for t in out}) == 2


def test_track_removed_after_buffer():
    trk = ByteTracker(frame_rate=30, track_buffer=10)
    for f in range(5):
        trk.update([Detection(_box(100 + f, 100), 0.9, "vehicle")])
    removed = []
    for _ in range(15):
        trk.update([])
        removed += trk.removed_ids
    assert removed == [1]


# =========================================================================== 2. calibration
def test_homography_fit_recovers_world_coordinates():
    cal = calibration()
    assert cal.rmse_m < 1e-6
    pts = np.array([[0, -30], [3, 0], [-8, 20], [30, 45]], float)
    px = np.array([world_to_px(p) for p in pts])
    assert np.allclose(cal.image_to_world(px), pts, atol=1e-6)
    assert np.allclose(cal.world_to_image(pts), px, atol=1e-4)
    rep = cal.report()
    assert rep["n_points"] == 7 and rep["max_error_m"] < 1e-6


def test_homography_validation_rejects_bad_input():
    ip, wp = calibration_points()
    with pytest.raises(CalibrationError):
        HomographyCalibration.fit(ip[:3], wp[:3])                          # 4개 미만
    with pytest.raises(CalibrationError):
        HomographyCalibration.fit(ip, wp[:-1])                             # 개수 불일치
    line_w = [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]
    line_i = [world_to_px(p).tolist() for p in line_w]
    with pytest.raises(CalibrationError):
        HomographyCalibration.fit(line_i, line_w)                          # 공선
    bad = [list(p) for p in wp]
    bad[2] = [bad[2][0] + 3.0, bad[2][1]]                                  # 한 점을 3 m 틀리게 입력
    with pytest.raises(CalibrationError, match="보정 오차"):
        HomographyCalibration.fit(ip, bad)


def test_missing_calibration_is_not_invented():
    cal, warns = HomographyCalibration.from_config({"image_points": [], "world_points": []})
    assert cal is None and warns


def test_point_beyond_horizon_is_nan():
    cal = calibration()
    # H_W2I 의 w = 1 + 0.002 y → y < -500 은 수평선 반대편. 그 쪽 영상점은 지면 좌표가 없다.
    from rule_based.calibration.homography import apply_homography
    from _synthetic_scene import H_W2I
    px, w = apply_homography(H_W2I, np.array([[0.0, -600.0]]))
    assert w[0] < 0
    assert np.isnan(cal.image_to_world(px)).all()


# =========================================================================== 3. speed / heading
def test_speed_and_heading_from_tracking():
    pipe = make_pipeline()
    objs = [{"cls": "vehicle", "path": straight([-30, 30], 0.0, 12.0)}]      # 동쪽으로 12 m/s = 43.2 km/h
    simulate(pipe, objs, 3.0)
    tr = pipe.track_manager.all_tracks()
    assert len(tr) == 1
    tr = tr[0]
    assert tr.speed_kph == pytest.approx(43.2, abs=0.3)
    assert tr.heading == pytest.approx(0.0, abs=1.0)
    assert tr.distance_m == pytest.approx(12.0 * (3.0 - 1 / FPS), rel=0.02)
    d = tr.to_dict()
    for k in ("track_id", "class_name", "bbox", "centroid", "timestamp", "trajectory", "world_position",
              "speed_kph", "heading"):
        assert k in d


def test_speed_noise_robustness_with_pixel_noise():
    pipe = make_pipeline()
    objs = [{"cls": "vehicle", "path": straight([-30, 30], 0.0, 8.0), "px_noise": 1.0}]
    simulate(pipe, objs, 3.0, seed=1)
    assert pipe.track_manager.all_tracks()[0].speed_kph == pytest.approx(28.8, abs=3.0)


def _tm_feed(tm, boxes, fps=5.0):
    """boxes: 프레임별 bbox (트랙 1개). TrackManager 에 직접 넣고 속도 이력을 돌려준다."""
    from types import SimpleNamespace
    out = []
    for i, b in enumerate(boxes):
        st = SimpleNamespace(track_id=1, class_name="vehicle", bbox=np.asarray(b, float), score=0.9,
                             last_detection=SimpleNamespace(bbox=np.asarray(b, float)))
        tm.update([st], i, i / fps)
        out.append(tm.tracks[1].speed_kph)
    return out


def test_bbox_merge_jump_does_not_make_stationary_vehicle_speed():
    # 정지 차량 박스가 뒤차와 합쳐져 높이 35 -> 90 px 로 커지고 하단(지면점)이 아래로 튐 (실측 cam4 오검출 재현)
    from rule_based.tracking.track_manager import TrackManager
    u, v = world_to_px([0.0, -10.0])
    small = [u - 25, v - 35, u + 25, v]
    big = [u - 30, v - 35, u + 30, v + 55]
    tm = TrackManager(calibration(), speed_window_s=1.0, speed_min_samples=4, speed_min_span_s=0.5)
    sp = _tm_feed(tm, [small] * 10 + [big] * 10)
    assert tm.tracks[1].n_jumps == 1
    assert max(x for x in sp if x is not None) < 3.0          # 불연속 이후 구간만 써서 정지 유지
    # 끄면 같은 입력이 수십 km/h 로 나온다 (기존 동작)
    tm_off = TrackManager(calibration(), speed_window_s=1.0, speed_min_samples=4, speed_min_span_s=0.5,
                          size_jump_ratio=None, max_step_speed_kph=None)
    assert max(x for x in _tm_feed(tm_off, [small] * 10 + [big] * 10) if x is not None) > 20.0


def test_smooth_approach_is_not_a_jump():
    # 다가오는 차량: 박스가 프레임마다 10 % 씩 커지며 이동 — 불연속으로 보지 않는다
    from rule_based.tracking.track_manager import TrackManager
    tm = TrackManager(calibration(), speed_window_s=1.0, speed_min_samples=4, speed_min_span_s=0.5)
    boxes = []
    for i in range(15):
        u, v = world_to_px([0.0, -20.0 + 1.6 * i])             # 1.6 m / 0.2 s = 28.8 km/h
        w, h = 30 * 1.1 ** i, 21 * 1.1 ** i
        boxes.append([u - w / 2, v - h, u + w / 2, v])
    sp = _tm_feed(tm, boxes)
    assert tm.tracks[1].n_jumps == 0 and sp[-1] == pytest.approx(28.8, abs=2.0)


def test_without_calibration_only_detection_and_tracking():
    pipe = make_pipeline(calibrated=False)
    assert pipe.engine.rules == []
    assert set(pipe.engine.disabled) == {"red_light", "speeding", "jaywalking", "right_turn"}
    assert any("보정" in w for w in pipe.warnings)
    simulate(pipe, [{"cls": "vehicle", "path": straight([0, -30], 90, 15.0)}], 3.0)
    tr = pipe.track_manager.all_tracks()[0]
    assert tr.speed_kph is None and tr.world_position is None
    assert tr.speed_px_s and tr.speed_px_s > 100 and tr.image_heading == pytest.approx(-90, abs=10)  # 영상 위쪽 (원근으로 소실점 쪽으로 약간 기욺)
    assert pipe.events == []


# =========================================================================== 4. stop line / signals
def test_stop_line_crossing_time_and_maneuver(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 16))
    simulate(pipe, [{"cls": "vehicle", "path": straight([0, -30], 90, 10.0)}], 6.0)
    cr = pipe.engine.stop_line.crossings
    assert len(cr) == 1
    # 앞부분 = 지면점 + 2 m → 지면점 y = -2 에서 통과 → t = 28 m / 10 m/s
    assert cr[0].arm == "S" and cr[0].t_cross == pytest.approx(2.8, abs=1 / FPS)
    assert cr[0].maneuver == "straight"


def test_signal_phase_decoding_does_not_guess():
    s = lambda c: SignalState("S", "TL", c, 0.0, "signal_log")
    assert [s(1).phase(m) for m in ("straight", "left", "right")] == ["red"] * 3
    assert s(16).phase("straight") == "green"
    assert s(16).phase("left") == "unknown"                 # 좌회전 화살표 꺼짐 ≠ 적색 비트 (비보호일 수 있음) → 추정 안 함
    assert s(1 | 16).phase("left") == "red"
    assert s(48).phase("left") == "green" and s(48).phase("straight") == "green"
    assert s(1 | 4).phase("straight") == "unknown"          # 확인되지 않은 비트(4) → 추정하지 않음
    assert s(0).phase("straight") == "unknown"


def test_signal_log_expires_after_max_age(tmp_path):
    p = tmp_path / "log.json"
    p.write_text(json.dumps({"entries": [{"t": 1.0, "traffic_light_id": "TL_S", "color": 1}]}))
    from rule_based.adapters.morai_signal_provider import SignalLogProvider
    prov = SignalLogProvider(p, {"S": ["TL_S"]}, max_age_s=1.0)
    assert prov.state("S", 0.5) is None                     # 관측 전
    assert prov.state("S", 1.5).raw_color == 1
    assert prov.state("S", 2.5) is None                     # 오래된 관측 → 모름


# =========================================================================== 5. red light
def test_red_light_violation_on_observed_red(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [{"cls": "vehicle", "path": straight([0, -30], 90, 7.0)}], 9.0)   # 25.2 km/h (속도위반 아님)
    assert _types(pipe) == ["red_light"]
    e = pipe.events[0]
    assert e["signal"]["raw_color"] == 1 and e["signal"]["source"] == "signal_log"
    assert e["evidence"]["maneuver"] == "straight" and e["timestamp_s"] == pytest.approx(4.0, abs=1 / FPS)
    for k in ("track_id", "violation_type", "timestamp_s", "position_world", "speed_kph", "signal", "evidence"):
        assert e[k] is not None


def test_no_red_light_on_green_or_unknown_signal(tmp_path):
    for sig in (signal_log(tmp_path, 16), signal_log(tmp_path, 1 | 4)):
        pipe = make_pipeline(sig)
        simulate(pipe, [{"cls": "vehicle", "path": straight([0, -30], 90, 7.0)}], 9.0)
        assert _types(pipe) == []
    pipe = make_pipeline(signal_log(tmp_path, None))        # provider 없음 → 신호 규칙 비활성
    assert "red_light" in pipe.engine.disabled and "right_turn" in pipe.engine.disabled


def test_vehicle_stopping_before_line_is_not_violation(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 1))
    # 지면점 y=-4 (앞부분 y=-2) 에서 멈추고 끝까지 서 있음
    simulate(pipe, [{"cls": "vehicle", "path": polyline_path([[0, -30], [0, 30]], 7.0, stop_at_s=26.0, hold_s=99)}], 8.0)
    assert _types(pipe) == [] and pipe.engine.stop_line.crossings == []


# =========================================================================== 6. right turn on red
def _right(stop=False):
    # 지면점 y=-3.5 (앞부분 y=-1.5) 에서 2 s 정지 후 우회전
    return {"cls": "vehicle", "path": polyline_path(right_turn_path(), 6.0, stop_at_s=26.5 if stop else None,
                                                     hold_s=2.0 if stop else 0.0)}


def test_right_turn_on_red_without_stop_is_separate_violation(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [_right(stop=False)], 12.0)
    assert _types(pipe) == ["right_turn_red_no_stop"]           # red_light 로 중복 기록되지 않는다
    ev = pipe.events[0]["evidence"]
    assert ev["maneuver"] == "right" and ev["longest_stop_s"] < 0.3


def test_right_turn_on_red_after_full_stop_is_legal(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [_right(stop=True)], 14.0)
    assert _types(pipe) == []
    assert pipe.engine.describe()["diagnostics"]["right_turn"]["stopped_before_turn"] == 1


def test_late_wide_right_turn_is_not_straight_red_light(tmp_path):
    # K-City 처럼 정지선 뒤 ~10 m 까지 직진하다 완만하게 오른쪽으로 꺾고, 카메라 트랙은 15 m 근처에서 끝난다.
    # 예전에는 8 m 에서 heading 변화 ≤ 20° 로 직진을 확정해 red_light 로 잡았다.
    path = polyline_path([[0, -30], [0, 9], [0.3, 11], [0.9, 13]], 6.0)
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [{"cls": "vehicle", "path": path}], 9.0)
    assert "red_light" not in _types(pipe)
    cr = pipe.engine.stop_line.crossings
    assert len(cr) == 1 and cr[0].maneuver == "right" and cr[0].chord_deg < 0


def test_straight_track_ending_early_is_still_straight(tmp_path):
    # 정지선 뒤 10 m 에서 화면을 벗어나는 직진 차량: chord_min_m(8 m) 이상 봤으니 마지막 위치로 직진 확정
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [{"cls": "vehicle", "path": polyline_path([[0, -30], [0, 10]], 7.0)}], 9.0)
    assert _types(pipe) == ["red_light"]
    assert pipe.events[0]["evidence"]["maneuver"] == "straight"


def test_right_turn_on_green_is_legal(tmp_path):
    pipe = make_pipeline(signal_log(tmp_path, 16))
    simulate(pipe, [_right(stop=False)], 12.0)
    assert _types(pipe) == []


# =========================================================================== 7. jaywalking
def test_jaywalking_outside_crosswalk(tmp_path):
    pipe = make_pipeline()
    simulate(pipe, [{"cls": "pedestrian", "path": straight([-6, -15], 0.0, 1.4)}], 9.0)   # 진입 차로를 가로지름
    assert _types(pipe) == ["jaywalking"]
    ev = pipe.events[0]["evidence"]
    assert ev["cross_distance_m"] >= 2.0 and ev["avg_speed_mps"] == pytest.approx(1.4, abs=0.2)


def test_crossing_on_crosswalk_is_not_jaywalking():
    pipe = make_pipeline()
    simulate(pipe, [{"cls": "pedestrian", "path": straight([-12, 2.2], 0.0, 1.4)}], 16.0)
    assert _types(pipe) == []


def test_standing_or_walking_along_road_is_not_jaywalking():
    pipe = make_pipeline()
    still = lambda p: (lambda t: np.asarray(p, float))
    objs = [{"cls": "pedestrian", "path": still([-4.5, -15]), "px_noise": 1.0},     # 도로 밖 가장자리에 서 있음
            {"cls": "pedestrian", "path": still([-3.0, -25]), "px_noise": 1.0},     # 도로 가장자리 안에 서 있음
            {"cls": "pedestrian", "path": straight([3.0, -34], 90.0, 1.3)}]         # 차로를 따라 걸음
    simulate(pipe, objs, 10.0, seed=3)
    assert _types(pipe) == []


# =========================================================================== 8. speeding / dedup
def test_speeding_requires_sustained_excess_and_is_recorded_once():
    pipe = make_pipeline()
    simulate(pipe, [{"cls": "vehicle", "path": straight([0, 22], 90, 15.0)}], 2.5)     # 54 km/h, 진출 차로
    assert _types(pipe) == ["speeding"]
    ev = pipe.events[0]
    assert ev["speed_kph"] > 30 and ev["evidence"]["sustained_s"] >= pipe.cfg["rules"]["speeding"]["min_duration_s"]
    assert ev["evidence"]["peak_speed_kph"] == pytest.approx(54.0, abs=1.0)


def test_single_frame_position_glitch_is_not_speeding():
    pipe = make_pipeline()
    objs = [{"cls": "vehicle", "path": straight([0, 22], 90, 7.0), "glitch": {40: [0.0, 1.5]}}]
    simulate(pipe, objs, 4.0)
    assert _types(pipe) == []


def test_event_manager_deduplicates_per_track_and_type():
    em = EventManager()
    c = ViolationCandidate(3, "vehicle", "red_light", 1.0, 30, [0, 0], [1, 1], 20.0, None, {"x": 1}, "red_light")
    assert em.add(c) is not None
    assert em.add(ViolationCandidate(3, "vehicle", "red_light", 1.2, 36, [0, 1], [1, 2], 21.0, None, {}, "red_light")) is None
    assert em.add(ViolationCandidate(3, "vehicle", "speeding", 1.2, 36, [0, 1], [1, 2], 41.0, None, {}, "speeding"))
    assert em.add(ViolationCandidate(4, "vehicle", "red_light", 1.2, 36, [0, 1], [1, 2], 21.0, None, {}, "red_light"))
    assert len(em.events) == 3 and em.duplicates["red_light"] == 1


def test_repeated_detection_produces_one_event_per_violation(tmp_path):
    """적색 위반 + 과속 차량이 여러 프레임 동안 계속 조건을 만족해도 유형별 이벤트는 1건."""
    pipe = make_pipeline(signal_log(tmp_path, 1))
    simulate(pipe, [{"cls": "vehicle", "path": straight([0, -30], 90, 14.0)}], 6.0)
    assert _types(pipe) == ["red_light", "speeding"]
    assert len({(e["track_id"], e["violation_type"]) for e in pipe.events}) == len(pipe.events)


# =========================================================================== 9. detector / sources / map
def test_yolo_detector_requires_existing_weights(tmp_path):
    with pytest.raises(DetectorUnavailable):
        YoloDetector(None, {"vehicle": ["car"]})
    with pytest.raises(DetectorUnavailable):
        YoloDetector(tmp_path / "missing.pt", {"vehicle": ["car"]})


def test_class_map_by_name_and_id():
    names = {0: "person", 1: "bicycle", 2: "car", 5: "bus", 7: "truck"}
    lookup, unmapped = build_class_lookup(names, {"vehicle": ["car", "BUS", 7], "pedestrian": ["person"]})
    assert lookup == {0: "pedestrian", 2: "vehicle", 5: "vehicle", 7: "vehicle"} and unmapped == ["bicycle"]
    with pytest.raises(ValueError):
        build_class_lookup(names, {"vehicle": ["car"], "pedestrian": ["car"]})


def test_map_geometry_from_real_intersection_report():
    from rule_based.calibration.map_geometry import MapGeometry
    rep = json.loads((ROOT / "outputs" / "intersection_report.json").read_text(encoding="utf-8"))
    g = MapGeometry.from_report(rep, 30.0)
    assert set(g.arms) == {a["name"] for a in rep["arms"]} and len(g.arms) == 4
    for a in rep["arms"]:
        arm = g.arms[a["name"]]
        for l in a["entry_links"]:
            assert abs(arm.signed_distance(l["end_xyz"])) < 0.5          # 진입 노드 = 정지선 위 (MGeo dist 0)
            assert arm.signed_distance(l["start_xyz"]) < -10
            mid = (np.asarray(l["start_xyz"][:2]) + np.asarray(l["end_xyz"][:2])) / 2
            assert g.road_contains(mid) and g.speed_zone_contains(mid)
    for c in rep["crosswalks"]:
        for poly in c["polygons"].values():
            assert g.crosswalk_at(np.mean(poly, axis=0)) == c["crosswalk_id"]


# =========================================================================== 10. end-to-end with video files
def test_end_to_end_video_outputs(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from rule_based.pipeline import run
    from rule_based.sources.video_source import VideoSource
    objs = [{"cls": "vehicle", "path": straight([0, -30], 90, 14.0)},
            {"cls": "pedestrian", "path": straight([-6, -15], 0.0, 1.4)}]
    n = int(4.0 * FPS)
    vid = tmp_path / "synthetic.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, IMAGE_SIZE)
    frames = []
    for i in range(n):
        dets = detections_at(objs, i / FPS, i)
        img = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 60, np.uint8)
        for d in dets:
            x1, y1, x2, y2 = map(int, d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), -1)
        w.write(img)
        frames.append({"frame_index": i, "detections": [d.to_dict() for d in dets]})
    w.release()
    det_path = tmp_path / "dets.json"
    det_path.write_text(json.dumps({"frames": frames}))

    pipe = make_pipeline(signal_log(tmp_path, 1))
    pipe.detector = ReplayDetector.from_file(det_path)
    src = VideoSource(str(vid))
    out = tmp_path / "out"
    summary = run(pipe, src, out, progress_every=0)
    src.close()
    assert summary["frames"] == n
    for f in ("tracking.mp4", "violations.mp4", "events.json", "tracks.jsonl", "summary.json"):
        assert (out / f).is_file() and (out / f).stat().st_size > 0, f
    events = json.loads((out / "events.json").read_text(encoding="utf-8"))["events"]
    assert sorted(e["violation_type"] for e in events) == ["jaywalking", "red_light", "speeding"]
    rows = [json.loads(l) for l in (out / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == n and rows[60]["tracks"] and rows[60]["tracks"][0]["world_position"] is not None
    cap = cv2.VideoCapture(str(out / "violations.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
    cap.release()
    # 저장된 tracks.jsonl 은 그대로 검출 재생 입력이 된다 (YOLO 없이 규칙만 다시 돌리기)
    re = ReplayDetector.from_file(out / "tracks.jsonl")
    assert len(re.frames) == n and len(re.detect(None, 60)) == len(frames[60]["detections"])


def test_cli_without_calibration_runs_detection_and_tracking(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from rule_based.main import main
    vid = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 240))
    frames = []
    for i in range(30):
        w.write(np.zeros((240, 320, 3), np.uint8))
        frames.append({"frame_index": i, "detections": [{"bbox": [10 + 3 * i, 100, 50 + 3 * i, 130],
                                                         "score": 0.9, "class_name": "vehicle"}]})
    w.release()
    (tmp_path / "d.json").write_text(json.dumps({"frames": frames}))
    rc = main(["--source", str(vid), "--detections", str(tmp_path / "d.json"), "--out", str(tmp_path / "o")])
    assert rc == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert s["calibration"] is None and s["rules"]["active"] == []
    assert s["map"]["source"] in ("mgeo", "intersection_report")
    assert s["n_tracks"]["vehicle"] == 1 and s["violation_counts"] == {}
    assert (tmp_path / "o" / "tracking.mp4").is_file()


def test_cli_reports_missing_weights(tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    from rule_based.main import main
    vid = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    assert main(["--source", str(vid), "--weights", str(tmp_path / "nope.pt")]) == 2
    assert "가중치" in capsys.readouterr().err
