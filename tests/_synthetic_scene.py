"""rule_based 테스트용 합성 장면 — MORAI/YOLO 없이 '영상 검출 → 추적 → 좌표 변환 → 규칙' 전 구간을 돌린다.

world(ENU, m) → image(px) 를 알려진 Homography 로 만들고, 객체의 *월드 궤적*을 영상 박스(하단 중앙 = 지면점)로 바꿔
가짜 Detection 으로 넣는다. 규칙은 이 박스에서 Homography 로 복원한 좌표만 본다.

합성 교차로 (진입 방향 북쪽 +Y):
  접근로 S: 진입 차로 (0,-35)→(0,0) 폭 7 m, 정지선 y=0 (x ∈ [-3.5, 3.5]), 신호등 TL_S
  횡단보도 CW_S: x ∈ [-10, 10], y ∈ [0.5, 4]
  교차로: x ∈ [-10, 10], y ∈ [0, 24]
  진출: 북 (0,24)→(0,60), 동 (10,10)→(45,10), 서 (-10,14)→(-45,14)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rule_based.adapters.morai_signal_provider import NoSignalProvider, SignalLogProvider  # noqa: E402
from rule_based.calibration.homography import HomographyCalibration, apply_homography  # noqa: E402
from rule_based.calibration.map_geometry import ArmGeometry, LaneGeometry, MapGeometry  # noqa: E402
from rule_based.detection.yolo_detector import Detection  # noqa: E402
from rule_based.pipeline import RuleBasedPipeline, load_config  # noqa: E402
from rule_based.sources.frame_source import Frame  # noqa: E402

H_W2I = np.array([[10.0, 0.0, 640.0], [0.0, -10.0, 600.0], [0.0, 0.002, 1.0]])
IMAGE_SIZE = (1280, 1000)
FPS = 30.0
CAL_WORLD = [[-20, -25], [20, -25], [25, 10], [-25, 10], [0, 40], [15, 30], [-15, 30]]
VEH_PX = (50, 35)
PED_PX = (14, 36)


def world_to_px(p):
    return apply_homography(H_W2I, np.asarray(p, float)[None])[0][0]


def calibration_points():
    img = apply_homography(H_W2I, np.asarray(CAL_WORLD, float))[0]
    return img.tolist(), CAL_WORLD


def calibration() -> HomographyCalibration:
    ip, wp = calibration_points()
    return HomographyCalibration.fit(ip, wp)


def synthetic_map(speed_limit=30.0) -> MapGeometry:
    arm = ArmGeometry("S", [[-3.5, 0.0], [0.0, 0.0], [3.5, 0.0]], 90.0, ["TL_S"], "CW_S", ["L_IN"], ["L_N", "L_E", "L_W"],
                      "STOP_S")
    lanes = [LaneGeometry("L_IN", "entry", [[0, -35], [0, 0]], 7.0),
             LaneGeometry("L_N", "exit", [[0, 24], [0, 60]], 7.0),
             LaneGeometry("L_E", "exit", [[10, 10], [45, 10]], 7.0),
             LaneGeometry("L_W", "exit", [[-10, 14], [-45, 14]], 7.0)]
    cw = {"CW_S": [[[-10, 0.5], [10, 0.5], [10, 4.0], [-10, 4.0]]]}
    junction = [[-10, 0], [10, 0], [10, 24], [-10, 24]]
    return MapGeometry({"S": arm}, cw, lanes, junction, speed_limit, "synthetic")


def signal_log(tmp_path, color: int | None, arm_signals=None):
    """color=None → 신호 provider 없음. 아니면 0~60 s 동안 0.2 s 마다 같은 색을 관측한 로그."""
    arm_signals = arm_signals or {"S": ["TL_S"]}
    if color is None:
        return NoSignalProvider(arm_signals)
    p = Path(tmp_path) / f"signal_{color}.json"
    p.write_text(json.dumps({"entries": [{"t": round(i * 0.2, 3), "traffic_light_id": "TL_S", "color": color}
                                         for i in range(300)]}), encoding="utf-8")
    return SignalLogProvider(p, arm_signals, max_age_s=1.0)


# --------------------------------------------------------------------------- motion
def straight(start, heading_deg, speed_mps, t0=0.0, t1=1e9):
    s, h = np.asarray(start, float), math.radians(heading_deg)
    d = np.array([math.cos(h), math.sin(h)])
    return lambda t: (s + d * speed_mps * (t - t0)) if t0 <= t <= t1 else None


def polyline_path(points, speed_mps, stop_at_s=None, hold_s=0.0, t0=0.0):
    """폴리라인을 일정 속도로 따라감. stop_at_s(m) 에서 hold_s 동안 정지."""
    P = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]

    def s_of(t):
        dt = t - t0
        if dt < 0:
            return None
        s = dt * speed_mps
        if stop_at_s is not None and s > stop_at_s:
            t_stop = stop_at_s / speed_mps
            s = stop_at_s if dt <= t_stop + hold_s else stop_at_s + (dt - t_stop - hold_s) * speed_mps
        return s if s <= cum[-1] else None

    def f(t):
        s = s_of(t)
        if s is None:
            return None
        i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
        return P[i] + (P[i + 1] - P[i]) * ((s - cum[i]) / max(seg[i], 1e-12))
    return f


def right_turn_path(radius=8.0):
    """북쪽으로 (0,-30)→(0,2), 중심 (r,2) 시계방향 1/4 원, 동쪽으로 (r, 2+r)→(45, 2+r)."""
    pts = [[0.0, -30.0], [0.0, 2.0]]
    for th in np.linspace(math.pi, math.pi / 2, 30)[1:]:
        pts.append([radius + radius * math.cos(th), 2.0 + radius * math.sin(th)])
    pts.append([45.0, 2.0 + radius])
    return pts


# --------------------------------------------------------------------------- run
def make_pipeline(signals=None, calibrated=True, map_geom="default", cfg_patch=None):
    cfg = load_config()
    # 합성 장면은 지면점(bbox 하단 중앙)이 차량 중심 쪽이라 앞부분 = 지면점 + 2 m 로 가정한다.
    # 실제 카메라용 기본값(rule_based.yaml stop_line.front_offset_m)과 분리해 테스트 기대값을 고정한다.
    cfg.setdefault("stop_line", {})["front_offset_m"] = 2.0
    for k, v in (cfg_patch or {}).items():
        cfg.setdefault(k, {}).update(v)
    m = synthetic_map() if map_geom == "default" else map_geom
    return RuleBasedPipeline(cfg, None, FPS, calibration() if calibrated else None, m,
                             signals or NoSignalProvider({"S": ["TL_S"]}))


def detections_at(objects, t, frame_index, rng=None):
    dets = []
    for o in objects:
        if frame_index in o.get("missing_frames", ()):
            continue
        p = o["path"](t)
        if p is None:
            continue
        if o.get("glitch") and frame_index in o["glitch"]:
            p = np.asarray(p) + np.asarray(o["glitch"][frame_index])
        u, v = world_to_px(p)
        w, h = VEH_PX if o["cls"] == "vehicle" else PED_PX
        if rng is not None and o.get("px_noise"):
            u, v = u + rng.normal(0, o["px_noise"]), v + rng.normal(0, o["px_noise"])
        score = o.get("score", 0.9)
        score = score(frame_index) if callable(score) else score
        dets.append(Detection([u - w / 2, v - h, u + w / 2, v], score, o["cls"]))
    return dets


def simulate(pipe: RuleBasedPipeline, objects, duration_s, seed=0):
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * FPS))
    for i in range(n):
        t = i / FPS
        pipe.process(Frame(i, t, None), detections_at(objects, t, i, rng))
    pipe.finish()
    return pipe
