"""rule_based 위반 판정 채점: 시나리오 정답(live_*.json) ↔ 카메라 녹화로 돌린 rule_based 판정.

한 에피소드 = 녹화 시작 → 시나리오 실행(live) → 녹화 종료 → 카메라마다 녹화 재생으로 rule_based → 정답과 비교.
MORAI NPC 는 같은 계획(seed)이어도 매번 다르게 움직이므로, 정답은 *그 실행의* live 기록을 쓴다.

    python -m evaluation.rule_eval episode --scenario jaywalking --seed 56591
    python -m evaluation.rule_eval batch --random 20 [--scenarios a,b] [--pick-seed 7] --name r20
    python -m evaluation.rule_eval batch --jobs-from outputs/batch_x/manifest.jsonl --name again
    python -m evaluation.rule_eval score outputs/eval/r20        # 녹화는 그대로 두고 재생+채점만 다시 (룰/설정 바꾼 뒤)

출력: outputs/eval/<name>/<유형>_seed<seed>/
  rec/          카메라 녹화 (evaluation.morai_cam_recorder)
  gt.json       그 실행의 live 기록 (정답)
  calib/        카메라별 보정점(cam<k>.yaml) + 확인용 겹침 그림(cam<k>_overlay.jpg)
  rb/cam<k>/    rule_based 출력 (events.json, summary.json, tracks.jsonl)
  score.json    채점 결과
outputs/eval/<name>/summary.json, summary.md : 전체 집계표

채점 규칙 (설정 가정 — 아래 기본값은 --window-pre/--window-post/--gate-* 로 바꾼다)
  * 비교 대상 위반 종류: rule_based 에 룰이 있는 것 (red_light, speeding, jaywalking, right_turn_red_no_stop).
    그 밖의 정답 종류(보행자 양보 등)는 '룰 없음' 으로 따로 센다.
  * 맞힘(TP): 정답 이벤트와 같은 종류의 rule_based 판정이, 정답 대상이 *보이는* 카메라(cameras)에서,
    정답 시각 −pre ~ +post 초 안에 나왔고, 판정 위치가 같은 시각 정답 대상 위치에서 gate m 이내.
    (같은 정답을 여러 카메라/여러 번 잡아도 맞힘 1개, 중복 판정은 잘못 잡음으로 세지 않는다)
  * 놓침(FN): 맞힘이 없고, 정답 대상이 판정 가능한 카메라(judgeable_cameras)가 녹화 카메라 안에 있음.
    판정 가능한 카메라가 없으면 '화면 밖' 으로 따로 센다.
  * 잘못 잡음(FP): 어느 정답과도 짝지어지지 않은 rule_based 판정.
  * 시각 맞추기: 녹화 t0_wall_s 와 live t0_wall_s (둘 다 이 PC 시계).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED = ("red_light", "speeding", "jaywalking", "right_turn_red_no_stop")
SCENARIOS = ("normal", "signal_violation", "speeding", "pedestrian_yield_violation", "jaywalking",
             "right_turn_violation", "illegal_parking", "pedestrian_waiting", "compound")
DEFAULTS = {"window_pre_s": 2.0, "window_post_s": 10.0, "gate_vehicle_m": 5.0, "gate_pedestrian_m": 3.0}


# ---------------------------------------------------------------------------------------------------- 보정
def _scenario_cfg():
    from rule_based.adapters.scenario_context import load_scenario_config
    return load_scenario_config(None)


def _area(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2


def make_calibration(cam: int, out_dir: Path, frame_path: Path | None = None) -> Path:
    """카메라 투영식(scenario_generation.camera_rig: 센서셋 pos/rot/FOV + 고정 Ego pose)으로 보정점을 만든다.

    화면 아래쪽에 흩어진 픽셀을 지면(횡단보도 평균 높이) 평면으로 역투영 → (픽셀, 지도 좌표) 쌍.
    Homography 검사(세 점 비공선)에 걸리는 점은 뺀다. 실제 화면과 맞는지는 overlay 그림으로 확인한다
    (지도 정지선=빨강, 횡단보도=노랑, 보정점=초록).
    """
    import cv2
    from scenario_generation.camera_rig import CameraRig
    cfg = _scenario_cfg()
    rig = CameraRig.from_config(cfg)
    if rig is None or cam not in rig.cams:
        raise ValueError(f"카메라 {cam} 투영식을 만들 수 없다 (live.ego.fixed_pose / camera_rig.sensor_set 확인)")
    rep = json.loads((PROJECT_ROOT / "outputs" / "intersection_report.json").read_text(encoding="utf-8"))
    ground_z = float(np.mean([cw["stripe_paths"][s]["z"] for cw in rep["crosswalks"] for s in cw["polygons"]]))
    c = rig.cams[cam]
    pos, yaw, pitch = rig.pose(cam)
    ya, pi = math.radians(yaw), math.radians(pitch)
    f = np.array([math.cos(pi) * math.cos(ya), math.cos(pi) * math.sin(ya), -math.sin(pi)])
    r = np.array([math.sin(ya), -math.cos(ya), 0.0])
    up = np.cross(r, f)
    fpx = (c["w"] / 2) / math.tan(math.radians(c["fov_h"] / 2))
    W, H = c["w"], c["h"]
    pix = [(0.20, 0.55), (0.55, 0.50), (0.85, 0.62), (0.10, 0.80), (0.42, 0.72),
           (0.70, 0.85), (0.93, 0.93), (0.30, 0.95), (0.62, 0.60), (0.05, 0.97)]
    pts = []
    for i, (a, b) in enumerate(pix):
        u, v = a * W, b * H
        ray = f + r * ((u - W / 2) / fpx) + up * (-(v - H / 2) / fpx)
        if ray[2] >= 0:
            continue
        t = (ground_z - pos[2]) / ray[2]
        if t > c["max_range"]:
            continue
        g = pos + t * ray
        pts.append({"name": f"G{i}", "image": [round(u, 1), round(v, 1)],
                    "world": [round(float(g[0]), 3), round(float(g[1]), 3)],
                    "note": f"camera_rig 역투영 (cam {cam}, z={ground_z:.2f}, 거리 {t:.1f} m)"})
    while True:
        bad: dict = {}
        for i, j, k in itertools.combinations(range(len(pts)), 3):
            if (_area(*(pts[n]["image"] for n in (i, j, k))) < 60
                    or _area(*(pts[n]["world"] for n in (i, j, k))) < 0.8):
                for n in (i, j, k):
                    bad[n] = bad.get(n, 0) + 1
        if not bad:
            break
        pts.pop(max(bad, key=bad.get))
    if len(pts) < 6:
        raise ValueError(f"카메라 {cam}: 쓸 수 있는 보정점이 {len(pts)}개뿐")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cam{cam}.yaml"
    path.write_text(yaml.safe_dump({"image_size": [W, H], "points": pts}, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    if frame_path is not None and frame_path.exists():
        img = cv2.imdecode(np.fromfile(str(frame_path), np.uint8), cv2.IMREAD_COLOR)
        for cw in rep["crosswalks"]:
            for sid, poly in cw["polygons"].items():
                z = cw["stripe_paths"][sid]["z"]
                qs = [rig.project([x, y, z], cam) for x, y in poly]
                for p, q in zip(qs, qs[1:] + qs[:1]):
                    if p and q:
                        cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 255, 255), 1)
        for arm in rep["arms"]:
            qs = [rig.project(p, cam) for p in arm["stop_line"]["points"]]
            for p, q in zip(qs, qs[1:]):
                if p and q:
                    cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 0, 255), 2)
        for p in pts:
            cv2.drawMarker(img, (int(p["image"][0]), int(p["image"][1])), (0, 255, 0), cv2.MARKER_SQUARE, 12, 2)
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            buf.tofile(str(out_dir / f"cam{cam}_overlay.jpg"))
    return path


# ---------------------------------------------------------------------------------------------------- rule_based 재생
_DETECTOR = None


def _detector(cfg: dict):
    global _DETECTOR
    if _DETECTOR is None:
        from rule_based.adapters.scenario_context import resolve
        from rule_based.detection.yolo_detector import YoloDetector
        d = cfg.get("detector") or {}
        w = d.get("weights") or "models/yolo26s.pt"
        _DETECTOR = YoloDetector(resolve(w), d.get("class_map") or {}, d.get("conf", 0.1), d.get("iou", 0.7),
                                 d.get("imgsz", 640), d.get("device", "auto"), d.get("half", "auto"), d.get("max_det", 300))
    return _DETECTOR


def sim_time_scale(gt: dict, min_kph: float = 10.0) -> float | None:
    """시뮬레이션 1 s 당 PC 시각(s) 의 역수 = (PC 시각으로 잰 이동 속도) / (MORAI 가 보고한 속도) 의 중앙값.

    MORAI 는 부하가 크면(카메라 4 대 렌더링) 실시간보다 느리게 돈다 (이 PC: 0.53~0.59). 정답 라벨의 속도·시간은
    시뮬레이션 기준이므로 카메라 녹화의 PC 시각을 이 값으로 늘려야 속도가 맞는다. 차량 궤적 텔레메트리로 잰
    *시계* 보정값이고 (어느 차량이 위반했는지 같은 정답 정보는 쓰지 않는다), 근거가 부족하면 None."""
    r = []
    for v in gt.get("vehicles", []):
        tr = np.array([row[:4] for row in v.get("trajectory") or []], float)
        if len(tr) < 3:
            continue
        d = np.linalg.norm(np.diff(tr[:, 1:3], axis=0), axis=1)
        dt = np.diff(tr[:, 0])
        sp = (tr[1:, 3] + tr[:-1, 3]) / 2
        m = (dt > 0.2) & (sp > min_kph)
        r.extend((d[m] / dt[m] * 3.6 / sp[m]).tolist())
    if len(r) < 10:
        return None
    s = float(np.median(r))
    return s if 0.05 < s < 1.5 else None


def _clock(ep: Path) -> dict:
    p = ep / "rb" / "clock.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"time_scale": 1.0, "start_t_rec": None}


def replay(ep: Path, cams: list[int], rule_cfg: str | None = None, video: bool = False,
           wall_clock: bool = False) -> dict:
    """녹화의 카메라마다 rule_based 를 돌린다. 반환: {cam: summary}

    wall_clock=False(기본): 시나리오 시작(정답 t=0) 전 프레임은 건너뛰고(스폰 자리에 멈춰 있던 차량을 '정지'로
    보지 않게), 녹화 시각을 시뮬레이션 시각으로 늘린다(sim_time_scale). 신호 로그도 같은 배율로 바꾼다.
    rb/clock.json 에 쓴 값으로 채점 때 정답 시각으로 되돌린다."""
    from rule_based.pipeline import build_pipeline, load_config, run
    from rule_based.sources.recorded_source import RecordedFrameSource
    import contextlib
    import io
    base = load_config(rule_cfg)
    rec = ep / "rec"
    out = {}
    clock = {"time_scale": 1.0, "start_t_rec": None, "source": "wall_clock"}
    if not wall_clock and (ep / "gt.json").exists():
        gt = json.loads((ep / "gt.json").read_text(encoding="utf-8"))
        meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
        if gt.get("t0_wall_s") is not None:
            clock["start_t_rec"] = round(max(0.0, float(gt["t0_wall_s"]) - float(meta["t0_wall_s"])), 4)
        s = sim_time_scale(gt)
        if s is not None:
            clock.update(time_scale=round(s, 4), source="vehicle telemetry (median PC-clock speed / reported speed)")
    (ep / "rb").mkdir(parents=True, exist_ok=True)
    (ep / "rb" / "clock.json").write_text(json.dumps(clock, indent=1), encoding="utf-8")
    sig_path = rec / "signals.json"
    if clock["time_scale"] != 1.0:
        sig = json.loads(sig_path.read_text(encoding="utf-8"))
        for row in sig.get("entries", []):
            row["t"] = round(float(row["t"]) * clock["time_scale"], 4)
        sig["time_base"] = f"frames.jsonl t × {clock['time_scale']} (simulation seconds)"
        sig_path = ep / "rb" / "signals_sim.json"
        sig_path.write_text(json.dumps(sig, indent=1), encoding="utf-8")
    for k in cams:
        first = rec / f"cam{k}" / "000000.jpg"
        calib = make_calibration(k, ep / "calib", first if first.exists() else None)
        cfg = copy.deepcopy(base)
        cfg["calibration"].update(image_points=[], world_points=[], points_file=str(calib))
        cfg["signal"].update(provider="log", log_path=str(sig_path))
        cfg["output"].update(tracking_video=video, violation_video=video, raw_video=False,
                             show_window=False, print_detections=False)
        src = RecordedFrameSource(rec, k, start_t=clock["start_t_rec"], time_scale=clock["time_scale"])
        pipe = build_pipeline(cfg, _detector(cfg), src.fps, source_is_live=False)
        with contextlib.redirect_stdout(io.StringIO()):          # 프레임 진행 출력은 숨긴다
            out[k] = run(pipe, src, ep / "rb" / f"cam{k}", run_meta={"camera": k, "recording": str(rec)},
                         progress_every=0)
    return out


# ---------------------------------------------------------------------------------------------------- 채점
def _traj(gt: dict) -> dict:
    tr = {}
    for v in gt.get("vehicles", []):
        if v.get("trajectory"):
            tr[v["vehicle_id"]] = np.array([row[:3] for row in v["trajectory"]], float)
    for p in gt.get("pedestrians", []):
        if p.get("trajectory"):
            tr[p["ped_id"]] = np.array([row[:3] for row in p["trajectory"]], float)
    return tr


def _pos_at(tr: np.ndarray, t: float):
    if tr is None or len(tr) == 0 or t < tr[0, 0] - 1.0 or t > tr[-1, 0] + 1.0:
        return None
    return np.array([np.interp(t, tr[:, 0], tr[:, 1]), np.interp(t, tr[:, 0], tr[:, 2])])


# 차량 기준점(trajectory x,y)은 뒤쪽(후륜축 부근)이고 rule_based 위치는 bbox 하단 = 앞범퍼 쪽이다 (카메라가 다가오는
# 차량 정면을 내려다봄). 점-점 거리면 차체 길이만큼(~3.8 m) 항상 벌어져 같은 차량도 gate 를 넘는다 → 차체 중심선
# (기준점 -1.2 m ~ +3.9 m, 2020_Kia_K5 등 AIMDrive 실측 길이 4.7~5.0 m, 중심 오프셋 +1.33 m) 까지의 거리로 본다.
VEHICLE_BODY_M = (-1.2, 3.9)


def _dist_to_actor(tr: np.ndarray, t: float, pos, vehicle: bool):
    gp = _pos_at(tr, t)
    if gp is None or pos is None:
        return None
    q = np.asarray(pos[:2], float)
    if not vehicle:
        return float(np.linalg.norm(gp - q))
    a, b = _pos_at(tr, t - 0.5), _pos_at(tr, t + 0.5)
    h = None if a is None or b is None else b - a
    if h is None or np.linalg.norm(h) < 0.3:                       # 정지/짧은 구간: 이동 방향을 가장 가까운 이동 구간에서
        d = np.diff(tr[:, 1:3], axis=0)
        mv = np.linalg.norm(d, axis=1) > 0.2
        if mv.any():
            j = np.flatnonzero(mv)[np.argmin(np.abs(tr[1:, 0][mv] - t))]
            h = d[j]
    if h is None or np.linalg.norm(h) < 1e-6:
        return float(np.linalg.norm(gp - q))
    h = h / np.linalg.norm(h)
    s = float(np.clip((q - gp) @ h, *VEHICLE_BODY_M))
    return float(np.linalg.norm(gp + s * h - q))


def score_episode(ep: Path, cams: list[int], opts: dict | None = None) -> dict:
    o = {**DEFAULTS, **(opts or {})}
    gt = json.loads((ep / "gt.json").read_text(encoding="utf-8"))
    meta = json.loads((ep / "rec" / "meta.json").read_text(encoding="utf-8"))
    if gt.get("t0_wall_s") is None:
        raise ValueError(f"{ep}/gt.json 에 t0_wall_s 가 없다 — 시각을 맞출 수 없다 (morai_runner 수정 전 기록)")
    offset = float(meta["t0_wall_s"]) - float(gt["t0_wall_s"])        # 녹화 t + offset = 정답 t
    clock = _clock(ep)
    scale = float(clock.get("time_scale") or 1.0)                     # rule_based 시각 / scale = 녹화 t
    trajs = _traj(gt)
    rb = []
    for k in cams:
        p = ep / "rb" / f"cam{k}" / "events.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text(encoding="utf-8"))["events"]:
            rb.append({"cam": k, "type": e["violation_type"], "t_gt": round(float(e["timestamp_s"]) / scale + offset, 2),
                       "track_id": e["track_id"], "class": e.get("class_name"),
                       "pos": e.get("position_world"), "reason": (e.get("evidence") or {}).get("reason", ""),
                       "matched": None})
    events = gt.get("violations", {}).get("events", [])
    rows = []
    for i, g in enumerate(events):
        actor = g.get("vehicle_id") or g.get("ped_id") or g.get("global_id")
        row = {"i": i, "type": g["type"], "actor": actor, "t_s": g.get("t_s"), "cameras": g.get("cameras") or [],
               "judgeable": [k for k in (g.get("judgeable_cameras") or []) if k in cams]}
        if g["type"] not in SUPPORTED:
            row["status"] = "no_rule"
            rows.append(row)
            continue
        gate = o["gate_pedestrian_m"] if str(actor).startswith("ped") else o["gate_vehicle_m"]
        best = None
        for e in rb:
            if e["type"] != g["type"] or e["cam"] not in row["cameras"]:
                continue
            dt = e["t_gt"] - float(g["t_s"])
            if not (-o["window_pre_s"] <= dt <= o["window_post_s"]):
                continue
            d = _dist_to_actor(trajs.get(actor), e["t_gt"], e["pos"], not str(actor).startswith("ped"))
            if d is not None and d > gate:
                continue
            e["matched"] = i
            if best is None or abs(dt) < abs(best[1]):
                best = (e, dt, d)
        if best:
            row.update(status="TP", cam=best[0]["cam"], delay_s=round(best[1], 2),
                       dist_m=None if best[2] is None else round(best[2], 2), rb_track=best[0]["track_id"])
        else:
            row["status"] = "FN" if row["judgeable"] else "out_of_view"
        rows.append(row)
    fps = [e for e in rb if e["matched"] is None]
    for e in fps:                                 # 잘못 잡은 판정에 가장 가까운 정답 대상(참고용)
        best = None
        for aid, tr in trajs.items():
            d = _dist_to_actor(tr, e["t_gt"], e["pos"], not str(aid).startswith("ped"))
            if d is not None:
                if best is None or d < best[1]:
                    best = (aid, d)
        e["nearest_actor"] = None if best is None else {"id": best[0], "dist_m": round(best[1], 2)}
    res = {"scenario": gt.get("scenario_type"), "seed": gt.get("seed"), "cams": cams, "time_offset_s": round(offset, 3),
           "clock": clock,
           "recording": {k: meta.get(k) for k in ("fps", "n_frames", "max_frame_gap_s", "missing_files", "signals")},
           "gt_events": rows, "rb_events": rb, "false_positives": fps, "options": o,
           "counts": _counts(rows, fps)}
    (ep / "score.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def _counts(rows, fps) -> dict:
    c: dict = {}
    for r in rows:
        s = c.setdefault(r["type"], {"gt": 0, "TP": 0, "FN": 0, "out_of_view": 0, "no_rule": 0, "FP": 0, "delays": []})
        s["gt"] += 1
        s[r["status"]] += 1
        if r["status"] == "TP":
            s["delays"].append(r["delay_s"])
    for e in fps:
        c.setdefault(e["type"], {"gt": 0, "TP": 0, "FN": 0, "out_of_view": 0, "no_rule": 0, "FP": 0, "delays": []})["FP"] += 1
    return c


def aggregate(scores: list) -> dict:
    tot: dict = {}
    for s in scores:
        for t, c in s["counts"].items():
            a = tot.setdefault(t, {"gt": 0, "TP": 0, "FN": 0, "out_of_view": 0, "no_rule": 0, "FP": 0, "delays": []})
            for k in ("gt", "TP", "FN", "out_of_view", "no_rule", "FP"):
                a[k] += c[k]
            a["delays"] += c["delays"]
    for a in tot.values():
        n = a["TP"] + a["FN"]
        a["recall"] = round(a["TP"] / n, 3) if n else None
        a["precision"] = round(a["TP"] / (a["TP"] + a["FP"]), 3) if a["TP"] + a["FP"] else None
        a["mean_delay_s"] = round(float(np.mean(a["delays"])), 2) if a["delays"] else None
    return tot


def table(tot: dict) -> str:
    lines = ["| 위반 종류 | 정답 | 맞힘 | 놓침 | 잘못 잡음 | 화면 밖 | 재현율 | 정밀도 | 평균 지연(s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = list(SUPPORTED) + sorted(t for t in tot if t not in SUPPORTED)
    for t in order:
        if t not in tot:
            continue
        a = tot[t]
        if t not in SUPPORTED:
            lines.append(f"| {t} (룰 없음) | {a['gt']} | - | - | - | - | - | - | - |")
            continue
        f = lambda v: "-" if v is None else v  # noqa: E731
        lines.append(f"| {t} | {a['gt']} | {a['TP']} | {a['FN']} | {a['FP']} | {a['out_of_view']} | "
                     f"{f(a.get('recall'))} | {f(a.get('precision'))} | {f(a.get('mean_delay_s'))} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- 실행
def _python_for_live(given: str | None) -> str:
    return given or sys.executable


def run_episode(scenario: str, seed: int, ep: Path, cams: list[int], duration: float | None = None,
                live_python: str | None = None, rule_cfg: str | None = None, video: bool = False,
                opts: dict | None = None) -> dict:
    ep.mkdir(parents=True, exist_ok=True)
    stop = ep / "rec.stop"
    stop.unlink(missing_ok=True)
    if (ep / "rec").exists():
        shutil.rmtree(ep / "rec")
    rec_log = open(ep / "rec.log", "w", encoding="utf-8")
    rp = subprocess.Popen([sys.executable, "-u", "-m", "evaluation.morai_cam_recorder", "--out", str(ep / "rec"),
                           "--stop-file", str(stop), "--cams", ",".join(map(str, cams))],
                          cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    ready = threading.Event()

    def pump():
        for line in rp.stdout:
            rec_log.write(line)
            rec_log.flush()
            if "[rec] ready" in line:
                ready.set()
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    if not ready.wait(60):
        rp.kill()
        raise RuntimeError(f"녹화기가 시작되지 않았다 — {ep / 'rec.log'}")
    cmd = [_python_for_live(live_python), "-m", "scenario_generation.main", "live", "--scenario", scenario,
           "--seed", str(seed)]
    if duration:
        cmd += ["--duration", str(duration)]
    with open(ep / "live.log", "w", encoding="utf-8") as lf:
        lr = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=lf, stderr=subprocess.STDOUT,
                            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    time.sleep(1.0)
    stop.write_text("stop")
    try:
        rp.wait(timeout=300)
    finally:
        th.join(timeout=5)
        rec_log.close()
        stop.unlink(missing_ok=True)
    if lr.returncode != 0:
        raise RuntimeError(f"live 실패 (종료 코드 {lr.returncode}) — {ep / 'live.log'}")
    gt_src = PROJECT_ROOT / "outputs" / f"live_{scenario}_seed{seed}.json"
    shutil.copy(gt_src, ep / "gt.json")
    replay(ep, cams, rule_cfg, video, wall_clock=(opts or {}).get("wall_clock", False))
    return score_episode(ep, cams, opts)


def _say_episode(s: dict):
    c = s["counts"]
    parts = []
    for t in SUPPORTED:
        if t in c:
            x = c[t]
            parts.append(f"{t}: 정답{x['gt']} 맞힘{x['TP']} 놓침{x['FN']} 잘못{x['FP']} 화면밖{x['out_of_view']}")
    print(f"[eval] {s['scenario']} seed {s['seed']} (rec {s['recording']['fps']} fps): "
          + ("; ".join(parts) or "비교할 위반 없음"), flush=True)


def write_summary(root: Path, scores: list, quiet: bool = False):
    tot = aggregate(scores)
    md = table(tot)
    (root / "summary.json").write_text(json.dumps({"episodes": len(scores), "by_type": tot,
                                                   "episode_list": [{"scenario": s["scenario"], "seed": s["seed"],
                                                                     "counts": s["counts"]} for s in scores]},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "summary.md").write_text(f"# rule_based 채점 ({len(scores)} 에피소드)\n\n{md}\n", encoding="utf-8")
    if not quiet:
        print(md, flush=True)
    return tot


def _jobs(a) -> list:
    if a.jobs_from:
        jobs = []
        for line in open(a.jobs_from, encoding="utf-8"):
            r = json.loads(line)
            jobs.append((r["scenario"], int(r["seed"])))
        return jobs
    if a.jobs:
        return [(j.split(":")[0], int(j.split(":")[1])) for j in a.jobs.split(",")]
    types = SCENARIOS if a.scenarios == "all" else tuple(a.scenarios.split(","))
    rng = random.Random(a.pick_seed)
    return [(rng.choice(types), rng.randrange(100000)) for _ in range(a.random)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rule_eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--cams", default="2,3,4,5")
        p.add_argument("--rule-config", help="rule_based 설정 (기본 rule_based/config/rule_based.yaml)")
        p.add_argument("--video", action="store_true", help="카메라별 tracking/violations 영상도 저장")
        p.add_argument("--window-pre", type=float, default=DEFAULTS["window_pre_s"])
        p.add_argument("--window-post", type=float, default=DEFAULTS["window_post_s"])
        p.add_argument("--gate-vehicle", type=float, default=DEFAULTS["gate_vehicle_m"])
        p.add_argument("--gate-pedestrian", type=float, default=DEFAULTS["gate_pedestrian_m"])
        p.add_argument("--wall-clock", action="store_true",
                       help="녹화 PC 시각 그대로 재생 (시나리오 시작 전 프레임 포함, 시뮬레이션 시각 보정 없음)")

    e = sub.add_parser("episode")
    e.add_argument("--scenario", required=True, choices=SCENARIOS)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--duration", type=float)
    e.add_argument("--name", default="single")
    e.add_argument("--live-python")
    common(e)
    b = sub.add_parser("batch")
    b.add_argument("--random", type=int, default=0)
    b.add_argument("--scenarios", default="all")
    b.add_argument("--pick-seed", type=int)
    b.add_argument("--jobs", help="유형:seed,유형:seed,...")
    b.add_argument("--jobs-from", help="scenario_generation batch 의 manifest.jsonl")
    b.add_argument("--duration", type=float)
    b.add_argument("--name", required=True)
    b.add_argument("--resume", action="store_true", help="score.json 이 있는 에피소드는 건너뜀")
    b.add_argument("--live-python")
    common(b)
    s = sub.add_parser("score")
    s.add_argument("root", help="outputs/eval/<name> 또는 에피소드 폴더")
    s.add_argument("--no-replay", action="store_true", help="rule_based 를 다시 돌리지 않고 채점만")
    common(s)
    a = ap.parse_args(argv)
    cams = [int(x) for x in a.cams.split(",")]
    opts = {"window_pre_s": a.window_pre, "window_post_s": a.window_post, "gate_vehicle_m": a.gate_vehicle,
            "gate_pedestrian_m": a.gate_pedestrian, "wall_clock": a.wall_clock}
    out_root = PROJECT_ROOT / "outputs" / "eval"

    if a.cmd == "episode":
        root = out_root / a.name
        sc = run_episode(a.scenario, a.seed, root / f"{a.scenario}_seed{a.seed}", cams, a.duration, a.live_python,
                         a.rule_config, a.video, opts)
        _say_episode(sc)
        write_summary(root, [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/score.json"))])
        return 0
    if a.cmd == "batch":
        root = out_root / a.name
        jobs = _jobs(a)
        if not jobs:
            print("실행할 에피소드가 없다 (--random N / --jobs / --jobs-from)", file=sys.stderr)
            return 2
        root.mkdir(parents=True, exist_ok=True)
        print(f"[eval] {len(jobs)} 에피소드 -> {root}: " + " ".join(f"{t}:{s}" for t, s in jobs), flush=True)
        scores, failed = [], []
        for n, (t, sd) in enumerate(jobs, 1):
            ep = root / f"{t}_seed{sd}"
            if a.resume and (ep / "score.json").exists():
                scores.append(json.loads((ep / "score.json").read_text(encoding="utf-8")))
                continue
            print(f"[eval] ({n}/{len(jobs)}) {t} seed {sd}", flush=True)
            try:
                sc = run_episode(t, sd, ep, cams, a.duration, a.live_python, a.rule_config, a.video, opts)
                scores.append(sc)
                _say_episode(sc)
            except Exception as exc:                    # 한 에피소드 실패로 전체를 멈추지 않는다
                failed.append({"scenario": t, "seed": sd, "error": repr(exc)})
                print(f"[eval] 실패 {t} seed {sd}: {exc!r}", flush=True)
            if scores:
                write_summary(root, scores, quiet=True)      # 중간에 멈춰도 그때까지의 집계가 남게
        root.mkdir(parents=True, exist_ok=True)
        (root / "failed.json").write_text(json.dumps(failed, ensure_ascii=False, indent=2), encoding="utf-8")
        write_summary(root, scores)
        if failed:
            print(f"[eval] 실패 {len(failed)}개 — {root / 'failed.json'}", flush=True)
        return 0 if not failed else 1
    if a.cmd == "score":
        root = Path(a.root)
        eps = [root] if (root / "gt.json").exists() else sorted(p.parent for p in root.glob("*/gt.json"))
        scores = []
        for ep in eps:
            if not a.no_replay:
                replay(ep, cams, a.rule_config, a.video, wall_clock=a.wall_clock)
            sc = score_episode(ep, cams, opts)
            scores.append(sc)
            _say_episode(sc)
        summary_root = root if not (root / "gt.json").exists() else root.parent
        write_summary(summary_root, scores)
        return 0


if __name__ == "__main__":
    sys.exit(main())
