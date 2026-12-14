"""녹화 CCTV 프레임별 객체 2D 바운딩박스 (정답 궤적 투영).

정답(gt.json)의 차량/보행자 궤적 [t, x, y, speed, link] 을 녹화 프레임 시각에 맞춰 보간하고,
AIMDrive 실측 3D 크기(profiles.json: size_lwh_m, center_offset_flu_m)로 만든 3D 박스의 8 꼭짓점을
카메라 리그(scenario_generation.camera_rig)로 투영해 2D 박스를 얻는다.

시각 정렬: 녹화 t + (meta.t0_wall_s - gt.t0_wall_s) = 정답 t  (evaluation/rule_eval.py 와 같은 규약)
한계: 가림(occlusion)은 고려하지 않는다. 진행 방향(yaw)은 궤적 차분으로 추정한다.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GROUND_Z = -0.58            # 교차로 지면 높이 (MGeo 횡단보도 z)
DEFAULT_SIZE = {"vehicle": ([4.8, 1.95, 1.55], [1.33, 0.0, 0.42]), "pedestrian": ([0.6, 0.6, 1.75], [0.0, 0.0, 0.9])}


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _rig_and_profiles():
    import yaml
    from scenario_generation.camera_rig import CameraRig
    cfg = yaml.safe_load(open(os.path.join(ROOT, "scenario_generation", "config", "intersection_config.yaml"), encoding="utf-8"))
    rig = CameraRig.from_config(cfg)
    prof = {}
    try:
        from scenario_generation.aimdrive_bridge import load_model_profiles
        prof = load_model_profiles(os.path.join(cfg["paths"]["aimdrive_root"], "utils", "scenario_runner", "data", "geometry",
                                                "object_geometry_registry_default3d_v2", "profiles.json"))
    except Exception:
        pass
    return rig, prof


def _cam_basis(rig, k):
    pos, yaw, pitch = rig.pose(k)
    ya, pi = math.radians(yaw), math.radians(pitch)
    f = np.array([math.cos(pi) * math.cos(ya), math.cos(pi) * math.sin(ya), -math.sin(pi)])
    r = np.array([math.sin(ya), -math.cos(ya), 0.0])
    u = np.cross(r, f)
    c = rig.cams[k]
    fpx = (c["w"] / 2) / math.tan(math.radians(c["fov_h"] / 2))
    return pos, f, r, u, fpx, c["w"], c["h"], c["max_range"]


def _project_box(basis, corners):
    pos, f, r, u, fpx, w, h, max_range = basis
    d = corners - pos
    zc = d @ f
    if (zc < 0.5).any() or np.linalg.norm(d.mean(0)) > max_range:
        return None
    px = w / 2 + fpx * (d @ r) / zc
    py = h / 2 - fpx * (d @ u) / zc
    x0, x1, y0, y1 = px.min(), px.max(), py.min(), py.max()
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return None
    full = (x1 - x0) * (y1 - y0)
    cx0, cx1, cy0, cy1 = max(0, x0), min(w - 1, x1), max(0, y0), min(h - 1, y1)
    if (cx1 - cx0) < 3 or (cy1 - cy0) < 3 or (cx1 - cx0) * (cy1 - cy0) < 0.35 * full:
        return None                                       # 대부분 화면 밖이면 표시하지 않음
    return [round(float(cx0), 1), round(float(cy0), 1), round(float(cx1), 1), round(float(cy1), 1), round(float(zc.min()), 1)]


def _interp(traj, t):
    """[t, x, y, ...] 궤적 -> (x, y, yaw) 또는 None(존재하지 않는 시각)."""
    if not traj or t < traj[0][0] - 1e-6 or t > traj[-1][0] + 0.3:
        return None
    i = 0
    while i + 1 < len(traj) and traj[i + 1][0] <= t:
        i += 1
    a = traj[i]
    b = traj[i + 1] if i + 1 < len(traj) else a
    s = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
    x, y = a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s
    yaw = None                                            # 이동한 구간 중 t 에 가장 가까운 방향
    for j in sorted(range(len(traj) - 1), key=lambda j: abs(traj[j][0] - t)):
        dx, dy = traj[j + 1][1] - traj[j][1], traj[j + 1][2] - traj[j][2]
        if dx * dx + dy * dy > 0.04:
            yaw = math.atan2(dy, dx)
            break
    return x, y, (yaw or 0.0)


def _corners(x, y, yaw, size, off):
    l, w, h = size
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = x + c * off[0] - s * off[1], y + s * off[0] + c * off[1]
    cz = GROUND_Z + off[2]
    pts = []
    for dl in (-l / 2, l / 2):
        for dw in (-w / 2, w / 2):
            for dh in (-h / 2, h / 2):
                pts.append([cx + c * dl - s * dw, cy + s * dl + c * dw, max(GROUND_Z, cz + dh)])
    return np.array(pts)


def build(ep_dir: str, gt_path: str | None = None, max_actors: int = 40) -> dict | None:
    """ep_dir = outputs/eval/.../<episode>/ (rec/, gt.json). 반환: {cams, n_frames, actors, boxes{cam: [[ [aid,x0,y0,x1,y1,depth] ]]}}"""
    rec = os.path.join(ep_dir, "rec")
    gt_path = gt_path or os.path.join(ep_dir, "gt.json")
    if not (os.path.isfile(gt_path) and os.path.isfile(os.path.join(rec, "meta.json"))):
        return None
    gt, meta = _load(gt_path), _load(os.path.join(rec, "meta.json"))
    frames = [json.loads(l) for l in open(os.path.join(rec, "frames.jsonl"), encoding="utf-8") if l.strip()]
    offset = float(meta["t0_wall_s"]) - float(gt["t0_wall_s"])
    rig, prof = _rig_and_profiles()
    if rig is None:
        return None

    viol = {}
    for e in (gt.get("violations") or {}).get("events", []):
        sid = e.get("vehicle_id") or e.get("ped_id")
        if sid:
            viol.setdefault(sid, []).append({"type": e["type"], "t_s": e.get("t_s")})

    actors = []
    for kind, key, idk in (("vehicle", "vehicles", "vehicle_id"), ("pedestrian", "pedestrians", "ped_id")):
        for a in gt.get(key, []):
            traj = a.get("trajectory") or []
            if not traj:
                continue
            p = prof.get(a.get("model")) or {}
            size, off = DEFAULT_SIZE[kind]
            size, off = p.get("size_lwh_m", size), p.get("center_offset_flu_m", off)
            actors.append({"id": a[idk], "kind": kind, "model": a.get("model"), "traj": traj, "size": size, "off": off,
                           "violations": viol.get(a[idk], [])})
    for a in (gt.get("parked") or []):
        if a.get("x") is not None and a.get("y") is not None:
            p = prof.get(a.get("model")) or {}
            size, off = DEFAULT_SIZE["vehicle"]
            vid = a.get("vehicle_id") or a.get("id")
            actors.append({"id": vid, "kind": "parked", "model": a.get("model"),
                           "traj": [[-1e9, a["x"], a["y"]], [1e9, a["x"] + math.cos(math.radians(a.get("yaw_deg", 0))) * 1e-3,
                                                              a["y"] + math.sin(math.radians(a.get("yaw_deg", 0))) * 1e-3]],
                           "size": p.get("size_lwh_m", size), "off": p.get("center_offset_flu_m", off),
                           "violations": viol.get(vid, [])})
    actors = actors[:max_actors]

    cams = [int(c) for c in meta["cams"] if int(c) in rig.cams]
    bases = {k: _cam_basis(rig, k) for k in cams}
    boxes = {str(k): [] for k in cams}
    for fr in frames:
        t = float(fr["t"]) + offset
        per = {k: [] for k in cams}
        for ai, a in enumerate(actors):
            st = _interp(a["traj"], t)
            if st is None:
                continue
            cs = _corners(*st, a["size"], a["off"])
            for k in cams:
                b = _project_box(bases[k], cs)
                if b:
                    per[k].append([ai] + b)
        for k in cams:
            per[k].sort(key=lambda r: -r[5])              # 먼 것부터 그려 가까운 박스가 위에 오도록
            boxes[str(k)].append(per[k])
    return {"cams": cams, "n_frames": len(frames), "offset_s": round(offset, 3),
            "frame_t": [round(float(f["t"]) + offset, 2) for f in frames],
            "actors": [{k: a[k] for k in ("id", "kind", "model", "violations")} for a in actors],
            "boxes": boxes}


def build_rule_based(ep_dir: str) -> dict | None:
    """rule_based 출력(rb/cam<k>/tracks.jsonl, events.json) → 프레임별 검출·추적 박스와 위반 판정.

    반환: {cams, n_frames, tracks{cam: [[ [track_id, x0, y0, x1, y1, class, speed_kph|None] ]]},
           events{cam: [{track_id, type, frame_index, t_rec, speed_kph, reason}]}, detector}
    frame_index 는 녹화 프레임 번호와 같다 (RecordedFrameSource 가 frames.jsonl 순서대로 읽음).
    """
    rb = os.path.join(ep_dir, "rb")
    if not os.path.isdir(rb):
        return None
    out = {"cams": [], "n_frames": 0, "tracks": {}, "events": {}, "detector": None}
    for name in sorted(os.listdir(rb)):
        if not name.startswith("cam"):
            continue
        k, d = name[3:], os.path.join(rb, name)
        tp = os.path.join(d, "tracks.jsonl")
        if not os.path.isfile(tp):
            continue
        frames = []
        for line in open(tp, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            i = int(r["frame_index"])
            while len(frames) <= i:
                frames.append([])
            for t in r.get("tracks", []):
                if t.get("state", "active") != "active" or not t.get("bbox"):
                    continue
                x0, y0, x1, y1 = (round(float(v), 1) for v in t["bbox"])
                sp = t.get("speed_kph")
                frames[i].append([int(t["track_id"]), x0, y0, x1, y1, t.get("class_name"),
                                  None if sp is None else round(float(sp), 1)])
        evs = []
        ep = os.path.join(d, "events.json")
        if os.path.isfile(ep):
            for e in (_load(ep).get("events") or []):
                ev = e.get("evidence") or {}
                evs.append({"track_id": e.get("track_id"), "type": e.get("violation_type"), "frame_index": e.get("frame_index"),
                            "t_rec": e.get("timestamp", e.get("timestamp_s")), "speed_kph": e.get("speed_kph"),
                            "reason": e.get("reason") or ev.get("reason")})
        sp = os.path.join(d, "summary.json")
        if out["detector"] is None and os.path.isfile(sp):
            det = _load(sp).get("detector") or {}
            out["detector"] = {k2: det.get(k2) for k2 in ("weights", "device", "conf")}
            if out["detector"]["weights"]:
                out["detector"]["weights"] = os.path.basename(out["detector"]["weights"])
        sc = os.path.join(ep_dir, "score.json")             # 채점 결과가 있으면 정답 객체 ID 를 붙인다
        if os.path.isfile(sc):
            s = _load(sc)
            gte = s.get("gt_events") or []
            for e in evs:
                m = next((r for r in s.get("rb_events", []) if str(r.get("cam")) == k and r.get("type") == e["type"]
                          and r.get("track_id") == e["track_id"]), None)
                if m is not None:
                    e["matched"] = m.get("matched") is not None
                    if m.get("matched") is not None and m["matched"] < len(gte):
                        e["gt_actor"] = gte[m["matched"]].get("actor")
        out["cams"].append(int(k))
        out["tracks"][k] = frames
        out["events"][k] = evs
        out["n_frames"] = max(out["n_frames"], len(frames))
    return out if out["cams"] else None


if __name__ == "__main__":                                 # 검증용: 박스를 프레임에 그려 저장
    import argparse
    from PIL import Image, ImageDraw
    ap = argparse.ArgumentParser()
    ap.add_argument("ep_dir")
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = build(a.ep_dir)
    tiles = []
    for k in res["cams"]:
        im = Image.open(os.path.join(a.ep_dir, "rec", f"cam{k}", f"{a.frame:06d}.jpg")).convert("RGB")
        d = ImageDraw.Draw(im)
        for ai, x0, y0, x1, y1, _ in res["boxes"][str(k)][a.frame]:
            act = res["actors"][ai]
            d.rectangle([x0, y0, x1, y1], outline=(255, 60, 60) if act["violations"] else (80, 255, 120), width=2)
            d.text((x0 + 2, y0 - 11), act["id"], fill=(255, 255, 255))
        tiles.append(im)
    W, H = tiles[0].size
    sheet = Image.new("RGB", (W * 2, H * 2))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 2) * W, (i // 2) * H))
    sheet.save(a.out)
    print("t_gt", res["frame_t"][a.frame], "actors", len(res["actors"]))
