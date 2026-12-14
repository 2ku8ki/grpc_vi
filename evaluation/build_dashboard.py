"""교통법규 위반 자동 수집 대시보드 생성기.

outputs/ 아래의 라이브 실행 결과(JSON, 'violations' 키 포함)를 모두 모아
접근로(구역) × 위반 유형으로 집계하고, 템플릿 HTML 에 데이터를 넣어
outputs/dashboard/index.html 로 쓴다.

구역(접근로) 판정 순서
  1) 이벤트의 arm (신호위반 / 우회전 위반)
  2) crosswalk_id → 횡단보도가 속한 arm (보행자 보호의무 위반 등)
  3) link → 진입/진출 링크가 속한 arm (과속 등)
  4) 주 카메라(cameras_primary) → 카메라가 보는 arm (2:S, 3:E, 4:W, 5:N)
  5) 위 모두 없으면 'C' (교차로 내부/구역 미상)

사용: python evaluation/build_dashboard.py [--outputs outputs] [--open]
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import shutil
import os
import sys
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "evaluation", "dashboard_template.html")
CAM_ARM = {2: "S", 3: "E", 4: "W", 5: "N"}


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _maps(outputs):
    rep = _load(os.path.join(outputs, "intersection_report.json")) or {}
    cw = {c["crosswalk_id"]: c["arm"] for c in rep.get("crosswalks", [])}
    link = {}
    for a in rep.get("arms", []):
        for key in ("entry_links", "exit_links", "upstream_links"):
            for l in a.get(key, []) or []:
                lid = l.get("link_id") if isinstance(l, dict) else l
                if lid:
                    link[lid] = a["name"]
    return cw, link


def _zone(e, cw, link):
    if e.get("arm"):
        return e["arm"], "arm"
    if e.get("crosswalk_id") in cw:
        return cw[e["crosswalk_id"]], "crosswalk"
    if e.get("link") in link:
        return link[e["link"]], "link"
    prim = e.get("cameras_primary") or []
    if prim and prim[0] in CAM_ARM:
        return CAM_ARM[prim[0]], "camera"
    return "C", "none"


def collect(outputs):
    cw, link = _maps(outputs)
    episodes, events = [], []
    for path in sorted(glob.glob(os.path.join(outputs, "**", "*.json"), recursive=True)):
        if os.sep + "dashboard" + os.sep in path:
            continue
        d = _load(path)
        if not isinstance(d, dict) or "violations" not in d:
            continue
        mtime = os.path.getmtime(path)
        rel = os.path.relpath(path, outputs).replace(os.sep, "/")
        ev = (d.get("violations") or {}).get("events", []) or []
        ep_id = len(episodes)
        episodes.append({
            "id": ep_id, "file": rel, "scenario": d.get("scenario_type"), "seed": d.get("seed"),
            "ts": mtime, "n_events": len(ev),
            "vehicles": len(d.get("vehicles") or []), "pedestrians": len(d.get("pedestrians") or []),
        })
        for e in ev:
            z, how = _zone(e, cw, link)
            speed = e.get("peak_speed_kph", e.get("speed_kph", e.get("vehicle_speed_kph")))
            events.append({
                "ep": ep_id, "type": e.get("type"), "zone": z, "zone_by": how,
                "t_s": e.get("t_s"), "ts": mtime + float(e.get("t_s") or 0.0),
                "subject": e.get("vehicle_id") or e.get("ped_id"),
                "speed_kph": round(speed, 1) if isinstance(speed, (int, float)) else None,
                "cameras": e.get("cameras_primary") or e.get("cameras") or [],
                "crosswalk_id": e.get("crosswalk_id"), "link": e.get("link"),
            })
    return episodes, events


def find_recording(outputs):
    """대시보드 CCTV 타일에 재생할 녹화 프레임 (outputs/eval/**/rec/meta.json)."""
    for meta in sorted(glob.glob(os.path.join(outputs, "eval", "**", "rec", "meta.json"), recursive=True)):
        m = _load(meta) or {}
        rec_dir = os.path.dirname(meta)
        cams = [c for c in m.get("cams", []) if os.path.isdir(os.path.join(rec_dir, f"cam{c}"))]
        if cams and m.get("n_frames"):
            rel = os.path.relpath(rec_dir, os.path.join(outputs, "dashboard")).replace(os.sep, "/")
            out = {"dir": rel, "cams": cams, "n_frames": m["n_frames"], "fps": m.get("fps", 5.0),
                   "source": os.path.relpath(rec_dir, outputs).replace(os.sep, "/"), "boxes": None, "rb": None}
            try:                                            # 정답 궤적을 투영한 프레임별 바운딩박스
                from cctv_boxes import build
                out["boxes"] = build(os.path.dirname(rec_dir))
            except Exception as ex:
                print(f"[warn] GT boxes skipped: {ex}")
            try:                                            # rule_based 검출·추적·위반 판정 (rb/cam<k>/)
                from cctv_boxes import build_rule_based
                out["rb"] = build_rule_based(os.path.dirname(rec_dir))
            except Exception as ex:                         # 박스 없이도 대시보드는 만든다
                print(f"[warn] rule_based boxes skipped: {ex}")
            return out
    return None


def bundle_media(rec: dict, outputs: str, size=(480, 360), quality=55) -> None:
    """녹화 프레임을 outputs/dashboard/media/ 로 줄여 복사하고 rec["dir"] 를 거기로 바꾼다.

    outputs/eval/ 은 .gitignore 라서 원본을 참조하면 pull 받은 다른 PC 에서 CCTV 화면이 비어 보인다.
    박스 좌표는 640x480 기준 viewBox 로 그리므로 같은 4:3 비율로 줄이면 그대로 맞는다.
    """
    from PIL import Image
    src = os.path.join(outputs, rec["source"])
    dst = os.path.join(outputs, "dashboard", "media")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    n = 0
    for c in rec["cams"]:
        os.makedirs(os.path.join(dst, f"cam{c}"), exist_ok=True)
        for i in range(rec["n_frames"]):
            f = os.path.join(src, f"cam{c}", f"{i:06d}.jpg")
            if os.path.isfile(f):
                Image.open(f).convert("RGB").resize(size, Image.LANCZOS).save(
                    os.path.join(dst, f"cam{c}", f"{i:06d}.jpg"), quality=quality, optimize=True)
                n += 1
    rec["dir"] = "media"
    mb = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(dst) for x in fs) / 2 ** 20
    print(f"media: {n} frames {size[0]}x{size[1]} q{quality} -> {dst} ({mb:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-media", action="store_true",
                    help="녹화 프레임을 dashboard/media 로 복사하지 않고 outputs/eval 원본을 참조 (이 PC 에서만 보임)")
    a = ap.parse_args()

    episodes, events = collect(a.outputs)
    rec = find_recording(a.outputs)
    if rec and not a.no_media:
        bundle_media(rec, a.outputs)
    data = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "episodes": episodes, "events": events,
        "recording": rec,
        "cam_arm": {str(k): v for k, v in CAM_ARM.items()},
    }
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    out_dir = os.path.join(a.outputs, "dashboard")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    by = {}
    for e in events:
        by[e["zone_by"]] = by.get(e["zone_by"], 0) + 1
    print(f"episodes={len(episodes)} events={len(events)} zone_by={by} -> {out}")
    if a.open:
        webbrowser.open("file:///" + out.replace(os.sep, "/"))


if __name__ == "__main__":
    main()
