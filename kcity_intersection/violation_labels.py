"""MORAI 실행 중 *관측된* 위반을 판정한다 (계획 필드가 아니라 실제 궤적 기준).

MORAI NPC 는 신호를 지키는 등 계획과 다르게 움직일 수 있으므로, 학습 라벨은 계획(planned_behavior)이 아니라
관측(observed)으로 만들고, 계획과 일치했는지(reproduced)를 따로 기록한다.

입력 samples[key] = [{"t","x","y","speed_kph","link","collisions"}...] (runner 가 poll 마다 쌓은 원본, 간축 전)
"""
from __future__ import annotations

import math

import numpy as np

from . import geometry as geo

# 판정 규칙(설정 live.violations 로 바꿀 수 있다). 근거 없는 법규 수치를 코드에 박지 않기 위해 기본값만 둔다.
DEFAULTS = {
    "speed_limit_kph": 30.0,        # 어린이 보호구역 제한속도 (도로교통법 시행규칙상 시속 30km 이하) — 구역 범위는 아래 zone 링크
    "speed_tolerance_kph": 0.0,
    # 보행자 양보 위반: 차량 외곽이 횡단보도 줄무늬에 겹치는 순간, 같은 횡단보도 위(줄무늬 + 여유)에 걷는 보행자가 있고
    # 차량이 달리는 중(서행 정지가 아님)이면 위반. 차량이 횡단보도 앞에서 서면 외곽이 겹치지 않아 위반이 아니다.
    "yield_ped_on_crosswalk_margin_m": 1.0,
    "yield_min_vehicle_kph": 5.0,
    "yield_min_ped_kph": 0.5,
    "speed_ignore_first_s": 0.5,     # 출발 직후 transient 제외
    # 대기 보행자 양보 위반: 횡단보도 줄무늬에서 waiting_zone_m 이내의 대기 위치에 서서(대기 위치에서 waiting_max_move_m 이상
    # 벗어나지 않음) 건너려는 보행자가 있는데, 차량이 yield_min_vehicle_kph 이상으로 그 횡단보도를 통과하면 위반 (설정 가정).
    # '서 있음'은 속도 readback(kinematic 보행에서는 0 일 수 있음)이 아니라 위치 변위로 판단한다.
    # 무단횡단: 보행자가 *도로(주행가능 영역) 위*를 걷는데 횡단보도 줄무늬에서 jaywalk_crosswalk_margin_m 보다 멀리 떨어져 있고,
    # 그렇게 걸은 누적 거리가 jaywalk_min_on_road_m 이상이면 위반 (설정 가정; 횡단보도 부근 기준거리 등 법규 수치는 반영하지 않음).
    "jaywalk_crosswalk_margin_m": 1.0,
    "jaywalk_min_on_road_m": 2.0,
    "waiting_zone_m": 4.0,
    "waiting_max_move_m": 0.5,
    "right_turn_stop_kph": 1.0,
    "park_min_stationary_s": 10.0,   # 금지구역에서 이 시간 이상 정지해 있으면 불법주정차 (시뮬 25 s 에 맞춘 설정 가정)     # 적색 우회전 일시정지로 인정하는 속도 (이하로 한 번이라도 섬)
}


def _cfg(cfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg or {})
    return out


def _zone_links(v: dict) -> set:
    """차량 경로의 진입·교차로·진출 링크 = 카메라가 보는 단속 구역."""
    return {v["entry_link"], v["junction_link"], v["exit_link"]}


def _headings(rows: list, fallback: float) -> list:
    """샘플 열의 진행 방향(deg). 거의 안 움직이면 직전 값을 유지한다."""
    out, last = [], fallback
    for i, r in enumerate(rows):
        a, b = rows[max(i - 1, 0)], rows[min(i + 1, len(rows) - 1)]
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        if math.hypot(dx, dy) > 0.05:
            last = math.degrees(math.atan2(dy, dx))
        out.append(last)
    return out


def _yield_events(v: dict, rows: list, ped_rows: dict, crosswalks: dict, c: dict) -> list:
    """차량 외곽(OBB)이 횡단보도 줄무늬에 겹친 첫 순간마다, 그 횡단보도 위를 걷는 보행자가 있으면 위반."""
    if not rows or not crosswalks:
        return []
    size, off = v["size_lwh_m"], v["center_offset_fl_m"]
    yaws = _headings(rows, float(v.get("yaw_deg", 0.0)))
    seen: dict = {}
    for r, yaw in zip(rows, yaws):
        if r["speed_kph"] < c["yield_min_vehicle_kph"]:
            continue
        obb = geo.box_corners(r["x"], r["y"], yaw, size[0], size[1], tuple(off))
        for cid, polys in crosswalks.items():
            if not any(geo.obb_intersect(obb, q) for q in polys):
                continue
            for pid, byt in ped_rows.items():
                q = byt.get(r["t"])
                if q is None or q["speed_kph"] < c["yield_min_ped_kph"] or (cid, pid) in seen:
                    continue
                pt = np.array([q["x"], q["y"]])
                d_cw = min(geo.point_polygon_dist(pt, poly) for poly in polys)
                if d_cw <= c["yield_ped_on_crosswalk_margin_m"]:
                    seen[(cid, pid)] = {
                        "type": "ped_yield_violation", "vehicle_id": v["vehicle_id"], "ped_id": pid, "crosswalk_id": cid,
                        "t_s": r["t"], "vehicle_speed_kph": round(r["speed_kph"], 1),
                        "ped_speed_kph": round(q["speed_kph"], 1),
                        "ped_to_vehicle_m": round(float(geo.point_polygon_dist(pt, obb)), 2),
                        "ped_to_crosswalk_m": round(float(d_cw), 2)}
    return [seen[k] for k in sorted(seen)]


def _waiting_events(v: dict, rows: list, ped_rows: dict, waiting: dict, crosswalks: dict, c: dict) -> list:
    """차량 외곽이 횡단보도 줄무늬에 겹친 첫 순간마다, 그 횡단보도 가까이 *대기 중*(출발 전)인 보행자가 있으면 위반."""
    if not rows or not crosswalks or not waiting:
        return []
    size, off = v["size_lwh_m"], v["center_offset_fl_m"]
    yaws = _headings(rows, float(v.get("yaw_deg", 0.0)))
    seen: dict = {}
    for r, yaw in zip(rows, yaws):
        if r["speed_kph"] < c["yield_min_vehicle_kph"]:
            continue
        obb = geo.box_corners(r["x"], r["y"], yaw, size[0], size[1], tuple(off))
        for cid, polys in crosswalks.items():
            if not any(geo.obb_intersect(obb, q) for q in polys):
                continue
            for pid, (sx, sy) in waiting.items():
                q = ped_rows.get(pid, {}).get(r["t"])
                if q is None or (cid, pid) in seen:
                    continue
                if math.hypot(q["x"] - sx, q["y"] - sy) > c["waiting_max_move_m"]:
                    continue                                   # 이미 걷기 시작함 (대기 아님)
                pt = np.array([q["x"], q["y"]])
                d_cw = min(geo.point_polygon_dist(pt, poly) for poly in polys)
                if d_cw <= c["waiting_zone_m"]:
                    seen[(cid, pid)] = {
                        "type": "ped_waiting_not_yielded", "vehicle_id": v["vehicle_id"], "ped_id": pid, "crosswalk_id": cid,
                        "t_s": r["t"], "vehicle_speed_kph": round(r["speed_kph"], 1),
                        "ped_to_vehicle_m": round(float(geo.point_polygon_dist(pt, obb)), 2),
                        "ped_to_crosswalk_m": round(float(d_cw), 2)}
    return [seen[k] for k in sorted(seen)]


def _jaywalk_events(plan: dict, samples: dict, drivable, crosswalks: dict, c: dict) -> list:
    """모든 보행자의 관측 궤적에서 무단횡단을 판정한다 (계획 kind 가 아니라 관측 기준). 이벤트의 주체는 보행자(vehicle_id=None)."""
    if drivable is None:
        return []
    polys = [q for qs in crosswalks.values() for q in qs]
    out = []
    for p in plan.get("pedestrians", []):
        rows = samples.get(p["ped_id"], [])
        if len(rows) < 2:
            continue
        pts = np.array([[r["x"], r["y"]] for r in rows])
        on_road = np.asarray(drivable.contains(pts), bool)
        far = np.array([(min(geo.point_polygon_dist(q, poly) for poly in polys) if polys else 1e9) for q in pts])
        bad = on_road & (far > c["jaywalk_crosswalk_margin_m"])
        # 연속된 두 샘플이 모두 '도로 위 + 횡단보도 밖' 인 구간의 길이를 누적 (제자리 서 있기는 걸은 거리에 안 잡힌다)
        seg = np.hypot(*(pts[1:] - pts[:-1]).T) * (bad[1:] & bad[:-1])
        if seg.sum() < c["jaywalk_min_on_road_m"]:
            continue
        first = int(np.flatnonzero(bad)[0])
        out.append({"type": "jaywalking", "vehicle_id": None, "ped_id": p["ped_id"], "subject": "pedestrian",
                    "t_s": rows[first]["t"], "on_road_m": round(float(seg.sum()), 2),
                    "min_dist_to_crosswalk_m": round(float(far[bad].min()), 2),
                    "planned_kind": p.get("kind")})
    return out


def label_run(plan: dict, samples: dict, vrec: dict, prec: dict, cfg: dict | None = None,
              link_end: dict | None = None, crosswalks: dict | None = None, parking: dict | None = None,
              drivable=None) -> dict:
    """link_end: {진입 링크 id: (x, y)} — 정지선 위치(진입 노드가 정지선 위, MGeo 로 dist=0 확인).
    crosswalks: {횡단보도 id: [줄무늬 폴리곤 (4,2)...]} — 보행자 양보 위반 판정용."""
    c = _cfg(cfg)
    link_end = link_end or {}
    crosswalks = {k: [np.asarray(q, float) for q in v] for k, v in (crosswalks or {}).items()}
    sig_by_arm = {s["arm"]: s["color_name"] for s in plan["signals"]}
    ped_actor = {pid: str(r.get("actor_id")) for pid, r in prec.items() if r.get("actor_id") is not None}
    actor_ped = {a: pid for pid, a in ped_actor.items()}
    ped_rows = {pid: {r["t"]: r for r in samples.get(pid, [])} for pid in prec}
    waiting = {p["ped_id"]: (float(p["start"][0]), float(p["start"][1])) for p in plan.get("pedestrians", []) if p.get("kind") == "waiting"}

    events: list[dict] = []
    per_vehicle: dict[str, list] = {}
    for v in plan["vehicles"]:
        vid = v["vehicle_id"]
        rows = samples.get(vid, [])
        ev: list[dict] = []
        zone = _zone_links(v)

        # 1) 속도위반 — 구역 링크 위에서 제한속도 초과
        over = [r for r in rows if r.get("link") in zone and r["t"] >= c["speed_ignore_first_s"]
                and r["speed_kph"] > c["speed_limit_kph"] + c["speed_tolerance_kph"]]
        if over:
            top = max(over, key=lambda r: r["speed_kph"])
            ev.append({"type": "speeding", "vehicle_id": vid, "t_s": over[0]["t"], "peak_t_s": top["t"],
                       "peak_speed_kph": round(top["speed_kph"], 1), "limit_kph": c["speed_limit_kph"],
                       "link": top.get("link")})

        # 2) 신호위반 — 적색 접근로 차량의 *앞 범퍼*가 정지선(= 진입 링크 끝)을 넘음.
        #    위치(x,y)는 차량 기준점(pivot)이고 앞 범퍼는 pivot 보다 front_m 앞이므로, 진입 링크 위에서는
        #    pivot 이 링크 끝에서 front_m 이내일 때, 교차로/진출 링크로 넘어갔으면 이미 넘은 것이다.
        if sig_by_arm.get(v["entry_arm"]) == "red":
            front = v["size_lwh_m"][0] / 2 + v["center_offset_fl_m"][0]
            end = link_end.get(v["entry_link"])
            crossed = None
            for r in rows:
                on_entry = r.get("link") == v["entry_link"]
                if r.get("link") in (v["junction_link"], v["exit_link"]) or (
                        on_entry and end is not None and math.hypot(r["x"] - end[0], r["y"] - end[1]) < front):
                    crossed = r
                    break
            if crossed is not None:
                # 적색에서 우회전은 정지선 앞 일시정지(속도 < stop_kph) 후에만 허용된다 → 서서 기다렸다면 위반이 아니다.
                stopped_first = any(r["t"] < crossed["t"] and r["speed_kph"] < c["right_turn_stop_kph"] for r in rows)
                right = v.get("maneuver") == "right"
                if not (right and stopped_first):
                    ev.append({"type": "right_turn_red_no_stop" if right else "red_light", "vehicle_id": vid,
                               "t_s": crossed["t"], "arm": v["entry_arm"], "speed_kph": round(crossed["speed_kph"], 1),
                               "maneuver": v.get("maneuver"), "stopped_first": stopped_first})

        # 3) 보행자 — 충돌 기록 / 근접 통과(양보 안 함 후보)
        hit = sorted({actor_ped[a] for r in rows for a in r.get("collisions", []) if a in actor_ped})
        for pid in hit:
            t_hit = next(r["t"] for r in rows if any(actor_ped.get(a) == pid for a in r.get("collisions", [])))
            ev.append({"type": "ped_collision", "vehicle_id": vid, "ped_id": pid, "t_s": t_hit})
        ev.extend(_yield_events(v, rows, ped_rows, crosswalks, c))
        ev.extend(_waiting_events(v, rows, ped_rows, waiting, crosswalks, c))
        per_vehicle[vid] = ev
        events.extend(ev)

    # 4) 불법주정차 — 주정차 차량이 금지구역(횡단보도/교차로 가장자리)에 min_stationary_s 이상 정지해 있음.
    #    구역 판정은 *관측된 위치*와 계획 차량 크기로 다시 계산한다 (계획 분류를 그대로 믿지 않는다).
    if parking:
        from .parking_spawner import zone_info
        cws = {cid: [np.asarray(q, float) for q in v] for cid, v in parking["crosswalks"].items()}
        for k in plan.get("parked", []):
            rows = samples.get(k["vehicle_id"], [])
            ev: list = []
            if len(rows) > 1:
                # 정지 구간: 첫 샘플 위치에서 0.5 m 이내이고 속도가 0.5 km/h 미만인 샘플의 시간 폭
                x0, y0 = rows[0]["x"], rows[0]["y"]
                still = [r for r in rows if r["speed_kph"] < 0.5 and math.hypot(r["x"] - x0, r["y"] - y0) < 0.5]
                dur = still[-1]["t"] - still[0]["t"] if still else 0.0
                x, y = float(np.median([r["x"] for r in rows])), float(np.median([r["y"] for r in rows]))
                zi = zone_info(geo.box_corners(x, y, k["yaw_deg"], k["size_lwh_m"][0], k["size_lwh_m"][1],
                                               tuple(k["center_offset_fl_m"])),
                               cws, np.asarray(parking["hull"], float), parking["zone"])
                if zi["restricted"] and dur >= parking["min_stationary_s"]:
                    ev.append({"type": "illegal_parking", "vehicle_id": k["vehicle_id"], "t_s": still[0]["t"],
                               "stationary_s": round(dur, 2), "reasons": zi["reasons"], "crosswalk_id": zi["crosswalk_id"],
                               "dist_to_crosswalk_m": zi["dist_to_crosswalk_m"],
                               "dist_to_junction_edge_m": zi["dist_to_junction_edge_m"]})
            per_vehicle[k["vehicle_id"]] = ev
            events.extend(ev)

    # 5) 무단횡단 — 보행자 주체 (drivable: 도로 폴리곤, .contains((N,2)) -> bool 배열)
    ped_ev = _jaywalk_events(plan, samples, drivable, crosswalks, c)
    events.extend(ped_ev)

    # 계획 대비 재현 여부 — 'planned' 만 있고 관측이 없으면 reproduced=False (위반을 못 만든 것)
    want = {"speeding": "speeding", "run_red_light": "red_light", "no_yield_to_pedestrian": "ped_yield_violation",
            "right_turn_red_no_stop": "right_turn_red_no_stop", "no_yield_to_waiting_pedestrian": "ped_waiting_not_yielded"}
    repro = []
    for v in plan["vehicles"]:
        b = (v.get("behavior") or {}).get("type")
        if b in want:
            got = [e for e in per_vehicle[v["vehicle_id"]] if e["type"] == want[b]
                   or (b in ("no_yield_to_pedestrian", "no_yield_to_waiting_pedestrian") and e["type"] == "ped_collision")]
            repro.append({"vehicle_id": v["vehicle_id"], "planned": b, "reproduced": bool(got)})
    for k in plan.get("parked", []):
        if (k.get("behavior") or {}).get("type") == "illegal_parking":
            repro.append({"vehicle_id": k["vehicle_id"], "planned": "illegal_parking",
                          "reproduced": bool(per_vehicle.get(k["vehicle_id"]))})
    for p in plan.get("pedestrians", []):
        if p.get("kind") == "jaywalk":
            repro.append({"vehicle_id": None, "ped_id": p["ped_id"], "planned": "jaywalking",
                          "reproduced": any(e["ped_id"] == p["ped_id"] for e in ped_ev)})
    want = {**want, "illegal_parking": "illegal_parking", "jaywalking": "jaywalking"}
    subj = lambda d: d.get("vehicle_id") or d.get("ped_id")                   # 위반 주체: 차량 또는 (무단횡단) 보행자
    unplanned = [e for e in events if not any(
        subj(r) == subj(e) and want[r["planned"]] == e["type"] for r in repro)]
    return {"rules": c, "events": events, "planned_vs_observed": repro,
            "unplanned_events": [{"type": e["type"], "vehicle_id": e.get("vehicle_id"), "t_s": e["t_s"],
                                  **({"ped_id": e["ped_id"]} if e.get("vehicle_id") is None else {})} for e in unplanned]}
