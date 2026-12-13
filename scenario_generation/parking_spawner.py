"""주정차 차량 생성 (불법주정차 위반 / 합법 주차 음성 샘플).

주정차 차량은 이동 차량과 분리한 별도 목록(`plan.parked`)이다: 경로가 없고, MORAI 에 정지(pause) 상태로 spawn 해서 끝까지 출발시키지 않는다.

금지구역 정의(설정 `parking.zone`, 값은 *설정 가정*이며 단속 기준에 맞게 확인/조정해야 한다):
  - 횡단보도: 차량 외곽이 횡단보도 줄무늬로부터 crosswalk_margin_m 이내 (0 이면 횡단보도 위에 걸친 경우만)
  - 교차로 가장자리: 차량 외곽이 교차로 내부 링크 집합의 볼록 껍질로부터 junction_edge_m 이내
둘 중 하나라도 해당하면 restricted → 오래 서 있으면 불법주정차. 둘 다 아니면 합법 주차(위반 아님).
구역 판정은 계획 생성, 독립 검증기, 관측 라벨에서 같은 함수(`zone_info`)를 쓴다.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np

from . import geometry as geo
from .intersection_map import IntersectionMap


def _poly_dist(a: np.ndarray, b: np.ndarray) -> float:
    """두 볼록 다각형 사이 최소 거리 (겹치면 0)."""
    if geo.obb_intersect(a, b):
        return 0.0
    return min(min(geo.point_polygon_dist(p, b) for p in a), min(geo.point_polygon_dist(q, a) for q in b))


def junction_hull(imap: IntersectionMap) -> np.ndarray:
    pts = np.vstack([imap.links[l].points[:, :2] for l in imap.junction_links])
    return geo.convex_hull(pts)


def zone_info(corners: np.ndarray, crosswalks: dict, hull: np.ndarray, zcfg: dict) -> dict:
    """차량 외곽(corners)이 주정차 금지구역인지. crosswalks: {id: [줄무늬 폴리곤...]}"""
    best_cw, best_id = float("inf"), None
    for cid, polys in crosswalks.items():
        for q in polys:
            d = _poly_dist(corners, np.asarray(q, float))
            if d < best_cw:
                best_cw, best_id = d, cid
    d_j = _poly_dist(corners, hull)
    reasons = []
    if best_cw <= float(zcfg["crosswalk_margin_m"]):
        reasons.append("crosswalk")
    if d_j <= float(zcfg["junction_edge_m"]):
        reasons.append("junction_edge")
    return {"restricted": bool(reasons), "reasons": reasons, "crosswalk_id": best_id,
            "dist_to_crosswalk_m": round(best_cw, 2), "dist_to_junction_edge_m": round(d_j, 2)}


class ParkingSpawner:
    def __init__(self, imap: IntersectionMap, cfg: dict, vehicle_spawner):
        self.imap, self.cfg, self.vs = imap, cfg, vehicle_spawner
        self.pk = cfg["parking"]
        self.hull = junction_hull(imap)
        self.crosswalks = {cid: list(cw.stripes.values()) for cid, cw in imap.crosswalks.items() if cw.arm}

    def zone(self, corners):
        return zone_info(corners, self.crosswalks, self.hull, self.pk["zone"])

    def spawn(self, n_illegal: int, n_legal: int, rng: random.Random, moving: list, peds: list, id_start: int = 0):
        imap, pk = self.imap, self.pk
        # moving / peds 는 dict (asdict 결과)
        used = {l for v in moving for l in v["route_links"]}
        route_pts = [imap.links[l].points[:, :2] for l in used]
        gap = float(self.vs.scfg["min_bumper_gap_m"]) / 2
        # 이동 차량 간격 규약과 동일(검증기와 같은 계산): 서로 gap/2 씩 부풀린 외곽끼리 겹치지 않아야 한다
        mv_boxes = [self.vs.corners(v["x"], v["y"], v["yaw_deg"], v["size_lwh_m"], v["center_offset_fl_m"], gap) for v in moving]
        cand = [i for i, (role, why) in imap.link_role.items()
                if role in ("spawn", "route") and why in set(pk["link_roles"]) and i not in used
                and not imap.links[i].is_lane_change and imap.links[i].length >= float(pk["min_link_length_m"])]
        placed, boxes, fails = [], [], Counter()
        diag = {"requested": {"illegal": n_illegal, "legal": n_legal}, "placed": {"illegal": 0, "legal": 0},
                "candidate_links": sorted(cand), "fail_reasons": {}}
        margin = float(self.vs.scfg["footprint_margin_m"])
        for kind, n in (("illegal", n_illegal), ("legal", n_legal)):
            for _ in range(n):
                ok = None
                for _try in range(int(pk["max_attempts"])):
                    if not cand:
                        fails["no_candidate_link"] += 1
                        break
                    lid = rng.choice(sorted(cand))
                    link = imap.links[lid]
                    name, size, off = rng.choice(self.vs.models)
                    m = float(pk["s_margin_m"])
                    if link.length <= 2 * m:
                        fails["link_too_short"] += 1
                        continue
                    s = rng.uniform(m, link.length - m)
                    x, y, z, yaw = link.at(s)
                    right = -geo.left_normal(yaw)
                    for lat in sorted(pk["lateral_offsets_m"], reverse=True):      # 가능한 한 오른쪽 가장자리로
                        px, py = np.array([x, y]) + right * float(lat)
                        c = self.vs.corners(px, py, yaw, size, off)
                        if imap.drivable is not None and not imap.drivable.contains_all(
                                geo.box_samples(self.vs.corners(px, py, yaw, size, off, margin))):
                            continue
                        break
                    else:
                        fails["outside_drivable_area"] += 1
                        continue
                    cg = self.vs.corners(px, py, yaw, size, off, gap)
                    if any(geo.obb_intersect(cg, b) for b in mv_boxes + boxes):
                        fails["overlap_vehicle"] += 1
                        continue
                    rc = float(pk["min_route_clearance_m"])
                    if any(geo.polyline_polygon_min_dist(r, c) < rc for r in route_pts) if hasattr(geo, "polyline_polygon_min_dist") \
                            else any(min(geo.point_polyline_dist(q, r) for q in c) < rc for r in route_pts):
                        fails["too_close_to_moving_route"] += 1
                        continue
                    pc = float(pk["min_ped_clearance_m"])
                    if any(geo.segment_polygon_dist(np.asarray(p["start"][:2], float), np.asarray(p["end"][:2], float), c) < pc
                           for p in peds):
                        fails["too_close_to_pedestrian"] += 1
                        continue
                    zi = self.zone(c)
                    if zi["restricted"] != (kind == "illegal"):
                        fails[f"zone_mismatch_{kind}"] += 1
                        continue
                    ok = (lid, s, name, size, off, (float(px), float(py), float(z), float(yaw)), float(lat), c, zi)
                    break
                if ok is None:
                    continue
                lid, s, name, size, off, pose, lat, c, zi = ok
                k = id_start + len(placed)
                placed.append({
                    "vehicle_id": f"park_{k:02d}", "model": name, "size_lwh_m": [round(v, 3) for v in size],
                    "center_offset_fl_m": [round(v, 3) for v in off], "spawn_link": lid, "s_m": round(s, 3),
                    "lateral_offset_m": round(lat, 2), "x": round(pose[0], 3), "y": round(pose[1], 3),
                    "z": round(pose[2], 3), "yaw_deg": round(pose[3], 3), "parking": kind, "zone": zi,
                    "behavior": {"type": "illegal_parking", **{k2: zi[k2] for k2 in ("reasons", "crosswalk_id")}} if kind == "illegal" else None,
                    "footprint": np.round(c, 3).tolist()})
                boxes.append(self.vs.corners(pose[0], pose[1], pose[3], size, off, gap))
                diag["placed"][kind] += 1
        diag["fail_reasons"] = dict(fails)
        return placed, diag
