"""보행자 Spawn / 횡단 경로 생성 (차량 Link 기반 로직과 분리).

정상 횡단 : MGeo singlecrosswalk 줄무늬(긴 축 = 횡단 방향)의 양쪽 변 중점 사이를 이동.
            변 중점 계산은 AIMDrive MGeoMapLoader._crosswalk_spawn_info_from_points 결과를 그대로 사용.
무단횡단 : 진입/진출 링크의 중심선에서 법선 방향으로 주행가능 폴리곤(road_mesh_out_line) 경계까지 탐색해
            횡단선을 만들고, 횡단보도/교차로 내부와 충분히 떨어진 곳만 허용.

보행자 시작/끝점은 횡단보도 변 또는 주행가능 영역 경계에서 도로면 안쪽으로 inset 한 점이다
(인도 영역은 MGeo 에 없으므로 인도 위 좌표를 추측하지 않는다).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path

from . import geometry as geo
from .intersection_map import IntersectionMap


@dataclass
class PedestrianSpawn:
    ped_id: str
    model: str
    kind: str                     # "crosswalk" | "jaywalk" | "waiting"
    start: tuple                  # (x, y, z)
    end: tuple
    heading_deg: float
    distance_m: float
    speed_mps: float
    start_delay_s: float
    crosswalk_id: str | None = None
    single_crosswalk_id: str | None = None
    arm: str | None = None
    ref_link: str | None = None
    ref_s_m: float | None = None
    crossing_width_m: float | None = None
    target_vehicle: str | None = None       # 양보 위반 유도용 보행자: 이 차량의 경로를 가로지른다
    conflict: dict | None = None            # {conflict_xy, t_vehicle_s, t_ped_s, lead_s, ...} (계획 시각, 검증/라벨용)
    wait_s: float = 0.0                     # kind="waiting": 등장 후 이 시간 동안 start(대기 위치)에 서 있다가 건너기 시작한다
    waiting: dict | None = None             # {crossing_start_xy, back_m, dist_to_crosswalk_m, mode, t_walk_start_s, ...}
    gate_vehicles: list = field(default_factory=list)  # 우연히 겹치지 않게: 이 차량들이 횡단보도를 *벗어난 것이 관측된 뒤에* 출발한다 (runner 가 확인)


def route_polyline(imap: IntersectionMap, links: list):
    """경로 링크 중심선을 이어 붙인 (N,2) 점열과 누적 길이. 경로 시작 = 첫 링크 시작(차량 s_m 의 기준)."""
    pts: list = []
    for lid in links:
        p = imap.links[lid].points[:, :2]
        pts.extend(p.tolist() if not pts or not np.allclose(pts[-1], p[0], atol=0.05) else p[1:].tolist())
    pts = np.asarray(pts, float)
    return pts, geo.cumulative(pts)


class PedestrianSpawner:
    def __init__(self, imap: IntersectionMap, cfg: dict, profiles: dict):
        self.imap, self.cfg = imap, cfg
        self.pcfg = cfg["pedestrians"]
        self.models = [m for m in self.pcfg["models"]
                       if profiles.get(m, {}).get("kind") == "pedestrian"]
        self.skipped_models = [m for m in self.pcfg["models"] if m not in self.models]
        if not self.models:
            raise RuntimeError("pedestrians.models 중 profiles.json 에 등록된 보행자가 없다")

    # ------------------------------------------------------------------ 신호/차량 문맥 (generate 가 차량 확정 후 설정)
    def set_context(self, walk_ids, vehicles, green_arms):
        """walk_ids: 보행 가능한 횡단보도 idx 집합 (None 이면 제한 없음). vehicles/green_arms: 최종 확정된 차량과 녹색 접근로."""
        self._walk = None if walk_ids is None else set(walk_ids)
        self._ctx_vehicles = list(vehicles or [])
        self._green = set(green_arms or ())
        self._route_cache = {}

    def _is_walk(self, cw) -> bool:
        walk = getattr(self, "_walk", None)
        return walk is None or cw.idx in walk

    def _moving_vehicles(self):
        """실제로 횡단보도를 지나가는 차량: 녹색 접근로 차량 + 적색을 무시하는 위반 차량. (적색 접근로 일반 차량은 정지선에서 선다)"""
        out = []
        for v in getattr(self, "_ctx_vehicles", []):
            b = (v.behavior or {}).get("type")
            if v.entry_arm in getattr(self, "_green", ()) or b in ("run_red_light", "right_turn_red_no_stop"):
                out.append(v)
        return out

    def _veh_arcs(self, v):
        cache = getattr(self, "_route_cache", None)
        if cache is None:
            cache = self._route_cache = {}
        if v.vehicle_id not in cache:
            pts, cum = route_polyline(self.imap, v.route_links)
            arcs = np.arange(0.0, cum[-1], 0.1)
            cache[v.vehicle_id] = (arcs, np.stack([np.interp(arcs, cum, pts[:, 0]), np.interp(arcs, cum, pts[:, 1])], 1))
        return cache[v.vehicle_id]

    def unsafe_intervals(self, poly) -> list:
        """이 줄무늬를 지나가는 차량들의 점유 시간 구간 [(a, b)...]. 보행자가 이 구간과 겹치게 건너면 양보 위반이 우연히 생긴다."""
        cc = self.pcfg["clean"]
        m = float(cc["margin_s"])
        extra_turn = float(self.pcfg["waiting"]["turn_extra_s"])
        out = []
        for v in self._moving_vehicles():
            arcs, xy = self._veh_arcs(v)
            ins = np.flatnonzero(Path(poly).contains_points(xy))
            ins = ins[arcs[ins] > v.s_m]
            if ins.size == 0:
                continue
            front = v.size_lwh_m[0] / 2 + v.center_offset_fl_m[0]
            rear = v.size_lwh_m[0] - front
            vv = max(v.target_speed_kph, 1.0) / 3.6
            t_in = (arcs[ins[0]] - front - v.s_m) / vv
            t_clear = (arcs[ins[-1]] + rear - v.s_m) / vv
            out.append((t_in - m, t_clear + (extra_turn if v.maneuver != "straight" else 0.0) + m, v.vehicle_id))
        return out

    def _clean_start(self, rng, poly, dur_s, lo, hi, default):
        """보행자가 횡단보도를 점유하는 [t, t+dur_s] 가 차량 점유 구간과 겹치지 않는 시작 시각을 고른다.
        지나가는 차량이 없으면 default 그대로. 못 찾으면 None."""
        iv = self.unsafe_intervals(poly)
        if not iv:
            return default, []
        for _ in range(int(self.pcfg["clean"]["tries"])):
            t = rng.uniform(lo, hi)
            if all(t + dur_s <= a or t >= b for a, b, _v in iv):
                # 계획상 보행자보다 *먼저* 지나가는 차량은 실제로 지나갔는지 확인한 뒤 출발(NPC 가 서거나 늦으면 계획 시각이 밀리므로)
                return round(t, 2), sorted({v for a, b, v in iv if b <= t})
        return None, []

    # ------------------------------------------------------------------ validation helpers
    def _vehicle_clearance_ok(self, a, b, vehicle_footprints) -> bool:
        lim = float(self.pcfg["min_vehicle_clearance_m"])
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        for fp in vehicle_footprints:
            fp = np.asarray(fp, float)
            if geo.segment_polygon_dist(a, b, fp, step=0.5) < lim:
                return False
        return True

    def _ped_separation_ok(self, a, placed, lim: float | None = None) -> bool:
        lim = float(self.pcfg["min_ped_separation_m"]) if lim is None else lim
        return all(np.hypot(a[0] - p.start[0], a[1] - p.start[1]) >= lim for p in placed)

    def _attrs(self, rng):
        return (rng.choice(self.models),
                round(rng.uniform(*self.pcfg["speed_mps"]), 2),
                round(rng.uniform(*self.pcfg["start_delay_s"]), 2))

    # ------------------------------------------------------------------ crosswalk
    def _crosswalk_one(self, rng, vehicle_footprints, placed, fails):
        cws = [c for c in self.imap.crosswalks.values() if c.arm and self._is_walk(c)]
        if not cws:
            fails["no_walk_crosswalk"] += 1
            return None
        cw = rng.choice(cws)
        sid = rng.choice(sorted(cw.stripes))
        sx, sy, ex, ey, z, dx, dy, dist = cw.stripe_paths[sid]
        poly = cw.stripes[sid]
        n = np.array([-dy, dx])
        width = float(np.ptp(poly @ n))
        half = max(width / 2 - float(self.pcfg["crosswalk_lateral_margin_m"]), 0.0)
        jit = rng.uniform(-half, half)
        inset = float(self.pcfg["crosswalk_start_inset_m"])
        d = np.array([dx, dy])
        s0 = np.array([sx, sy]) + d * inset + n * jit
        e0 = np.array([ex, ey]) - d * inset + n * jit
        if rng.random() < 0.5:                       # 방향 랜덤화
            s0, e0 = e0, s0
        P = Path(poly)
        if not (P.contains_point(s0) and P.contains_point(e0)):
            fails["crosswalk_endpoint_outside_stripe"] += 1
            return None
        if not self._vehicle_clearance_ok(s0, e0, vehicle_footprints):
            fails["crosswalk_too_close_to_vehicle"] += 1
            return None
        if not self._ped_separation_ok(s0, placed):
            fails["crosswalk_ped_overlap"] += 1
            return None
        model, speed, delay = self._attrs(rng)
        gate = []
        if hasattr(self, "_ctx_vehicles"):
            dur = float(np.linalg.norm(e0 - s0)) / speed
            ext = float((self.cfg.get("live", {}).get("ped_exit_extension_m") or {}).get("crosswalk", 0.0)) / speed
            hi = min(float(self.pcfg["clean"]["max_start_delay_s"]),
                     float(self.cfg.get("live", {}).get("duration_s", 25.0)) - dur - ext - 1.0)
            delay, gate = self._clean_start(rng, poly, dur, 0.0, max(hi, 0.0), delay)
            if delay is None:
                fails["crosswalk_vehicle_overlap"] += 1
                return None
        head = math.degrees(math.atan2(e0[1] - s0[1], e0[0] - s0[0]))
        return PedestrianSpawn(
            ped_id="", model=model, kind="crosswalk", start=(round(s0[0], 3), round(s0[1], 3), round(z, 3)),
            end=(round(e0[0], 3), round(e0[1], 3), round(z, 3)), heading_deg=round(head, 2),
            distance_m=round(float(np.linalg.norm(e0 - s0)), 2), speed_mps=speed, start_delay_s=delay,
            crosswalk_id=cw.idx, single_crosswalk_id=sid, arm=cw.arm, crossing_width_m=round(dist, 2),
            gate_vehicles=gate)

    # ------------------------------------------------------------------ jaywalk
    def _scan_boundary(self, p, normal, max_d, step=0.1):
        """p 에서 normal 방향으로 주행가능 영역을 벗어나기 직전 거리. 못 찾으면 None (벡터화)."""
        ds = np.arange(step, max_d + step / 2, step)
        inside = self.imap.drivable.contains(p[None, :] + ds[:, None] * normal[None, :])
        out = np.flatnonzero(~inside)
        if out.size == 0:
            return None
        return float(ds[out[0]] - step)

    def _jaywalk_one(self, rng, vehicle_footprints, placed, fails):
        jc = self.pcfg["jaywalk"]
        imap = self.imap
        if imap.drivable is None:
            fails["no_drivable_mesh"] += 1
            return None
        roles = set(jc["link_roles"])
        cand = [i for i, (r, why) in imap.link_role.items() if why in roles]
        if not cand:
            fails["no_candidate_link"] += 1
            return None
        lid = rng.choice(sorted(cand))
        link = imap.links[lid]
        m = float(jc["s_margin_m"])
        if link.length <= 2 * m:
            fails["link_too_short"] += 1
            return None
        s = rng.uniform(m, link.length - m)
        x, y, z, yaw = link.at(s)
        c = np.array([x, y])
        nrm = geo.left_normal(yaw)
        dl = self._scan_boundary(c, nrm, float(jc["max_half_width_m"]))
        dr_ = self._scan_boundary(c, -nrm, float(jc["max_half_width_m"]))
        if dl is None or dr_ is None:
            fails["no_road_boundary_found"] += 1
            return None
        inset = float(jc["edge_inset_m"])
        width = dl + dr_
        if width < float(jc["min_width_m"]):
            fails["road_too_narrow"] += 1
            return None
        a, b = c + nrm * (dl - inset), c - nrm * (dr_ - inset)
        if rng.random() < 0.5:
            a, b = b, a
        # 횡단보도 / 교차로 내부와 충분히 떨어진 곳만
        for cw in imap.crosswalks.values():
            for poly in cw.stripes.values():
                if geo.segment_polygon_dist(a, b, poly) < float(jc["min_crosswalk_clearance_m"]):
                    fails["near_crosswalk"] += 1
                    return None
        for ji in imap.junction_links:
            if geo.segment_polyline_dist(a, b, imap.links[ji].points) < float(jc["min_junction_clearance_m"]):
                fails["near_junction_link"] += 1
                return None
        if not self._vehicle_clearance_ok(a, b, vehicle_footprints):
            fails["jaywalk_too_close_to_vehicle"] += 1
            return None
        if not self._ped_separation_ok(a, placed):
            fails["jaywalk_ped_overlap"] += 1
            return None
        model, speed, delay = self._attrs(rng)
        head = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        arm = imap.entry_to_arm.get(link.to_node) or imap.exit_to_arm.get(link.from_node)
        return PedestrianSpawn(
            ped_id="", model=model, kind="jaywalk", start=(round(a[0], 3), round(a[1], 3), round(z, 3)),
            end=(round(b[0], 3), round(b[1], 3), round(z, 3)), heading_deg=round(head, 2),
            distance_m=round(float(np.linalg.norm(b - a)), 2), speed_mps=speed, start_delay_s=delay,
            arm=arm, ref_link=lid, ref_s_m=round(s, 2), crossing_width_m=round(width, 2))

    # ------------------------------------------------------------------ 양보 위반 유도 (차량 경로 기준 횡단보도 보행자)
    def conflict_pedestrian(self, v, vehicle_footprints, placed, rng, ycfg, fails):
        """차량 v 의 경로가 지나가는 횡단보도 줄무늬를 골라, 앞 범퍼가 교차점에 도착하기 lead_s 초 전에 보행자가 그 지점을 지나가게 한다.

        보행자는 줄무늬 긴 축(횡단 방향)으로 걷고, 횡단선은 차량 경로와 교차하도록 줄무늬 폭 방향 위치(jit)를 정한다.
        시작 지연 = 차량 도착시각 - lead_s - (시작점→교차점 보행시간). 가능한 (횡단보도, 줄무늬, 방향) 중 지연이 가장 이른 순서로 고른다.
        차량은 시작 시각부터 target_speed 로 등속 주행한다고 가정한다 (실측: 출발 즉시 목표 속도).
        """
        imap = self.imap
        poly_r, cum = route_polyline(imap, v.route_links)
        front = v.size_lwh_m[0] / 2 + v.center_offset_fl_m[0]
        v_veh = max(v.target_speed_kph, 1.0) / 3.6
        step = 0.1
        arcs = np.arange(0.0, cum[-1], step)
        xy = np.stack([np.interp(arcs, cum, poly_r[:, 0]), np.interp(arcs, cum, poly_r[:, 1])], 1)
        model, speed, _ = self._attrs(rng)
        lead = float(ycfg["lead_s"])
        lo, hi = float(ycfg["min_start_delay_s"]), float(ycfg["max_start_delay_s"])
        inset = float(self.pcfg["crosswalk_start_inset_m"])
        options = []
        for cw in imap.crosswalks.values():
            if not cw.arm or not self._is_walk(cw):                   # 보행자 신호가 '정지'인 횡단보도에서는 건너지 않는다
                continue
            for sid in sorted(cw.stripes):
                poly = cw.stripes[sid]
                ins = np.flatnonzero(Path(poly).contains_points(xy))
                ins = ins[arcs[ins] > v.s_m]                          # 이미 지나간 구간은 제외
                if ins.size == 0:
                    continue
                k = ins[ins.size // 2]
                P, a_c = xy[k], float(arcs[k])
                sx, sy, ex, ey, z, dx, dy, dist = cw.stripe_paths[sid]
                d = np.array([dx, dy])
                n = np.array([-dy, dx])
                width = float(np.ptp(poly @ n))
                half = max(width / 2 - float(self.pcfg["crosswalk_lateral_margin_m"]), 0.0)
                jit = float((P - np.array([sx, sy])) @ n)
                if abs(jit) > half + 0.3:
                    fails["yield_route_outside_stripe_width"] += 1
                    continue
                jit = float(np.clip(jit, -half, half))
                a0 = np.array([sx, sy]) + d * inset + n * jit
                b0 = np.array([ex, ey]) - d * inset + n * jit
                P_ped = a0 + d * float((P - a0) @ d)                 # 횡단선 위 교차점
                t_b = (a_c - front - v.s_m) / v_veh                  # 앞 범퍼가 교차점에 도착하는 시각
                for s0, e0 in ((a0, b0), (b0, a0)):
                    walk = float(np.linalg.norm(P_ped - s0))
                    remain = float(np.linalg.norm(e0 - P_ped))
                    delay = t_b - lead - walk / speed
                    if not (lo <= delay <= hi) or remain < lead * speed + 1.0:
                        fails["yield_timing_infeasible"] += 1
                        continue
                    if not (Path(poly).contains_point(s0) and Path(poly).contains_point(e0)):
                        fails["crosswalk_endpoint_outside_stripe"] += 1
                        continue
                    options.append((delay, cw, sid, z, s0, e0, P_ped, walk, t_b))
        options.sort(key=lambda o: (o[0], o[2]))
        for delay, cw, sid, z, s0, e0, P_ped, walk, t_b in options:
            if not self._vehicle_clearance_ok(s0, e0, vehicle_footprints):
                fails["yield_ped_too_close_to_vehicle"] += 1
                continue
            if not self._ped_separation_ok(s0, placed):
                fails["yield_ped_overlap"] += 1
                continue
            head = math.degrees(math.atan2(e0[1] - s0[1], e0[0] - s0[0]))
            return PedestrianSpawn(
                ped_id="", model=model, kind="crosswalk", start=(round(s0[0], 3), round(s0[1], 3), round(z, 3)),
                end=(round(e0[0], 3), round(e0[1], 3), round(z, 3)), heading_deg=round(head, 2),
                distance_m=round(float(np.linalg.norm(e0 - s0)), 2), speed_mps=speed, start_delay_s=round(delay, 2),
                crosswalk_id=cw.idx, single_crosswalk_id=sid, arm=cw.arm,
                crossing_width_m=round(float(cw.stripe_paths[sid][7]), 2), target_vehicle=v.vehicle_id,
                conflict={"conflict_xy": [round(float(P_ped[0]), 2), round(float(P_ped[1]), 2)],
                          "t_vehicle_front_s": round(t_b, 2), "t_ped_at_conflict_s": round(delay + walk / speed, 2),
                          "lead_s": lead, "vehicle_speed_kph": v.target_speed_kph})
        return None

    # ------------------------------------------------------------------ 대기 보행자 (횡단하려는 보행자)
    def _waiting_spawn(self, cw, sid, z, s0, e0, delay, wait_s, speed, model, rng, vehicle_footprints, placed, fails, mode,
                       extra=None, target_vehicle=None, conflict=None):
        """횡단 시작점 s0 -> 끝점 e0. 대기 위치 = s0 에서 횡단 반대 방향으로 주행가능 영역 경계까지 간 뒤 curb_margin_m 더 나간 점."""
        wc = self.pcfg["waiting"]
        imap = self.imap
        if imap.drivable is None:
            fails["no_drivable_mesh"] += 1
            return None
        dc = (e0 - s0) / float(np.linalg.norm(e0 - s0))
        back = self._scan_boundary(s0, -dc, float(wc["max_back_m"]))
        if back is None:
            fails["waiting_no_curb_found"] += 1
            return None
        w = s0 - dc * (back + float(wc["curb_margin_m"]))
        if imap.drivable.contains(w[None, :]).any():
            fails["waiting_pos_on_road"] += 1
            return None
        poly = cw.stripes[sid]
        dist = float(geo.point_polygon_dist(w, poly))
        if dist > float(wc["max_dist_to_crosswalk_m"]):
            fails["waiting_too_far_from_crosswalk"] += 1
            return None
        if not self._vehicle_clearance_ok(w, e0, vehicle_footprints):
            fails["waiting_too_close_to_vehicle"] += 1
            return None
        if not self._ped_separation_ok(w, placed, float(wc["min_separation_m"])):
            fails["waiting_ped_overlap"] += 1
            return None
        head = math.degrees(math.atan2(e0[1] - w[1], e0[0] - w[0]))
        info = {"mode": mode, "crossing_start_xy": [round(float(s0[0]), 3), round(float(s0[1]), 3)], "back_m": round(back, 2),
                "dist_to_crosswalk_m": round(dist, 2), "t_walk_start_s": round(delay + wait_s, 2)}
        info.update(extra or {})
        return PedestrianSpawn(
            ped_id="", model=model, kind="waiting", start=(round(float(w[0]), 3), round(float(w[1]), 3), round(z, 3)),
            end=(round(float(e0[0]), 3), round(float(e0[1]), 3), round(z, 3)), heading_deg=round(head, 2),
            distance_m=round(float(np.linalg.norm(e0 - w)), 2), speed_mps=speed, start_delay_s=round(delay, 2),
            crosswalk_id=cw.idx, single_crosswalk_id=sid, arm=cw.arm, crossing_width_m=round(float(cw.stripe_paths[sid][7]), 2),
            target_vehicle=target_vehicle, conflict=conflict, wait_s=round(wait_s, 2), waiting=info)

    def _waiting_one(self, rng, vehicle_footprints, placed, fails):
        wc = self.pcfg["waiting"]
        cws = [c for c in self.imap.crosswalks.values() if c.arm and self._is_walk(c)]
        if not cws:
            fails["no_walk_crosswalk"] += 1
            return None
        cw = rng.choice(cws)
        sid = rng.choice(sorted(cw.stripes))
        sx, sy, ex, ey, z, dx, dy, dist = cw.stripe_paths[sid]
        poly = cw.stripes[sid]
        n = np.array([-dy, dx])
        width = float(np.ptp(poly @ n))
        half = max(width / 2 - float(self.pcfg["crosswalk_lateral_margin_m"]), 0.0)
        jit = rng.uniform(-half, half)
        inset = float(self.pcfg["crosswalk_start_inset_m"])
        d = np.array([dx, dy])
        s0 = np.array([sx, sy]) + d * inset + n * jit
        e0 = np.array([ex, ey]) - d * inset + n * jit
        if rng.random() < 0.5:
            s0, e0 = e0, s0
        P = Path(poly)
        if not (P.contains_point(s0) and P.contains_point(e0)):
            fails["crosswalk_endpoint_outside_stripe"] += 1
            return None
        model, speed, _ = self._attrs(rng)
        delay = round(rng.uniform(*wc["start_delay_s"]), 2)
        wait = round(rng.uniform(*wc["wait_s"]), 2)
        iv = self.unsafe_intervals(poly) if hasattr(self, "_ctx_vehicles") else []
        if iv:
            # 건너기 시작 시각(= delay + wait)부터 횡단 시간 동안이 지나가는 차량 점유 구간과 겹치지 않게 (delay, wait) 를 다시 뽑는다
            dur = float(np.linalg.norm(e0 - s0)) / speed
            ok = None
            for _ in range(int(self.pcfg["clean"]["tries"])):
                dl, wt = rng.uniform(*wc["start_delay_s"]), rng.uniform(*wc["wait_s"])
                t = dl + wt
                # 등장(dl)부터 횡단이 끝날 때까지 차량이 이 횡단보도를 지나가지 않아야 한다 (대기 중 통과 = 대기 보행자 미양보 라벨)
                if all(t + dur <= lo or dl >= hi_ for lo, hi_, _v in iv):
                    ok = (round(dl, 2), round(wt, 2))
                    break
            if ok is None:
                fails["waiting_vehicle_overlap"] += 1
                return None
            delay, wait = ok
        return self._waiting_spawn(cw, sid, z, s0, e0, delay, wait, speed, model, rng, vehicle_footprints, placed, fails,
                                   "independent")

    def waiting_conflict_pedestrian(self, v, vehicle_footprints, placed, rng, ycfg, fails):
        """차량 v 의 경로가 지나가는 횡단보도 줄무늬 한쪽 끝에서 보행자가 대기한다. 차량이 횡단보도를 완전히 벗어난 뒤(+post_clear_s,
        좌/우회전은 +turn_extra_s) 건너기 시작하므로, 차량이 지나가는 동안 보행자는 계속 대기 중이다(= 양보받지 못한 횡단 대기 보행자)."""
        wc = self.pcfg["waiting"]
        imap = self.imap
        poly_r, cum = route_polyline(imap, v.route_links)
        front = v.size_lwh_m[0] / 2 + v.center_offset_fl_m[0]
        rear = v.size_lwh_m[0] - front
        v_veh = max(v.target_speed_kph, 1.0) / 3.6
        arcs = np.arange(0.0, cum[-1], 0.1)
        xy = np.stack([np.interp(arcs, cum, poly_r[:, 0]), np.interp(arcs, cum, poly_r[:, 1])], 1)
        model, speed, _ = self._attrs(rng)
        lo = float(ycfg["min_start_delay_s"])
        inset = float(self.pcfg["crosswalk_start_inset_m"])
        extra = float(wc["turn_extra_s"]) if v.maneuver != "straight" else 0.0
        options = []
        for cw in imap.crosswalks.values():
            if not cw.arm or not self._is_walk(cw):
                continue
            for sid in sorted(cw.stripes):
                poly = cw.stripes[sid]
                ins = np.flatnonzero(Path(poly).contains_points(xy))
                ins = ins[arcs[ins] > v.s_m]
                if ins.size == 0:
                    continue
                a_in, a_out = float(arcs[ins[0]]), float(arcs[ins[-1]])
                sx, sy, ex, ey, z, dx, dy, dist = cw.stripe_paths[sid]
                d = np.array([dx, dy])
                n = np.array([-dy, dx])
                width = float(np.ptp(poly @ n))
                half = max(width / 2 - float(self.pcfg["crosswalk_lateral_margin_m"]), 0.0)
                P = xy[ins[ins.size // 2]]
                jit = float(np.clip((P - np.array([sx, sy])) @ n, -half, half))
                a0 = np.array([sx, sy]) + d * inset + n * jit
                b0 = np.array([ex, ey]) - d * inset + n * jit
                t_in = (a_in - front - v.s_m) / v_veh                  # 앞 범퍼가 횡단보도에 닿는 시각
                t_clear = (a_out + rear - v.s_m) / v_veh               # 뒤 범퍼가 횡단보도를 벗어나는 시각
                t_walk = t_clear + float(wc["post_clear_s"]) + extra
                delay = max(lo, t_in - float(wc["pre_visible_s"]))
                if t_walk > float(wc["max_walk_start_s"]) or t_walk - delay < 1.0:
                    fails["waiting_timing_infeasible"] += 1
                    continue
                for s0, e0 in ((a0, b0), (b0, a0)):
                    if not (Path(poly).contains_point(s0) and Path(poly).contains_point(e0)):
                        fails["crosswalk_endpoint_outside_stripe"] += 1
                        continue
                    options.append((t_walk, delay, cw, sid, z, s0, e0, t_in, t_clear))
        # 우회전 차량은 '회전 후 나오는(진출) 횡단보도'의 대기 보행자를 우선한다 (우회전 중 횡단보도 보행자 미양보가 대표 위반).
        # 진출 횡단보도가 불가능하면(타이밍/위치) 기존처럼 가장 빨리 통과하는 횡단보도로 대체한다.
        prefer_exit = bool(wc.get("right_turn_prefer_exit_crosswalk", True)) and v.maneuver == "right"
        options.sort(key=lambda o: (0 if (prefer_exit and o[2].arm == v.exit_arm) else 1, o[0], o[3]))
        for t_walk, delay, cw, sid, z, s0, e0, t_in, t_clear in options:
            ped = self._waiting_spawn(
                cw, sid, z, s0, e0, delay, t_walk - delay, speed, model, rng, vehicle_footprints, placed, fails, "vehicle_conflict",
                extra={"t_vehicle_front_enter_s": round(t_in, 2), "t_vehicle_clear_s": round(t_clear, 2),
                       "post_clear_s": float(wc["post_clear_s"]), "turn_extra_s": extra, "vehicle_speed_kph": v.target_speed_kph},
                target_vehicle=v.vehicle_id)
            if ped is not None:
                return ped
        return None

    def spawn_waiting(self, n: int, rng: random.Random, vehicle_footprints: list, placed: list):
        """독립 대기 보행자 n 명 (차량 경로와 무관한 시각/위치). placed 는 기존 보행자 목록(간격 검사용); 새 보행자만 돌려준다."""
        out: list = []
        fails = Counter()
        attempts = int(self.pcfg["jaywalk"]["max_attempts"])
        for _ in range(n):
            for _try in range(attempts):
                p = self._waiting_one(rng, vehicle_footprints, placed + out, fails)
                if p is not None:
                    out.append(p)
                    break
        return out, {"requested": n, "placed": len(out), "fail_reasons": dict(fails)}

    # ------------------------------------------------------------------ public
    def spawn(self, n_crosswalk: int, n_jaywalk: int, rng: random.Random, vehicle_footprints: list):
        placed: list[PedestrianSpawn] = []
        fails = Counter()
        diag = {"requested": {"crosswalk": n_crosswalk, "jaywalk": n_jaywalk}, "placed": {}, "fail_reasons": {},
                "skipped_models": self.skipped_models}
        attempts = int(self.pcfg["jaywalk"]["max_attempts"])
        for kind, n, fn in (("crosswalk", n_crosswalk, self._crosswalk_one),
                            ("jaywalk", n_jaywalk, self._jaywalk_one)):
            got = 0
            for _ in range(n):
                for _try in range(attempts):
                    p = fn(rng, vehicle_footprints, placed, fails)
                    if p is not None:
                        p.ped_id = f"ped_{len(placed):02d}"
                        placed.append(p)
                        got += 1
                        break
            diag["placed"][kind] = got
        diag["fail_reasons"] = dict(fails)
        return placed, diag
