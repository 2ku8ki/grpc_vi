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
    kind: str                     # "crosswalk" | "jaywalk"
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

    # ------------------------------------------------------------------ validation helpers
    def _vehicle_clearance_ok(self, a, b, vehicle_footprints) -> bool:
        lim = float(self.pcfg["min_vehicle_clearance_m"])
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        for fp in vehicle_footprints:
            fp = np.asarray(fp, float)
            if geo.segment_polygon_dist(a, b, fp, step=0.5) < lim:
                return False
        return True

    def _ped_separation_ok(self, a, placed) -> bool:
        lim = float(self.pcfg["min_ped_separation_m"])
        return all(np.hypot(a[0] - p.start[0], a[1] - p.start[1]) >= lim for p in placed)

    def _attrs(self, rng):
        return (rng.choice(self.models),
                round(rng.uniform(*self.pcfg["speed_mps"]), 2),
                round(rng.uniform(*self.pcfg["start_delay_s"]), 2))

    # ------------------------------------------------------------------ crosswalk
    def _crosswalk_one(self, rng, vehicle_footprints, placed, fails):
        cws = [c for c in self.imap.crosswalks.values() if c.arm]
        if not cws:
            fails["no_crosswalk"] += 1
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
        head = math.degrees(math.atan2(e0[1] - s0[1], e0[0] - s0[0]))
        return PedestrianSpawn(
            ped_id="", model=model, kind="crosswalk", start=(round(s0[0], 3), round(s0[1], 3), round(z, 3)),
            end=(round(e0[0], 3), round(e0[1], 3), round(z, 3)), heading_deg=round(head, 2),
            distance_m=round(float(np.linalg.norm(e0 - s0)), 2), speed_mps=speed, start_delay_s=delay,
            crosswalk_id=cw.idx, single_crosswalk_id=sid, arm=cw.arm, crossing_width_m=round(dist, 2))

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
            if not cw.arm:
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
