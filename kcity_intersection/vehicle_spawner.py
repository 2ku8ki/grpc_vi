"""MGeo Link 기반 NPC 차량 Spawn 샘플링.

좌표 박스에서의 uniform random 이 아니라:
  spawn 가능 링크(진입 링크[+설정 시 상류]) 선택 → 그 링크에서 실제 연결이 확인되는 경로 선택
  → 링크 중심선 arclength s 샘플링 → AIMDrive interpolate_on_polyline 으로 x,y,z,yaw 결정
  → 차량 외곽 전체가 주행가능 폴리곤 및 링크 폭 안인지, 다른 차량/예약 영역과 겹치지 않는지 검증.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from .intersection_map import IntersectionMap


@dataclass
class VehicleSpawn:
    vehicle_id: str
    model: str
    size_lwh_m: tuple
    center_offset_fl_m: tuple
    spawn_link: str
    s_m: float
    x: float
    y: float
    z: float
    yaw_deg: float
    entry_arm: str
    exit_arm: str
    maneuver: str
    entry_link: str
    junction_link: str
    exit_link: str
    route_links: list
    route_length_m: float
    target_speed_kph: float
    behavior: dict | None = None
    footprint: list = field(default_factory=list)   # 외곽 4 꼭짓점 [[x,y],...]


class VehicleSpawner:
    def __init__(self, imap: IntersectionMap, cfg: dict, profiles: dict):
        self.imap = imap
        self.cfg = cfg
        self.scfg = cfg["spawn"]
        self.models = []
        missing = []
        for name in self.scfg["vehicle_models"]:
            p = profiles.get(name)
            if p and p.get("kind") == "vehicle":
                self.models.append((name, tuple(p["size_lwh_m"]), tuple(p["center_offset_flu_m"][:2])))
            else:
                missing.append(name)
        if not self.models:
            raise RuntimeError("spawn.vehicle_models 중 profiles.json 에 크기가 있는 차량이 없다")
        self.skipped_models = missing

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def corners(x, y, yaw, size, off, grow=0.0):
        return geo.box_corners(x, y, yaw, size[0] + 2 * grow, size[1] + 2 * grow, off)

    def check(self, link_id: str, s: float, size, off, placed_boxes: list, reserved: list):
        """(ok, reason, pose, corners). reason 은 실패 원인 식별자."""
        link = self.imap.links[link_id]
        x, y, z, yaw = link.at(s)
        margin = float(self.scfg["footprint_margin_m"])
        c = self.corners(x, y, yaw, size, off)
        # 1) 주행가능 영역 (외곽 + 모든 구멍 제외) — 차량 전체
        if self.imap.drivable is not None:
            if not self.imap.drivable.contains_all(geo.box_samples(self.corners(x, y, yaw, size, off, margin))):
                return False, "outside_drivable_area", None, c
        # 2) 링크 폭 (차로 안)
        lim = link.width / 2 + float(self.scfg["lane_tolerance_m"])
        if max(geo.point_polyline_dist(p, link.points) for p in c) > lim:
            return False, "outside_lane_width", None, c
        # 3) 다른 차량 / 예약 영역
        gap = float(self.scfg["min_bumper_gap_m"]) / 2
        cg = self.corners(x, y, yaw, size, off, gap)
        for other in placed_boxes:
            if geo.obb_intersect(cg, other):
                return False, "overlap_vehicle", None, c
        for other in reserved:
            if geo.obb_intersect(cg, other):
                return False, "overlap_reserved", None, c
        return True, "ok", (x, y, z, yaw), c

    def reserved_boxes(self, extra: list | None = None) -> list:
        out = []
        for r in list(self.scfg.get("reserved_footprints") or []) + list(extra or []):
            x, y, yaw, l, w = map(float, r)
            out.append(geo.box_corners(x, y, yaw, l, w))
        return out

    # ------------------------------------------------------------------ sampling
    def spawn(self, count: int, rng: random.Random, speed_kph: tuple, maneuver_weights: dict,
              extra_reserved: list | None = None):
        """count 대의 VehicleSpawn 과 진단 정보를 반환. 못 채우면 diagnostics 에 이유를 남긴다."""
        imap = self.imap
        reserved = self.reserved_boxes(extra_reserved)
        spawn_links = sorted(imap.spawn_links())
        routes_by_link = {l: imap.routes_for(l) for l in spawn_links}
        placed, boxes, fails = [], [], Counter()
        gap = float(self.scfg["min_bumper_gap_m"]) / 2
        diag = {"requested": count, "placed": 0, "fail_reasons": {}, "skipped_models": self.skipped_models}

        for k in range(count):
            ok_vehicle = None
            for _ in range(int(self.scfg["max_attempts"])):
                link_id = rng.choice(spawn_links)
                routes = routes_by_link[link_id]
                if not routes:
                    fails["no_connected_route"] += 1
                    continue
                w = [max(float(maneuver_weights.get(r.maneuver, 0.0)), 0.0) for r in routes]
                if sum(w) <= 0:
                    fails["no_route_with_positive_weight"] += 1
                    continue
                route = rng.choices(routes, weights=w, k=1)[0]
                name, size, off = rng.choice(self.models)
                link = imap.links[link_id]
                rear = size[0] / 2 - off[0]
                front = size[0] / 2 + off[0]
                s_lo = float(self.scfg["start_margin_m"]) + rear
                s_hi = link.length - float(self.scfg["stop_line_margin_m"]) - front
                if s_hi < s_lo:
                    fails["link_too_short_for_model"] += 1
                    continue
                s = rng.uniform(s_lo, s_hi)
                ok, why, pose, c = self.check(link_id, s, size, off, boxes, reserved)
                if not ok:
                    fails[why] += 1
                    continue
                x, y, z, yaw = pose
                v_lim = min([imap.links[i].max_speed for i in route.links
                             if imap.links[i].max_speed] or [speed_kph[1]])
                speed = round(min(rng.uniform(*speed_kph), float(v_lim)), 1)
                ok_vehicle = VehicleSpawn(
                    vehicle_id=f"veh_{k:02d}", model=name, size_lwh_m=tuple(round(v, 3) for v in size),
                    center_offset_fl_m=tuple(round(v, 3) for v in off), spawn_link=link_id,
                    s_m=round(s, 3), x=round(x, 3), y=round(y, 3), z=round(z, 3), yaw_deg=round(yaw, 3),
                    entry_arm=route.entry_arm, exit_arm=route.exit_arm, maneuver=route.maneuver,
                    entry_link=route.entry_link, junction_link=route.junction_link, exit_link=route.exit_link,
                    route_links=list(route.links), route_length_m=round(route.length_m, 2),
                    target_speed_kph=speed, footprint=np.round(c, 3).tolist())
                break
            if ok_vehicle is None:
                diag.setdefault("unplaced", []).append(f"veh_{k:02d}")
                continue
            placed.append(ok_vehicle)
            boxes.append(self.corners(ok_vehicle.x, ok_vehicle.y, ok_vehicle.yaw_deg,
                                      ok_vehicle.size_lwh_m, ok_vehicle.center_offset_fl_m, gap))
        diag["placed"] = len(placed)
        diag["fail_reasons"] = dict(fails)
        return placed, diag

    # ------------------------------------------------------------------ candidate cloud (시각화용)
    def candidate_points(self, step: float = 1.0, model_index: int = 0):
        """링크별로 유효한 spawn 위치(대표 모델 1개 기준)를 격자로 나열 — 지도 검증용."""
        name, size, off = self.models[model_index]
        out = []
        reserved = self.reserved_boxes()
        for lid in sorted(self.imap.spawn_links()):
            link = self.imap.links[lid]
            rear, front = size[0] / 2 - off[0], size[0] / 2 + off[0]
            s = float(self.scfg["start_margin_m"]) + rear
            s_hi = link.length - float(self.scfg["stop_line_margin_m"]) - front
            while s <= s_hi + 1e-9:
                ok, why, pose, _ = self.check(lid, s, size, off, [], reserved)
                if ok:
                    out.append((lid, s, pose))
                s += step
        return out
