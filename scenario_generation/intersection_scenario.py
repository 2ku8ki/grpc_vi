"""시나리오 계획 생성(Dry-run) + 독립 검증.

같은 (config, scenario_type, seed) 는 항상 같은 계획(JSON)을 만든다.
차량/보행자/개수/신호/위반 행동 각각이 `"{seed}|<name>"` 으로 시드된 독립 난수열을 쓰므로,
예를 들어 보행자 수를 바꿔도 차량 배치는 달라지지 않는다.

위반 행동(run_red_light, speeding, no_yield_to_pedestrian)은 *계획 필드*로만 기록한다.
실제 재현(Ego 제어기/NPC 제어)은 MORAI 연동 단계(6~7)에서 구현한다.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import yaml

from . import aimdrive_bridge, geometry as geo
from .intersection_map import IntersectionMap, MGeoData
from .parking_spawner import ParkingSpawner, zone_info
from .pedestrian_spawner import PedestrianSpawn, PedestrianSpawner
from .vehicle_spawner import VehicleSpawn, VehicleSpawner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "intersection_config.yaml"


class ScenarioType(str, Enum):
    NORMAL = "normal"
    SIGNAL_VIOLATION = "signal_violation"
    SPEEDING = "speeding"
    PEDESTRIAN_YIELD_VIOLATION = "pedestrian_yield_violation"
    JAYWALKING = "jaywalking"
    RIGHT_TURN_VIOLATION = "right_turn_violation"
    ILLEGAL_PARKING = "illegal_parking"
    PEDESTRIAN_WAITING = "pedestrian_waiting"
    COMPOUND = "compound"


def _rng(seed: int, name: str) -> random.Random:
    return random.Random(f"{seed}|{name}")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class ScenarioPlan:
    schema: str
    scenario_type: str
    seed: int
    config_sha256: str
    intersection: str
    vehicles: list
    pedestrians: list
    signals: list
    diagnostics: dict
    warnings: list = field(default_factory=list)
    parked: list = field(default_factory=list)      # 주정차 차량(경로 없음, MORAI 에 정지 spawn)
    ped_signals: list = field(default_factory=list)  # 보행자 신호등별 보행/정지 상태 (횡단보도 보행자는 '보행'일 때만 건넘)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=_json_default))

    def to_json(self, indent=2) -> str:
        return json.dumps(asdict(self), default=_json_default, indent=indent, ensure_ascii=False, sort_keys=True)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json(indent=None).encode("utf-8")).hexdigest()


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class _V:
    """dict/dataclass 차량을 stop_line_distance_m(속성 접근) 에 넘기기 위한 얇은 래퍼."""
    def __init__(self, v):
        self._v = v

    def __getattr__(self, k):
        return self._v[k] if isinstance(self._v, dict) else getattr(self._v, k)


class IntersectionScenario:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.aim = aimdrive_bridge.activate(cfg["paths"]["aimdrive_root"])
        self.data = MGeoData(cfg["paths"]["mgeo_root"], self.aim)
        self.imap = IntersectionMap(self.data, cfg)
        self.profiles = aimdrive_bridge.load_model_profiles(self.aim.profiles_path)
        self.vehicles = VehicleSpawner(self.imap, cfg, self.profiles)
        self.peds = PedestrianSpawner(self.imap, cfg, self.profiles)
        self.parking = ParkingSpawner(self.imap, cfg, self.vehicles)
        self.config_sha = hashlib.sha256(
            json.dumps({k: v for k, v in cfg.items() if k != "live"},   # live(실행 설정)는 계획 내용과 무관
                       sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> "IntersectionScenario":
        p = Path(path) if path else DEFAULT_CONFIG
        with open(p, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # ------------------------------------------------------------------ planning
    def _signal_plan(self, policy: str, rng: random.Random):
        colors = self.cfg["signal_colors"]
        arms = list(self.imap.arms.values())
        green_arms: set[str] = set()
        if policy == "random_axis":
            first = rng.choice(sorted(a.name for a in arms))
            b0 = self.imap.arms[first].bearing_deg
            opp = min((a for a in arms if a.name != first),
                      key=lambda a: abs(geo.wrap_deg(a.bearing_deg - b0 - 180.0)))
            green_arms = {first, opp.name}
        elif policy != "all_red":
            raise ValueError(f"unknown signal.policy: {policy}")
        plan = []
        for a in arms:
            # 좌회전 차량은 직진 녹색만으로는 출발하지 않는다(실측: 좌회전 NPC 정지) → 옵션으로 직진+좌회전 녹색(비트 OR)을 함께 켠다
            green = colors["straight_green"] | (colors["left_green"] if self.cfg.get("signal_green_includes_left") else 0)
            color = green if a.name in green_arms else colors["red"]
            for s in a.car_signals:
                plan.append({"traffic_light_id": s["id"], "arm": a.name, "controller": s.get("controller"),
                             "color": int(color),
                             "color_name": "straight_green" if a.name in green_arms else "red"})
        return plan, green_arms

    def walk_crosswalks(self, green_arms) -> set | None:
        """보행자 신호가 '보행'인 횡단보도 idx 집합 = 보행자 신호등의 동기화 그룹 접근로(phase_arm)가 녹색인 횡단보도. 준수 끄면 None."""
        if not self.cfg["pedestrians"].get("signal_compliance", False):
            return None
        return {c.idx for c in self.imap.crosswalks.values() if c.arm and c.phase_arm in set(green_arms)}

    def _ped_signal_plan(self, green_arms) -> list:
        col = self.cfg.get("ped_signal_colors") or {}
        out = []
        for c in self.imap.crosswalks.values():
            if not c.arm:
                continue
            walk = c.phase_arm in set(green_arms)
            for tid in c.ped_signal_ids:
                color = col.get("walk" if walk else "stop")
                out.append({"traffic_light_id": tid, "crosswalk_id": c.idx, "arm": c.arm, "phase_arm": c.phase_arm,
                            "walk": bool(walk), "color_name": "walk" if walk else "stop",
                            "color": None if color is None else int(color)})
        return out

    # ------------------------------------------------------------------ 정지 가능성 (MORAI NPC 실측)
    def _stoppability_cfg(self) -> dict:
        c = {"stop_decel_mps2": 7.0, "run_decel_mps2": 12.0, "run_max_speed_kph": 75.0, "min_cap_kph": 5.0, "stop_margin_m": 0.0}
        c.update(self.cfg.get("stoppability", {}))
        return c

    def stop_line_distance_m(self, v) -> float:
        """차량 앞 범퍼 → 정지선(= 진입 링크 끝, MGeo 진입 노드가 정지선 위, dist=0) 까지 경로상 거리."""
        d = 0.0
        for lid in v.route_links:
            d += self.imap.links[lid].length
            if lid == v.entry_link:
                break
        return d - v.s_m - (v.size_lwh_m[0] / 2 + v.center_offset_fl_m[0])

    def _run_red_speed_kph(self, v, st: dict) -> float:
        """이 속도 이상이면 NPC 가 정지선 앞에서 멈출 수 없다 (감속도 run_decel_mps2 가정)."""
        d = max(self.stop_line_distance_m(v), 0.0)
        return math.sqrt(2.0 * float(st["run_decel_mps2"]) * d) * 3.6

    def _reroute_red_right_turns(self, vehicles, green_arms, notes):
        """적색 접근로 우회전 차량 중 위반으로 지정되지 않은 차량은 직진(없으면 좌회전)으로 바꾼다.

        MORAI NPC 는 적색 우회전에서 정지하지 않으므로(실측) 그대로 두면 '정상' 차량이 우회전 위반이 된다. 출발 위치(링크/s)는 그대로이고
        같은 링크에서 갈 수 있는 다른 기동으로 경로만 바꾼다.
        """
        for v in vehicles:
            if v.entry_arm in green_arms or v.maneuver != "right" or (v.behavior or {}).get("type") == "right_turn_red_no_stop":
                continue
            routes = self.imap.routes_for(v.spawn_link)
            alt = next((r for m in ("straight", "left") for r in routes if r.maneuver == m), None)
            if alt is None:
                notes.append(f"{v.vehicle_id}: 적색 접근로 우회전이지만 대체 경로 없음")
                continue
            notes.append(f"{v.vehicle_id}: 적색 접근로 우회전 → {alt.maneuver} 로 변경 (NPC 는 적색 우회전에서 서지 않음)")
            v.maneuver, v.exit_arm, v.entry_link, v.junction_link, v.exit_link = (
                alt.maneuver, alt.exit_arm, alt.entry_link, alt.junction_link, alt.exit_link)
            v.route_links, v.route_length_m = list(alt.links), round(alt.length_m, 2)

    def _enforce_stoppability(self, vehicles, green_arms, notes):
        """적색 접근로의 비위반 차량은 정지선 앞에서 멈출 수 있는 속도로 제한한다 (v <= sqrt(2·a_stop·d))."""
        st = self._stoppability_cfg()
        for v in vehicles:
            if v.entry_arm in green_arms or (v.behavior or {}).get("type") in ("run_red_light", "right_turn_red_no_stop"):
                continue
            d = max(self.stop_line_distance_m(v), 0.0)
            d_eff = max(d - float(st.get("stop_margin_m", 0.0)), 0.0)        # 정지선 앞 여유
            cap = max(math.sqrt(2.0 * float(st["stop_decel_mps2"]) * d_eff) * 3.6, float(st["min_cap_kph"]))
            if v.target_speed_kph > cap:
                notes.append(f"{v.vehicle_id}: 적색 접근로 정지 가능 속도로 제한 {v.target_speed_kph:.1f}→{cap:.1f} kph (정지선까지 {d:.1f} m)")
                v.target_speed_kph = round(cap, 1)

    # ------------------------------------------------------------------ 같은 차로 추종 (추돌 방지)
    @staticmethod
    def _a(v, k):
        return v[k] if isinstance(v, dict) else getattr(v, k)

    def _lane_x(self, v) -> float:
        """차로 좌표: 진입 링크 끝(정지선)을 0 으로 한 차량 중심의 위치(음수). 상류 링크에서 출발한 차량도 같은 차로로 비교된다."""
        total = 0.0
        for lid in self._a(v, "route_links"):
            total += self.imap.links[lid].length
            if lid == self._a(v, "entry_link"):
                break
        return self._a(v, "s_m") - total

    def _push_back(self, v, min_d: float, vehicles: list, free: list, notes: list) -> bool:
        """차량 v 를 같은 경로(진입·교차로·진출 링크) 그대로 정지선에서 min_d m 이상 떨어진 위치로 옮긴다.
        새 위치보다 앞(또는 겹치는) 같은 차로 차량은 계획에서 뺀다. 다른 차량/주행가능영역 검사는 spawn 과 같다."""
        d0 = self.stop_line_distance_m(v)
        if d0 >= min_d:
            return True
        size, off = v.size_lwh_m, v.center_offset_fl_m
        front, rear = size[0] / 2 + off[0], size[0] / 2 - off[0]
        sc = self.cfg["spawn"]
        gap = float(sc["min_bumper_gap_m"]) / 2
        reserved = self.vehicles.reserved_boxes()
        best = None
        for link_id, chain in sorted(self.imap.spawn_chain.items()):
            if not chain or chain[-1] != v.entry_link:
                continue
            route = next((r for r in self.imap.routes_for(link_id)
                          if r.junction_link == v.junction_link and r.exit_link == v.exit_link), None)
            if route is None:
                continue
            total = sum(self.imap.links[l].length for l in chain)
            s_hi = min(total - front - min_d, self.imap.links[link_id].length - float(sc["stop_line_margin_m"]) - front)
            s_lo = float(sc["start_margin_m"]) + rear
            s = max(s_hi, s_lo)                  # min_d 를 못 채우는 짧은 차로(남측 진입 20 m)는 가장 뒤에서부터
            while s >= s_lo:
                lane_x = s - total
                drop = [o for o in vehicles if o is not v and o.entry_link == v.entry_link
                        and self._lane_x(o) > lane_x - (size[0] + float(sc["min_bumper_gap_m"]))]
                keep = [self.vehicles.corners(o.x, o.y, o.yaw_deg, o.size_lwh_m, o.center_offset_fl_m, gap)
                        for o in vehicles if o is not v and o not in drop]
                ok, _, pose, c = self.vehicles.check(link_id, s, size, off, keep, reserved)
                if ok:
                    d = total - s - front
                    # min_d 이상인 자리 중 가장 가까운 곳, 그런 자리가 없으면 가장 먼 곳
                    if best is None or (d >= min_d and (best[0] < min_d or d < best[0])) or (best[0] < min_d and d > best[0]):
                        best = (d, link_id, s, pose, c, route, drop)
                    break
                s -= 0.5
        if best is not None and best[0] <= d0 + 0.5:
            best = None
        if best is None:
            notes.append(f"{v.vehicle_id}: 정지선에서 {min_d:.0f} m 이상 떨어진 자리를 못 찾음 — {d0:.1f} m 에서 출발")
            return False
        d, link_id, s, (x, y, z, yaw), c, route, drop = best
        for o in drop:
            vehicles.remove(o)
            if o in free:
                free.remove(o)
        v.spawn_link, v.s_m = link_id, round(s, 3)
        v.x, v.y, v.z, v.yaw_deg = round(x, 3), round(y, 3), round(z, 3), round(yaw, 3)
        v.route_links, v.route_length_m = list(route.links), round(route.length_m, 2)
        v.footprint = np.round(c, 3).tolist()
        notes.append(f"{v.vehicle_id}: 카메라가 접근을 보도록 정지선 {d0:.1f} m → {d:.1f} m 로 물림"
                     + ("" if d >= min_d else f" (목표 {min_d:.0f} m 는 차로가 짧아 불가)")
                     + (f" (앞을 막는 같은 차로 차량 {', '.join(o.vehicle_id for o in drop)} 제외)" if drop else ""))
        return True

    def _lanes(self, vehicles) -> dict:
        """진입 링크(= 같은 차로, 상류 링크 포함) 별로 정지선에 가까운(앞) 차량부터 정렬."""
        lanes: dict = {}
        for v in vehicles:
            lanes.setdefault(self._a(v, "entry_link"), []).append(v)
        for lst in lanes.values():
            lst.sort(key=lambda v: -self._lane_x(v))
        return lanes

    def _is_stopper(self, v, green_arms) -> bool:
        """적색 접근로에서 정지선에 서는 차량 (위반 차량은 서지 않는다)."""
        beh = (self._a(v, "behavior") or {}).get("type")
        return self._a(v, "entry_arm") not in green_arms and beh not in ("run_red_light", "right_turn_red_no_stop")

    def _follow_cap_kph(self, f, ahead: list, green_arms) -> float | None:
        """같은 차로 앞차(ahead: 가까운 순)들을 들이받지 않을 뒤차 f 의 최대 목표 속도. 제한 없으면 None."""
        if not ahead:
            return None
        fl, st = self.cfg.get("following", {}), self._stoppability_cfg()
        min_gap, dec = float(fl.get("min_gap_m", 3.0)), float(fl.get("decel_mps2", 4.0))
        front = lambda v: self._a(v, "size_lwh_m")[0] / 2 + self._a(v, "center_offset_fl_m")[0]   # noqa: E731
        rear = lambda v: self._a(v, "size_lwh_m")[0] - front(v)                                      # noqa: E731
        caps = []
        lead = ahead[0]
        gap = (self._lane_x(lead) - rear(lead)) - (self._lane_x(f) + front(f))
        if self._is_stopper(f, green_arms):
            # 적색 대기: 정지선에 서는 앞차들이 줄지어 서므로 뒤차의 정지 가능 거리는 그만큼 짧아진다
            queue = sum(self._a(a, "size_lwh_m")[0] + float(fl.get("stop_queue_gap_m", 3.0))
                        for a in ahead if self._is_stopper(a, green_arms))
            if queue > 0:
                d = max(self.stop_line_distance_m(_V(f)) - float(st.get("stop_margin_m", 0.0)) - queue, 0.0)
                caps.append(max(math.sqrt(2.0 * float(st["stop_decel_mps2"]) * d) * 3.6, float(st["min_cap_kph"])))
        if not self._is_stopper(lead, green_arms):           # 앞차가 달리는 중이면 앞차 속도까지 줄일 수 있는 간격만큼만 빠르게
            vl = self._a(lead, "target_speed_kph") / 3.6
            caps.append(max(math.sqrt(vl * vl + 2.0 * dec * max(gap - min_gap, 0.0)) * 3.6, float(st["min_cap_kph"])))
        return min(caps) if caps else None

    def _enforce_following(self, vehicles, green_arms, notes):
        for lst in self._lanes(vehicles).values():
            for i in range(1, len(lst)):
                f = lst[i]
                cap = self._follow_cap_kph(f, lst[:i][::-1], green_arms)
                if cap is not None and f.target_speed_kph > cap + 1e-9:
                    if (f.behavior or {}).get("type") in ("run_red_light", "speeding", "right_turn_red_no_stop"):
                        notes.append(f"{f.vehicle_id}: 위반 차량이 같은 차로 앞차 뒤에 있어 추돌 위험 (제한 {cap:.1f} kph 적용 불가)")
                        continue
                    notes.append(f"{f.vehicle_id}: 같은 차로 앞차 추돌 방지로 속도 제한 {f.target_speed_kph:.1f}→{cap:.1f} kph")
                    f.target_speed_kph = round(cap, 1)

    # ------------------------------------------------------------------ 교차로 안 경로 교차 충돌 회피
    _VIOLATORS = ("run_red_light", "speeding", "right_turn_red_no_stop")

    def _sim_tracks(self, vehicles, green_arms, only=None) -> dict:
        """일정 속도 모델: 각 차량의 시간별 (x, y, yaw_deg, 유효) 궤적. 적색 접근로 비위반 차량은 정지선 앞(+대기열)에서 서고, 경로 끝 retire 거리에 닿으면 사라진다."""
        from .pedestrian_spawner import route_polyline
        jc = self.cfg["junction_conflicts"]
        dt, hor = float(jc["dt_s"]), float(jc["horizon_s"])
        ts = np.arange(0.0, hor + 1e-9, dt)
        retire = float((self.cfg.get("live") or {}).get("vehicle_retire_before_end_m", 10.0))
        gap = float(self.cfg.get("following", {}).get("stop_queue_gap_m", 3.0))
        stop_margin = float(self._stoppability_cfg().get("stop_margin_m", 0.0))
        queue: dict = {}
        out = {}
        for lst in self._lanes(vehicles).values():
            ahead = 0.0
            for v in lst:
                queue[self._a(v, "vehicle_id")] = ahead
                if self._is_stopper(v, green_arms):
                    ahead += self._a(v, "size_lwh_m")[0] + gap
        for v in vehicles:
            vid = self._a(v, "vehicle_id")
            if only is not None and vid not in only:
                continue
            pts, cum = route_polyline(self.imap, self._a(v, "route_links"))
            size, off = self._a(v, "size_lwh_m"), self._a(v, "center_offset_fl_m")
            front = size[0] / 2 + off[0]
            arc = self._a(v, "s_m") + max(self._a(v, "target_speed_kph"), 0.0) / 3.6 * ts
            if self._is_stopper(v, green_arms):
                total = 0.0
                for lid in self._a(v, "route_links"):
                    total += self.imap.links[lid].length
                    if lid == self._a(v, "entry_link"):
                        break
                limit = total - front - stop_margin - queue[vid]
                arc = np.minimum(arc, max(limit, self._a(v, "s_m")))
            valid = arc <= cum[-1] - retire
            a = np.minimum(arc, cum[-1])
            x, y = np.interp(a, cum, pts[:, 0]), np.interp(a, cum, pts[:, 1])
            a2 = np.minimum(a + 0.5, cum[-1])
            a1 = np.maximum(a2 - 1.0, 0.0)
            yaw = np.degrees(np.arctan2(np.interp(a2, cum, pts[:, 1]) - np.interp(a1, cum, pts[:, 1]),
                                       np.interp(a2, cum, pts[:, 0]) - np.interp(a1, cum, pts[:, 0])))
            out[vid] = (ts, x, y, yaw, valid, size, off)
        return out

    def _junction_conflicts(self, vehicles, green_arms) -> list:
        """[(t, id_a, id_b)] 시간순. 일정 속도 모델에서 두 차량 외곽(margin 만큼 여유)이 겹치는 첫 시각."""
        jc = self.cfg["junction_conflicts"]
        grow = float(jc["margin_m"]) / 2.0
        tr = self._sim_tracks(vehicles, green_arms)
        lane = {self._a(v, "vehicle_id"): self._a(v, "entry_link") for v in vehicles}
        ids = list(tr)
        found = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if lane[a] == lane[b]:
                    continue                                    # 같은 차로 앞뒤는 following 규칙이 맡는다
                t = self._track_conflict(tr[a], tr[b], grow)
                if t is not None:
                    found.append((t, a, b))
        return sorted(found)

    def _track_conflict(self, ta_, tb_, grow):
        ta, xa, ya, yawa, va, sza, offa = ta_
        _, xb, yb, yawb, vb, szb, offb = tb_
        reach = 0.5 * (math.hypot(sza[0], sza[1]) + math.hypot(szb[0], szb[1])) + 2 * grow + 0.5      # 외곽 원 반지름 합 (이보다 멀면 겹칠 수 없음)
        for k in np.flatnonzero(va & vb & (np.hypot(xa - xb, ya - yb) < reach)):
            ca = self.vehicles.corners(xa[k], ya[k], yawa[k], sza, offa, grow)
            cb = self.vehicles.corners(xb[k], yb[k], yawb[k], szb, offb, grow)
            if geo.obb_intersect(ca, cb):
                return float(ta[k])
        return None

    def _pair_conflict_t(self, vehicles, green_arms, a, b):
        tr = self._sim_tracks(vehicles, green_arms, only={a.vehicle_id, b.vehicle_id})
        return self._track_conflict(tr[a.vehicle_id], tr[b.vehicle_id], float(self.cfg["junction_conflicts"]["margin_m"]) / 2.0)

    def _resolve_junction_conflicts(self, vehicles, green_arms, notes):
        jc = self.cfg.get("junction_conflicts") or {}
        if not jc.get("enabled", False):
            return
        factor, vmin = float(jc["slow_factor"]), float(jc["min_speed_kph"])
        by = lambda vid: next(v for v in vehicles if v.vehicle_id == vid)          # noqa: E731
        viol = lambda v: (v.behavior or {}).get("type") in self._VIOLATORS          # noqa: E731

        def arrival(v):                      # 진입 링크 끝(정지선)까지 도착 시각 — 먼저 오는 차량이 우선
            return -self._lane_x(v) / max(v.target_speed_kph / 3.6, 0.5)

        for _ in range(int(jc["max_rounds"])):
            conflicts = self._junction_conflicts(vehicles, green_arms)
            if not conflicts:
                return
            t, ia, ib = conflicts[0]
            a, b = by(ia), by(ib)
            if viol(a) != viol(b):
                yielder = b if viol(a) else a                       # 위반 차량(계획된 행동)은 그대로, 상대가 양보
            else:
                yielder = a if arrival(a) > arrival(b) else b        # 늦게 도착하는 쪽이 양보
            other = a if yielder is b else b
            old = yielder.target_speed_kph
            cleared = False
            if not viol(yielder):
                # 이 한 쌍이 풀릴 때까지 양보 차량을 점점 줄여 본다 (전체를 매번 다시 계산하지 않는다)
                sp = old
                while sp > vmin + 1e-9:
                    sp = max(sp * factor, vmin)
                    yielder.target_speed_kph = round(sp, 1)
                    if self._pair_conflict_t(vehicles, green_arms, a, b) is None:
                        cleared = True
                        break
            if cleared:
                notes.append(f"{yielder.vehicle_id}: 교차로 안에서 {other.vehicle_id} 와 경로가 겹쳐(t={t:.1f}s) 감속 {old:.1f}→{yielder.target_speed_kph:.1f} kph")
            else:
                yielder.target_speed_kph = old
                vehicles.remove(yielder)
                notes.append(f"{yielder.vehicle_id}: 교차로 안에서 {other.vehicle_id} 와 경로가 겹쳐(t={t:.1f}s) 제거")
            self._enforce_following(vehicles, green_arms, notes)        # 감속 때문에 뒤차가 앞차에 붙지 않게

    def _validate_junction_conflicts(self, plan) -> list[str]:
        if not (self.cfg.get("junction_conflicts") or {}).get("enabled", False):
            return []
        green = set(plan.diagnostics.get("green_arms", []))
        return [f"{a} 와 {b}: 교차로 안에서 경로가 겹침(t={t:.1f}s, 일정 속도 모델)" for t, a, b in self._junction_conflicts(plan.vehicles, green)]

    def _validate_following(self, plan) -> list[str]:
        green = set(plan.diagnostics.get("green_arms", []))
        out = []
        for lst in self._lanes(plan.vehicles).values():
            for i in range(1, len(lst)):
                f = lst[i]
                cap = self._follow_cap_kph(f, lst[:i][::-1], green)
                if cap is not None and f["target_speed_kph"] > cap + 0.11:
                    out.append(f"{f['vehicle_id']}: 같은 차로 앞차 {lst[i - 1]['vehicle_id']} 추돌 위험 (속도 {f['target_speed_kph']} > 허용 {cap:.1f} kph)")
        return out

    def _enforce_speed_zone(self, vehicles, notes):
        """속도위반(speeding)/신호위반(run_red_light, 정지 불가 속도 필요)이 아닌 차량은 보호구역 제한속도 이하로 맞춘다."""
        z = self.cfg.get("speed_zone")
        if not z:
            return
        cap = float(z["limit_kph"]) - float(z.get("normal_margin_kph", 0.0))
        for v in vehicles:
            if (v.behavior or {}).get("type") in ("speeding", "run_red_light"):   # right_turn_red_no_stop 은 서행 우회전이라 제한 적용
                continue
            if v.target_speed_kph > cap:
                notes.append(f"{v.vehicle_id}: 보호구역 제한속도로 속도 제한 {v.target_speed_kph:.1f}→{cap:.1f} kph")
                v.target_speed_kph = round(cap, 1)

    def _assign_behaviors(self, spec: dict, vehicles, peds, green_arms, rng, notes):
        free = list(vehicles)
        rng.shuffle(free)

        def take(pred, k):
            got = [v for v in free if pred(v)][:k]
            for v in got:
                free.remove(v)
            return got

        min_d = {"right_turn_red_no_stop": 15.0, "speeding": 20.0}
        min_d.update(self.cfg.get("violator_min_stop_line_dist_m") or {})

        def take_far(pred, k, kind):
            """take 와 같되, 고른 차량을 정지선에서 min_d[kind] m 이상 떨어진 곳으로 물린다(_push_back).
            카메라가 정지선 앞 접근(일시정지 여부)과 과속 구간을 볼 수 있게 한다 — 정지선 1~6 m 앞에서 출발한
            위반 차량은 0.3 s 만에 정지선을 넘어, 녹화로는 일시정지 여부·속도를 판단할 수 없었다 (obs38).
            같은 차로의 맨 앞 차량만 후보라서 '먼 후보'는 거의 없다 → 위치를 옮기고 앞을 막는 같은 차로 차량은 뺀다."""
            got = take(pred, k)
            for v in got:
                self._push_back(v, min_d.get(kind, 0.0), vehicles, free, notes)
            return got

        st = self._stoppability_cfg()
        lead_of = {l: lst[0].vehicle_id for l, lst in self._lanes(vehicles).items()}
        is_lead = lambda v: lead_of.get(v.entry_link) == v.vehicle_id          # noqa: E731  같은 차로 맨 앞 차량만 고속 위반 후보 (앞차를 들이받지 않게)
        deferred: dict = {}
        for kind, p in (spec or {}).items():
            k = rng.randint(*p["vehicles"])
            if kind == "run_red_light":
                # 적색 접근로 차량 중 '멈출 수 없는 속도'(v >= sqrt(2·a_run·d))로 현실적으로 도달 가능한 차량만 위반으로 지정한다.
                # MORAI NPC 는 신호를 지키므로 위반은 정지선까지 거리 d 가 제동거리보다 짧아야 만들어진다 (README 6단계 실측).
                red = [v for v in free if v.entry_arm not in green_arms and v.maneuver == "straight" and is_lead(v)]   # 고속 회전은 NPC 가 차로를 벗어난다(실측) → 직진만   # 우회전은 아래 별도 유형
                req = {v.vehicle_id: self._run_red_speed_kph(v, st) for v in red}
                cand = sorted((v for v in red if req[v.vehicle_id] <= st["run_max_speed_kph"]),
                              key=lambda v: (req[v.vehicle_id], v.vehicle_id))
                got = cand[:k]
                for v in got:
                    free.remove(v)
                    v.target_speed_kph = round(max(v.target_speed_kph, req[v.vehicle_id]), 1)
                    v.behavior = {"type": "run_red_light", "arm": v.entry_arm,
                                  "dist_to_stop_line_m": round(self.stop_line_distance_m(v), 2),
                                  "min_unstoppable_speed_kph": round(req[v.vehicle_id], 1),
                                  "traffic_light_ids": [s["id"] for s in self.imap.arms[v.entry_arm].car_signals]}
            elif kind == "right_turn_red_no_stop":
                # MORAI NPC 는 적색에서도 서지 않고 우회전한다(실측) → 적색 접근로 우회전 차량이 곧 '일시정지 없는 적색 우회전' 위반이 된다.
                got = take_far(lambda v: v.entry_arm not in green_arms and v.maneuver == "right" and is_lead(v), k, kind)
                for v in got:
                    v.behavior = {"type": "right_turn_red_no_stop", "arm": v.entry_arm,
                                  "dist_to_stop_line_m": round(self.stop_line_distance_m(v), 2)}
            elif kind == "speeding":
                # 적색 접근로에서 과속 차량은 의도치 않게 신호도 위반하므로 녹색 접근로 차량만 고른다.
                got = take_far(lambda v: v.entry_arm in green_arms and v.maneuver == "straight" and is_lead(v), k, kind)   # 고속 회전 금지(차로 이탈)
                for v in got:
                    v.target_speed_kph = round(rng.uniform(*p["speed_kph"]), 1)
                    v.behavior = {"type": "speeding", "speed_kph": v.target_speed_kph}
            elif kind == "no_yield_to_waiting_pedestrian":
                deferred["no_yield_to_waiting_pedestrian"] = k
                continue
            elif kind == "no_yield_to_pedestrian":
                # 최종 속도(정지 가능/보호구역 제한 적용 후)로 도착 시각을 계산해야 하므로 보행자 생성은 뒤로 미룬다.
                deferred["no_yield_to_pedestrian"] = k
                continue
            else:
                raise ValueError(f"unknown behavior: {kind}")
            if len(got) < k:
                notes.append(f"behavior {kind}: 요청 {k}대 중 {len(got)}대만 조건에 맞아 배정")
        return deferred

    def _assign_yield_conflicts(self, k, vehicles, peds, green_arms, rng, notes):
        """no_yield_to_pedestrian: 녹색 접근로 차량 중 경로가 횡단보도 줄무늬를 지나가는 차량마다 그 차량 전용 횡단 보행자를 만든다.

        보행자는 요청한 crosswalk 보행자 수에 더해 추가된다(target_vehicle 로 구분). 못 만든 차량은 배정하지 않고 notes 에 남긴다.
        """
        ycfg = self.cfg["pedestrians"]["yield_conflict"]
        fps = [v.footprint for v in vehicles]
        free = [v for v in vehicles if v.behavior is None and v.entry_arm in green_arms]
        rng.shuffle(free)
        free.sort(key=lambda v: v.maneuver == "straight")        # 보행자 신호 준수 시 '보행' 횡단보도를 지나는 건 회전 차량뿐 → 회전 차량 우선
        fails: Counter = Counter()
        done = 0
        for v in free:
            if done >= k:
                break
            ped = self.peds.conflict_pedestrian(v, fps, peds, rng, ycfg, fails)
            if ped is None:
                continue
            ped.ped_id = f"ped_{len(peds):02d}"
            peds.append(ped)
            v.behavior = {"type": "no_yield_to_pedestrian", "ped_id": ped.ped_id, "crosswalk_id": ped.crosswalk_id,
                          "single_crosswalk_id": ped.single_crosswalk_id}
            done += 1
        if done < k:
            notes.append(f"behavior no_yield_to_pedestrian: 요청 {k}대 중 {done}대만 배정 (원인: {dict(fails)})")

    def _assign_waiting_conflicts(self, k, vehicles, peds, green_arms, rng, notes):
        """no_yield_to_waiting_pedestrian: 녹색 접근로 차량 중 경로가 횡단보도 줄무늬를 지나가는 차량마다, 그 횡단보도 끝에서 대기하는 보행자를 만든다.
        보행자는 차량이 횡단보도를 벗어난 뒤에야 건너기 시작한다(차량이 지나가는 동안 계속 대기 = 양보받지 못한 횡단 대기 보행자)."""
        ycfg = self.cfg["pedestrians"]["yield_conflict"]
        fps = [v.footprint for v in vehicles]
        free = [v for v in vehicles if v.behavior is None and v.entry_arm in green_arms]
        rng.shuffle(free)
        free.sort(key=lambda v: v.maneuver == "straight")
        fails: Counter = Counter()
        done = 0
        for v in free:
            if done >= k:
                break
            ped = self.peds.waiting_conflict_pedestrian(v, fps, peds, rng, ycfg, fails)
            if ped is None:
                continue
            ped.ped_id = f"ped_{len(peds):02d}"
            peds.append(ped)
            v.behavior = {"type": "no_yield_to_waiting_pedestrian", "ped_id": ped.ped_id, "crosswalk_id": ped.crosswalk_id,
                          "single_crosswalk_id": ped.single_crosswalk_id}
            done += 1
        if done < k:
            notes.append(f"behavior no_yield_to_waiting_pedestrian: 요청 {k}대 중 {done}대만 배정 (원인: {dict(fails)})")

    def generate(self, scenario_type: str | ScenarioType = "normal", seed: int | None = None,
                 vehicle_count: int | None = None, crosswalk_peds: int | None = None,
                 jaywalk_peds: int | None = None) -> ScenarioPlan:
        st = ScenarioType(scenario_type).value
        seed = int(self.cfg.get("random", {}).get("seed", 0) if seed is None else seed)
        preset = self.cfg["scenarios"][st]
        counts = _rng(seed, "counts")
        n_veh = vehicle_count if vehicle_count is not None else counts.randint(*preset["vehicles"]["count"])
        n_cw = crosswalk_peds if crosswalk_peds is not None else counts.randint(*preset["pedestrians"]["crosswalk"])
        n_jw = jaywalk_peds if jaywalk_peds is not None else counts.randint(*preset["pedestrians"]["jaywalk"])
        n_wt = counts.randint(*preset["pedestrians"].get("waiting", [0, 0]))

        vehicles, vdiag = self.vehicles.spawn(
            n_veh, _rng(seed, "vehicles"), tuple(preset["vehicles"]["target_speed_kph"]),
            preset["vehicles"]["maneuver_weights"])
        signals, green = self._signal_plan(preset["signal"]["policy"], _rng(seed, "signals"))
        notes: list[str] = []
        deferred = self._assign_behaviors(preset.get("behavior"), vehicles, [], green, _rng(seed, "behavior"), notes)
        self._reroute_red_right_turns(vehicles, green, notes)
        self._enforce_stoppability(vehicles, green, notes)
        self._enforce_speed_zone(vehicles, notes)
        self._enforce_following(vehicles, green, notes)
        self._resolve_junction_conflicts(vehicles, green, notes)
        # 보행자는 차량의 최종 경로/속도와 신호가 확정된 뒤에 만든다: 보행자 신호가 '보행'인 횡단보도에서만, 의도하지 않은 차량과 겹치지 않게
        ped_signals = self._ped_signal_plan(green)
        self.peds.set_context(self.walk_crosswalks(green), vehicles, green)
        peds, pdiag = self.peds.spawn(n_cw, n_jw, _rng(seed, "pedestrians"), [v.footprint for v in vehicles])
        if n_wt:                                        # 독립 대기 보행자: 별도 난수열이라 기존 유형의 계획은 달라지지 않는다
            wp, wdiag = self.peds.spawn_waiting(n_wt, _rng(seed, "waiting"), [v.footprint for v in vehicles], peds)
            for p in wp:
                p.ped_id = f"ped_{len(peds):02d}"
                peds.append(p)
            pdiag["requested"]["waiting"], pdiag["placed"]["waiting"] = n_wt, wdiag["placed"]
            for k2, n2 in wdiag["fail_reasons"].items():
                pdiag["fail_reasons"][k2] = pdiag["fail_reasons"].get(k2, 0) + n2
        if deferred.get("no_yield_to_pedestrian"):        # 최종 차량 속도가 정해진 뒤에 보행자 타이밍을 계산
            self._assign_yield_conflicts(deferred["no_yield_to_pedestrian"], vehicles, peds, green,
                                         _rng(seed, "yield"), notes)

        if deferred.get("no_yield_to_waiting_pedestrian"):
            self._assign_waiting_conflicts(deferred["no_yield_to_waiting_pedestrian"], vehicles, peds, green,
                                           _rng(seed, "waiting_yield"), notes)

        parked, kdiag = [], {}
        pk = preset.get("parking")
        if pk:
            prng = _rng(seed, "parking")
            parked, kdiag = self.parking.spawn(prng.randint(*pk.get("illegal", [0, 0])), prng.randint(*pk.get("legal", [0, 0])),
                                               prng, [asdict(v) for v in vehicles], [asdict(p) for p in peds])
            for kind in ("illegal", "legal"):
                if kdiag["placed"][kind] < kdiag["requested"][kind]:
                    notes.append(f"주정차({kind}) {kdiag['requested'][kind]}대 요청, {kdiag['placed'][kind]}대만 배치 "
                                 f"(원인: {kdiag['fail_reasons']})")

        warns = list(self.imap.warnings) + notes
        if vdiag["placed"] < n_veh:
            warns.append(f"차량 {n_veh}대 요청, {vdiag['placed']}대만 배치 (원인: {vdiag['fail_reasons']})")
        for kind, want in (("crosswalk", n_cw), ("jaywalk", n_jw), ("waiting", n_wt)):
            if pdiag["placed"].get(kind, 0) < want:
                warns.append(f"보행자({kind}) {want}명 요청, {pdiag['placed'].get(kind, 0)}명만 배치 "
                             f"(원인: {pdiag['fail_reasons']})")
        plan = ScenarioPlan(
            schema="kcity_intersection_plan_v1", scenario_type=st, seed=seed, config_sha256=self.config_sha,
            intersection=self.imap.name, vehicles=[asdict(v) for v in vehicles],
            pedestrians=[asdict(p) for p in peds], signals=signals,
            diagnostics={"vehicles": vdiag, "pedestrians": pdiag, "parking": kdiag, "green_arms": sorted(green),
                         "requested": {"vehicles": n_veh, "crosswalk_peds": n_cw, "jaywalk_peds": n_jw,
                                                                    "waiting_peds": n_wt}},
            warnings=warns, parked=parked, ped_signals=ped_signals)
        return plan

    # ------------------------------------------------------------------ independent validation
    def validate(self, plan: ScenarioPlan) -> list[str]:
        """계획을 스포너와 별개 코드 경로로 다시 검사한다. 빈 리스트 = 통과."""
        im, sp, cfg = self.imap, self.vehicles, self.cfg
        issues: list[str] = []
        boxes = []
        reserved = sp.reserved_boxes()
        margin = float(cfg["spawn"]["footprint_margin_m"])
        for v in plan.vehicles:
            vid = v["vehicle_id"]
            link = im.links.get(v["spawn_link"])
            if link is None or im.link_role.get(v["spawn_link"], ("", ""))[0] != "spawn":
                issues.append(f"{vid}: spawn_link {v['spawn_link']} 은 spawn 가능 링크가 아님")
                continue
            if link.is_lane_change:
                issues.append(f"{vid}: 차로변경 링크")
            if v["route_links"][0] != v["spawn_link"]:
                issues.append(f"{vid}: route 가 spawn_link 에서 시작하지 않음")
            if not im.validate_route(v["route_links"]):
                issues.append(f"{vid}: route 의 연속 링크가 MGeo 노드로 연결되지 않음")
            if not any(m.entry_link == v["entry_link"] and m.junction_link == v["junction_link"]
                       and m.exit_link == v["exit_link"] and m.maneuver == v["maneuver"] for m in im.movements):
                issues.append(f"{vid}: (진입,교차로,진출,{v['maneuver']}) 조합이 MGeo 연결에 없음")
            if v["junction_link"] not in v["route_links"] or v["exit_link"] not in v["route_links"]:
                issues.append(f"{vid}: route 가 교차로 링크/진출 링크를 통과하지 않음")
            x, y, z, yaw = link.at(v["s_m"])
            if abs(geo.wrap_deg(yaw - v["yaw_deg"])) > 0.01 or abs(x - v["x"]) > 0.01 or abs(y - v["y"]) > 0.01:
                issues.append(f"{vid}: 기록된 pose 가 링크 중심선 보간값과 다름")
            size, off = v["size_lwh_m"], v["center_offset_fl_m"]
            if im.drivable is not None and not im.drivable.contains_all(
                    geo.box_samples(sp.corners(v["x"], v["y"], v["yaw_deg"], size, off, margin))):
                issues.append(f"{vid}: 차량 외곽이 주행가능 영역 밖")
            c = sp.corners(v["x"], v["y"], v["yaw_deg"], size, off)
            if max(geo.point_polyline_dist(p, link.points) for p in c) > link.width / 2 + float(cfg["spawn"]["lane_tolerance_m"]):
                issues.append(f"{vid}: 차량이 차로 폭 밖")
            s_front = v["s_m"] + size[0] / 2 + off[0]
            if s_front > link.length + 1e-6:
                issues.append(f"{vid}: 차량 전면이 정지선(링크 끝)을 넘음")
            cg = sp.corners(v["x"], v["y"], v["yaw_deg"], size, off, float(cfg["spawn"]["min_bumper_gap_m"]) / 2)
            for o in reserved:
                if geo.obb_intersect(cg, o):
                    issues.append(f"{vid}: 예약(Ego/기존 NPC) 영역과 겹침")
            for pid, pb in boxes:
                if geo.obb_intersect(cg, pb):
                    issues.append(f"{vid}: {pid} 와 최소 간격 위반")
            boxes.append((vid, cg))
        issues.extend(self._validate_following(plan))
        issues.extend(self._validate_junction_conflicts(plan))
        # 주정차 차량: 이동 경로 밖, 주행가능 영역 안, 이동 차량/보행자와 안 겹침, 구역 판정(zone)이 기록과 같음
        used = {l for v in plan.vehicles for l in v["route_links"]}
        pk = cfg.get("parking", {})
        for kv in plan.parked:
            kid = kv["vehicle_id"]
            size, off = kv["size_lwh_m"], kv["center_offset_fl_m"]
            c = sp.corners(kv["x"], kv["y"], kv["yaw_deg"], size, off)
            if kv["spawn_link"] in used:
                issues.append(f"{kid}: 주정차 링크 {kv['spawn_link']} 가 이동 차량 경로에 포함됨")
            rc = float(pk.get("min_route_clearance_m", 0.0))                 # 주정차 차량 뒤로 이동 차량이 오지 않도록: 어떤 이동 경로와도 떨어져 있어야 함
            for v in plan.vehicles:
                for lid in v["route_links"]:
                    if min(geo.point_polyline_dist(q, im.links[lid].points[:, :2]) for q in c) < rc - 1e-6:
                        issues.append(f"{kid}: 이동 차량 {v['vehicle_id']} 경로({lid})와 너무 가까움")
                        break
            if im.drivable is not None and not im.drivable.contains_all(
                    geo.box_samples(sp.corners(kv["x"], kv["y"], kv["yaw_deg"], size, off, margin))):
                issues.append(f"{kid}: 주정차 차량 외곽이 주행가능 영역 밖")
            cg = sp.corners(kv["x"], kv["y"], kv["yaw_deg"], size, off, float(cfg["spawn"]["min_bumper_gap_m"]) / 2)
            for pid, pb in boxes:
                if geo.obb_intersect(cg, pb):
                    issues.append(f"{kid}: {pid} 와 최소 간격 위반")
            boxes.append((kid, cg))
            for p in plan.pedestrians:
                if geo.segment_polygon_dist(np.asarray(p["start"][:2], float), np.asarray(p["end"][:2], float), c)                         < float(pk.get("min_ped_clearance_m", 0.0)) - 1e-6:
                    issues.append(f"{kid}: 보행자 {p['ped_id']} 경로와 너무 가까움")
            zi = zone_info(c, self.parking.crosswalks, self.parking.hull, pk["zone"])
            if zi["restricted"] != (kv["parking"] == "illegal") or zi["restricted"] != bool((kv["zone"] or {}).get("restricted")):
                issues.append(f"{kid}: 금지구역 판정({zi['restricted']})이 기록({kv['parking']})과 다름")
        pc = cfg["pedestrians"]
        for i, p in enumerate(plan.pedestrians):
            a, b = np.asarray(p["start"][:2]), np.asarray(p["end"][:2])
            pid = p["ped_id"]
            if p["kind"] == "crosswalk":
                poly = im.crosswalks[p["crosswalk_id"]].stripes[p["single_crosswalk_id"]]
                from matplotlib.path import Path as _P
                if not (_P(poly).contains_point(a) and _P(poly).contains_point(b)):
                    issues.append(f"{pid}: 횡단보도 줄무늬 폴리곤 밖")
            elif p["kind"] == "waiting":
                issues.extend(self._validate_waiting(plan, p, a, b))
            else:
                if im.drivable is None or not im.drivable.contains(np.vstack([a, b])).all():
                    issues.append(f"{pid}: 무단횡단 시작/끝이 주행가능 영역 밖")
                if any(geo.segment_polygon_dist(a, b, poly) < float(pc["jaywalk"]["min_crosswalk_clearance_m"]) - 1e-6
                       for cw in im.crosswalks.values() for poly in cw.stripes.values()):
                    issues.append(f"{pid}: 무단횡단이 횡단보도와 너무 가까움 (사실상 횡단보도 횡단)")
            issues.extend(self._validate_ped_signal_and_vehicles(plan, p))
            for v in plan.vehicles:
                if geo.segment_polygon_dist(a, b, np.asarray(v["footprint"]), step=0.5) < float(pc["min_vehicle_clearance_m"]) - 1e-6:
                    issues.append(f"{pid}: {v['vehicle_id']} 초기 위치와 최소 거리 위반")
            for q in plan.pedestrians[:i]:
                if np.hypot(*(a - np.asarray(q["start"][:2]))) < float(pc["min_ped_separation_m"]) - 1e-6:
                    issues.append(f"{pid}: {q['ped_id']} 와 시작점 간격 위반")
            if p["speed_mps"] <= 0 or p["start_delay_s"] < 0:
                issues.append(f"{pid}: 속도/지연 값 이상")
        return issues

    def _validate_ped_signal_and_vehicles(self, plan: ScenarioPlan, p: dict) -> list[str]:
        """횡단보도 보행자(crosswalk/waiting) 는 보행자 신호가 '보행'인 횡단보도에서만 건너고, 의도한 충돌 대상이 아닌 보행자는 지나가는
        차량(스포너와 별개로 다시 계산)과 같은 횡단보도 점유 시간이 겹치지 않아야 한다."""
        from matplotlib.path import Path as _P
        from .pedestrian_spawner import route_polyline
        if p["kind"] not in ("crosswalk", "waiting") or not self.cfg["pedestrians"].get("signal_compliance", False):
            return []
        pid, out = p["ped_id"], []
        im, pc = self.imap, self.cfg["pedestrians"]
        green = set(plan.diagnostics.get("green_arms", []))
        cw = im.crosswalks[p["crosswalk_id"]]
        if cw.phase_arm not in green:
            out.append(f"{pid}: 보행자 신호가 '정지'인 횡단보도({cw.arm}, 신호 그룹 {cw.phase_arm})에서 횡단")
        if p.get("target_vehicle") or (p["kind"] == "waiting" and (p.get("waiting") or {}).get("mode") != "independent"):
            return out                                                       # 의도한 충돌 보행자는 차량과 겹치는 게 목적
        poly = cw.stripes[p["single_crosswalk_id"]]
        if p["kind"] == "waiting":
            # 대기 중에 차량이 지나가도 '대기 보행자 미양보' 가 되므로 등장(start_delay)부터 횡단이 끝날 때까지가 점유 구간
            s0 = np.asarray(p["waiting"]["crossing_start_xy"], float)
            t0 = p["start_delay_s"]
            t1 = p["waiting"]["t_walk_start_s"] + float(np.hypot(*(np.asarray(p["end"][:2], float) - s0))) / p["speed_mps"]
        else:
            s0, t0 = np.asarray(p["start"][:2], float), p["start_delay_s"]
            t1 = t0 + float(np.hypot(*(np.asarray(p["end"][:2], float) - s0))) / p["speed_mps"]
        m, extra_turn = float(pc["clean"]["margin_s"]), float(pc["waiting"]["turn_extra_s"])
        for v in plan.vehicles:
            bt = (v.get("behavior") or {}).get("type")
            if v["entry_arm"] not in green and bt not in ("run_red_light", "right_turn_red_no_stop"):
                continue                                                     # 적색 접근로 일반 차량은 정지선에서 선다
            pts, cum = route_polyline(im, v["route_links"])
            arcs = np.arange(0.0, cum[-1], 0.1)
            xy = np.stack([np.interp(arcs, cum, pts[:, 0]), np.interp(arcs, cum, pts[:, 1])], 1)
            ins = np.flatnonzero(_P(poly).contains_points(xy))
            ins = ins[arcs[ins] > v["s_m"]]
            if ins.size == 0:
                continue
            front = v["size_lwh_m"][0] / 2 + v["center_offset_fl_m"][0]
            rear = v["size_lwh_m"][0] - front
            vv = max(v["target_speed_kph"], 1.0) / 3.6
            a_ = (arcs[ins[0]] - front - v["s_m"]) / vv - m
            b_ = (arcs[ins[-1]] + rear - v["s_m"]) / vv + (extra_turn if v["maneuver"] != "straight" else 0.0) + m
            if not (t1 <= a_ + 0.05 or t0 >= b_ - 0.05):
                out.append(f"{pid}: {v['vehicle_id']} 의 횡단보도 점유 시간({a_:.1f}~{b_:.1f}s) 과 겹쳐 건넘({t0:.1f}~{t1:.1f}s)")
        return out

    def _validate_waiting(self, plan: ScenarioPlan, p: dict, a, b) -> list[str]:
        """대기 보행자: 대기 위치는 도로 밖(연석 쪽)이고 횡단보도 가까이에 있으며, 횡단 경로는 줄무늬를 지나 끝점이 줄무늬 안이다.
        차량 충돌형은 보행자가 차량이 횡단보도를 완전히 벗어난 뒤에 건너기 시작하는지를 차량 경로로 다시 계산해 확인한다."""
        from matplotlib.path import Path as _P
        from .pedestrian_spawner import route_polyline
        im, pc = self.imap, self.cfg["pedestrians"]
        wc = pc["waiting"]
        pid, out = p["ped_id"], []
        wi = p.get("waiting") or {}
        poly = im.crosswalks[p["crosswalk_id"]].stripes[p["single_crosswalk_id"]]
        if im.drivable is None or im.drivable.contains(a[None, :]).any():
            out.append(f"{pid}: 대기 위치가 도로(주행가능 영역) 위")
        if geo.point_polygon_dist(a, poly) > float(wc["max_dist_to_crosswalk_m"]) + 1e-6:
            out.append(f"{pid}: 대기 위치가 횡단보도에서 너무 멂")
        s0 = np.asarray(wi.get("crossing_start_xy", a), float)
        if not (_P(poly).contains_point(s0) and _P(poly).contains_point(b)):
            out.append(f"{pid}: 횡단 시작/끝점이 줄무늬 밖")
        if geo.point_segment_dist(s0, a, b) > 0.05 if hasattr(geo, "point_segment_dist") else False:
            out.append(f"{pid}: 대기 위치-횡단 시작점-끝점이 한 직선이 아님")
        for q in plan.pedestrians:
            if q["ped_id"] != pid and np.hypot(*(a - np.asarray(q["start"][:2]))) < float(wc["min_separation_m"]) - 1e-6:
                out.append(f"{pid}: {q['ped_id']} 와 대기 위치 간격 부족 (MORAI 가 근접 spawn 을 거부)")
        if p["wait_s"] <= 0 or abs(p["start_delay_s"] + p["wait_s"] - wi.get("t_walk_start_s", -1)) > 0.02:
            out.append(f"{pid}: 대기 시간/건너기 시작 시각 기록 불일치")
        if wi.get("t_walk_start_s", 0) > float(wc["max_walk_start_s"]) + 1e-6:
            out.append(f"{pid}: 건너기 시작이 너무 늦음")
        if p.get("target_vehicle"):
            v = next((x for x in plan.vehicles if x["vehicle_id"] == p["target_vehicle"]), None)
            if v is None or (v.get("behavior") or {}).get("type") != "no_yield_to_waiting_pedestrian":
                out.append(f"{pid}: 목표 차량/행동 기록 불일치")
            else:
                poly_r, cum = route_polyline(im, v["route_links"])
                arcs = np.arange(0.0, cum[-1], 0.1)
                xy = np.stack([np.interp(arcs, cum, poly_r[:, 0]), np.interp(arcs, cum, poly_r[:, 1])], 1)
                ins = np.flatnonzero(_P(poly).contains_points(xy))
                ins = ins[arcs[ins] > v["s_m"]]
                if ins.size == 0:
                    out.append(f"{pid}: 목표 차량 경로가 이 횡단보도를 지나지 않음")
                else:
                    front = v["size_lwh_m"][0] / 2 + v["center_offset_fl_m"][0]
                    rear = v["size_lwh_m"][0] - front
                    vv = max(v["target_speed_kph"], 1.0) / 3.6
                    t_in = (arcs[ins[0]] - front - v["s_m"]) / vv
                    t_clear = (arcs[ins[-1]] + rear - v["s_m"]) / vv
                    extra = float(wc["turn_extra_s"]) if v["maneuver"] != "straight" else 0.0
                    if wi["t_walk_start_s"] < t_clear + float(wc["post_clear_s"]) + extra - 0.05:
                        out.append(f"{pid}: 차량이 횡단보도를 벗어나기 전에 건너기 시작함")
                    if p["start_delay_s"] > t_in + 1e-6:
                        out.append(f"{pid}: 차량이 횡단보도에 닿은 뒤에 등장함 (대기 모습이 안 보임)")
        return out

    # ------------------------------------------------------------------ live (6단계)
    def run_live(self, plan: ScenarioPlan, duration_s: float | None = None, keep_actors: bool = False,
                 grpc=None) -> dict:
        """계획을 MORAI gRPC 로 실행하고 관측 결과(dict)를 돌려준다. 검증 실패한 계획은 실행하지 않는다."""
        issues = self.validate(plan)
        if issues:
            raise ValueError(f"검증 실패 계획은 실행하지 않음: {issues}")
        from .morai_runner import LiveRunner
        report = LiveRunner(self, grpc=grpc).run(plan, duration_s=duration_s, keep_actors=keep_actors)
        report["plan_sha256"] = plan.sha256()
        return report
