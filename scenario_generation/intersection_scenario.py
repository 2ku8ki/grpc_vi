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

    # ------------------------------------------------------------------ 정지 가능성 (MORAI NPC 실측)
    def _stoppability_cfg(self) -> dict:
        c = {"stop_decel_mps2": 7.0, "run_decel_mps2": 12.0, "run_max_speed_kph": 75.0, "min_cap_kph": 5.0}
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
            cap = max(math.sqrt(2.0 * float(st["stop_decel_mps2"]) * d) * 3.6, float(st["min_cap_kph"]))
            if v.target_speed_kph > cap:
                notes.append(f"{v.vehicle_id}: 적색 접근로 정지 가능 속도로 제한 {v.target_speed_kph:.1f}→{cap:.1f} kph (정지선까지 {d:.1f} m)")
                v.target_speed_kph = round(cap, 1)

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

        st = self._stoppability_cfg()
        deferred: dict = {}
        for kind, p in (spec or {}).items():
            k = rng.randint(*p["vehicles"])
            if kind == "run_red_light":
                # 적색 접근로 차량 중 '멈출 수 없는 속도'(v >= sqrt(2·a_run·d))로 현실적으로 도달 가능한 차량만 위반으로 지정한다.
                # MORAI NPC 는 신호를 지키므로 위반은 정지선까지 거리 d 가 제동거리보다 짧아야 만들어진다 (README 6단계 실측).
                red = [v for v in free if v.entry_arm not in green_arms and v.maneuver != "right"]   # 우회전은 아래 별도 유형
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
                got = take(lambda v: v.entry_arm not in green_arms and v.maneuver == "right", k)
                for v in got:
                    v.behavior = {"type": "right_turn_red_no_stop", "arm": v.entry_arm,
                                  "dist_to_stop_line_m": round(self.stop_line_distance_m(v), 2)}
            elif kind == "speeding":
                # 적색 접근로에서 과속 차량은 의도치 않게 신호도 위반하므로 녹색 접근로 차량만 고른다.
                got = take(lambda v: v.entry_arm in green_arms, k)
                for v in got:
                    v.target_speed_kph = round(rng.uniform(*p["speed_kph"]), 1)
                    v.behavior = {"type": "speeding", "speed_kph": v.target_speed_kph}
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

        vehicles, vdiag = self.vehicles.spawn(
            n_veh, _rng(seed, "vehicles"), tuple(preset["vehicles"]["target_speed_kph"]),
            preset["vehicles"]["maneuver_weights"])
        peds, pdiag = self.peds.spawn(n_cw, n_jw, _rng(seed, "pedestrians"), [v.footprint for v in vehicles])
        signals, green = self._signal_plan(preset["signal"]["policy"], _rng(seed, "signals"))
        notes: list[str] = []
        deferred = self._assign_behaviors(preset.get("behavior"), vehicles, peds, green, _rng(seed, "behavior"), notes)
        self._reroute_red_right_turns(vehicles, green, notes)
        self._enforce_stoppability(vehicles, green, notes)
        self._enforce_speed_zone(vehicles, notes)
        if deferred.get("no_yield_to_pedestrian"):        # 최종 차량 속도가 정해진 뒤에 보행자 타이밍을 계산
            self._assign_yield_conflicts(deferred["no_yield_to_pedestrian"], vehicles, peds, green,
                                         _rng(seed, "yield"), notes)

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
        for kind, want in (("crosswalk", n_cw), ("jaywalk", n_jw)):
            if pdiag["placed"].get(kind, 0) < want:
                warns.append(f"보행자({kind}) {want}명 요청, {pdiag['placed'].get(kind, 0)}명만 배치 "
                             f"(원인: {pdiag['fail_reasons']})")
        plan = ScenarioPlan(
            schema="kcity_intersection_plan_v1", scenario_type=st, seed=seed, config_sha256=self.config_sha,
            intersection=self.imap.name, vehicles=[asdict(v) for v in vehicles],
            pedestrians=[asdict(p) for p in peds], signals=signals,
            diagnostics={"vehicles": vdiag, "pedestrians": pdiag, "parking": kdiag, "green_arms": sorted(green),
                         "requested": {"vehicles": n_veh, "crosswalk_peds": n_cw, "jaywalk_peds": n_jw}},
            warnings=warns, parked=parked)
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
        # 주정차 차량: 이동 경로 밖, 주행가능 영역 안, 이동 차량/보행자와 안 겹침, 구역 판정(zone)이 기록과 같음
        used = {l for v in plan.vehicles for l in v["route_links"]}
        pk = cfg.get("parking", {})
        for kv in plan.parked:
            kid = kv["vehicle_id"]
            size, off = kv["size_lwh_m"], kv["center_offset_fl_m"]
            c = sp.corners(kv["x"], kv["y"], kv["yaw_deg"], size, off)
            if kv["spawn_link"] in used:
                issues.append(f"{kid}: 주정차 링크 {kv['spawn_link']} 가 이동 차량 경로에 포함됨")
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
            else:
                if im.drivable is None or not im.drivable.contains(np.vstack([a, b])).all():
                    issues.append(f"{pid}: 무단횡단 시작/끝이 주행가능 영역 밖")
                if any(geo.segment_polygon_dist(a, b, poly) < float(pc["jaywalk"]["min_crosswalk_clearance_m"]) - 1e-6
                       for cw in im.crosswalks.values() for poly in cw.stripes.values()):
                    issues.append(f"{pid}: 무단횡단이 횡단보도와 너무 가까움 (사실상 횡단보도 횡단)")
            for v in plan.vehicles:
                if geo.segment_polygon_dist(a, b, np.asarray(v["footprint"]), step=0.5) < float(pc["min_vehicle_clearance_m"]) - 1e-6:
                    issues.append(f"{pid}: {v['vehicle_id']} 초기 위치와 최소 거리 위반")
            for q in plan.pedestrians[:i]:
                if np.hypot(*(a - np.asarray(q["start"][:2]))) < float(pc["min_ped_separation_m"]) - 1e-6:
                    issues.append(f"{pid}: {q['ped_id']} 와 시작점 간격 위반")
            if p["speed_mps"] <= 0 or p["start_delay_s"] < 0:
                issues.append(f"{pid}: 속도/지연 값 이상")
        return issues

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
