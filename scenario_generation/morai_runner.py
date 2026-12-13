"""6단계: dry-run 계획(ScenarioPlan) 을 MORAI gRPC 로 실행하고 관측 결과를 기록한다.

서버 호출은 전부 AIMDrive `MoraiGrpcClient`(수정 없이 import) 를 쓴다. 단위 규약은 원본으로 확인한 값만 쓴다.
  - 차량 spawn velocity / set_velocity : km/h   (AIMDrive roundabout.py 주석 "spawn/set_velocity use km/h")
  - 차량 set_vehicle_speed_limit        : m/s    (actor_set.proto VehicleDynamicsSpeedLimit "제한 하려는 속력 (m/s)")
  - 보행자 waypoint speed               : km/h   (actor_spawn.proto PedestrianWaypoint "보행 속도 kph")
  - ActorState.velocity                 : km/h   (AIMDrive get_ego_motion_state 주석)
  - yaw : 계획의 yaw_deg 를 그대로 Transform.rotation.z 에 넣는다 (AIMDrive 도 interpolate_on_polyline yaw 를 그대로 사용).

*위반 행동은 강제하지 않는다.* run_red_light/speeding/no_yield_to_pedestrian 은 계획 필드일 뿐이며, 이 실행기는
MORAI 내장 NPC AI 가 신호/보행자에 실제로 어떻게 반응하는지를 *관측해서 기록*한다 (entered_on_red 등).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .violation_labels import label_run

MPS_TO_KPH = 3.6


def _count_types(events: list) -> dict:
    out: dict = {}
    for e in events:
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


class LiveRunError(RuntimeError):
    pass


def _poly_cum(points: np.ndarray) -> np.ndarray:
    d = np.hypot(*np.diff(points[:, :2], axis=0).T) if len(points) > 1 else np.zeros(0)
    return np.concatenate([[0.0], np.cumsum(d)])


def first_waypoint_ahead(points: np.ndarray, s_m: float) -> int:
    """spawn 위치(s_m) 와 같거나 앞에 있는 첫 waypoint 인덱스 (뒤로 가지 않도록)."""
    cum = _poly_cum(points)
    ahead = np.nonzero(cum >= s_m - 0.05)[0]
    return int(ahead[0]) if len(ahead) else len(points) - 1


class LiveRunner:
    def __init__(self, sc, grpc=None, sleep=time.sleep, clock=time.monotonic):
        self.sc = sc
        self.lc = sc.cfg["live"]
        self.grpc = grpc
        self._sleep = sleep
        self._clock = clock
        self.log: list[str] = []

    # ------------------------------------------------------------------ client
    def make_client(self):
        """AIMDrive MoraiGrpcClient 를 설정에서 만든다 (aimdrive_bridge.activate 가 sys.path 를 이미 설정)."""
        from utils.scenario_runner.adapters.morai_grpc import MoraiGrpcClient

        lc = self.lc
        return MoraiGrpcClient({
            "grpc": dict(lc["grpc"]),
            "paths": {"grpc_src": lc["grpc_src"]},
            "morai": {"map_name": lc["map_name"], "ego_vehicle_model": lc["ego_vehicle_model"]},
        })

    def _say(self, msg: str):
        self.log.append(msg)
        print(f"[live] {msg}", flush=True)

    # ------------------------------------------------------------------ ego
    def pick_ego_pose(self, plan: dict) -> dict:
        """Ego 는 정지 상태로 둔다. 교차로에서 멀고 NPC 경로와 무관한 일반 주행 링크 중앙에 놓는다."""
        im = self.sc.imap
        ec = self.lc["ego"]
        fp = ec.get("fixed_pose")
        if fp:
            # CCTV 카메라는 Ego 기준 상대 위치에 붙어 있어서 Ego pose 가 곧 카메라 위치다 → 자동 선택하지 않는다.
            x, y, z, yaw = (float(fp[k]) for k in ("x", "y", "z", "yaw_deg"))
            jc = np.mean([im.links[l].points[:, :2].mean(axis=0) for l in im.junction_links], axis=0)
            pose = {"link_id": None, "x": x, "y": y, "z": z, "yaw_deg": yaw, "fixed": True,
                    "distance_from_junction_m": float(math.hypot(x - jc[0], y - jc[1]))}
            near = [float(math.hypot(x - q[0], y - q[1]))
                    for q in [np.asarray(v["footprint"]).mean(axis=0) for v in plan["vehicles"]]
                    + [np.asarray(p[k][:2]) for p in plan["pedestrians"] for k in ("start", "end")]]
            pose["min_dist_to_plan_actor_m"] = min(near) if near else None
            cam = ec.get("camera_offset")
            if cam:
                a = math.radians(yaw)
                fwd = np.array([math.cos(a), math.sin(a)])
                left = np.array([-math.sin(a), math.cos(a)])
                # MORAI 센서 Y 부호 규약은 미확인 → 좌(+Y) 가정과 우(+Y) 가정 둘 다 기록해 영상과 대조한다.
                p_l = np.array([x, y]) + fwd * cam["x"] + left * cam["y"]
                p_r = np.array([x, y]) + fwd * cam["x"] - left * cam["y"]
                pose["camera_world_if_y_left"] = [float(p_l[0]), float(p_l[1]), z + float(cam["z"])]
                pose["camera_world_if_y_right"] = [float(p_r[0]), float(p_r[1]), z + float(cam["z"])]
            return pose
        used ={lid for v in plan["vehicles"] for lid in v["route_links"]}
        jc = np.mean([im.links[l].points[:, :2].mean(axis=0) for l in im.junction_links], axis=0)
        npc = [np.asarray(v["footprint"]).mean(axis=0) for v in plan["vehicles"]]
        for p in plan["pedestrians"]:
            npc += [np.asarray(p["start"][:2]), np.asarray(p["end"][:2])]
        best = None
        for lid, L in im.links.items():
            if lid in used or L.link_type != "6" or L.is_lane_change or L.length < 12.0:
                continue
            x, y, z, yaw = L.at(L.length / 2.0)
            dj = float(math.hypot(x - jc[0], y - jc[1]))
            if dj < float(ec["min_distance_from_junction_m"]):
                continue
            if npc and min(float(math.hypot(x - q[0], y - q[1])) for q in npc) < float(ec["clearance_from_npc_m"]):
                continue
            if im.drivable is not None and not bool(im.drivable.contains(np.array([[x, y]])).all()):
                continue
            if best is None or dj < best["distance_from_junction_m"]:
                best = {"link_id": lid, "x": float(x), "y": float(y), "z": float(z), "yaw_deg": float(yaw),
                        "distance_from_junction_m": dj}
        if best is None:
            raise LiveRunError("Ego 를 둘 수 있는 링크를 찾지 못함 (live.ego 조건 완화 필요)")
        return best

    # ------------------------------------------------------------------ steps
    def _start(self, ego: dict):
        g = self.grpc
        g.connect()
        ego_tf = g.make_transform(ego["x"], ego["y"], ego["z"], ego["yaw_deg"])
        try:
            g.start_world(ego_tf)
        except Exception as exc:  # start_simulation 실패 시 SDK 가 AttributeError 등을 낸다
            raise LiveRunError(f"start_world 실패 (map={self.lc['map_name']}): {exc!r}") from exc
        g.resume_world()
        # 같은 맵이 이미 떠 있으면 start 가 ego_transform 을 무시할 수 있으므로 명시적으로 이동시킨다.
        ok = bool(g.set_ego_transform(ego_tf))
        ego["set_transform_ok"] = ok
        try:
            ex, ey = g.get_ego_xy()
            ego["actual_xy"] = [float(ex), float(ey)]
            ego["actual_offset_m"] = float(math.hypot(ex - ego["x"], ey - ego["y"]))
        except Exception as exc:
            ego["actual_xy"] = None
            self._say(f"Ego 위치 확인 실패: {exc!r}")
        g.reset_actors()  # 이 client_key 가 만든 이전 실행 잔여물만 제거

    def _apply_signals(self, plan: dict) -> list:
        out = []
        for s in plan["signals"]:
            r = self.grpc.set_traffic_light_color_verified(
                s["traffic_light_id"], s["color"], impulse=bool(self.lc["signal_impulse"]), set_sibling=True)
            r = dict(r)
            r["verified_immediately"] = bool(r.get("verified"))
            # 설정은 다음 프레임에 반영되므로 즉시 readback 은 이전 값을 줄 수 있다 → 잠시 폴링해서 확인한다.
            r["verified_after_s"] = 0.0 if r["verified_immediately"] else None
            waited = 0.0
            while r["accepted"] and not r["verified"] and waited < float(self.lc["signal_verify_timeout_s"]):
                self._sleep(0.25)
                waited += 0.25
                now = self.grpc.get_traffic_light_state_by_id(s["traffic_light_id"])
                if now is not None and int(now.get("color")) == int(s["color"]):
                    r["verified"], r["after"], r["verified_after_s"] = True, now, waited
            r["arm"], r["color_name"] = s["arm"], s["color_name"]
            out.append(r)
            self._say(f"signal {s['arm']} {s['traffic_light_id']} -> {s['color_name']}({s['color']}) "
                      f"accepted={r['accepted']} verified={r['verified']}")
        return out

    def _spawn_vehicle(self, v: dict) -> dict:
        """1단계: 정지(pause) 상태로 spawn + 경로 + 속도 제한. 출발은 _release_vehicle 에서 한꺼번에.

        계획의 최소 간격(min_bumper_gap)은 *정지 상태* 기준이므로, 먼저 만든 차가 바로 출발하면 뒤이어 spawn 되는
        차와의 간격이 줄어 서버가 NOT_CREATE_OBJECT 로 거부한다(seed 7 에서 실측). 전부 멈춘 채로 만들고 동시에 출발시킨다.
        """
        g, vid = self.grpc, v["vehicle_id"]
        kph = float(v["target_speed_kph"])
        rec = {"vehicle_id": vid, "model": v["model"], "spawned": False, "route_accepted": None,
               "unpaused": None, "speed_limit_accepted": None, "ai_enabled": None, "velocity_accepted": None,
               "actor_id": None, "_kph": kph}
        tf = g.make_transform(v["x"], v["y"], v["z"], v["yaw_deg"])
        actor = g.spawn_vehicle(transform=tf, model_name=v["model"], label=vid, velocity=0.0, multi_ego=False,
                                pause=True)
        if actor is None:
            self._say(f"{vid}: spawn 실패")
            return rec
        rec["spawned"], rec["actor_id"] = True, str(actor.get_id())
        link = self.sc.imap.links[v["route_links"][0]]
        idx = first_waypoint_ahead(link.points, float(v["s_m"]))
        rec["route_first_waypoint_idx"] = idx
        rec["route_accepted"] = bool(g.set_vehicle_route(
            actor, v["route_links"], decision_range=float(self.lc["decision_range_m"]),
            route_waypoint_indices={v["route_links"][0]: idx}, label=vid))
        if not rec["route_accepted"]:
            actor.destroy()
            rec["spawned"] = False
            self._say(f"{vid}: route 거부 → 제거")
            return rec
        rec["speed_limit_accepted"] = bool(g.set_vehicle_speed_limit(actor, kph / MPS_TO_KPH, enabled=True))
        rec["_actor"] = actor
        return rec

    def _spawn_parked(self, k: dict) -> dict:
        """주정차 차량: 정지(pause) 상태로 spawn 하고 끝까지 출발시키지 않는다 (경로/속도 설정 없음)."""
        kid = k["vehicle_id"]
        rec = {"vehicle_id": kid, "model": k["model"], "spawned": False, "actor_id": None, "parking": k["parking"]}
        tf = self.grpc.make_transform(k["x"], k["y"], k["z"], k["yaw_deg"])
        actor = self.grpc.spawn_vehicle(transform=tf, model_name=k["model"], label=kid, velocity=0.0, multi_ego=False,
                                        pause=True)
        if actor is None:
            self._say(f"{kid}: spawn 실패")
            return rec
        rec["spawned"], rec["actor_id"], rec["_actor"] = True, str(actor.get_id()), actor
        return rec

    def _release_vehicle(self, rec: dict):
        """2단계: 출발. AIMDrive roundabout.py 순서(pause 해제 → AI → velocity)를 따른다."""
        if not rec.get("spawned"):
            return
        actor, kph = rec["_actor"], rec["_kph"]
        rec["unpaused"] = bool(actor.set_pause(False))
        rec["ai_enabled"] = bool(self.grpc.set_vehicle_ai(actor, True))
        rec["velocity_accepted"] = bool(self.grpc.set_vehicle_velocity(actor, kph))

    def _spawn_ped(self, p: dict) -> dict:
        """연속 보행 방식 (AIMDrive tunnel_dynamic.py 가 실서버 readback 으로 확인해 둔 규약).

        - waypoint 계열 API(spawn_pedestrian_with_waypoints, SetPedestrianWaypoint)는 보행자를 걷게 하지 않고
          종점으로 즉시 옮겨 놓는다 → 쓰지 않는다 (이 서버에서도 실측으로 재확인).
        - ControlPedestrian 은 연속 보행시키며 direction 은 XY 단위벡터가 아니라 *Euler 회전(z=yaw)* 이다
          (actor_control.proto: "x Roll, y Pitch, z Yaw, CCW, 동쪽이 0도"). speed 는 km/h.
        - 종점은 위치를 감시하다가 speed 0 으로 정지시킨다 (move_dist = 경로 길이 + 여유 까지 계속 걷기 때문).
        """
        pid = p["ped_id"]
        sx, sy, sz = p["start"]
        dx, dy = p["end"][0] - sx, p["end"][1] - sy
        length = math.hypot(dx, dy)
        kph = p["speed_mps"] * MPS_TO_KPH
        rec = {"ped_id": pid, "kind": p["kind"], "model": p["model"], "spawned": False, "actor_id": None,
               "yaw_deg": math.degrees(math.atan2(dy, dx)), "_dir": (dx / length, dy / length), "_len": length,
               "_start": (sx, sy), "_z": sz, "_v_mps": float(p["speed_mps"]), "stopped_t_s": None,
               "walk_cmd_accepted": None, "locomotion": None}
        tf = self.grpc.make_transform(sx, sy, sz, rec["yaw_deg"])
        ped = self.grpc.spawn_pedestrian(
            transform=tf, model_name=p["model"], label=pid, velocity=kph,
            active_dist=0.0, move_dist=length + float(self.lc["ped_move_dist_margin_m"]), start_action=True)
        if ped is None:
            self._say(f"{pid}: spawn 실패")
            return rec
        getter = getattr(ped, "get_id", None)
        rec["spawned"] = True
        rec["actor_id"] = str(getter()) if getter else None
        rec["_actor"] = ped
        rec["_rot"] = self.grpc.make_transform(0.0, 0.0, 0.0, rec["yaw_deg"]).rotation
        rec["walk_cmd_accepted"] = bool(ped.control(rec["_rot"], kph))
        return rec

    def _step_kinematic_peds(self, prec: dict, rows: dict, t: float):
        """MORAI 자체 보행이 막혀 있으면(실측: 속도 명령은 받고 걷는 모션은 나오지만 위치가 변하지 않음) set_transform 으로 이동시킨다.

        - 자체 보행이 되는 서버에서는 건드리지 않는다: spawn 후 ped_native_check_s 안에 계획 진행량의 일부(ped_native_min_ratio)도
          못 걸으면 그때부터 계획 속도로 직접 이동시킨다 (locomotion 필드에 방식 기록).
        - 이동은 계획 경로(직선) 위 위치를 시간에 비례해 set_transform 한다. 걷는 애니메이션은 control 명령으로 유지된다.
        """
        mode = str(self.lc.get("ped_locomotion", "auto"))
        check_s = float(self.lc.get("ped_native_check_s", 1.0))
        min_ratio = float(self.lc.get("ped_native_min_ratio", 0.25))
        for rec in prec.values():
            if not rec.get("spawned") or rec.get("stopped_t_s") is not None:
                continue
            elapsed = t - rec["t_spawned_s"]
            row = rows.get(rec.get("actor_id") or "")
            ux, uy = rec["_dir"]
            if rec.get("locomotion") is None:
                if mode == "kinematic":
                    rec["locomotion"] = "kinematic_set_transform"
                elif mode == "native":
                    rec["locomotion"] = "native"
                elif elapsed >= check_s and row is not None:
                    prog = (row["x"] - rec["_start"][0]) * ux + (row["y"] - rec["_start"][1]) * uy
                    if prog < min_ratio * rec["_v_mps"] * elapsed:
                        rec["locomotion"] = "kinematic_set_transform"
                        rec["native_progress_m_at_switch"] = round(prog, 3)
                        self._say(f"{rec['ped_id']}: 자체 보행 안 됨(진행 {prog:.2f} m / {elapsed:.1f} s) → set_transform 이동으로 전환")
                    else:
                        rec["locomotion"] = "native"
            if rec.get("locomotion") != "kinematic_set_transform":
                continue
            if "_k_t0" not in rec:
                rec["_k_t0"] = rec["t_spawned_s"]        # 전환 지연 때문에 계획 타이밍(횡단보도 도착 시각)이 밀리지 않도록 spawn 시각 기준
            s = min(rec["_len"], rec["_v_mps"] * (t - rec["_k_t0"]))
            tf = self.grpc.make_transform(rec["_start"][0] + ux * s, rec["_start"][1] + uy * s, rec["_z"], rec["yaw_deg"])
            rec["kinematic_steps"] = rec.get("kinematic_steps", 0) + 1
            if not rec["_actor"].set_transform(tf):
                rec["kinematic_set_transform_failures"] = rec.get("kinematic_set_transform_failures", 0) + 1

    def _stop_peds_at_end(self, prec: dict, rows: dict, t: float):
        """종점(길이 - stop_margin) 에 도달한 보행자를 정지시킨다 (보행자는 move_dist 까지 계속 걷기 때문)."""
        for rec in prec.values():
            row = rows.get(rec.get("actor_id") or "")
            if not rec["spawned"] or rec["stopped_t_s"] is not None or row is None:
                continue
            ux, uy = rec["_dir"]
            prog = (row["x"] - rec["_start"][0]) * ux + (row["y"] - rec["_start"][1]) * uy
            if prog >= rec["_len"] - float(self.lc["ped_stop_margin_m"]):
                rec["stop_accepted"] = bool(rec["_actor"].control(rec["_rot"], 0.0))
                rec["stopped_t_s"] = round(t, 2)

    def _poll(self) -> dict:
        resp = self.grpc.world.get_all_actors_state(vehicle=True, pedestrian=True, obstacle=False)
        rows = {}
        for st in list(getattr(resp, "states", [])):
            aid = str(st.actor_info.id.value).strip()
            loc, vel = st.transform.location, st.velocity
            row = {"x": float(loc.x), "y": float(loc.y),
                   "speed_kph": float(math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2))}
            try:
                row["link"] = str(st.vehicle_state.current_link_info.id.value)
                row["collisions"] = [str(c) for c in st.vehicle_state.collision_objects if str(c).strip()]
            except Exception:
                row["link"], row["collisions"] = "", []
            rows[aid] = row
        return rows

    # ------------------------------------------------------------------ run
    def run(self, plan, duration_s: float | None = None, keep_actors: bool = False) -> dict:
        plan = plan.to_dict() if hasattr(plan, "to_dict") else plan
        duration = float(duration_s if duration_s is not None else self.lc["duration_s"])
        poll_s = float(self.lc["poll_s"])
        if self.grpc is None:
            self.grpc = self.make_client()
        ego = self.pick_ego_pose(plan)
        self._say(f"Ego -> {ego['link_id']} ({ego['x']:.1f},{ego['y']:.1f}) "
                  f"junction 으로부터 {ego['distance_from_junction_m']:.0f} m")
        report = {"schema": "kcity_intersection_live_v1", "plan_sha256": None, "scenario_type": plan["scenario_type"],
                  "seed": plan["seed"], "map_name": self.lc["map_name"], "duration_s": duration,
                  "ego": ego, "signals": [], "vehicles": [], "pedestrians": [], "errors": []}
        vrec: dict = {}
        krec: dict = {}
        prec: dict = {}
        samples: dict = {}
        try:
            self._start(ego)
            report["signals"] = self._apply_signals(plan)
            for v in plan["vehicles"]:
                vrec[v["vehicle_id"]] = self._spawn_vehicle(v)
            for k in plan.get("parked", []):
                krec[k["vehicle_id"]] = self._spawn_parked(k)
            for rec in vrec.values():          # 전 차량 동시 출발 (t0 = 출발 시각)
                self._release_vehicle(rec)
            t0 = self._clock()
            pending = sorted(plan["pedestrians"], key=lambda p: p["start_delay_s"])
            step_s = min(float(self.lc.get("ped_step_s", 0.05)), poll_s)
            next_poll, rows = 0.0, {}
            while True:
                t = self._clock() - t0
                while pending and pending[0]["start_delay_s"] <= t:
                    p = pending.pop(0)
                    rec = self._spawn_ped(p)
                    rec["t_spawned_s"] = round(t, 2)
                    prec[p["ped_id"]] = rec
                if t >= next_poll:        # 상태 조회/기록은 poll_s 주기, 보행자 이동 갱신은 더 촘촘한 step_s 주기
                    rows = self._poll()
                    for key, rec in list(vrec.items()) + list(krec.items()) + list(prec.items()):
                        row = rows.get(rec.get("actor_id") or "")
                        if row is not None:
                            samples.setdefault(key, []).append({"t": round(t, 2), **row})
                    self._stop_peds_at_end(prec, rows, t)
                    next_poll = t + poll_s
                self._step_kinematic_peds(prec, rows, t)
                if t >= duration and not pending:
                    break
                walking = any(r.get("spawned") and r.get("stopped_t_s") is None for r in prec.values())
                self._sleep(step_s if walking else poll_s)
        except Exception as exc:
            report["errors"].append(repr(exc))
            self._say(f"오류: {exc!r}")
        finally:
            if self.grpc is not None and not keep_actors:
                try:
                    report["cleanup_ok"] = bool(self.grpc.reset_actors())
                except Exception as exc:
                    report["cleanup_ok"] = False
                    report["errors"].append(f"cleanup: {exc!r}")
            else:
                report["cleanup_ok"] = None if keep_actors else False
        report["vehicles"] = [self._summ_vehicle(v, vrec.get(v["vehicle_id"]), samples.get(v["vehicle_id"], []), plan)
                              for v in plan["vehicles"]]
        report["pedestrians"] = [self._summ_ped(p, prec.get(p["ped_id"]), samples.get(p["ped_id"], []))
                                 for p in plan["pedestrians"]]
        report["parked"] = [self._summ_parked(k, krec.get(k["vehicle_id"]), samples.get(k["vehicle_id"], []))
                            for k in plan.get("parked", [])]
        link_end = {v["entry_link"]: tuple(map(float, self.sc.imap.links[v["entry_link"]].points[-1, :2]))
                    for v in plan["vehicles"]}
        rules = dict(self.lc.get("violations") or {})
        rules["speed_limit_kph"] = float(self.sc.cfg["speed_zone"]["limit_kph"])
        cws = {cid: [np.asarray(q, float) for q in cw.stripes.values()]
               for cid, cw in self.sc.imap.crosswalks.items() if cw.arm}
        pz = {"crosswalks": cws, "hull": self.sc.parking.hull, "zone": self.sc.cfg["parking"]["zone"],
              "min_stationary_s": float(rules["park_min_stationary_s"])}
        report["violations"] = label_run(plan, samples, vrec, prec, rules, link_end, cws, parking=pz)
        report["summary"] = self._summary(report)
        return report

    # ------------------------------------------------------------------ summaries
    @staticmethod
    def _path_len(rows) -> float:
        return float(sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(rows, rows[1:])))

    def _summ_vehicle(self, v: dict, rec: dict | None, rows: list, plan: dict) -> dict:
        rec = {k: x for k, x in (rec or {"vehicle_id": v["vehicle_id"], "spawned": False}).items()
               if not k.startswith("_")}
        links: list = []
        for r in rows:
            if r["link"] and (not links or links[-1] != r["link"]):
                links.append(r["link"])
        sig = next((s for s in plan["signals"] if s["arm"] == v["entry_arm"]), None)
        entered = v["junction_link"] in links
        rec.update({
            "planned_behavior": (v.get("behavior") or {}).get("type"), "maneuver": v["maneuver"],
            "planned_route": v["route_links"], "observed_links": links,
            "samples": len(rows), "moved_m": round(self._path_len(rows), 2),
            "max_speed_kph": round(max((r["speed_kph"] for r in rows), default=0.0), 1),
            "target_speed_kph": v["target_speed_kph"],
            "final_xy": [round(rows[-1]["x"], 2), round(rows[-1]["y"], 2)] if rows else None,
            "entered_junction": entered, "reached_exit": v["exit_link"] in links,
            "signal_at_entry": sig["color_name"] if sig else None,
            "entered_on_red": bool(entered and sig and sig["color_name"] == "red"),
            "collisions": sorted({c for r in rows for c in r.get("collisions", [])}),
            "trajectory": self._traj(rows),
        })
        return rec

    @staticmethod
    def _traj(rows: list, every: int = 2) -> list:
        """[t, x, y, speed_kph, link] — 보고서 크기를 위해 every 샘플마다 + 마지막 샘플."""
        keep = rows[::every] + ([rows[-1]] if rows and (len(rows) - 1) % every else [])
        return [[r["t"], round(r["x"], 2), round(r["y"], 2), round(r["speed_kph"], 1), r.get("link", "")] for r in keep]

    def _summ_parked(self, k: dict, rec: dict | None, rows: list) -> dict:
        rec = {x: y for x, y in (rec or {"vehicle_id": k["vehicle_id"], "spawned": False}).items() if not x.startswith("_")}
        rec.update({"planned_parking": k["parking"], "planned_zone": k["zone"], "samples": len(rows),
                    "moved_m": round(self._path_len(rows), 2),
                    "max_speed_kph": round(max((r["speed_kph"] for r in rows), default=0.0), 1),
                    "stationary_s": round(rows[-1]["t"] - rows[0]["t"], 2) if len(rows) > 1 else 0.0,
                    "final_xy": [round(rows[-1]["x"], 2), round(rows[-1]["y"], 2)] if rows else None})
        return rec

    def _summ_ped(self, p: dict, rec: dict | None, rows: list) -> dict:
        rec = {k: x for k, x in (rec or {"ped_id": p["ped_id"], "spawned": False}).items() if not k.startswith("_")}
        sx, sy = p["start"][0], p["start"][1]
        end = np.asarray(p["end"][:2])
        length = float(math.hypot(end[0] - sx, end[1] - sy))
        first, final = (rows[0], rows[-1]) if rows else (None, None)
        moved = self._path_len(rows)
        d_end = float(math.hypot(final["x"] - end[0], final["y"] - end[1])) if final else None
        first_off = float(math.hypot(first["x"] - sx, first["y"] - sy)) if first else None
        # 도착 = 실제로 걸었고(계획 길이의 80%+), 종점 근처에 섰고, 시작이 시작점 근처였다 (순간이동을 도착으로 오인하지 않음)
        walked = moved >= 0.8 * length
        rec.update({
            "samples": len(rows), "moved_m": round(moved, 2), "planned_length_m": round(length, 2),
            "planned_distance_m": p.get("distance_m"),
            "first_sample_offset_from_start_m": None if first_off is None else round(first_off, 2),
            "teleported": bool(first_off is not None and first_off > 3.0),
            "max_speed_kph": round(max((r["speed_kph"] for r in rows), default=0.0), 2),
            "planned_speed_kph": round(p["speed_mps"] * MPS_TO_KPH, 2),
            "final_xy": [round(final["x"], 2), round(final["y"], 2)] if final else None,
            "final_dist_to_end_m": None if d_end is None else round(d_end, 2),
            "walked": bool(walked),
            "arrived": bool(final and walked and d_end <= float(self.lc["ped_arrive_tol_m"])
                            and not (first_off is not None and first_off > 3.0)),
            "trajectory": self._traj(rows),
        })
        return rec

    @staticmethod
    def _summary(rep: dict) -> dict:
        V, P, S = rep["vehicles"], rep["pedestrians"], rep["signals"]
        return {
            "vehicles_spawned": f"{sum(v['spawned'] for v in V)}/{len(V)}",
            "vehicles_route_accepted": f"{sum(bool(v.get('route_accepted')) for v in V)}/{len(V)}",
            "vehicles_moved_>1m": f"{sum(v.get('moved_m', 0) > 1.0 for v in V)}/{len(V)}",
            "vehicles_entered_junction": f"{sum(v.get('entered_junction', False) for v in V)}/{len(V)}",
            "vehicles_reached_exit": f"{sum(v.get('reached_exit', False) for v in V)}/{len(V)}",
            "vehicles_entered_on_red": [v["vehicle_id"] for v in V if v.get("entered_on_red")],
            "parked_spawned": f"{sum(k['spawned'] for k in rep.get('parked', []))}/{len(rep.get('parked', []))}",
            "pedestrians_spawned": f"{sum(p['spawned'] for p in P)}/{len(P)}",
            "pedestrians_walked": f"{sum(p.get('walked', False) for p in P)}/{len(P)}",
            "pedestrians_arrived": f"{sum(p.get('arrived', False) for p in P)}/{len(P)}",
            "pedestrians_teleported": [p["ped_id"] for p in P if p.get("teleported")],
            "signals_verified": f"{sum(bool(s.get('verified')) for s in S)}/{len(S)}",
            "collisions": {v["vehicle_id"]: v["collisions"] for v in V if v.get("collisions")},
            "observed_violations": _count_types(rep.get("violations", {}).get("events", [])),
            "planned_violations_reproduced": [f"{r['vehicle_id']}:{r['planned']}={'O' if r['reproduced'] else 'X'}"
                                              for r in rep.get("violations", {}).get("planned_vs_observed", [])],
            "errors": rep["errors"], "cleanup_ok": rep.get("cleanup_ok"),
        }


def write_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"live_{report['scenario_type']}_seed{report['seed']}.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
