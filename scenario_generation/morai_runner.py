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

from .camera_rig import CameraRig, annotate as annotate_cameras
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
        self._used_actor_ids: set = set()   # 한 에피소드에서 이미 받은 차량 actor id (서버가 중복 id 를 돌려주는 경우 감지)
        self.rig = CameraRig.from_config(sc.cfg)   # Ego 고정 + 센서셋이 있으면 카메라 가시성 라벨을 붙인다
        self.world_started = False      # 이 인스턴스가 start_world 를 한 번이라도 성공했는가 (배치에서 재사용 판단)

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
        self.world_started = True

    def _ego_actor_id(self):
        try:
            return str(self.grpc.get_ego().get_id())
        except Exception:
            return None

    def _leftover(self, ego: dict) -> list:
        """Ego 를 뺀 현재 차량/보행자 id. 이전 실행 잔여물 확인용."""
        eid = self._ego_actor_id()
        out = []
        for aid, r in self._poll().items():
            if aid == eid or (eid is None and math.hypot(r["x"] - ego["x"], r["y"] - ego["y"]) < 3.0):
                continue
            out.append(aid)
        return sorted(out)

    def _reuse(self, ego: dict):
        """배치의 2번째 이후 에피소드: 월드를 다시 시작하지 않고(= Ego/카메라 유지) 초기 상태로만 되돌린다.

        start_world 는 시뮬레이터를 재시작해 사용자가 단 카메라가 사라질 수 있으므로 쓰지 않는다. 순서:
        내 client_key 액터 삭제 → 잔여물 확인(남으면 재삭제) → 재개 → Ego 위치 확인/복귀. 신호는 계획 적용 단계에서 다시 설정된다.
        """
        g, bc = self.grpc, (self.lc.get("batch") or {})
        g.reset_actors()
        left = self._leftover(ego)
        for _ in range(int(bc.get("reset_retries", 2))):
            if not left:
                break
            self._sleep(float(bc.get("settle_s", 1.0)))
            g.reset_actors()
            left = self._leftover(ego)
        ego["leftover_after_reset"] = left            # 비어 있지 않으면 다른 client_key 가 만든 액터일 수 있다 (이 도구로는 못 지움)
        if left:
            self._say(f"초기화 후에도 액터가 남아 있음: {left}")
        g.resume_world()
        try:
            ex, ey = g.get_ego_xy()
            off = float(math.hypot(ex - ego["x"], ey - ego["y"]))
            ego["actual_xy"], ego["actual_offset_m"] = [float(ex), float(ey)], off
            if off > float(bc.get("ego_tol_m", 1.0)):
                self._say(f"Ego 가 {off:.1f} m 이동해 있음 → 고정 위치로 복귀")
                ego["set_transform_ok"] = bool(g.set_ego_transform(g.make_transform(ego["x"], ego["y"], ego["z"], ego["yaw_deg"])))
        except Exception as exc:
            ego["actual_xy"] = None
            self._say(f"Ego 위치 확인 실패: {exc!r}")
        ego["world_reused"] = True

    def _gear_park(self):
        try:
            from proto.morai.actor.actor_enum_pb2 import GEAR_MODE_P
        except ImportError:                       # proto 경로가 없는 환경(테스트). 값은 actor_enum.proto 의 GEAR_MODE_P = 1
            GEAR_MODE_P = 1
        return self.grpc.get_ego().set_vehicle_gear(GEAR_MODE_P)

    def _hold_ego(self, ego: dict):
        """Ego 정지 제어값 적용. AIMDrive 클라이언트의 기존 메서드만 쓴다(모두 원본에서 확인):
          set_ego_control_mode_auto  - VEHICLE_CONTROL_AUTO_MODE 로 변경 후 실제 모드 확인
          reset_ego_motion           - cruise 끄기 + control(steer 0, speed 0, brake 1.0, throttle 0) + set_velocity(0)
          get_ego().set_vehicle_gear(GEAR_MODE_P)
        각 단계의 성공 여부를 ego["hold"]["steps"] 에 기록하고, 실패해도 에피소드는 계속한다(실패는 리포트에서 확인)."""
        hc = (self.lc["ego"].get("hold") or {})
        h = ego["hold"] = {"enabled": bool(hc.get("enabled", False)), "steps": {}, "errors": []}
        self._hold_state = {"next": 0.0, "corrections": 0, "refresh_ok": 0, "refresh_fail": 0, "max_drift_m": 0.0,
                            "max_speed_kph": 0.0, "samples": 0, "ego_id": None}
        if not h["enabled"]:
            return
        g = self.grpc

        def step(name, fn):
            try:
                ok = bool(fn())
            except Exception as exc:
                ok = False
                h["errors"].append(f"{name}: {exc!r}")
            h["steps"][name] = ok

        if str(hc.get("control_mode", "auto")) == "auto":
            step("control_mode_auto", g.set_ego_control_mode_auto)
        step("brake_and_zero_velocity", g.reset_ego_motion)
        if str(hc.get("gear", "P")) == "P":
            step("gear_P", self._gear_park)
        self._hold_state["ego_id"] = self._ego_actor_id()
        h["ego_actor_id"] = self._hold_state["ego_id"]
        self._say(f"Ego 정지 제어: {h['steps']}" + (f" 오류={h['errors']}" if h["errors"] else ""))

    def _hold_tick(self, ego: dict, rows: dict, t: float):
        """poll 마다: Ego 위치/속도 감시, refresh_s 마다 정지 명령 재전송, drift_tol_m 초과 시 복귀."""
        h = ego.get("hold") or {}
        st = getattr(self, "_hold_state", None)
        if not h.get("enabled") or st is None:
            return
        hc = self.lc["ego"]["hold"]
        row = rows.get(st["ego_id"] or "")
        drift = None
        if row is not None:
            drift = float(math.hypot(row["x"] - ego["x"], row["y"] - ego["y"]))
            st["samples"] += 1
            st["max_drift_m"] = max(st["max_drift_m"], drift)
            st["max_speed_kph"] = max(st["max_speed_kph"], row["speed_kph"])
        if t < st["next"]:
            return
        st["next"] = t + float(hc.get("refresh_s", 1.0))
        try:
            if drift is not None and drift > float(hc.get("drift_tol_m", 0.5)):
                self._say(f"Ego 가 {drift:.2f} m 밀려남 → 복귀")
                self.grpc.set_ego_transform(self.grpc.make_transform(ego["x"], ego["y"], ego["z"], ego["yaw_deg"]))
                st["corrections"] += 1
            ok = bool(self.grpc.stop_ego_control())
        except Exception as exc:
            ok = False
            h["errors"].append(f"refresh: {exc!r}")
        st["refresh_ok" if ok else "refresh_fail"] += 1

    def _hold_summary(self, ego: dict) -> dict:
        h, st = ego.get("hold") or {}, getattr(self, "_hold_state", None) or {}
        if not h.get("enabled"):
            return {"enabled": False}
        tol = float(self.lc["ego"]["hold"].get("drift_tol_m", 0.5))
        stol = float(self.lc["ego"]["hold"].get("speed_tol_kph", 0.5))
        out = {"enabled": True, "steps": h["steps"], "errors": h["errors"][:5], "samples": st.get("samples", 0),
               "max_drift_m": round(st.get("max_drift_m", 0.0), 3), "max_speed_kph": round(st.get("max_speed_kph", 0.0), 3),
               "corrections": st.get("corrections", 0), "refresh_ok": st.get("refresh_ok", 0),
               "refresh_fail": st.get("refresh_fail", 0)}
        out["held"] = bool(all(h["steps"].values()) and not h["errors"] and out["samples"] > 0
                           and out["max_drift_m"] <= tol and out["max_speed_kph"] <= stol)
        return out

    def _set_light(self, tid: str, color: int, sibling: bool) -> dict:
        r = dict(self.grpc.set_traffic_light_color_verified(tid, color, impulse=bool(self.lc["signal_impulse"]), set_sibling=sibling))
        r["verified_immediately"] = bool(r.get("verified"))
        # 설정은 다음 프레임에 반영되므로 즉시 readback 은 이전 값을 줄 수 있다 → 잠시 폴링해서 확인한다.
        r["verified_after_s"] = 0.0 if r["verified_immediately"] else None
        waited = 0.0
        while r["accepted"] and not r["verified"] and waited < float(self.lc["signal_verify_timeout_s"]):
            self._sleep(0.25)
            waited += 0.25
            now = self.grpc.get_traffic_light_state_by_id(tid)
            if now is not None and int(now.get("color")) == int(color):
                r["verified"], r["after"], r["verified_after_s"] = True, now, waited
        return r

    def _apply_signals(self, plan: dict) -> list:
        out = []
        for s in plan["signals"]:
            r = self._set_light(s["traffic_light_id"], s["color"], True)
            r["arm"], r["color_name"] = s["arm"], s["color_name"]
            out.append(r)
            self._say(f"signal {s['arm']} {s['traffic_light_id']} -> {s['color_name']}({s['color']}) "
                      f"accepted={r['accepted']} verified={r['verified']}")
        return out

    def _apply_ped_signals(self, plan: dict) -> list:
        """보행자 신호등을 보행/정지로 맞춘다 (차량 신호 다음에). set_sibling=False: 같은 그룹의 차량 신호등을 건드리지 않는다.
        색 값이 설정(ped_signal_colors)에 없으면 설정하지 않고 그 사실만 기록한다."""
        out = []
        for s in plan.get("ped_signals", []):
            rec = {k: s[k] for k in ("traffic_light_id", "crosswalk_id", "arm", "phase_arm", "walk", "color_name", "color")}
            if s["color"] is None:
                rec.update(applied=False, verified=False, reason="ped_signal_colors 미설정 (서버가 보행자 신호등을 조회/검증하지 못함)")
            else:
                r = self._set_light(s["traffic_light_id"], s["color"], False)
                rec.update(applied=True, accepted=r["accepted"], verified=r["verified"], before=r.get("before"), after=r.get("after"))
                self._say(f"ped signal {s['arm']} {s['traffic_light_id']} -> {s['color_name']}({s['color']}) "
                          f"accepted={r['accepted']} verified={r['verified']}")
            out.append(rec)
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
        aid = str(actor.get_id())
        if aid in self._used_actor_ids:
            # 서버가 'SUCCESS' 로 답하면서 이미 있는 차량의 id 를 돌려주는 경우가 있다(실측: normal seed 6, 차량 10대째 veh_09 가 veh_00 의 id '1').
            # 그대로 두면 이 차량의 경로/속도 설정이 먼저 만든 차량에 덮어써지고 기록도 섞인다 → 실패로 처리하고 destroy 는 하지 않는다(같은 actor 를 지워 버림).
            rec["spawn_error"] = f"duplicate_actor_id:{aid}"
            self._say(f"{vid}: 서버가 이미 사용 중인 actor id {aid} 를 반환 → spawn 실패로 처리")
            return rec
        self._used_actor_ids.add(aid)
        rec["spawned"], rec["actor_id"] = True, aid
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
        aid = str(actor.get_id())
        if aid in self._used_actor_ids:
            rec["spawn_error"] = f"duplicate_actor_id:{aid}"
            self._say(f"{kid}: 서버가 이미 사용 중인 actor id {aid} 를 반환 → spawn 실패로 처리")
            return rec
        self._used_actor_ids.add(aid)
        rec["spawned"], rec["actor_id"], rec["_actor"] = True, aid, actor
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
        plan_len = math.hypot(dx, dy)
        ext = float((self.lc.get("ped_exit_extension_m") or {}).get(p["kind"], 0.0))
        length = plan_len + ext                    # 실제로 걷는 길이 = 계획 길이 + 횡단보도 밖으로 나가는 연장
        kph = p["speed_mps"] * MPS_TO_KPH
        rec = {"ped_id": pid, "kind": p["kind"], "model": p["model"], "spawned": False, "actor_id": None,
               "yaw_deg": math.degrees(math.atan2(dy, dx)), "_dir": (dx / plan_len, dy / plan_len), "_len": length, "exit_extension_m": ext,
               "_start": (sx, sy), "_z": sz, "_v_mps": float(p["speed_mps"]), "stopped_t_s": None,
               "walk_cmd_accepted": None, "locomotion": None}
        waiting = p["kind"] == "waiting"             # 대기 보행자: 서 있다가 wait_s 뒤에 걷기 시작 (spawn 은 정지 상태)
        rec.update(_kph=kph, _wait_s=float(p.get("wait_s") or 0.0) if waiting else 0.0)
        if waiting:
            rec["wait_s_planned"] = rec["_wait_s"]
        tf = self.grpc.make_transform(sx, sy, sz, rec["yaw_deg"])
        ped = self.grpc.spawn_pedestrian(
            transform=tf, model_name=p["model"], label=pid, velocity=0.0 if waiting else kph,
            active_dist=0.0, move_dist=length + float(self.lc["ped_move_dist_margin_m"]), start_action=not waiting)
        if ped is None:
            self._say(f"{pid}: spawn 실패")
            return rec
        getter = getattr(ped, "get_id", None)
        rec["spawned"] = True
        rec["actor_id"] = str(getter()) if getter else None
        rec["_actor"] = ped
        rec["_rot"] = self.grpc.make_transform(0.0, 0.0, 0.0, rec["yaw_deg"]).rotation
        if not waiting:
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
            walk_t0 = rec["t_spawned_s"] + rec.get("_wait_s", 0.0)        # 대기 보행자는 wait_s 동안 제자리 (이동/자체보행 판정 모두 건너뜀)
            if t < walk_t0:
                continue
            if rec.get("_wait_s") and "t_walk_started_s" not in rec:
                rec["t_walk_started_s"] = round(t, 2)
                rec["walk_cmd_accepted"] = bool(rec["_actor"].control(rec["_rot"], rec["_kph"]))
            elapsed = t - walk_t0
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
                rec["_k_t0"] = walk_t0                    # 전환 지연 때문에 계획 타이밍(횡단보도 도착 시각)이 밀리지 않도록 spawn 시각 기준
            s = min(rec["_len"], rec["_v_mps"] * (t - rec["_k_t0"]))
            tf = self.grpc.make_transform(rec["_start"][0] + ux * s, rec["_start"][1] + uy * s,
                                          float(self.lc.get("ped_kinematic_z_m", 0.0)), rec["yaw_deg"])
            rec["kinematic_steps"] = rec.get("kinematic_steps", 0) + 1
            if not rec["_actor"].set_transform(tf):
                rec["kinematic_set_transform_failures"] = rec.get("kinematic_set_transform_failures", 0) + 1

    def _stop_peds_at_end(self, prec: dict, rows: dict, t: float):
        """종점(길이 - stop_margin) 에 도달한 보행자를 정지시킨다 (보행자는 move_dist 까지 계속 걷기 때문).
        ped_after_arrival=despawn 이면 정지 후 ped_despawn_dwell_s 뒤 제거한다(종점에 서 있는 보행자가 '횡단 대기'로 오해되지 않게)."""
        if str(self.lc.get("ped_after_arrival", "despawn")) == "despawn":
            dwell = float(self.lc.get("ped_despawn_dwell_s", 1.0))
            for rec in prec.values():
                if rec.get("despawned_t_s") is not None:
                    if rec.get("despawn_confirmed") is None and (rec.get("actor_id") or "") not in rows:
                        rec["despawn_confirmed"] = True       # destroy() 는 반환값이 없어서, 이후 폴링에서 사라졌는지로 확인한다
                elif rec.get("stopped_t_s") is not None and t - rec["stopped_t_s"] >= dwell:
                    try:
                        rec["_actor"].destroy()
                    except Exception as exc:
                        rec["despawn_error"] = repr(exc)
                    rec["despawned_t_s"] = round(t, 2)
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
            row = {"x": float(loc.x), "y": float(loc.y), "z": float(getattr(loc, "z", 0.0)),
                   "speed_kph": float(math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2))}
            try:
                row["link"] = str(st.vehicle_state.current_link_info.id.value)
                row["collisions"] = [str(c) for c in st.vehicle_state.collision_objects if str(c).strip()]
            except Exception:
                row["link"], row["collisions"] = "", []
            rows[aid] = row
        return rows

    # ------------------------------------------------------------------ 경로 끝 차량 제거
    def _retire_vehicles(self, plan: dict, vrec: dict, rows: dict, t: float):
        """경로가 끝난 NPC 는 제멋대로 돌아다닌다(실측: 도로 밖 잔디로 나가거나 U턴해 교차로로 되돌아옴) → 경로 끝 직전에 제거한다.
        제거 조건: (a) 마지막 링크 위에서 링크 끝까지 vehicle_retire_before_end_m 이하, (b) 진출 링크를 지난 뒤 경로 밖 링크로 나감."""
        if not self.lc.get("vehicle_retire", True):
            return
        before = float(self.lc.get("vehicle_retire_before_end_m", 10.0))
        links = self.sc.imap.links
        for v in plan["vehicles"]:
            rec = vrec.get(v["vehicle_id"])
            if not rec or not rec.get("spawned") or rec.get("retired_t_s") is not None or "_actor" not in rec:
                continue
            row = rows.get(rec.get("actor_id") or "")
            if row is None:
                continue
            route, lk = v["route_links"], row.get("link", "")
            if lk == v["exit_link"] or lk in route[route.index(v["exit_link"]):]:
                rec["_past_exit"] = True
            reason = None
            if lk == route[-1] and math.hypot(row["x"] - links[lk].points[-1, 0], row["y"] - links[lk].points[-1, 1]) <= before:
                reason = "near_route_end"
            elif rec.get("_past_exit") and lk not in route:
                reason = "left_route"
            if reason:
                try:
                    rec["_actor"].destroy()
                    rec["retired_t_s"], rec["retire_reason"] = round(t, 2), reason
                except Exception as exc:
                    rec["retire_error"] = repr(exc)
                    rec["retired_t_s"] = round(t, 2)

    # ------------------------------------------------------------------ 보행자 게이팅 (우연한 양보 위반 방지)
    def _gate_deadline(self, p: dict, duration: float) -> float:
        speed = max(float(p["speed_mps"]), 0.1)
        ext = float((self.lc.get("ped_exit_extension_m") or {}).get("crosswalk", 0.0)) / speed
        return duration - float(p.get("distance_m") or 0.0) / speed - ext - 1.0

    @staticmethod
    def _dist_to_poly(pt, poly) -> float:
        from matplotlib.path import Path as _P
        poly = np.asarray(poly, float)[:, :2]
        if _P(poly).contains_point(pt):
            return 0.0
        best = float("inf")
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            ab = b - a
            L = float(ab @ ab)
            u = 0.0 if L == 0 else min(max(float((np.asarray(pt) - a) @ ab) / L, 0.0), 1.0)
            best = min(best, float(np.hypot(*(np.asarray(pt) - (a + u * ab)))))
        return best

    def _gate_cleared(self, p: dict, samples: dict, vrec: dict, t: float) -> bool:
        cc = self.sc.cfg["pedestrians"]["clean"]
        on_m, clear_m, after_s = float(cc["gate_on_m"]), float(cc["gate_clear_m"]), float(cc["gate_after_s"])
        poly = self.sc.imap.crosswalks[p["crosswalk_id"]].stripes[p["single_crosswalk_id"]]
        for vid in p["gate_vehicles"]:
            rows = samples.get(vid, [])
            on_i = next((i for i, r in enumerate(rows) if self._dist_to_poly((r["x"], r["y"]), poly) <= on_m), None)
            if on_i is None:
                return False                                  # 아직 횡단보도에 닿지도 않음 (정지/지연)
            out_t = None
            for r in rows[on_i:]:
                if self._dist_to_poly((r["x"], r["y"]), poly) > clear_m:
                    out_t = r["t"] if out_t is None else out_t
                else:
                    out_t = None
            if out_t is None or t < out_t + after_s:
                return False
        return True

    # ------------------------------------------------------------------ run
    def run(self, plan, duration_s: float | None = None, keep_actors: bool = False, reuse_world: bool = False) -> dict:
        """reuse_world=True 이고 이 인스턴스가 이미 월드를 시작했으면 start_world 없이 초기화만 한다 (반복 실행용)."""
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
        self._used_actor_ids: set = set()
        vrec: dict = {}
        krec: dict = {}
        prec: dict = {}
        samples: dict = {}
        try:
            if reuse_world and self.world_started:
                self._reuse(ego)
            else:
                self._start(ego)
            self._hold_ego(ego)
            report["signals"] = self._apply_signals(plan)
            report["ped_signals"] = self._apply_ped_signals(plan)
            for v in plan["vehicles"]:
                vrec[v["vehicle_id"]] = self._spawn_vehicle(v)
            for k in plan.get("parked", []):
                krec[k["vehicle_id"]] = self._spawn_parked(k)
            for rec in vrec.values():          # 전 차량 동시 출발 (t0 = 출발 시각)
                self._release_vehicle(rec)
            t0 = self._clock()
            # 이벤트 t_s(= t0 기준 상대 시각)를 다른 프로세스 기록(카메라 녹화 등)과 맞추기 위한 PC 시각
            report["t0_wall_s"] = time.time()
            pending = sorted(plan["pedestrians"], key=lambda p: p["start_delay_s"])
            step_s = min(float(self.lc.get("ped_step_s", 0.05)), poll_s)
            retry_s, retry_gap_s = float(self.lc.get("ped_spawn_retry_s", 3.0)), float(self.lc.get("ped_spawn_retry_gap_s", 0.3))
            spawn_first, spawn_tries = {}, {}
            next_poll, rows = 0.0, {}
            while True:
                t = self._clock() - t0
                while pending and pending[0]["start_delay_s"] <= t:
                    p = pending.pop(0)
                    if p.get("gate_vehicles") and self.lc.get("ped_gating", True):
                        # 우연히 겹치지 않게: 먼저 지나가기로 한 차량이 실제로 횡단보도를 벗어난 것을 확인한 뒤 출발 (NPC 가 서거나 늦을 수 있음)
                        deadline = self._gate_deadline(p, duration)
                        if not self._gate_cleared(p, samples, vrec, t):
                            if t < deadline:
                                pending.append(dict(p, start_delay_s=t + poll_s))
                                pending.sort(key=lambda q: q["start_delay_s"])
                                continue
                            prec[p["ped_id"]] = {"ped_id": p["ped_id"], "spawned": False, "gated_out": True,
                                                 "gate_vehicles": list(p["gate_vehicles"])}
                            self._say(f"{p['ped_id']}: 먼저 지나갈 차량 {p['gate_vehicles']} 이 횡단보도를 벗어나지 않아 보행자를 내보내지 않음")
                            continue
                        p = dict(p, gate_released_t_s=round(t, 2))
                    rec = self._spawn_ped(p)
                    rec["t_spawned_s"] = round(t, 2)
                    first = spawn_first.setdefault(p["ped_id"], t)
                    rec["spawn_attempts"] = spawn_tries[p["ped_id"]] = spawn_tries.get(p["ped_id"], 0) + 1
                    if not rec["spawned"] and t - first < retry_s:
                        # MORAI 는 다른 보행자/차량이 가까이 있으면 'Unknown error' 로 spawn 을 거부한다(실측: seed 4 보행자 2.1 m 간격,
                        # seed 11 지나가는 차량) → 잠시 뒤 다시 시도한다. 늦게 뜬 만큼 그 보행자의 타이밍도 늦어진다(t_spawned_s 에 기록).
                        pending.append(dict(p, start_delay_s=t + retry_gap_s))
                        pending.sort(key=lambda q: q["start_delay_s"])
                        continue
                    if rec["spawned"] and spawn_tries[p["ped_id"]] > 1:
                        rec["spawn_delayed_s"] = round(t - first, 2)
                    prec[p["ped_id"]] = rec
                if t >= next_poll:        # 상태 조회/기록은 poll_s 주기, 보행자 이동 갱신은 더 촘촘한 step_s 주기
                    rows = self._poll()
                    self._hold_tick(ego, rows, t)
                    for key, rec in list(vrec.items()) + list(krec.items()) + list(prec.items()):
                        row = rows.get(rec.get("actor_id") or "")
                        if row is not None:
                            samples.setdefault(key, []).append({"t": round(t, 2), **row})
                    self._stop_peds_at_end(prec, rows, t)
                    self._retire_vehicles(plan, vrec, rows, t)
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
        report["violations"] = label_run(plan, samples, vrec, prec, rules, link_end, cws, parking=pz,
                                       drivable=self.sc.imap.drivable)
        report["ego_hold"] = self._hold_summary(ego)
        if self.rig is not None:
            report["cameras"] = annotate_cameras(report["violations"], plan, samples, self.rig)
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
        # 도착 = 계획 끝점 *이상* 진행했고(연장 구간 포함) 경로에서 옆으로 벗어나지 않음
        ux, uy = ((end[0] - sx) / length, (end[1] - sy) / length) if length > 0 else (1.0, 0.0)
        if final:
            prog = (final["x"] - sx) * ux + (final["y"] - sy) * uy
            lat = abs(-(final["x"] - sx) * uy + (final["y"] - sy) * ux)
            d_end = float(math.hypot(max(0.0, length - prog), lat))
        else:
            d_end = None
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
            "wait_s_planned": p.get("wait_s") if p["kind"] == "waiting" else None,
            "waiting_mode": (p.get("waiting") or {}).get("mode"),
            "despawned_t_s": rec.get("despawned_t_s"),
            "despawn_confirmed": rec.get("despawn_confirmed"),
            "z_first": None if not rows else round(rows[0].get("z", 0.0), 3),
            "z_min": None if not rows else round(min(r.get("z", 0.0) for r in rows), 3),
            "z_drop_m": None if not rows else round(rows[0].get("z", 0.0) - min(r.get("z", 0.0) for r in rows), 3),
            # 대기 보행자는 연석(인도 -> 차도) 단차가 z 낙차에 섞이므로(실측 0.2~0.3 m) 더 큰 임계값을 쓴다
            "buried_suspect": bool(rows and rows[0].get("z", 0.0) - min(r.get("z", 0.0) for r in rows)
                                   > float(self.lc.get("ped_buried_drop_waiting_m" if p["kind"] == "waiting" else "ped_buried_drop_m", 0.3))),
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
            "pedestrians_buried_suspect": [p["ped_id"] for p in P if p.get("buried_suspect")],
            "pedestrians_teleported": [p["ped_id"] for p in P if p.get("teleported")],
            "signals_verified": f"{sum(bool(s.get('verified')) for s in S)}/{len(S)}",
            "ped_signals_verified": f"{sum(bool(s.get('verified')) for s in rep.get('ped_signals', []))}/{len(rep.get('ped_signals', []))}",
            "collisions": {v["vehicle_id"]: v["collisions"] for v in V if v.get("collisions")},
            "observed_violations": _count_types(rep.get("violations", {}).get("events", [])),
            "planned_violations_reproduced": [f"{r.get('vehicle_id') or r.get('ped_id')}:{r['planned']}={'O' if r['reproduced'] else 'X'}"
                                              for r in rep.get("violations", {}).get("planned_vs_observed", [])],
            "ego_hold": {k: rep.get("ego_hold", {}).get(k) for k in ("held", "max_drift_m", "max_speed_kph", "corrections")},
            "errors": rep["errors"], "cleanup_ok": rep.get("cleanup_ok"),
        }


def write_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"live_{report['scenario_type']}_seed{report['seed']}.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
