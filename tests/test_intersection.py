"""핵심 불변식 테스트. 실행: python -m pytest tests -q  (MGeo/AIMDrive 경로가 설정 파일과 같아야 한다)"""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_generation.intersection_scenario import IntersectionScenario, ScenarioType  # noqa: E402


@pytest.fixture(scope="module")
def sc():
    # AIMDrive/MGeo 는 설정 파일(paths.*)의 로컬 경로에 있어야 한다. 없는 PC 에서는 에러 대신 이유를 밝히고 건너뛴다.
    import yaml
    from scenario_generation.intersection_scenario import DEFAULT_CONFIG
    paths = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))["paths"]
    missing = [k for k in ("aimdrive_root", "mgeo_root") if not Path(paths[k]).exists()]
    if missing:
        pytest.skip(f"AIMDrive/MGeo 경로 없음 ({', '.join(f'{k}={paths[k]}' for k in missing)}) — intersection_config.yaml paths 수정 필요")
    return IntersectionScenario.from_config()


def test_target_intersection_identified(sc):
    im = sc.imap
    assert len(im.junction_links) == 12 and len(im.arms) == 4
    assert all(m.consistent for m in im.movements)            # MGeo related_signal == 기하 판정
    assert {m.maneuver for m in im.movements} == {"straight", "left", "right"}
    assert all(a.stop_line and a.car_signals and a.crosswalk for a in im.arms.values())
    assert im.mesh_coverage > 0.99
    assert not im.warnings


def test_no_lane_change_links_in_graph(sc):
    g, L = sc.imap.graph, sc.imap.links
    assert all(not L[n].is_lane_change for ns in g.adj.values() for n in ns)


@pytest.mark.parametrize("stype", [t.value for t in ScenarioType])
def test_plans_valid_and_reproducible(sc, stype):
    for seed in (0, 1, 2):
        p = sc.generate(stype, seed)
        assert sc.validate(p) == []
        assert p.sha256() == sc.generate(stype, seed).sha256()
    assert sc.generate(stype, 0).sha256() != sc.generate(stype, 1).sha256()


def test_vehicles_independent_of_pedestrian_count(sc):
    a = sc.generate("normal", 5, crosswalk_peds=0)
    b = sc.generate("normal", 5, crosswalk_peds=2)
    assert a.vehicles == b.vehicles


def test_validator_rejects_bad_plans(sc):
    p = sc.generate("compound", 2)
    def bad(f):
        q = copy.deepcopy(p)
        f(q)
        return sc.validate(q)
    assert bad(lambda q: q.vehicles[0].update(x=q.vehicles[0]["x"] + 25, y=q.vehicles[0]["y"] + 25))
    assert bad(lambda q: q.vehicles[0].update(spawn_link=q.vehicles[0]["junction_link"]))
    assert bad(lambda q: q.vehicles[0].update(maneuver="left" if q.vehicles[0]["maneuver"] != "left" else "right"))
    cw = next(x for x in p.pedestrians if x["kind"] == "crosswalk")
    assert bad(lambda q: next(x for x in q.pedestrians if x["kind"] == "crosswalk").update(
        start=(cw["start"][0] + 9, cw["start"][1], cw["start"][2])))


# ---------------------------------------------------------------- 6단계: 실행기 (서버 없이 Fake 클라이언트로)
class _Tf(tuple):
    """(x, y, z, yaw) + .rotation (Euler, z=yaw) — make_transform 의 실제 반환 형태 흉내."""
    @property
    def rotation(self):
        from types import SimpleNamespace as NS
        return NS(x=0.0, y=0.0, z=self[3])


class _Actor:
    def __init__(self, aid, log, owner=None):
        self.aid, self.log, self.owner = aid, log, owner

    def get_id(self):
        return self.aid

    def control(self, direction, speed):                                   # Pedestrian.control(rotation, speed_kph)
        import math
        self.log.append(("ped_control", self.aid, direction.z, speed))
        if speed > 0:
            self.owner.walking[self.aid] = [math.cos(math.radians(direction.z)), math.sin(math.radians(direction.z))]
        else:
            self.owner.walking.pop(self.aid, None)
        return True

    def set_pause(self, on):
        self.log.append(("set_pause", self.aid, on))
        return True

    def set_transform(self, tf):                                           # Actor.set_transform — 위치를 그대로 옮긴다
        self.log.append(("set_transform", self.aid, tf[0], tf[1], tf[2]))
        self.owner.pos[self.aid] = tf
        return True

    def destroy(self):
        self.log.append(("destroy", self.aid))
        if self.owner is not None:
            self.owner.pos.pop(self.aid, None)
            self.owner.walking.pop(self.aid, None)


class FakeGrpc:
    """MoraiGrpcClient 가 쓰는 메서드만 흉내. 호출 인자를 log 에 남긴다."""

    def __init__(self, reject_route_for=None):
        from types import SimpleNamespace as NS
        self.log, self.n, self.pos, self.reject_route_for = [], 0, {}, reject_route_for
        self.walking = {}
        self.world = NS(get_all_actors_state=self._states)
        self._NS = NS

    def connect(self): self.log.append(("connect",))
    def make_transform(self, x, y, z, yaw): return _Tf((x, y, z, yaw))
    def start_world(self, tf): self.log.append(("start_world", tf))
    def resume_world(self): self.log.append(("resume",))
    def set_ego_transform(self, tf): self.ego = tf; self.log.append(("ego_set_transform", tf[0], tf[1])); self.pos["EGO"] = tf; return True
    def get_ego(self):
        g = self
        return type("E", (), {"get_id": lambda s: "EGO", "set_vehicle_gear": lambda s, gear: g.log.append(("ego_gear", gear)) or True})()
    def set_ego_control_mode_auto(self): self.log.append(("ego_mode_auto",)); return True
    def reset_ego_motion(self): self.log.append(("ego_reset_motion",)); return True
    def stop_ego_control(self): self.log.append(("ego_stop",)); return True
    def get_ego_xy(self): return self.ego[0], self.ego[1]
    def reset_actors(self): self.log.append(("reset_actors",)); return True

    def set_traffic_light_color_verified(self, tl, color, impulse=True, set_sibling=True):
        self.log.append(("signal", tl, color, impulse))
        return {"accepted": True, "verified": True, "id": tl, "target_color": color}

    def _new(self, tf):
        self.n += 1
        aid = f"A{self.n}"
        self.pos[aid] = tf
        return _Actor(aid, self.log, self)

    def spawn_vehicle(self, transform, model_name, label, velocity, multi_ego, pause=False):
        self.log.append(("spawn_vehicle", label, velocity, multi_ego, pause))
        a = self._new(transform)
        self.link_of = getattr(self, "link_of", {})
        return a

    def set_vehicle_route(self, actor, links, decision_range, route_waypoint_indices, label):
        self.log.append(("route", label, list(links), dict(route_waypoint_indices)))
        return label != self.reject_route_for

    def set_vehicle_speed_limit(self, actor, limit, enabled=True): self.log.append(("limit", actor.aid, limit)); return True
    def set_vehicle_ai(self, actor, on): self.log.append(("ai", actor.aid, on)); return True
    def set_vehicle_velocity(self, actor, v): self.log.append(("velocity", actor.aid, v)); return True

    def spawn_pedestrian(self, transform, model_name, label, velocity, active_dist, move_dist, start_action):
        self.log.append(("spawn_ped", label, velocity, active_dist, move_dist, start_action, transform[3]))
        return self._new(transform)                                   # control() 명령을 받기 전에는 걷지 않는다

    def _states(self, vehicle, pedestrian, obstacle):
        NS = self._NS
        for aid, d in self.walking.items():                           # 걷는 보행자는 폴링마다 1.0 m 전진
            x, y, z, yaw = self.pos[aid]
            self.pos[aid] = (x + d[0], y + d[1], z, yaw)
        st = [NS(actor_info=NS(id=NS(value=aid)), transform=NS(location=NS(x=tf[0], y=tf[1], z=tf[2])),
                 velocity=NS(x=0.0 if aid == "EGO" else 5.0, y=0.0, z=0.0),
                 vehicle_state=NS(current_link_info=NS(id=NS(value="L")), collision_objects=[]))
              for aid, tf in self.pos.items()]
        return NS(states=st)


def _run_fake(sc, plan, duration=30.0, **kw):
    from scenario_generation.morai_runner import LiveRunner
    gating = kw.pop("gating", False)
    g = FakeGrpc(**kw)
    sc.cfg["live"]["ped_gating"] = gating            # FakeGrpc 차량은 움직이지 않으므로 기본은 끔
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=duration)
    return g, rep


def test_live_commands_units_and_order(sc):
    plan = sc.generate("compound", 3)
    g, rep = _run_fake(sc, plan)
    L = g.log
    assert L[0][0] == "connect" and ("reset_actors",) in L and L[-1] == ("reset_actors",)   # 시작/끝 정리
    assert not rep["errors"] and rep["summary"]["vehicles_spawned"] == f"{len(plan.vehicles)}/{len(plan.vehicles)}"
    for s in plan.signals:                                                                   # 계획 신호 그대로, 영구 설정으로 적용
        assert ("signal", s["traffic_light_id"], s["color"], False) in L                    # (impulse 면 MORAI 신호 주기가 덮어씀)
    first_release = next(k for k, e in enumerate(L) if e[0] == "set_pause" and e[2] is False)
    last_spawn = max(k for k, e in enumerate(L) if e[0] == "spawn_vehicle")
    assert last_spawn < first_release            # 경쟁 상태 방지: 모든 차량을 만든 뒤에야 첫 차량이 출발한다 (seed 7 실측 버그)
    for v in plan.vehicles:
        vid, kph = v["vehicle_id"], v["target_speed_kph"]
        assert ("spawn_vehicle", vid, 0.0, False, True) in L                                 # 정지(pause) 상태로 spawn
        route = next(e for e in L if e[0] == "route" and e[1] == vid)
        assert route[2] == v["route_links"] and 0 <= route[3][v["route_links"][0]]
        k_route = next(k for k, e in enumerate(L) if e[0] == "route" and e[1] == vid)
        lim = next(e for e in L[k_route:] if e[0] == "limit")                                # 이 차량 route 직후의 speed limit
        assert abs(lim[2] - kph / 3.6) < 1e-9                                                # speed limit = m/s
        aid = lim[1]
        idx = lambda kind: next(k for k, e in enumerate(L) if e[0] == kind and e[1] in (aid, vid))  # noqa: E731
        assert idx("route") < idx("limit") < first_release                                   # route → limit → (전원) 출발
        assert ("velocity", aid, kph) in L                                                   # 출발 후 velocity = km/h
        assert next(k for k, e in enumerate(L) if e[:2] == ("set_pause", aid)) < idx("ai") < idx("velocity")
    import math
    for p in plan.pedestrians:                                                               # 보행자: 직선 보행 방식
        e = next(e for e in L if e[0] == "spawn_ped" and e[1] == p["ped_id"])
        dx, dy = p["end"][0] - p["start"][0], p["end"][1] - p["start"][1]
        assert abs(e[2] - p["speed_mps"] * 3.6) < 1e-9                                        # velocity = km/h
        assert e[3] == 0.0 and e[5] is True                                                   # active_dist=0, start_action
        ext = sc.cfg["live"]["ped_exit_extension_m"].get(p["kind"], 0.0)
        assert abs(e[4] - (math.hypot(dx, dy) + ext + 2.0)) < 1e-9                           # move_dist = 길이 + 횡단보도 밖 연장 + 2 m
        assert abs(math.cos(math.radians(e[6])) * math.hypot(dx, dy) - dx) < 1e-6             # yaw = 진행 방향
        walk = [x for x in L if x[0] == "ped_control" and x[3] > 0
                and abs(x[3] - p["speed_mps"] * 3.6) < 1e-9 and abs(x[2] - e[6]) < 1e-9]       # Euler yaw + km/h 로 걷기 명령
        assert len(walk) == 1
        assert any(x[0] == "ped_control" and x[1] == walk[0][1] and x[3] == 0.0 for x in L)   # 같은 보행자를 종점에서 정지
    ped_rep = rep["pedestrians"]
    assert all(r["walked"] and r["arrived"] and not r["teleported"] for r in ped_rep)


def test_live_teleported_pedestrian_is_not_reported_as_arrived(sc):
    """실측에서 겪은 오류의 회귀 방지: 서버가 보행자를 종점에 즉시 놓으면 '도착'이 아니라 teleported 로 보고해야 한다."""
    import math

    class _NoWalk(dict):
        def __setitem__(self, k, v):                                                          # control 명령을 받아도 안 걷는다
            pass

    class Teleporting(FakeGrpc):
        def __init__(self):
            super().__init__()
            self.walking = _NoWalk()

        def spawn_pedestrian(self, transform, *a, **k):
            x, y, z, yaw = transform
            a_ = self._new((x + 10 * math.cos(math.radians(yaw)), y + 10 * math.sin(math.radians(yaw)), z, yaw))
            return a_                                                                         # walking 등록 안 함 → 정지

    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 3)
    g, t = Teleporting(), {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=20.0)
    assert rep["pedestrians"] and all(p["teleported"] and not p["walked"] and not p["arrived"] for p in rep["pedestrians"])
    assert rep["summary"]["pedestrians_arrived"].startswith("0/")
    assert len(rep["summary"]["pedestrians_teleported"]) == len(plan.pedestrians)


def test_live_route_rejection_destroys_actor(sc):
    plan = sc.generate("normal", 1, crosswalk_peds=0)
    bad = plan.vehicles[0]["vehicle_id"]
    g, rep = _run_fake(sc, plan, reject_route_for=bad)
    assert any(e[0] == "destroy" for e in g.log)
    assert next(v for v in rep["vehicles"] if v["vehicle_id"] == bad)["spawned"] is False


def test_live_refuses_invalid_plan(sc):
    p = sc.generate("compound", 2)
    p.vehicles[0].update(x=p.vehicles[0]["x"] + 25, y=p.vehicles[0]["y"] + 25)
    g = FakeGrpc()
    with pytest.raises(ValueError):
        sc.run_live(p, grpc=g)
    assert g.log == []                                                                        # 서버에 아무것도 보내지 않음


def test_ego_far_from_junction_and_npcs(sc):
    import math
    from scenario_generation.morai_runner import LiveRunner, first_waypoint_ahead
    plan = sc.generate("compound", 3).to_dict()
    ego = LiveRunner(sc, grpc=FakeGrpc()).pick_ego_pose(plan)
    assert ego["distance_from_junction_m"] >= 60.0
    assert all(math.hypot(ego["x"] - v["x"], ego["y"] - v["y"]) >= 25.0 for v in plan["vehicles"])
    assert ego["link_id"] not in {l for v in plan["vehicles"] for l in v["route_links"]}
    pts = sc.imap.links[plan["vehicles"][0]["spawn_link"]].points
    s = plan["vehicles"][0]["s_m"]
    i = first_waypoint_ahead(pts, s)
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    assert cum[i] >= s - 0.05 and (i == 0 or cum[i - 1] < s - 0.05)                          # 바로 앞 waypoint


def test_ego_fixed_pose_is_used_verbatim_and_camera_recorded(sc):
    import math
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 3).to_dict()
    r = LiveRunner(sc, grpc=FakeGrpc())
    fp = r.lc["ego"]["fixed_pose"]
    ego = r.pick_ego_pose(plan)
    assert (ego["x"], ego["y"], ego["z"], ego["yaw_deg"]) == (fp["x"], fp["y"], fp["z"], fp["yaw_deg"])
    assert ego["fixed"] and ego["min_dist_to_plan_actor_m"] >= 25.0
    # 카메라는 Ego 앞 50 m, 위 26 m (좌/우 8 m 는 Y 부호 미확인이라 두 후보를 모두 기록)
    for k in ("camera_world_if_y_left", "camera_world_if_y_right"):
        cx, cy, cz = ego[k]
        assert abs(cz - (fp["z"] + 26.0)) < 1e-9
        assert abs(math.hypot(cx - fp["x"], cy - fp["y"]) - math.hypot(50.0, 8.0)) < 1e-6
    # fixed_pose 를 끄면 자동 선택으로 돌아간다
    r.lc["ego"]["fixed_pose"] = None          # sc.cfg 는 공유 객체이므로 반드시 복구
    try:
        auto = r.pick_ego_pose(plan)
    finally:
        r.lc["ego"]["fixed_pose"] = fp
    assert not auto.get("fixed") and auto["link_id"]


def test_violation_labels_from_observed_trajectories():
    from scenario_generation.violation_labels import label_run
    def veh(i, arm, beh=None):
        return {"vehicle_id": i, "entry_arm": arm, "entry_link": f"E{i}", "junction_link": f"J{i}",
                "exit_link": f"X{i}", "behavior": {"type": beh} if beh else None,
                "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.5, 0.0]}
    plan = {"vehicles": [veh("a", "N", "speeding"), veh("b", "N", "run_red_light"), veh("c", "N", "run_red_light"),
                         veh("d", "S", "no_yield_to_pedestrian"), veh("e", "N", "run_red_light")],
            "signals": [{"arm": "N", "color_name": "red"}, {"arm": "S", "color_name": "straight_green"}]}
    R = lambda t, x, y, v, link, col=(): {"t": t, "x": x, "y": y, "speed_kph": v, "link": link, "collisions": list(col)}
    samples = {
        "a": [R(0, 0, 50, 20, "far_away_link"), R(1, 5, 50, 52.0, "far_away_link")],                       # 링크 이름이 구역과 다르면 무시
        "b": [R(0, 0, 50, 20, "Eb"), R(1, 5, 50, 20, "Eb")],                            # 정지선 앞 — 위반 아님
        "c": [R(0, 0, 50, 25, "Ec"), R(1, 5, 50, 31.0, "Jc"), R(2, 9, 50, 31.0, "Jc")],  # 적색 진입 + 31>30
        "d": [R(0, 0, 0, 10, "Ed"), R(1, 4, 0, 12, "Jd", ["99"])],
        "e": [R(0, 0, 80, 20, "Ee"), R(1, 29.0, 80, 0.0, "Ee")],                       # 정지했지만 앞 범퍼(2.5 m)가 정지선을 1.5 m 넘음
        "p0": [R(0, 5, 3, 4.0, ""), R(1, 5, 1.5, 4.0, "")],
    }
    out = label_run(plan, samples, {}, {"p0": {"actor_id": 99}}, {"speed_limit_kph": 30.0},
                    link_end={"Ea": (60.0, 50.0), "Eb": (30.0, 50.0), "Ec": (30.0, 50.0), "Ee": (30.0, 80.0)},
                    crosswalks={"CW": [[(3.5, -3.0), (6.0, -3.0), (6.0, 3.0), (3.5, 3.0)]]})
    ev = {(e["type"], e["vehicle_id"]) for e in out["events"]}
    assert ("red_light", "c") in ev and ("speeding", "c") in ev
    assert not any(e["vehicle_id"] == "b" for e in out["events"])                    # 적색이지만 멈춤 → 위반 없음
    assert not any(e["vehicle_id"] == "a" for e in out["events"])                    # 구역 링크가 아니면 속도위반 아님
    assert ("ped_collision", "d") in ev and ("ped_yield_violation", "d") in ev    # 차량 외곽이 횡단보도에 겹칠 때 보행자가 그 위에 있음
    rep = {r["vehicle_id"]: r["reproduced"] for r in out["planned_vs_observed"]}
    assert ("red_light", "e") in ev                                                  # 정지선 앞 범퍼 기준 (기준점이 아직 링크 안이어도)
    assert rep == {"a": False, "b": False, "c": True, "d": True, "e": True}                     # 계획했지만 못 만든 위반을 솔직히 표시


def test_generated_speeds_respect_zone_and_stoppability(sc):
    import math
    st, z = sc._stoppability_cfg(), sc.cfg["speed_zone"]
    zone_cap = z["limit_kph"] - z["normal_margin_kph"]
    n_red = n_speed = 0
    for scen in ("normal", "signal_violation", "speeding", "compound"):
        for seed in range(12):
            plan = sc.generate(scen, seed)
            green = set(plan.diagnostics["green_arms"])
            by_id = {v["vehicle_id"]: v for v in plan.vehicles}
            for v in plan.vehicles:
                beh = (v["behavior"] or {}).get("type")
                if beh == "run_red_light":      # 정지선 앞에서 멈출 수 없는 속도여야 위반이 성립한다
                    n_red += 1
                    assert v["target_speed_kph"] >= v["behavior"]["min_unstoppable_speed_kph"] - 0.11
                elif beh == "speeding":
                    n_speed += 1
                    assert v["entry_arm"] in green and v["target_speed_kph"] > z["limit_kph"]
                else:
                    assert v["target_speed_kph"] <= zone_cap + 1e-9
                    if v["entry_arm"] not in green and beh != "right_turn_red_no_stop":   # 적색 접근로 비위반 차량은 멈출 수 있어야 한다 (적색 우회전 위반 차량은 서지 않는다)
                        d = max(sc.stop_line_distance_m(type("V", (), {**v, "size_lwh_m": v["size_lwh_m"],
                                "center_offset_fl_m": v["center_offset_fl_m"]})), 0.0)
                        d_eff = max(d - st["stop_margin_m"], 0.0)                 # 정지선 앞 여유(stop_margin_m)까지 감안한 제동 거리
                        assert v["target_speed_kph"] <= max(math.sqrt(2 * st["stop_decel_mps2"] * d_eff) * 3.6, st["min_cap_kph"]) + 0.11
            assert not sc.validate(plan)
    assert n_red > 0 and n_speed > 0


def test_ped_native_walk_is_kept_and_blocked_walk_falls_back_to_set_transform(sc):
    import math
    plan = sc.generate("compound", 3)
    # 1) 자체 보행이 되는 서버: set_transform 으로 건드리지 않는다
    g, rep = _run_fake(sc, plan, duration=30.0)
    assert all(p["locomotion"] == "native" for p in rep["pedestrians"])
    assert not any(e[0] == "set_transform" for e in g.log)

    # 2) 속도 명령은 받지만 위치가 변하지 않는 서버(실측 MORAI 증상): 계획 속도로 직접 이동시키고 그 사실을 기록한다
    class _NoWalk(dict):
        def __setitem__(self, k, v):
            pass

    class Blocked(FakeGrpc):
        def __init__(self):
            super().__init__()
            self.walking = _NoWalk()

    from scenario_generation.morai_runner import LiveRunner
    g, t = Blocked(), {"v": 0.0}

    def clock():
        t["v"] += 0.5
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=40.0)
    peds = rep["pedestrians"]
    assert peds and all(p["locomotion"] == "kinematic_set_transform" and p["walked"] and p["arrived"]
                        and not p["teleported"] for p in peds)
    for p, q in zip(peds, plan.pedestrians):
        assert p["kinematic_steps"] > 3 and not p.get("kinematic_set_transform_failures")
        sets = [e for e in g.log if e[0] == "set_transform" and e[1] == p["actor_id"]]
        d = [math.hypot(b[2] - a[2], b[3] - a[3]) for a, b in zip(sets, sets[1:])]
        assert max(d) <= q["speed_mps"] * 1.0 + 1e-6                      # 계획 속도(≈ 시간 간격 0.5 s) 이상으로 순간이동하지 않는다


def test_yield_label_needs_overlap_with_crosswalk_and_pedestrian_on_it():
    from scenario_generation.violation_labels import label_run
    v = {"vehicle_id": "a", "entry_arm": "S", "entry_link": "E", "junction_link": "J", "exit_link": "X",
         "behavior": {"type": "no_yield_to_pedestrian"}, "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.0, 0.0]}
    plan = {"vehicles": [v], "signals": [{"arm": "S", "color_name": "straight_green"}]}
    R = lambda t, x, y, k: {"t": t, "x": x, "y": y, "speed_kph": k, "link": "E", "collisions": []}
    cw = {"CW": [[(10.0, -3.0), (12.0, -3.0), (12.0, 3.0), (10.0, 3.0)]]}
    ped_on = {"p": [R(0, 11.0, 0.5, 4.0), R(1, 11.0, 1.5, 4.0), R(2, 11.0, 2.5, 4.0)]}
    run = lambda veh_rows, ped_rows: label_run(plan, {"a": veh_rows, **ped_rows}, {}, {k: {"actor_id": k} for k in ped_rows},
                                                 {}, {}, cw)["events"]
    # 1) 달리는 차량이 횡단보도를 지나는 동안 보행자가 그 위에 있음 → 위반 (벡터 위치 + 속도 5 km/h 이상)
    ev = run([R(0, 5.0, 0.0, 20.0), R(1, 11.0, 0.0, 20.0), R(2, 17.0, 0.0, 20.0)], ped_on)
    assert [(e["type"], e["ped_id"], e["crosswalk_id"], e["t_s"]) for e in ev] == [("ped_yield_violation", "p", "CW", 1)]
    # 2) 차량이 횡단보도 앞에서 섰다 → 외곽이 줄무늬에 안 닿음 → 위반 아님
    assert run([R(0, 5.0, 0.0, 10.0), R(1, 7.0, 0.0, 0.0), R(2, 7.0, 0.0, 0.0)], ped_on) == []
    # 3) 보행자가 횡단보도에서 한참 떨어져 있음(1 m 여유 밖) → 위반 아님
    far = {"p": [R(0, 11.0, 9.0, 4.0), R(1, 11.0, 9.0, 4.0), R(2, 11.0, 9.0, 4.0)]}
    assert run([R(0, 5.0, 0.0, 20.0), R(1, 11.0, 0.0, 20.0), R(2, 17.0, 0.0, 20.0)], far) == []
    # 4) 보행자가 서 있다(0.5 km/h 미만) → 횡단 중이 아니므로 위반 아님
    still = {"p": [R(0, 11.0, 0.5, 0.0), R(1, 11.0, 1.5, 0.0), R(2, 11.0, 2.5, 0.0)]}
    assert run([R(0, 5.0, 0.0, 20.0), R(1, 11.0, 0.0, 20.0), R(2, 17.0, 0.0, 20.0)], still) == []


def test_conflict_pedestrian_is_timed_to_cross_the_vehicle_route(sc):
    import numpy as np
    from scenario_generation.pedestrian_spawner import route_polyline
    n = 0
    for seed in range(15):
        plan = sc.generate("pedestrian_yield_violation", seed)
        assert not sc.validate(plan)
        by = {v["vehicle_id"]: v for v in plan.vehicles}
        for q in plan.pedestrians:
            if not q["target_vehicle"]:
                continue
            n += 1
            v = by[q["target_vehicle"]]
            assert v["behavior"]["type"] == "no_yield_to_pedestrian" and v["behavior"]["ped_id"] == q["ped_id"]
            cf = q["conflict"]
            # 횡단선이 실제로 차량 경로(중심선)와 만난다
            pts, _ = route_polyline(sc.imap, v["route_links"])
            a, b = np.asarray(q["start"][:2]), np.asarray(q["end"][:2])
            seg = np.linspace(a, b, 200)
            dmin = min(float(np.min(np.hypot(*(pts - p).T))) for p in seg[::5])
            assert dmin < 0.6, dmin
            # 타이밍: 보행자는 앞 범퍼보다 lead_s 먼저 교차점을 지난다
            assert abs((cf["t_vehicle_front_s"] - cf["t_ped_at_conflict_s"]) - cf["lead_s"]) < 0.02
            assert q["start_delay_s"] >= 0.3
            assert q["kind"] == "crosswalk" and q["crosswalk_id"] == v["behavior"]["crosswalk_id"]
    assert n >= 5


def test_right_turn_on_red_is_violation_only_without_a_full_stop():
    from scenario_generation.violation_labels import label_run
    def veh(i, man):
        return {"vehicle_id": i, "entry_arm": "N", "entry_link": f"E{i}", "junction_link": f"J{i}", "exit_link": f"X{i}",
                "behavior": None, "maneuver": man, "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.0, 0.0]}
    plan = {"vehicles": [veh("a", "right"), veh("b", "right"), veh("c", "straight")],
            "signals": [{"arm": "N", "color_name": "red"}]}
    R = lambda t, x, k, link: {"t": t, "x": x, "y": 0.0, "speed_kph": k, "link": link, "collisions": []}
    samples = {"a": [R(0, 0, 15, "Ea"), R(1, 5, 15, "Ja")],                          # 서지 않고 우회전 → 위반
               "b": [R(0, 0, 15, "Eb"), R(1, 2, 0.0, "Eb"), R(2, 3, 8, "Eb"), R(3, 9, 8, "Jb")],   # 일시정지 후 우회전 → 위반 아님
               "c": [R(0, 0, 5, "Ec"), R(1, 3, 0.0, "Ec"), R(2, 9, 8, "Jc")]}       # 직진은 서 있다 가도 적색 통과 → 위반
    ev = {(e["type"], e["vehicle_id"]): e for e in label_run(plan, samples, {}, {})["events"]}
    assert ("right_turn_red_no_stop", "a") in ev and ev[("right_turn_red_no_stop", "a")]["stopped_first"] is False
    assert ("red_light", "a") not in ev                     # 우회전은 신호위반과 다른 유형(일시정지 위반)으로 기록
    assert ("right_turn_red_no_stop", "b") not in ev and ("red_light", "b") not in ev
    assert ("red_light", "c") in ev


def test_parked_vehicles_plan_is_valid_and_zone_classification_matches(sc):
    from scenario_generation.parking_spawner import zone_info
    import numpy as np
    from scenario_generation import geometry as geo
    n = {"illegal": 0, "legal": 0}
    for seed in range(12):
        plan = sc.generate("illegal_parking", seed)
        assert not sc.validate(plan)
        used = {l for v in plan.vehicles for l in v["route_links"]}
        for k in plan.parked:
            n[k["parking"]] += 1
            assert k["spawn_link"] not in used
            c = geo.box_corners(k["x"], k["y"], k["yaw_deg"], k["size_lwh_m"][0], k["size_lwh_m"][1], tuple(k["center_offset_fl_m"]))
            zi = zone_info(c, sc.parking.crosswalks, sc.parking.hull, sc.cfg["parking"]["zone"])
            assert zi["restricted"] == (k["parking"] == "illegal")           # 금지구역 안 = 불법, 밖 = 합법 주차(음성 샘플)
            assert bool(k["behavior"]) == (k["parking"] == "illegal")
    assert n["illegal"] >= 5 and n["legal"] >= 1


def test_illegal_parking_label_needs_restricted_zone_and_long_stop(sc):
    from scenario_generation.violation_labels import label_run
    import numpy as np
    zone = {"crosswalk_margin_m": 0.0, "junction_edge_m": 5.0}
    hull = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    pk = {"crosswalks": {}, "hull": hull, "zone": zone, "min_stationary_s": 10.0}

    def park(x, y):
        return {"vehicle_id": "p", "parking": "illegal", "yaw_deg": 0.0, "size_lwh_m": [4.0, 1.8, 1.5],
                "center_offset_fl_m": [0.0, 0.0], "behavior": {"type": "illegal_parking"}}
    R = lambda t, x, y, k=0.0: {"t": t, "x": x, "y": y, "speed_kph": k, "link": "L", "collisions": []}

    def run(rows):
        plan = {"vehicles": [], "signals": [], "parked": [park(0, 0)]}
        return label_run(plan, {"p": rows}, {}, {}, {}, {}, {}, parking=pk)

    near = [R(t, 13.0, 5.0) for t in range(0, 15)]                    # 교차로 껍질에서 3 m (< 5 m) 에 15 s 정지 → 불법
    out = run(near)
    assert [e["type"] for e in out["events"]] == ["illegal_parking"] and out["planned_vs_observed"][0]["reproduced"]
    assert run([R(t, 13.0, 5.0) for t in range(0, 6)])["events"] == []   # 6 s 만 서 있음 → 아직 위반 아님
    far = run([R(t, 40.0, 5.0) for t in range(0, 15)])                   # 껍질에서 30 m → 금지구역 아님 (합법 주차)
    assert far["events"] == [] and far["planned_vs_observed"][0]["reproduced"] is False
    moving = [R(t, 13.0 + 2 * t, 5.0, 20.0) for t in range(0, 15)]       # 움직이는 차량은 정지 시간이 짧아 위반 아님
    assert run(moving)["events"] == []


def test_parked_vehicle_is_spawned_paused_and_never_released(sc):
    # 주정차는 이동 차량 경로·간격 제약 때문에 못 놓이는 seed 가 있다(모델 풀이 바뀌면 달라짐) → 놓인 첫 seed 를 쓴다
    plan = next(p for p in (sc.generate("illegal_parking", s) for s in range(12)) if p.parked)
    g, rep = _run_fake(sc, plan, duration=10.0)
    for k in plan.parked:
        assert ("spawn_vehicle", k["vehicle_id"], 0.0, False, True) in g.log           # 정지(pause) 상태로 spawn
        assert not any(e[0] == "route" and e[1] == k["vehicle_id"] for e in g.log)     # 경로 없음
    spawned = [e for e in g.log if e[0] == "spawn_vehicle"]
    parked_ids = {e[1] for e in spawned if e[1].startswith("park_")}
    assert parked_ids == {k["vehicle_id"] for k in plan.parked}
    assert rep["summary"]["parked_spawned"] == f"{len(plan.parked)}/{len(plan.parked)}"


def test_right_turn_on_red_is_planned_only_for_designated_violators(sc):
    n = 0
    for scen in ("normal", "signal_violation", "right_turn_violation", "compound"):
        for seed in range(15):
            plan = sc.generate(scen, seed)
            green = set(plan.diagnostics["green_arms"])
            for v in plan.vehicles:
                if v["maneuver"] == "right" and v["entry_arm"] not in green:
                    assert (v["behavior"] or {}).get("type") == "right_turn_red_no_stop"   # NPC 는 적색 우회전에서 안 서므로 정상 차량으로 둘 수 없다
                    n += 1
            assert not sc.validate(plan)
    assert n >= 5


# ---------------------------------------------------------------- 7단계: 배치(반복 실행/초기화)
class _BatchFake(FakeGrpc):
    """reset_actors 가 실제로 액터를 지우는 Fake (잔여물 확인 로직 검증용)."""

    def __init__(self, fail_spawn=False, keep_on_reset=False):
        super().__init__()
        self.fail_spawn, self.keep_on_reset = fail_spawn, keep_on_reset
        self.ego = (0.0, 0.0, 0.0, 0.0)

    def reset_actors(self):
        self.log.append(("reset_actors",))
        if not self.keep_on_reset:
            self.pos = {k: v for k, v in self.pos.items() if k == "EGO"}
            self.walking.clear()
        return True

    def spawn_vehicle(self, *a, **k):
        if self.fail_spawn:
            raise RuntimeError("boom")
        return super().spawn_vehicle(*a, **k)


def _batch(sc, tmp_path, fakes, **kw):
    """fakes: 팩토리가 차례로 돌려줄 Fake 목록. 반환: (BatchRunner, 만들어진 Fake 목록)"""
    from scenario_generation.batch import BatchRunner
    from scenario_generation.morai_runner import LiveRunner
    made, t = [], {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]

    def factory():
        g = fakes.pop(0) if fakes else _BatchFake()
        made.append(g)
        return LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock)
    return BatchRunner(sc, tmp_path, runner_factory=factory, sleep=lambda s: None, clock=clock), made


def test_batch_starts_world_once_and_resets_between_episodes(sc, tmp_path):
    import json
    b, made = _batch(sc, tmp_path, [])
    jobs = [("compound", 3), ("signal_violation", 1), ("normal", 2)]
    s = b.run(jobs, duration_s=10.0, retries=0)
    L = made[0].log
    assert len(made) == 1 and s["status"] == {"ok": 3}
    assert sum(1 for e in L if e[0] == "start_world") == 1                       # 월드 재시작은 첫 에피소드만 (카메라 유지)
    assert sum(1 for e in L if e[0] == "reset_actors") >= 2 * 3                  # 에피소드마다 시작/끝 정리
    lines = [json.loads(x) for x in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["key"] for r in lines] == ["compound_seed3", "signal_violation_seed1", "normal_seed2"]
    assert [r["brief"]["world_reused"] for r in lines] == [False, True, True]
    assert all(r["brief"]["leftover_after_reset"] in (None, []) for r in lines)
    assert (tmp_path / "live_compound_seed3.json").exists() and (tmp_path / "summary.json").exists()


def test_batch_restart_every_restarts_world(sc, tmp_path):
    b, made = _batch(sc, tmp_path, [])
    b.run([("normal", 1), ("normal", 2), ("normal", 3), ("normal", 4)], duration_s=5.0, retries=0, restart_every=2)
    assert sum(1 for e in made[0].log if e[0] == "start_world") == 2


def test_batch_failed_episode_is_retried_with_fresh_client(sc, tmp_path):
    b, made = _batch(sc, tmp_path, [_BatchFake(fail_spawn=True)])
    s = b.run([("normal", 1), ("normal", 2)], duration_s=5.0, retries=1)
    assert s["status"] == {"ok": 2}
    assert len(made) == 2 and made[1] is not made[0]                              # 실패 후 새 클라이언트
    assert any(e[0] == "start_world" for e in made[1].log)                        # 복구 = 월드 재시작
    first = next(r for r in s["episodes"] if r["key"] == "normal_seed1")
    assert first["attempts"] == 2


def test_batch_gives_up_after_retries_and_continues(sc, tmp_path):
    b, made = _batch(sc, tmp_path, [_BatchFake(fail_spawn=True), _BatchFake(fail_spawn=True)])
    s = b.run([("normal", 1), ("normal", 2)], duration_s=5.0, retries=1)
    assert s["status"] == {"failed": 1, "ok": 1}                                  # 첫 에피소드는 포기, 다음은 계속
    s2 = _batch(sc, tmp_path / "x", [_BatchFake(fail_spawn=True)])[0].run(
        [("normal", 1), ("normal", 2)], duration_s=5.0, retries=0, stop_on_error=True)
    assert s2["completed"] == 1


def test_batch_resume_skips_finished_episodes_and_invalid_plans_never_reach_server(sc, tmp_path, monkeypatch):
    b, made = _batch(sc, tmp_path, [])
    b.run([("normal", 1), ("normal", 2)], duration_s=5.0, retries=0)
    b2, made2 = _batch(sc, tmp_path, [])
    s = b2.run([("normal", 1), ("normal", 2), ("normal", 3)], duration_s=5.0, retries=0, resume=True)
    assert s["status"] == {"skipped": 2, "ok": 1}
    assert sum(1 for e in made2[0].log if e[0] == "spawn_vehicle") > 0
    assert any(e[0] == "start_world" for e in made2[0].log)                        # 새로 실행한 첫 에피소드는 월드를 시작

    b3, made3 = _batch(sc, tmp_path / "inv", [])
    monkeypatch.setattr(sc, "validate", lambda p: ["bad"])
    s3 = b3.run([("normal", 1)], duration_s=5.0, retries=0)
    assert s3["status"] == {"invalid": 1} and made3[0].log == []


def test_batch_records_leftover_actors_and_aggregates_planned_reproduction(sc, tmp_path):
    b, made = _batch(sc, tmp_path, [_BatchFake(keep_on_reset=True)])
    s = b.run([("signal_violation", 1), ("signal_violation", 2)], duration_s=10.0, retries=0)
    assert s["by_scenario"]["signal_violation"]["episodes_with_leftover"] == 1    # 첫 에피소드는 reset 직후라 비어 있고, 2번째만 잔여물
    planned = s["by_scenario"]["signal_violation"]["planned"]
    assert planned and all(set(v) == {"planned", "reproduced"} for v in planned.values())


def test_build_jobs_is_seed_major_and_deduplicated():
    from scenario_generation.batch import build_jobs
    assert build_jobs(["a", "b"], [1, 2, 1]) == [("a", 1), ("b", 1), ("a", 2), ("b", 2)]


# ---------------------------------------------------------------- 카메라 가시성 라벨
def _rig(sc, **over):
    import copy
    from scenario_generation.camera_rig import CameraRig
    cfg = copy.deepcopy(sc.cfg)
    cfg["live"]["ego"]["camera_rig"].update(over)
    return CameraRig.from_config(cfg)


def test_camera_rig_matches_morai_screenshot_calibration(sc):
    """카메라 3 화면: 30 km/h 표지(77.6, 1188.9, z≈2.1 m)가 화면 중앙 오른쪽에 보인다 → yaw 는 Ego yaw 에 더한다. 반대 부호면 안 보인다."""
    import numpy as np
    sign = np.array([77.6, 1188.9, -0.32 + 2.1])
    u, v, d = _rig(sc, yaw_sign=1).project(sign, 3)
    assert 320 < u < 640 and 0 < v < 240 and 10 < d < 16                      # 중앙보다 오른쪽, 위쪽, 약 13 m
    assert _rig(sc, yaw_sign=-1).project(sign, 3) is None
    # 카메라 2~5 는 접근로 S,E,W,N 을 하나씩 본다 (config looks_at_arm)
    r = _rig(sc)
    for cam, arm in sc.cfg["live"]["ego"]["camera_rig"]["looks_at_arm"].items():
        A = sc.imap.arms[arm]
        cw = np.array(list(sc.imap.crosswalks[A.crosswalk].stripes.values())).reshape(-1, 2).mean(axis=0)
        assert int(cam) in r.seen(np.array([*cw, -0.32]))


def test_camera_event_annotation(sc):
    import numpy as np
    from scenario_generation.camera_rig import annotate, _intervals
    r = _rig(sc)
    plan = sc.generate("compound", 3).to_dict()
    v = plan["vehicles"][0]
    vid = v["vehicle_id"]
    cw = np.array(list(sc.imap.crosswalks[sc.imap.arms["E"].crosswalk].stripes.values())).reshape(-1, 2).mean(axis=0)
    rows = [{"t": float(t), "x": float(cw[0]), "y": float(cw[1]), "speed_kph": 20.0} for t in range(4)]
    out = {"events": [{"type": "red_light", "vehicle_id": vid, "t_s": 1.0}]}
    info = annotate(out, plan, {vid: rows}, r)
    e = out["events"][0]
    assert e["global_id"] == vid and 3 in e["cameras"] and 3 in e["judgeable_cameras"]
    assert set(e["judgeable_cameras"]) <= set(r.primary) and e["vehicle_px"]["width_px"] > 0
    assert info["tracks"][vid]["intervals"][3] == [[0.0, 3.0]] and info["tracks"][vid]["primary_coverage"] == 1.0
    assert _intervals([0.0, 0.5, 3.0, 3.5], 1.0) == [[0.0, 0.5], [3.0, 3.5]]
    assert info["rig"]["cameras"][3]["udp_port"] == 9093 and info["rig"]["y_sign_confirmed"]


def test_camera_y_sign_ambiguity_flag_and_pedestrian_needs_both_visible(sc):
    import numpy as np
    from scenario_generation.camera_rig import annotate
    r = _rig(sc, y_sign_confirmed=False)
    plan = sc.generate("compound", 3).to_dict()
    vid, pid = plan["vehicles"][0]["vehicle_id"], plan["pedestrians"][0]["ped_id"]
    z = -0.32
    pt = next(np.array([x, y, z]) for x in range(30, 110, 2) for y in range(1160, 1240, 2)
              if set(r.seen(np.array([x, y, z]))) != set(r.seen(np.array([x, y, z]), -1)))   # Y 부호에 따라 달라지는 지점이 존재
    rows = [{"t": 0.0, "x": float(pt[0]), "y": float(pt[1]), "speed_kph": 10.0}]
    out = {"events": [{"type": "red_light", "vehicle_id": vid, "t_s": 0.0}]}
    annotate(out, plan, {vid: rows}, r)
    assert out["events"][0]["y_ambiguous"] is True
    far = [{"t": 0.0, "x": 500.0, "y": 500.0, "speed_kph": 3.0}]                  # 보행자는 모든 카메라 밖
    cw = np.array(list(sc.imap.crosswalks[sc.imap.arms["E"].crosswalk].stripes.values())).reshape(-1, 2).mean(axis=0)
    veh = [{"t": 0.0, "x": float(cw[0]), "y": float(cw[1]), "speed_kph": 10.0}]
    out = {"events": [{"type": "ped_yield_violation", "vehicle_id": vid, "ped_id": pid, "t_s": 0.0}]}
    annotate(out, plan, {vid: veh, pid: far}, r)
    assert out["events"][0]["cameras"] and out["events"][0]["judgeable_cameras"] == []   # 차량만 보이면 양보 위반을 판단할 수 없다


def test_live_report_has_camera_tracks_and_batch_counts_event_visibility(sc, tmp_path):
    plan = sc.generate("compound", 3)
    g, rep = _run_fake(sc, plan)
    assert set(rep["cameras"]["tracks"]) >= {v["vehicle_id"] for v in plan.vehicles}
    assert rep["cameras"]["rig"]["primary"] == [2, 3, 4, 5]
    from scenario_generation.batch import aggregate
    rec = {"status": "ok", "scenario": "x", "brief": {
        "observed_violations": {}, "planned_vs_observed": [], "unplanned_events": [], "collisions": {},
        "pedestrians_teleported": [], "leftover_after_reset": [],
        "events": [{"type": "red_light", "judgeable_cameras": [3], "cameras_primary": [3], "y_ambiguous": False},
                   {"type": "red_light", "judgeable_cameras": [], "cameras_primary": [], "y_ambiguous": True}]}}
    s = aggregate([rec])["by_scenario"]["x"]
    assert (s["events"], s["events_seen_by_primary"], s["events_y_ambiguous"], s["events_by_judgeable_camera"]) == (2, 1, 1, {"3": 1})


# ---------------------------------------------------------------- Ego 정지 제어
def test_ego_hold_controls_are_applied_in_order_and_refreshed(sc):
    plan = sc.generate("compound", 3)
    g, rep = _run_fake(sc, plan, duration=30.0)
    L = [e[0] for e in g.log]
    assert L.index("ego_set_transform") < L.index("ego_mode_auto") < L.index("ego_reset_motion") < L.index("ego_gear")
    assert ("ego_gear", 1) in g.log                                                    # GEAR_MODE_P = 1 (actor_enum.proto)
    assert L.index("ego_gear") < L.index("signal")                                    # 신호/NPC 생성 전에 Ego 부터 고정
    assert L.count("ego_stop") >= 2                                                   # refresh_s 마다 정지 명령 재전송
    h = rep["ego_hold"]
    assert h["held"] is True and all(h["steps"].values()) and h["max_drift_m"] == 0.0 and h["samples"] > 0
    assert rep["summary"]["ego_hold"]["held"] is True


def test_ego_pushed_away_is_returned_and_reported_as_not_held(sc):
    class Pushed(FakeGrpc):
        def _states(self, vehicle, pedestrian, obstacle):
            if "EGO" in self.pos and not getattr(self, "_pushed", False) and self.n:
                x, y, z, yaw = self.pos["EGO"]
                self.pos["EGO"] = (x + 2.0, y, z, yaw)                                  # NPC 에 밀린 것처럼 2 m 이동
                self._pushed = True
            return super()._states(vehicle, pedestrian, obstacle)
    from scenario_generation.morai_runner import LiveRunner
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    g = Pushed()
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(sc.generate("normal", 1), duration_s=15.0)
    h = rep["ego_hold"]
    assert h["corrections"] >= 1 and h["max_drift_m"] >= 2.0 and h["held"] is False
    assert sum(1 for e in g.log if e[0] == "ego_set_transform") >= 2                  # 시작 시 1번 + 복귀


def test_ego_hold_failure_is_recorded_but_does_not_abort_the_run(sc):
    class NoAuto(FakeGrpc):
        def set_ego_control_mode_auto(self):
            raise RuntimeError("mode refused")
    from scenario_generation.morai_runner import LiveRunner
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=NoAuto(), sleep=lambda s: None, clock=clock).run(sc.generate("normal", 1), duration_s=10.0)
    assert not rep["errors"] and rep["summary"]["vehicles_spawned"].split("/")[0] != "0"
    assert rep["ego_hold"]["steps"]["control_mode_auto"] is False and rep["ego_hold"]["held"] is False
    assert any("mode refused" in e for e in rep["ego_hold"]["errors"])


def test_ego_hold_can_be_disabled_and_batch_counts_unheld_episodes(sc):
    import copy
    from scenario_generation.intersection_scenario import IntersectionScenario
    from scenario_generation.morai_runner import LiveRunner
    from scenario_generation.batch import aggregate
    s2 = copy.copy(sc)
    s2.cfg = copy.deepcopy(sc.cfg)
    s2.cfg["live"]["ego"]["hold"]["enabled"] = False
    g = FakeGrpc()
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(s2, grpc=g, sleep=lambda s: None, clock=clock).run(sc.generate("normal", 1), duration_s=8.0)
    assert rep["ego_hold"] == {"enabled": False} and not [e for e in g.log if e[0].startswith("ego_") and e[0] != "ego_set_transform"]
    b = {"observed_violations": {}, "planned_vs_observed": [], "unplanned_events": [], "collisions": {},
         "pedestrians_teleported": [], "leftover_after_reset": []}
    agg = aggregate([{"status": "ok", "scenario": "x", "brief": {**b, "ego_hold": {"held": False}}},
                     {"status": "ok", "scenario": "x", "brief": {**b, "ego_hold": {"held": True}}}])
    assert agg["by_scenario"]["x"]["ego_not_held"] == 1


def test_kinematic_pedestrian_uses_ground_relative_z_not_plan_z(sc):
    """실측: set_transform 의 z 는 지면 기준 높이. 계획 z(≈-0.5)를 그대로 넣으면 보행자가 지면 아래로 묻힌다(사용자 영상에서 확인)."""
    import math

    class _NoWalk(dict):
        def __setitem__(self, k, v):
            pass

    class Blocked(FakeGrpc):
        def __init__(self):
            super().__init__()
            self.walking = _NoWalk()
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 3)
    g, t = Blocked(), {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=30.0)
    steps = [e for e in g.log if e[0] == "set_transform" and e[1] in {p["actor_id"] for p in rep["pedestrians"] if p.get("actor_id")}]
    assert steps and all(abs(e[4] - sc.cfg["live"]["ped_kinematic_z_m"]) < 1e-9 for e in steps)
    assert any(p["z_min"] is not None for p in rep["pedestrians"])


def test_buried_pedestrian_is_flagged(sc):
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 3).to_dict()
    p = plan["pedestrians"][0]
    rows = [{"t": 0.0, "x": p["start"][0], "y": p["start"][1], "z": -0.7, "speed_kph": 0.0},
            {"t": 1.0, "x": p["start"][0], "y": p["start"][1], "z": -1.5, "speed_kph": 3.0}]
    r = LiveRunner(sc)
    out = r._summ_ped(p, {"ped_id": p["ped_id"], "spawned": True}, rows)
    assert out["buried_suspect"] is True and abs(out["z_drop_m"] - 0.8) < 1e-9
    rows[1]["z"] = -0.72
    assert r._summ_ped(p, {"ped_id": p["ped_id"], "spawned": True}, rows)["buried_suspect"] is False


def test_camera4_screenshot_calibrates_y_sign(sc):
    """카메라 4 화면(2026-12-13): W 횡단보도 줄무늬 중심이 (285,281)px 에 보인다. y_sign=+1 예측 (298,290), -1 예측 (292,154)."""
    import numpy as np
    cw = np.array(list(sc.imap.crosswalks[sc.imap.arms["W"].crosswalk].stripes.values())).reshape(-1, 2).mean(axis=0)
    pt = np.array([*cw, -0.7])
    u, v, _ = _rig(sc, y_sign=1).project(pt, 4)
    assert abs(u - 285) < 30 and abs(v - 281) < 30
    u2, v2, _ = _rig(sc, y_sign=-1).project(pt, 4)
    assert abs(v2 - 281) > 100


def test_arrived_pedestrians_are_removed_not_left_standing_at_the_crosswalk_end(sc):
    """실측(seed 2): 보행자가 도착 5~10 s 후 25 s 까지 종점에 서 있어 '횡단 대기'처럼 보였다 → 도착 후 dwell 뒤 제거."""
    import copy
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 3)
    g, rep = _run_fake(sc, plan, duration=40.0)
    dw = sc.cfg["live"]["ped_despawn_dwell_s"]
    peds = [p for p in rep["pedestrians"] if p["arrived"]]
    assert peds
    for p in peds:
        assert p["despawned_t_s"] is not None and p["despawned_t_s"] - p["stopped_t_s"] >= dw
        assert ("destroy", p["actor_id"]) in g.log and p["despawn_confirmed"] is True   # 이후 폴링에서 사라짐
        assert p["samples"] and rep["violations"] is not None
    # 이동 중인 보행자는 제거하지 않는다: 도착 전 샘플에서 destroy 가 앞서지 않음
    for p in peds:
        assert g.log.index(("destroy", p["actor_id"])) > max(i for i, e in enumerate(g.log) if e[:2] == ("ped_control", p["actor_id"]) and e[3] > 0)
    s2 = copy.copy(sc)
    s2.cfg = copy.deepcopy(sc.cfg)
    s2.cfg["live"]["ped_after_arrival"] = "stand"
    g2 = FakeGrpc()
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep2 = LiveRunner(s2, grpc=g2, sleep=lambda s: None, clock=clock).run(plan, duration_s=40.0)
    assert all(p["despawned_t_s"] is None for p in rep2["pedestrians"])
    assert not [e for e in g2.log if e[0] == "destroy"]


def test_crosswalk_pedestrian_walks_past_the_crosswalk_end_before_stopping(sc):
    """사용자 영상(카메라 4): 보행자가 횡단보도 위(끝 가장자리)에서 멈추고 사라졌다 → 끝점에서 3 m 더 걸어 횡단보도 밖에서 제거."""
    import math

    class _NoWalk(dict):
        def __setitem__(self, k, v):
            pass

    class Blocked(FakeGrpc):
        def __init__(self):
            super().__init__()
            self.walking = _NoWalk()
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("compound", 2)
    g, t = Blocked(), {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=40.0)
    ext = sc.cfg["live"]["ped_exit_extension_m"]
    by_id = {p["ped_id"]: p for p in plan.pedestrians}
    checked = 0
    for r in rep["pedestrians"]:
        p = by_id[r["ped_id"]]
        L = math.hypot(p["end"][0] - p["start"][0], p["end"][1] - p["start"][1])
        walked = math.hypot(r["final_xy"][0] - p["start"][0], r["final_xy"][1] - p["start"][1])
        want = L + ext.get(p["kind"], 0.0) - sc.cfg["live"]["ped_stop_margin_m"]
        assert r["arrived"] and abs(walked - want) < 1.2 and r["despawn_confirmed"] is True
        if p["kind"] == "crosswalk":
            assert walked > L + 1.5                                                   # 계획 끝점(횡단보도 가장자리)을 넘어 걸었다
            checked += 1
        else:
            assert walked > L                                                         # 무단횡단도 도로 가장자리를 넘어 걷는다
    assert checked


# ---------------------------------------------------------------- 대기 보행자 (횡단하려고 서 있는 보행자)
def test_waiting_pedestrians_stand_off_road_near_crosswalk_and_wait_for_the_vehicle(sc):
    import numpy as np
    n_ind = n_conf = 0
    for seed in range(12):
        plan = sc.generate("pedestrian_waiting", seed)
        assert sc.validate(plan) == []
        by = {v["vehicle_id"]: v for v in plan.vehicles}
        for p in plan.pedestrians:
            if p["kind"] != "waiting":
                continue
            wc = sc.cfg["pedestrians"]["waiting"]
            a = np.asarray(p["start"][:2], float)
            assert not sc.imap.drivable.contains(a[None, :]).any()                  # 대기 위치는 도로 밖(연석 쪽)
            assert p["waiting"]["dist_to_crosswalk_m"] <= wc["max_dist_to_crosswalk_m"]
            assert p["wait_s"] > 0 and abs(p["start_delay_s"] + p["wait_s"] - p["waiting"]["t_walk_start_s"]) < 0.02
            if p["waiting"]["mode"] == "independent":
                n_ind += 1
                assert wc["wait_s"][0] - 0.01 <= p["wait_s"] <= wc["wait_s"][1] + 0.01
            else:
                n_conf += 1
                v = by[p["target_vehicle"]]
                assert v["behavior"]["type"] == "no_yield_to_waiting_pedestrian" and v["behavior"]["ped_id"] == p["ped_id"]
                # 차량이 횡단보도를 완전히 벗어난 뒤에야 건너기 시작하고, 차량이 닿기 전에 이미 서 있다
                assert p["waiting"]["t_walk_start_s"] >= p["waiting"]["t_vehicle_clear_s"] + wc["post_clear_s"] - 0.01
                assert p["start_delay_s"] <= p["waiting"]["t_vehicle_front_enter_s"]
    assert n_ind >= 3 and n_conf >= 3
    # 검증기는 잘못된 대기 계획을 잡는다
    plan = sc.generate("pedestrian_waiting", 2)
    wp = next(p for p in plan.pedestrians if p["waiting"]["mode"] == "vehicle_conflict")

    def bad(**kw):
        q = copy.deepcopy(plan)
        next(p for p in q.pedestrians if p["ped_id"] == wp["ped_id"]).update(**kw)
        return sc.validate(q)
    mid = [(wp["start"][0] + wp["end"][0]) / 2, (wp["start"][1] + wp["end"][1]) / 2, wp["start"][2]]
    assert bad(start=tuple(mid))                                                    # 대기 위치가 도로 위
    early = dict(wait_s=1.0)                                                        # 시각 기록과 불일치 (+ 차량이 지나가기 전에 출발)
    assert bad(**early)
    w2 = copy.deepcopy(wp["waiting"])
    w2["t_walk_start_s"] = wp["start_delay_s"] + 1.0
    assert bad(wait_s=1.0, waiting=w2)                                              # 일관되게 앞당겨도 차량이 아직 횡단보도 위


def test_waiting_label_needs_a_still_pedestrian_near_crosswalk_and_a_running_vehicle():
    from scenario_generation.violation_labels import label_run
    v = {"vehicle_id": "a", "entry_arm": "S", "entry_link": "E", "junction_link": "J", "exit_link": "X",
         "behavior": {"type": "no_yield_to_waiting_pedestrian"}, "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.0, 0.0]}
    plan = {"vehicles": [v], "signals": [{"arm": "S", "color_name": "straight_green"}],
            "pedestrians": [{"ped_id": "p", "kind": "waiting", "start": (11.0, 6.0, 0.0)}]}
    R = lambda t, x, y, k: {"t": t, "x": x, "y": y, "speed_kph": k, "link": "E", "collisions": []}
    cw = {"CW": [[(10.0, -3.0), (12.0, -3.0), (12.0, 3.0), (10.0, 3.0)]]}
    run = lambda veh, ped, p=plan: label_run(p, {"a": veh, "p": ped}, {}, {"p": {"actor_id": "p"}}, {}, {}, cw)
    fast = [R(0, 5.0, 0.0, 20.0), R(1, 11.0, 0.0, 20.0), R(2, 17.0, 0.0, 20.0)]
    still = [R(i, 11.0, 6.0, 0.0) for i in range(3)]
    out = run(fast, still)
    assert [(e["type"], e["ped_id"], e["t_s"]) for e in out["events"]] == [("ped_waiting_not_yielded", "p", 1)]
    assert out["planned_vs_observed"] == [{"vehicle_id": "a", "planned": "no_yield_to_waiting_pedestrian", "reproduced": True}]
    assert out["unplanned_events"] == []
    # 속도 readback 이 0 이어도(kinematic 보행) 위치가 대기 위치를 벗어났으면 이미 걷는 중 → 대기 위반 아님
    walking = [R(0, 11.0, 6.0, 0.0), R(1, 11.0, 4.0, 0.0), R(2, 11.0, 2.0, 0.0)]
    assert run(fast, walking)["events"] == []
    # 대기 위치가 횡단보도에서 4 m 보다 멀면 아님
    far = copy.deepcopy(plan)
    far["pedestrians"][0]["start"] = (11.0, 12.0, 0.0)
    assert run(fast, [R(i, 11.0, 12.0, 0.0) for i in range(3)], far)["events"] == []
    # 차량이 횡단보도 앞에서 섬 -> 위반 아님
    assert run([R(0, 5.0, 0.0, 10.0), R(1, 7.0, 0.0, 0.0), R(2, 7.0, 0.0, 0.0)], still)["events"] == []


def test_waiting_pedestrian_stands_still_then_walks_after_wait_s(sc):
    plan = next(q for q in (sc.generate("pedestrian_waiting", sd) for sd in range(30))
                if sum(x["kind"] == "waiting" for x in q.pedestrians) >= 2)
    g, rep = _run_fake(sc, plan, duration=40.0)
    by = {p["ped_id"]: p for p in plan.pedestrians}
    n = 0
    for r in rep["pedestrians"]:
        p = by[r["ped_id"]]
        if p["kind"] != "waiting":
            continue                                          # 같은 계획의 일반 횡단보도 보행자는 대상 아님
        assert r["spawned"] and r["wait_s_planned"] == p["wait_s"]
        spawn = next(e for e in g.log if e[0] == "spawn_ped" and e[1] == r["ped_id"])
        assert spawn[2] == 0.0 and spawn[5] is False                                # 정지 상태로 spawn, 자체 보행 시작 안 함
        ctl = [i for i, e in enumerate(g.log) if e[:2] == ("ped_control", r["actor_id"]) and e[3] > 0]
        assert ctl and g.log.index(spawn) < ctl[0]
        # 대기 시간이 지나기 전에는 걷기 명령도 위치 이동도 없다
        assert r["t_walk_started_s"] - r["t_spawned_s"] >= p["wait_s"] - 1e-6
        assert r["t_walk_started_s"] - r["t_spawned_s"] < p["wait_s"] + 2.5         # 가짜 시계 1 s 단위
        assert not [e for e in g.log[:ctl[0]] if e[:2] == ("set_transform", r["actor_id"])]   # 걷기 전에는 위치를 옮기지 않음
        assert r["walked"] and r["arrived"]
        n += 1
    assert n >= 2


def test_rejected_ped_spawn_is_retried_for_a_while_then_given_up(sc):
    """실측: MORAI 는 근처에 보행자/차량이 있으면 spawn 을 거부(Unknown error) → 잠시 뒤 재시도, 계속 거부되면 포기."""
    class Reject(FakeGrpc):
        def __init__(self, n):
            super().__init__()
            self.n_reject = n

        def spawn_pedestrian(self, transform, model_name, label, velocity, active_dist, move_dist, start_action):
            if label == "ped_00" and self.n_reject > 0:
                self.n_reject -= 1
                self.log.append(("spawn_ped_rejected", label))
                return None
            return super().spawn_pedestrian(transform, model_name, label, velocity, active_dist, move_dist, start_action)
    from scenario_generation.morai_runner import LiveRunner

    def run(n):
        g, t = Reject(n), {"v": 0.0}

        def clock():
            t["v"] += 0.5
            return t["v"]
        return g, LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(sc.generate("pedestrian_waiting", 1), duration_s=40.0)
    g, rep = run(2)                                        # 두 번 거부된 뒤 성공
    r0 = next(p for p in rep["pedestrians"] if p["ped_id"] == "ped_00")
    assert r0["spawned"] and r0["spawn_attempts"] == 3 and r0["spawn_delayed_s"] > 0
    assert all(p["spawned"] for p in rep["pedestrians"])
    g, rep = run(10 ** 6)                                  # 계속 거부 -> 제한 시간 뒤 포기, 한 번만 기록
    r0 = next(p for p in rep["pedestrians"] if p["ped_id"] == "ped_00")
    assert not r0["spawned"] and r0["spawn_attempts"] >= 3
    assert len([e for e in g.log if e[0] == "spawn_ped_rejected"]) < 30
    assert [p["ped_id"] for p in rep["pedestrians"]].count("ped_00") == 1


def test_jaywalking_label_is_observed_on_road_walk_away_from_crosswalks(sc):
    from matplotlib.path import Path as P
    from scenario_generation.violation_labels import label_run

    class Road:                                                      # x 0~20, y -10~10 이 도로
        def contains(self, pts):
            return P([(0, -10), (20, -10), (20, 10), (0, 10)]).contains_points(np.asarray(pts, float))
    import numpy as np
    plan = {"vehicles": [], "signals": [], "parked": [],
            "pedestrians": [{"ped_id": "ped_00", "kind": "jaywalk"}, {"ped_id": "ped_01", "kind": "crosswalk"},
                            {"ped_id": "ped_02", "kind": "jaywalk"}]}
    cw = {"CW": [[(8.0, -10.0), (12.0, -10.0), (12.0, 10.0), (8.0, 10.0)]]}               # 횡단보도: x 8~12
    R = lambda t, x, y: {"t": t, "x": x, "y": y, "speed_kph": 4.0, "link": "", "collisions": []}
    samples = {"ped_00": [R(i, 2.0, -6.0 + 2 * i) for i in range(7)],                     # 횡단보도 밖(x=2) 도로 위를 12 m 걷는다
               "ped_01": [R(i, 9.0, -6.0 + 2 * i) for i in range(7)],                     # 횡단보도 위를 걷는다
               "ped_02": [R(i, 2.0, 0.0) for i in range(7)]}                              # 도로 위에 서 있기만 한다
    out = label_run(plan, samples, {}, {k: {"actor_id": k} for k in samples}, {}, {}, cw, drivable=Road())
    ev = [e for e in out["events"] if e["type"] == "jaywalking"]
    assert [(e["ped_id"], e["vehicle_id"]) for e in ev] == [("ped_00", None)]
    assert ev[0]["on_road_m"] >= 11.9 and ev[0]["min_dist_to_crosswalk_m"] >= 5.9
    # 계획의 jaywalk 보행자 중 걸은 것만 재현, 서 있기만 한 것은 재현 실패(X), 횡단보도 보행자는 위반 아님
    assert {(r["ped_id"], r["reproduced"]) for r in out["planned_vs_observed"]} == {("ped_00", True), ("ped_02", False)}
    assert out["unplanned_events"] == []
    # 도로 폴리곤이 없으면 판정하지 않는다
    assert not [e for e in label_run(plan, samples, {}, {}, {}, {}, cw)["events"] if e["type"] == "jaywalking"]


def test_jaywalking_scenario_live_report_has_pedestrian_events_with_cameras(sc):
    plan = sc.generate("jaywalking", 1)
    g, rep = _run_fake(sc, plan, duration=40.0)
    ev = [e for e in rep["violations"]["events"] if e["type"] == "jaywalking"]
    jw = {p["ped_id"] for p in plan.pedestrians if p["kind"] == "jaywalk"}
    assert jw and {e["ped_id"] for e in ev} == jw
    for e in ev:
        assert e["vehicle_id"] is None and e["global_id"] == e["ped_id"] and "cameras" in e
    assert all(r["reproduced"] for r in rep["violations"]["planned_vs_observed"] if r["planned"] == "jaywalking")
    assert not [u for u in rep["violations"]["unplanned_events"] if u["type"] == "jaywalking"]
    assert any(s.endswith(":jaywalking=O") for s in rep["summary"]["planned_violations_reproduced"])


# ---------------------------------------------------------------- 보행자 신호 준수 / 차량과 겹치지 않는 보행자
def test_crosswalk_signal_phase_is_perpendicular_axis_and_matches_mgeo_groups(sc):
    from scenario_generation import geometry as geo
    cws = [c for c in sc.imap.crosswalks.values() if c.arm]
    assert len(cws) == 4
    for c in cws:
        assert c.phase_arm and c.phase_arm != c.arm
        diff = abs(geo.wrap_deg(sc.imap.arms[c.arm].bearing_deg - sc.imap.arms[c.phase_arm].bearing_deg))
        assert 70 < diff < 110, (c.arm, c.phase_arm, diff)          # 횡단보도가 건너는 도로의 직각 방향 신호 그룹
    assert {c.phase_arm for c in cws} == {c.arm for c in cws}        # 4 접근로가 1:1 로 대응


@pytest.mark.parametrize("stype", [t.value for t in ScenarioType])
def test_pedestrians_cross_only_when_their_pedestrian_signal_is_walk(sc, stype):
    n = 0
    for seed in range(8):
        plan = sc.generate(stype, seed)
        green = set(plan.diagnostics["green_arms"])
        walk = {s["crosswalk_id"] for s in plan.ped_signals if s["walk"]}
        assert {s["arm"] for s in plan.ped_signals if s["walk"]} == {c.arm for c in sc.imap.crosswalks.values()
                                                                     if c.arm and c.phase_arm in green}
        for p in plan.pedestrians:
            if p["kind"] in ("crosswalk", "waiting"):
                n += 1
                assert p["crosswalk_id"] in walk
    assert stype in ("speeding",) or n > 0 or stype in ("normal", "signal_violation", "illegal_parking", "jaywalking")


def test_validator_rejects_pedestrian_crossing_on_dont_walk_or_overlapping_a_vehicle(sc):
    plan = sc.generate("normal", 5)
    p = next(q for q in plan.pedestrians if q["kind"] == "crosswalk")
    green = plan.diagnostics["green_arms"]
    bad_cw = next(c for c in sc.imap.crosswalks.values() if c.arm and c.phase_arm not in green)
    q = copy.deepcopy(plan)
    next(x for x in q.pedestrians if x["ped_id"] == p["ped_id"]).update(
        crosswalk_id=bad_cw.idx, single_crosswalk_id=sorted(bad_cw.stripes)[0])
    assert any("정지" in i for i in sc.validate(q))
    # 의도한 충돌 보행자에서 target_vehicle 을 지우면(= 우연히 겹친 보행자) 차량 점유 시간과 겹쳐 검증 실패
    plan = next(sc.generate("pedestrian_yield_violation", s) for s in range(30)
                if any(x["target_vehicle"] for x in sc.generate("pedestrian_yield_violation", s).pedestrians))
    assert sc.validate(plan) == []
    q = copy.deepcopy(plan)
    tp = next(x for x in q.pedestrians if x["target_vehicle"])
    tp["target_vehicle"] = None
    assert any("점유 시간" in i for i in sc.validate(q))


def test_incidental_crosswalk_pedestrians_are_timed_away_from_vehicles(sc):
    """normal 계획 40개: 보행자는 80% 이상 배치되고(시간 창을 못 찾으면 겹쳐 놓지 않고 생략) 검증(차량 점유 시간 비중복 포함)을 통과한다."""
    placed = req = 0
    for seed in range(40):
        plan = sc.generate("normal", seed)
        assert sc.validate(plan) == []
        placed += sum(p["kind"] == "crosswalk" for p in plan.pedestrians)
        req += plan.diagnostics["requested"]["crosswalk_peds"]
    assert req > 20 and placed >= 0.8 * req


def test_ped_signals_are_applied_only_when_colors_are_configured_and_never_touch_car_lights(sc):
    import copy as _c
    plan = sc.generate("normal", 2)
    assert len(plan.ped_signals) == 8 and all(s["color"] is None for s in plan.ped_signals)
    g, rep = _run_fake(sc, plan, duration=5.0)
    assert [s["applied"] for s in rep["ped_signals"]] == [False] * 8 and rep["summary"]["ped_signals_verified"] == "0/8"
    s2 = _c.copy(sc)
    s2.cfg = _c.deepcopy(sc.cfg)
    s2.cfg["ped_signal_colors"] = {"walk": 16, "stop": 1}
    plan2 = s2.generate("normal", 2)
    assert {s["color"] for s in plan2.ped_signals} == {16, 1}
    g, rep = _run_fake(s2, plan2, duration=5.0)
    assert all(s["applied"] and s["verified"] for s in rep["ped_signals"]) and rep["summary"]["ped_signals_verified"] == "8/8"
    car = {s["traffic_light_id"] for s in plan2.signals}
    sent = [e for e in g.log if e[0] == "signal"]
    assert {e[1] for e in sent} == car | {s["traffic_light_id"] for s in plan2.ped_signals}


def test_launch_transient_speed_is_not_a_speeding_violation():
    """release 직후(t < speed_ignore_first_s) 의 순간 속도 튐은 속도위반이 아니다 (실측 normal 20개 중 2개가 30.0~30.2 km/h)."""
    from scenario_generation.violation_labels import label_run
    plan = {"vehicles": [{"vehicle_id": "g", "entry_arm": "S", "entry_link": "Eg", "junction_link": "Jg", "exit_link": "Xg",
                          "behavior": None, "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.5, 0.0]},
                         {"vehicle_id": "h", "entry_arm": "S", "entry_link": "Eh", "junction_link": "Jh", "exit_link": "Xh",
                          "behavior": None, "size_lwh_m": [4.0, 1.8, 1.5], "center_offset_fl_m": [0.5, 0.0]}],
            "signals": [{"arm": "S", "color_name": "straight_green"}]}
    R = lambda t, v: {"t": t, "x": t * 3.0, "y": 0.0, "speed_kph": v, "link": "Jg", "collisions": []}
    Rh = lambda t, v: {**R(t, v), "link": "Jh"}
    samples = {"g": [R(0.0, 31.0), R(1.0, 25.0), R(2.0, 25.0)], "h": [Rh(0.0, 25.0), Rh(1.0, 35.0), Rh(2.0, 35.0)]}
    out = label_run(plan, samples, {}, {}, {"speed_limit_kph": 30.0}, link_end={}, crosswalks={})
    ev = {(e["type"], e["vehicle_id"]) for e in out["events"]}
    assert ("speeding", "g") not in ev and ("speeding", "h") in ev


def _gate_case(sc, moving: bool):
    """normal 계획 중 횡단보도 보행자가 '차량 한 대가 먼저 지나간 뒤' 출발해야 하는 계획을 찾아, FakeGrpc 의 그 차량을 횡단보도를 가로지르게 움직이거나 세워 둔다."""
    import numpy as np
    plan = p = None
    for sd in range(60):
        plan = sc.generate("normal", sd)
        p = next((q for q in plan.pedestrians if len(q.get("gate_vehicles") or []) == 1), None)
        if p:
            break
    assert p is not None
    gv = p["gate_vehicles"][0]
    cen = np.mean(np.asarray(sc.imap.crosswalks[p["crosswalk_id"]].stripes[p["single_crosswalk_id"]], float)[:, :2], axis=0)

    class G(FakeGrpc):
        def __init__(self):
            super().__init__()
            self.vl, self.polls = {}, 0

        def spawn_vehicle(self, transform, model_name, label, velocity, multi_ego, pause=False):
            a = super().spawn_vehicle(transform, model_name, label, velocity, multi_ego, pause)
            self.vl[a.aid] = label
            return a

        def _states(self, vehicle, pedestrian, obstacle):
            self.polls += 1
            for aid, lab in self.vl.items():
                if lab == gv and moving:                        # 횡단보도 중심을 통과하는 직선 이동 (-24 m ... +24 m)
                    self.pos[aid] = (cen[0] - 24.0 + 3.0 * self.polls, cen[1], 0.0, 0.0)
                elif lab == gv:
                    self.pos[aid] = (cen[0] - 60.0, cen[1], 0.0, 0.0)  # 횡단보도에 닿지 못함
            return super()._states(vehicle, pedestrian, obstacle)

    from scenario_generation.morai_runner import LiveRunner
    g = G()
    sc.cfg["live"]["ped_gating"] = True
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=40.0)
    return g, rep, p["ped_id"], gv


def test_crosswalk_pedestrian_waits_until_earlier_vehicle_has_cleared_the_crosswalk(sc):
    g, rep, pid, gv = _gate_case(sc, moving=True)
    ped = next(r for r in rep["pedestrians"] if r["ped_id"] == pid)
    assert ped["spawned"] and not ped.get("gated_out")
    assert g.polls > 10                                            # 차량이 횡단보도를 완전히 벗어날 때까지 기다린 뒤에 spawn


def test_crosswalk_pedestrian_is_not_released_if_earlier_vehicle_never_reaches_the_crosswalk(sc):
    g, rep, pid, gv = _gate_case(sc, moving=False)
    ped = next(r for r in rep["pedestrians"] if r["ped_id"] == pid)
    assert not ped["spawned"] and ped["gated_out"] and ped["gate_vehicles"] == [gv]
    assert not any(e[0] == "spawn_ped" and e[1] == pid for e in g.log)


def test_same_lane_followers_are_slowed_so_they_cannot_rear_end_the_leader(sc):
    """실측(normal seed 4/7/9): 정지 간격(3 m)만 보고 spawn 하면 빠른 뒤차가 느린 앞차/적신호 대기열에 붙는다 → 뒤차 속도를 제한한다."""
    orig = sc._enforce_following
    found = None
    for sd in range(40):
        plan = sc.generate("normal", sd)
        sc._enforce_following = lambda *a, **k: None                       # 추종 제한 없이 만든 같은 계획과 비교
        try:
            raw = sc.generate("normal", sd)
        finally:
            sc._enforce_following = orig
        slowed = [(a["vehicle_id"], b["target_speed_kph"]) for a, b in zip(plan.vehicles, raw.vehicles)
                  if a["target_speed_kph"] < b["target_speed_kph"] - 0.5]
        if slowed:
            found = (plan, slowed[0])
            break
    assert found, "추종 제한이 걸리는 계획이 없다"
    plan, (vid, raw_kph) = found
    assert not sc.validate(plan)
    next(v for v in plan.vehicles if v["vehicle_id"] == vid)["target_speed_kph"] = raw_kph      # 검증기는 스포너와 별개로 추돌 위험을 잡아야 한다
    assert any("추돌 위험" in i for i in sc.validate(plan))


def test_high_speed_violators_are_never_placed_behind_another_vehicle_in_the_same_lane(sc):
    n = 0
    for scen in ("signal_violation", "speeding", "compound", "right_turn_violation"):
        for seed in range(20):
            plan = sc.generate(scen, seed)
            for lst in sc._lanes(plan.vehicles).values():
                for f in lst[1:]:
                    assert (f["behavior"] or {}).get("type") not in ("run_red_light", "speeding", "right_turn_red_no_stop")
                    n += 1
    assert n > 0


def test_speeding_and_red_light_runners_only_go_straight(sc):
    """고속 회전은 NPC 가 차로를 벗어나 잔디로 나간다(실측 compound 1/7: 67~74 kph 우회전) → 속도/신호 위반 차량은 직진만."""
    n = 0
    for scen in ("signal_violation", "speeding", "compound"):
        for seed in range(25):
            for v in sc.generate(scen, seed).vehicles:
                if (v["behavior"] or {}).get("type") in ("speeding", "run_red_light"):
                    assert v["maneuver"] == "straight"
                    n += 1
    assert n > 10


def test_vehicle_is_removed_near_the_end_of_its_route_instead_of_wandering_off(sc):
    """경로가 끝난 NPC 는 도로 밖으로 나가거나 U턴해 돌아온다(실측) → 마지막 링크 끝 10 m 전에 제거한다."""
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("normal", 0).to_dict()
    v0 = plan["vehicles"][0]
    last = sc.imap.links[v0["route_links"][-1]]

    class G(FakeGrpc):
        def _states(self, vehicle, pedestrian, obstacle):
            r = super()._states(vehicle, pedestrian, obstacle)
            for st in r.states:
                aid = str(st.actor_info.id.value)
                if aid != "EGO" and any(e[0] == "spawn_vehicle" and e[1] == v0["vehicle_id"] for e in self.log) \
                        and getattr(self, "_v0", None) == aid:
                    st.transform.location.x, st.transform.location.y = float(last.points[-1, 0]) - 4.0, float(last.points[-1, 1])
                    st.vehicle_state.current_link_info.id.value = last.idx
            return r

        def spawn_vehicle(self, transform, model_name, label, velocity, multi_ego, pause=False):
            a = super().spawn_vehicle(transform, model_name, label, velocity, multi_ego, pause)
            if label == v0["vehicle_id"]:
                self._v0 = a.aid
            return a

    g = G()
    sc.cfg["live"]["ped_gating"] = False
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=10.0)
    rec = next(v for v in rep["vehicles"] if v["vehicle_id"] == v0["vehicle_id"])
    assert rec["retired_t_s"] is not None and rec["retire_reason"] == "near_route_end"
    assert ("destroy", g._v0) in g.log
    others = [v for v in rep["vehicles"] if v["vehicle_id"] != v0["vehicle_id"]]
    assert all(v.get("retired_t_s") is None for v in others)       # 경로 끝에 있지 않은 차량은 제거하지 않는다


def test_parked_vehicles_hug_the_roadside_and_no_moving_route_comes_near(sc):
    """불법/합법 주정차 차량은 주행 가능 영역이 허용하는 한 도로 오른쪽 가장자리로 붙이고, 어떤 이동 차량 경로와도 떨어져 있다(뒤로 차가 오지 않음)."""
    from scenario_generation import geometry as geo
    lat, n = [], 0
    rc = sc.cfg["parking"]["min_route_clearance_m"]
    for seed in range(30):
        plan = sc.generate("illegal_parking", seed)
        assert not sc.validate(plan)
        for k in plan.parked:
            lat.append(k["lateral_offset_m"])
            c = __import__("numpy").asarray(k["footprint"])
            for v in plan.vehicles:
                for lid in v["route_links"]:
                    assert min(geo.point_polyline_dist(q, sc.imap.links[lid].points[:, :2]) for q in c) >= rc - 1e-6
            n += 1
    assert n >= 15 and __import__("numpy").median(lat) >= 1.7        # 이전에는 전부 1.0 m (차로 중앙 쪽)


def test_duplicate_actor_id_from_server_is_treated_as_spawn_failure(sc):
    """서버가 SUCCESS 로 답하면서 이미 있는 차량의 actor id 를 돌려주면(실측 normal seed 6) 그 차량의 경로/속도가 먼저 만든 차량에 덮어써진다 → 실패 처리."""
    from scenario_generation.morai_runner import LiveRunner
    plan = sc.generate("normal", 0)

    class G(FakeGrpc):
        def spawn_vehicle(self, transform, model_name, label, velocity, multi_ego, pause=False):
            a = super().spawn_vehicle(transform, model_name, label, velocity, multi_ego, pause)
            if label == "veh_01":
                self.log.append(("dup_returned", label))
                return self.first
            self.first = getattr(self, "first", a)
            return a
    g = G()
    sc.cfg["live"]["ped_gating"] = False
    t = {"v": 0.0}

    def clock():
        t["v"] += 1.0
        return t["v"]
    rep = LiveRunner(sc, grpc=g, sleep=lambda s: None, clock=clock).run(plan, duration_s=5.0)
    recs = {v["vehicle_id"]: v for v in rep["vehicles"]}
    assert recs["veh_00"]["spawned"] and not recs["veh_01"]["spawned"]
    assert recs["veh_01"]["spawn_error"].startswith("duplicate_actor_id")
    assert not any(e[0] == "route" and e[1] == "veh_01" for e in g.log)          # 중복 id 차량에는 경로를 설정하지 않는다
    assert ("destroy", recs["veh_00"]["actor_id"]) not in g.log                  # 먼저 만든 차량을 지우지 않는다


def test_crossing_vehicles_are_never_in_the_same_junction_space_at_the_same_time(sc):
    """실측: 20개 중 10개에서 교차로 안 외곽 겹침(최대 1.66 m). 일정 속도 모델에서 교차 경로 차량이 겹치면 늦게 오는 비위반 차량을 감속/제거한다."""
    jc = sc.cfg["junction_conflicts"]
    found = None
    for scen in ("normal", "compound"):
        for seed in range(30):
            jc["enabled"] = False
            raw = sc.generate(scen, seed)
            jc["enabled"] = True
            if sc._junction_conflicts(raw.vehicles, set(raw.diagnostics["green_arms"])):
                found = (scen, seed, raw)
                break
        if found:
            break
    jc["enabled"] = True
    assert found, "해소 전에 충돌하는 계획이 없다 (검증 대상 없음)"
    scen, seed, raw = found
    assert any("교차로 안" in i for i in sc.validate(raw))                       # 해소 전 계획은 검증기가 잡는다
    fixed = sc.generate(scen, seed)
    assert not sc._junction_conflicts(fixed.vehicles, set(fixed.diagnostics["green_arms"]))
    assert not sc.validate(fixed)
    viol = [v for v in fixed.vehicles if (v["behavior"] or {}).get("type") in ("run_red_light", "speeding", "right_turn_red_no_stop")]
    raw_ids = {v["vehicle_id"]: v for v in raw.vehicles}
    for v in viol:                                                              # 위반 차량의 계획된 속도/행동은 건드리지 않는다
        assert v["target_speed_kph"] == raw_ids[v["vehicle_id"]]["target_speed_kph"]


def test_camera_observable_violators_start_back_from_stop_line(sc):
    """적색 우회전·과속 위반 차량은 카메라가 접근을 볼 수 있게 정지선에서 떨어져 출발한다.
    (정지선 1~6 m 앞에서 출발하면 녹화로는 일시정지 여부/속도를 판단할 수 없었다.)
    짧은 차로(남측 진입 20 m)는 목표 거리를 못 채우므로 차로가 허락하는 만큼만 요구한다."""
    want = {"right_turn_red_no_stop": 15.0, "speeding": 20.0}
    seen = 0
    for st, seed in (("right_turn_violation", 2), ("right_turn_violation", 67972), ("compound", 0), ("speeding", 90900)):
        plan = sc.generate(st, seed)
        assert sc.validate(plan) == []
        for v in plan.vehicles:
            kind = (sc._a(v, "behavior") or {}).get("type")
            if kind not in want:
                continue
            seen += 1
            d = sc.stop_line_distance_m(v if not isinstance(v, dict) else type("V", (), v)())
            lane_len = sum(sc.imap.links[lid].length for lid in sc.imap.spawn_chain[sc._a(v, "spawn_link")])
            assert d >= min(want[kind], lane_len - 6.0) - 0.01, (st, seed, sc._a(v, "vehicle_id"), kind, d)
    assert seen >= 5
