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
        self.log.append(("set_transform", self.aid, tf[0], tf[1]))
        self.owner.pos[self.aid] = tf
        return True

    def destroy(self):
        self.log.append(("destroy", self.aid))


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
    def set_ego_transform(self, tf): self.ego = tf; return True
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
        st = [NS(actor_info=NS(id=NS(value=aid)), transform=NS(location=NS(x=tf[0], y=tf[1])),
                 velocity=NS(x=5.0, y=0.0, z=0.0),
                 vehicle_state=NS(current_link_info=NS(id=NS(value="L")), collision_objects=[]))
              for aid, tf in self.pos.items()]
        return NS(states=st)


def _run_fake(sc, plan, duration=30.0, **kw):
    from scenario_generation.morai_runner import LiveRunner
    g = FakeGrpc(**kw)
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
    for s in plan.signals:                                                                   # 계획 신호 그대로 적용
        assert ("signal", s["traffic_light_id"], s["color"], True) in L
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
        assert abs(e[4] - (math.hypot(dx, dy) + 2.0)) < 1e-9                                  # move_dist = 길이 + 2 m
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
                    if v["entry_arm"] not in green:   # 적색 접근로 비위반 차량은 멈출 수 있어야 한다
                        d = max(sc.stop_line_distance_m(type("V", (), {**v, "size_lwh_m": v["size_lwh_m"],
                                "center_offset_fl_m": v["center_offset_fl_m"]})), 0.0)
                        assert v["target_speed_kph"] <= max(math.sqrt(2 * st["stop_decel_mps2"] * d) * 3.6, st["min_cap_kph"]) + 0.11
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
    plan = sc.generate("illegal_parking", 1)
    assert plan.parked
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
