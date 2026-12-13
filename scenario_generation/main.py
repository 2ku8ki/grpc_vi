"""실행 진입점.

  python -m scenario_generation.main report                    # 1~4단계: 교차로 식별 결과(JSON/MD) + 지도 이미지
  python -m scenario_generation.main plan --scenario compound --seed 3
  python -m scenario_generation.main visualize --scenario compound --seed 3 [--show]
  python -m scenario_generation.main sweep --seeds 0-49 --scenario all   # 반복 생성 + 독립 검증 통계
  python -m scenario_generation.main live --scenario compound --seed 3 [--duration 25] [--keep]   # 6단계: MORAI 실행
  python -m scenario_generation.main batch --scenarios compound,illegal_parking --seeds 0-9 --name a [--resume]   # 7단계: 반복 실행
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .intersection_scenario import (DEFAULT_CONFIG, IntersectionScenario, ScenarioType, _resolve)

SCENARIOS = [t.value for t in ScenarioType]


def _seeds(spec: str):
    if "-" in spec:
        a, b = spec.split("-")
        return range(int(a), int(b) + 1)
    return [int(x) for x in spec.split(",")]


def _link_line(l):
    return (f"{l['link_id']} ({l['from_node']}→{l['to_node']}, {l['length_m']}m, "
            f"yaw {l['yaw_start_deg']}→{l['yaw_end_deg']})")


def _write_report(sc: IntersectionScenario, out_dir: Path):
    d = sc.imap.describe()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "intersection_report.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    road = d["road_id"]["values"] or d["road_id"]["note"]
    L = [f"# {d['intersection']} — MGeo 분석 결과", "",
         f"- MGeo: `{d['mgeo_root']}`", f"- 중심(ENU): {d['center_xy']}",
         f"- **Road ID**: {road}",
         f"- 주행가능 폴리곤 포함률(대상 링크 차선 가장자리): {d['drivable_mesh_coverage']}",
         f"- 교차로 내부 링크({len(d['junction_links'])}): " + ", ".join(j["link_id"] for j in d["junction_links"]), "",
         "## Arm (진입/진출/정지선/신호등/횡단보도)", "",
         "| Arm | 진입 Link | 진출 Link | 정지선 | 차량 신호등(컨트롤러) | 횡단보도 |",
         "|---|---|---|---|---|---|"]
    for a in d["arms"]:
        ent = "<br>".join(_link_line(l) for l in a["entry_links"])
        ext = "<br>".join(_link_line(l) for l in a["exit_links"])
        sl = a["stop_line"]["idx"] if a["stop_line"] else "-"
        tl = ", ".join(f"{s['id']}({s.get('controller')})" for s in a["car_traffic_lights"])
        L.append(f"| {a['name']} | {ent} | {ext} | {sl} | {tl} | {a['crosswalk']} |")
    L += ["", "## 연결 경로 (MGeo 노드 연결로 확인된 기동)", "",
          "| 진입 arm | 진입 Link | 교차로 Link | 진출 Link | 진출 arm | 기동 | Δyaw° | 기하 검증 |",
          "|---|---|---|---|---|---|---|---|"]
    for m in d["movements"]:
        L.append(f"| {m['entry_arm']} | {m['entry_link']} | {m['junction_link']} | {m['exit_link']} | {m['exit_arm']} | "
                 f"{m['maneuver']} | {m['yaw_delta_deg']} | {'OK' if m['consistent'] else 'MISMATCH'} |")
    L += ["", "## 횡단보도", "",
          "| Crosswalk | Arm | 줄무늬(single) | 보행자 신호등 | 신호등이 횡단보도 6m 이내 |", "|---|---|---|---|---|"]
    for c in d["crosswalks"]:
        L.append(f"| {c['crosswalk_id']} | {c['arm']} | {', '.join(c['single_crosswalks'])} | "
                 f"{', '.join(c['pedestrian_signals'])} | {c['pedestrian_signal_near_crosswalk']} |")
    lr = d["link_roles"]
    L += ["", "## Link 역할", "", f"- spawn 가능: {', '.join(lr['spawn_eligible'])}",
          f"- 경로 전용({len(lr['route_only'])}): {', '.join(lr['route_only'])}",
          f"- ROI 안에서 제외된 링크: {', '.join(lr['excluded_in_roi']) or '-'}",
          f"- 맵 전체 제외 링크 수: {lr['excluded_total']} (차로변경 링크 + 대상 교차로와 연결되지 않은 도로)", ""]
    if d["warnings"]:
        L += ["## 경고", ""] + [f"- {w}" for w in d["warnings"]]
    (out_dir / "intersection_report.md").write_text("\n".join(L), encoding="utf-8")
    return d


def cmd_report(a):
    from .visualize_intersection import render
    sc = IntersectionScenario.from_config(a.config)
    out = _resolve(sc.cfg["paths"]["output_dir"])
    d = _write_report(sc, out)
    png, _ = render(sc, None, out / "intersection_map.png", show=a.show)
    print(f"junction links ({len(d['junction_links'])}): " + ", ".join(j["link_id"] for j in d["junction_links"]))
    for ar in d["arms"]:
        print(f"  [{ar['name']}] entry {[l['link_id'] for l in ar['entry_links']]} "
              f"exit {[l['link_id'] for l in ar['exit_links']]} stop_line={ar['stop_line'] and ar['stop_line']['idx']} "
              f"TL={[s['id'] for s in ar['car_traffic_lights']]} CW={ar['crosswalk']}")
    print("Road ID:", d["road_id"]["values"] or "(MGeo 에 없음 — 전부 빈 문자열)")
    print("mesh coverage:", d["drivable_mesh_coverage"], "| warnings:", d["warnings"] or "none")
    print("wrote:", out / "intersection_report.json", "|", out / "intersection_report.md", "|", png)
    return 0


def cmd_plan(a):
    sc = IntersectionScenario.from_config(a.config)
    plan = sc.generate(a.scenario, a.seed, a.vehicles, a.crosswalk_peds, a.jaywalk_peds)
    issues = sc.validate(plan)
    out = (Path(a.out) if a.out
           else _resolve(sc.cfg["paths"]["output_dir"]) / f"plan_{plan.scenario_type}_seed{plan.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(plan.to_json(), encoding="utf-8")
    print(f"scenario={plan.scenario_type} seed={plan.seed} vehicles={len(plan.vehicles)} "
          f"peds={len(plan.pedestrians)} sha256={plan.sha256()[:12]}")
    for v in plan.vehicles:
        beh = v["behavior"] and v["behavior"]["type"]
        print(f"  {v['vehicle_id']} {v['model']:<24} {v['entry_arm']}->{v['exit_arm']} {v['maneuver']:<8} "
              f"link={v['spawn_link']} s={v['s_m']:.1f} ({v['x']:.1f},{v['y']:.1f}) yaw={v['yaw_deg']:.1f} "
              f"v={v['target_speed_kph']}kph beh={beh}")
    for p in plan.pedestrians:
        print(f"  {p['ped_id']} {p['model']:<8} {p['kind']:<9} ({p['start'][0]:.1f},{p['start'][1]:.1f})->"
              f"({p['end'][0]:.1f},{p['end'][1]:.1f}) v={p['speed_mps']}m/s delay={p['start_delay_s']}s"
              + (f" wait={p['wait_s']}s(건너기 시작 {p['waiting']['t_walk_start_s']}s, {p['waiting']['mode']}"
                 f"{', 대상 ' + p['target_vehicle'] if p.get('target_vehicle') else ''})" if p["kind"] == "waiting" else ""))
    for k in plan.parked:
        z = k["zone"]
        print(f"  {k['vehicle_id']} {k['model']:<24} 주정차({k['parking']}) link={k['spawn_link']} ({k['x']:.1f},{k['y']:.1f}) "
              f"횡단보도 {z['dist_to_crosswalk_m']} m / 교차로 가장자리 {z['dist_to_junction_edge_m']} m 금지구역={z['restricted']}")
    for w in plan.warnings:
        print("  WARN:", w)
    print("validation:", "PASS" if not issues else "FAIL")
    for i in issues:
        print("  -", i)
    print("wrote:", out)
    return 1 if issues else 0


def cmd_visualize(a):
    from .visualize_intersection import main as vmain
    argv = ["--config", a.config]
    if a.scenario:
        argv += ["--scenario", a.scenario]
    if a.seed is not None:
        argv += ["--seed", str(a.seed)]
    if a.out:
        argv += ["--out", a.out]
    if a.show:
        argv.append("--show")
    return vmain(argv)


def cmd_sweep(a):
    sc = IntersectionScenario.from_config(a.config)
    types = SCENARIOS if a.scenario == "all" else [a.scenario]
    bad = 0
    print(f"{'scenario':<28}{'plans':>6}{'veh placed/req':>16}{'ped placed/req':>16}"
          f"{'validation fail':>17}{'non-repro':>11}")
    for t in types:
        n = vp = vr = pp = pr = fails = nr = 0
        for s in _seeds(a.seeds):
            p = sc.generate(t, s)
            n += 1
            vp += len(p.vehicles)
            vr += p.diagnostics["requested"]["vehicles"]
            pp += len(p.pedestrians)
            pr += (p.diagnostics["requested"]["crosswalk_peds"] + p.diagnostics["requested"]["jaywalk_peds"]
                   + p.diagnostics["requested"].get("waiting_peds", 0))
            if sc.validate(p):
                fails += 1
            if sc.generate(t, s).sha256() != p.sha256():
                nr += 1
        bad += fails + nr
        print(f"{t:<28}{n:>6}{f'{vp}/{vr}':>16}{f'{pp}/{pr}':>16}{fails:>17}{nr:>11}")
    return 1 if bad else 0


def cmd_live(a):
    from .morai_runner import write_report
    sc = IntersectionScenario.from_config(a.config)
    plan = sc.generate(a.scenario, a.seed, a.vehicles, a.crosswalk_peds, a.jaywalk_peds)
    print(f"plan: scenario={plan.scenario_type} seed={plan.seed} vehicles={len(plan.vehicles)} "
          f"peds={len(plan.pedestrians)} sha256={plan.sha256()[:12]}")
    report = sc.run_live(plan, duration_s=a.duration, keep_actors=a.keep)
    out = write_report(report, _resolve(sc.cfg["paths"]["output_dir"]))
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("wrote:", out)
    return 1 if report["errors"] else 0


def cmd_batch(a):
    from .batch import BatchRunner, build_jobs
    sc = IntersectionScenario.from_config(a.config)
    scen = SCENARIOS if a.scenarios == "all" else [x.strip() for x in a.scenarios.split(",")]
    for t in scen:
        if t not in SCENARIOS:
            print(f"알 수 없는 시나리오 유형: {t} (가능: {', '.join(SCENARIOS)})")
            return 2
    name = a.name
    if a.random:
        import random
        import time
        rng = random.Random(a.pick_seed)
        jobs, seen = [], set()
        while len(jobs) < a.random:                    # 유형은 균등, seed 는 0~99999 에서 무작위 (중복 제외)
            j = (rng.choice(scen), rng.randrange(100000))
            if j not in seen:
                seen.add(j)
                jobs.append(j)
        if name == "run":
            name = time.strftime("random_%Y%m%d_%H%M%S")
        print(f"랜덤 {a.random} 에피소드 (유형 {','.join(scen)}; 같은 목록을 다시 쓰려면 --pick-seed {a.pick_seed if a.pick_seed is not None else '<지정 안 함>'}): "
              + " ".join(f"{t}:{s}" for t, s in jobs))
    else:
        jobs = build_jobs(scen, list(_seeds(a.seeds)))
    out = _resolve(sc.cfg["paths"]["output_dir"]) / f"batch_{name}"
    print(f"batch: {len(jobs)} 에피소드 ({','.join(scen)} x {'랜덤 seed' if a.random else 'seeds ' + a.seeds}) -> {out}")
    summary = BatchRunner(sc, out).run(jobs, duration_s=a.duration, resume=a.resume, retries=a.retries,
                                       restart_every=a.restart_every, stop_on_error=a.stop_on_error)
    print(json.dumps({k: summary[k] for k in ("jobs", "completed", "status", "by_scenario", "elapsed_s")},
                     ensure_ascii=False, indent=2))
    print("wrote:", out / "summary.json")
    return 0 if set(summary["status"]) <= {"ok", "skipped"} else 1


def build_parser():
    ap = argparse.ArgumentParser(prog="scenario_generation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--show", action="store_true")
    r.set_defaults(fn=cmd_report)
    p = sub.add_parser("plan")
    p.add_argument("--scenario", default="normal", choices=SCENARIOS)
    p.add_argument("--seed", type=int)
    p.add_argument("--vehicles", type=int)
    p.add_argument("--crosswalk-peds", type=int)
    p.add_argument("--jaywalk-peds", type=int)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_plan)
    v = sub.add_parser("visualize")
    v.add_argument("--scenario", choices=SCENARIOS)
    v.add_argument("--seed", type=int)
    v.add_argument("--out")
    v.add_argument("--show", action="store_true")
    v.set_defaults(fn=cmd_visualize)
    s = sub.add_parser("sweep")
    s.add_argument("--seeds", default="0-19")
    s.add_argument("--scenario", default="all", choices=SCENARIOS + ["all"])
    s.set_defaults(fn=cmd_sweep)
    lv = sub.add_parser("live", help="6단계: 계획을 MORAI gRPC 로 실행 (서버 필요)")
    lv.add_argument("--scenario", default="normal", choices=SCENARIOS)
    lv.add_argument("--seed", type=int)
    lv.add_argument("--vehicles", type=int)
    lv.add_argument("--crosswalk-peds", type=int)
    lv.add_argument("--jaywalk-peds", type=int)
    lv.add_argument("--duration", type=float, help="관측 시간(s). 기본: live.duration_s")
    lv.add_argument("--keep", action="store_true", help="종료 후 액터를 지우지 않음 (MORAI 화면에서 직접 확인)")
    lv.set_defaults(fn=cmd_live)
    b = sub.add_parser("batch", help="7단계: 여러 시나리오/seed 를 연속 실행 (월드 재시작 없이 초기화, 실패 재시도, 이어하기)")
    b.add_argument("--scenarios", default="all", help="쉼표 구분 유형 또는 all")
    b.add_argument("--seeds", default="0-4", help="예: 0-9 또는 1,3,7")
    b.add_argument("--random", type=int, metavar="N", help="--seeds 대신 (유형, seed) 를 무작위로 N 개 뽑아 실행")
    b.add_argument("--pick-seed", type=int, help="--random 의 추첨 결과를 재현하기 위한 난수 시드")
    b.add_argument("--name", default="run", help="결과 폴더 outputs/batch_<name>/")
    b.add_argument("--duration", type=float, help="에피소드당 관측 시간(s)")
    b.add_argument("--resume", action="store_true", help="오류 없이 끝난 같은 계획의 리포트는 건너뜀")
    b.add_argument("--retries", type=int, help="실패 시 재시도 횟수 (기본 live.batch.retries)")
    b.add_argument("--restart-every", type=int, help="N 개마다 월드 재시작 (기본 live.batch.restart_every, 0=첫 에피소드만)")
    b.add_argument("--stop-on-error", action="store_true")
    b.set_defaults(fn=cmd_batch)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
