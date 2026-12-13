"""7단계: 여러 (시나리오 유형, seed) 에피소드를 MORAI 에서 연속 실행하고 초기화/집계한다.

한 에피소드 = 계획 생성 → 독립 검증 → 월드 초기화 → 실행 → 관측 라벨 → 리포트 저장.

설계 규칙
  - 월드는 첫 에피소드에서만 start_world 한다. 이후는 액터 정리·잔여물 확인·Ego 위치 확인만 한다(`LiveRunner._reuse`).
    start_world 는 시뮬레이터를 재시작해 사용자가 단 카메라가 사라질 수 있다. `restart_every=N` 이면 N 개마다 다시 시작한다.
  - 에피소드가 실패(오류/예외)하면 클라이언트를 새로 만들고 월드를 다시 시작해 `retries` 번까지 재시도한다. 그래도 실패면
    기록하고 다음 에피소드로 넘어간다(`stop_on_error` 면 중단).
  - 검증 실패 계획은 서버에 아무것도 보내지 않고 `invalid` 로 기록한다.
  - `resume` 이면 이미 오류 없이 끝난 리포트(같은 plan_sha256)는 건너뛴다. 중간에 끊겨도 그 지점부터 이어서 할 수 있다.
  - 에피소드마다 manifest.jsonl 에 한 줄씩 즉시 기록하고, 끝나면 summary.json 에 집계를 쓴다.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .intersection_scenario import IntersectionScenario
from .morai_runner import LiveRunner, write_report


def build_jobs(scenarios: list, seeds: list) -> list:
    """seed 우선(seed 별로 유형을 번갈아). 중간에 멈춰도 유형이 고르게 쌓이도록 한다."""
    jobs, seen = [], set()
    for s in seeds:
        for t in scenarios:
            if (t, s) not in seen:
                seen.add((t, s))
                jobs.append((t, int(s)))
    return jobs


def _brief(rep: dict) -> dict:
    v = rep.get("violations", {})
    S = rep.get("summary", {})
    return {
        "observed_violations": S.get("observed_violations", {}),
        "events": [{"type": e["type"], "global_id": e.get("global_id"), "judgeable_cameras": e.get("judgeable_cameras"),
                    "cameras_primary": e.get("cameras_primary"), "y_ambiguous": e.get("y_ambiguous")}
                   for e in v.get("events", [])],
        "planned_vs_observed": v.get("planned_vs_observed", []),
        "unplanned_events": v.get("unplanned_events", []),
        "collisions": S.get("collisions", {}),
        "vehicles_spawned": S.get("vehicles_spawned"), "pedestrians_spawned": S.get("pedestrians_spawned"),
        "pedestrians_teleported": S.get("pedestrians_teleported", []),
        "parked_spawned": S.get("parked_spawned"),
        "leftover_after_reset": rep.get("ego", {}).get("leftover_after_reset"),
        "ego_hold": {k: rep.get("ego_hold", {}).get(k) for k in ("held", "max_drift_m", "max_speed_kph", "corrections")},
        "world_reused": bool(rep.get("ego", {}).get("world_reused")),
        "errors": rep.get("errors", []),
    }


def aggregate(records: list) -> dict:
    """에피소드 기록 → 유형별 집계. planned 재현율은 계획 대비 관측(planned_vs_observed) 기준."""
    out: dict = {"episodes": len(records), "status": {}, "by_scenario": {}}
    for r in records:
        out["status"][r["status"]] = out["status"].get(r["status"], 0) + 1
        if r["status"] not in ("ok", "skipped"):
            continue
        b = r["brief"]
        s = out["by_scenario"].setdefault(r["scenario"], {
            "episodes": 0, "observed_violations": {}, "planned": {}, "unplanned_events": {}, "collisions": 0,
            "episodes_with_leftover": 0, "episodes_with_teleported_peds": 0,
            "ego_not_held": 0, "events": 0, "events_seen_by_primary": 0, "events_y_ambiguous": 0, "events_by_judgeable_camera": {}})
        s["episodes"] += 1
        for k, n in b["observed_violations"].items():
            s["observed_violations"][k] = s["observed_violations"].get(k, 0) + n
        for p in b["planned_vs_observed"]:
            c = s["planned"].setdefault(p["planned"], {"planned": 0, "reproduced": 0})
            c["planned"] += 1
            c["reproduced"] += int(bool(p["reproduced"]))
        for e in b["unplanned_events"]:
            s["unplanned_events"][e["type"]] = s["unplanned_events"].get(e["type"], 0) + 1
        s["ego_not_held"] += int((b.get("ego_hold") or {}).get("held") is False)
        for e in b.get("events", []):
            s["events"] += 1
            s["events_seen_by_primary"] += int(bool(e.get("cameras_primary")))
            s["events_y_ambiguous"] += int(bool(e.get("y_ambiguous")))
            for k in e.get("judgeable_cameras") or []:
                s["events_by_judgeable_camera"][str(k)] = s["events_by_judgeable_camera"].get(str(k), 0) + 1
        s["collisions"] += sum(len(v) for v in b["collisions"].values())
        s["episodes_with_leftover"] += int(bool(b["leftover_after_reset"]))
        s["episodes_with_teleported_peds"] += int(bool(b["pedestrians_teleported"]))
    return out


class BatchRunner:
    def __init__(self, sc: IntersectionScenario, out_dir: Path, runner_factory=None,
                 sleep=time.sleep, clock=time.monotonic):
        """runner_factory: LiveRunner 를 새로 만드는 함수 (테스트에서 Fake 클라이언트를 주입)."""
        self.sc, self.out_dir = sc, Path(out_dir)
        self.bc = dict(sc.cfg["live"].get("batch") or {})
        self._factory = runner_factory or (lambda: LiveRunner(sc))
        self.runner = self._factory()
        self._sleep, self._clock = sleep, clock

    def _say(self, msg: str):
        print(f"[batch] {msg}", flush=True)

    def _fresh_runner(self):
        """실패 후 복구: 클라이언트를 버리고 새로 만든다 (다음 run 은 월드를 다시 시작한다). 옛 클라이언트의 finalize 는
        시뮬레이터를 멈추므로 부르지 않는다."""
        self.runner = self._factory()

    def _existing_ok(self, plan) -> dict | None:
        p = self.out_dir / f"live_{plan.scenario_type}_seed{plan.seed}.json"
        if not p.exists():
            return None
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        if rep.get("errors") or rep.get("plan_sha256") != plan.sha256() or rep.get("cleanup_ok") is False:
            return None
        return rep

    def run(self, jobs: list, duration_s: float | None = None, resume: bool = False, retries: int | None = None,
            restart_every: int | None = None, stop_on_error: bool = False) -> dict:
        bc = self.bc
        retries = int(bc.get("retries", 1) if retries is None else retries)
        restart_every = int(bc.get("restart_every", 0) if restart_every is None else restart_every)
        gap_s = float(bc.get("inter_episode_s", 1.0))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.out_dir / "manifest.jsonl"
        records: list = []
        t_batch = self._clock()
        started = 0                                   # 이 실행에서 월드를 쓴 에피소드 수 (restart_every 계산용)
        with manifest.open("w", encoding="utf-8") as mf:
            for idx, (stype, seed) in enumerate(jobs):
                rec = {"index": idx, "key": f"{stype}_seed{seed}", "scenario": stype, "seed": seed,
                       "status": None, "attempts": 0, "plan_sha256": None, "report": None, "elapsed_s": 0.0, "brief": None}
                t0 = self._clock()
                try:
                    plan = self.sc.generate(stype, seed)
                    rec["plan_sha256"] = plan.sha256()
                    issues = self.sc.validate(plan)
                    if issues:
                        rec.update(status="invalid", error=f"검증 실패: {issues}")
                    else:
                        old = self._existing_ok(plan) if resume else None
                        if old is not None:
                            rec.update(status="skipped", brief=_brief(old),
                                       report=str(self.out_dir / f"live_{stype}_seed{seed}.json"))
                        else:
                            self._episode(plan, rec, duration_s, retries, restart_every, started)
                            started += 1
                            if idx + 1 < len(jobs) and gap_s > 0:
                                self._sleep(gap_s)
                except Exception as exc:               # 계획 생성 등 서버 밖 오류도 배치를 멈추지 않는다
                    rec.update(status="failed", error=repr(exc))
                rec["elapsed_s"] = round(self._clock() - t0, 1)
                records.append(rec)
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                self._say(f"[{idx + 1}/{len(jobs)}] {rec['key']} -> {rec['status']}"
                          + (f" attempts={rec['attempts']}" if rec["attempts"] else "")
                          + (f" violations={rec['brief']['observed_violations']}" if rec.get("brief") else "")
                          + (f" {rec['error']}" if rec.get("error") else ""))
                if stop_on_error and rec["status"] in ("failed",):
                    self._say("stop_on_error: 중단")
                    break
        summary = aggregate(records)
        summary.update({"jobs": len(jobs), "completed": len(records), "elapsed_s": round(self._clock() - t_batch, 1),
                        "out_dir": str(self.out_dir), "settings": {"duration_s": duration_s, "retries": retries,
                                                                   "restart_every": restart_every, "resume": resume},
                        "episodes": [{k: r[k] for k in ("key", "status", "attempts", "elapsed_s")} for r in records]})
        (self.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    def _episode(self, plan, rec: dict, duration_s, retries: int, restart_every: int, started: int):
        reuse = not (restart_every and started and started % restart_every == 0)
        last = ""
        for attempt in range(1, retries + 2):
            rec["attempts"] = attempt
            try:
                rep = self.runner.run(plan, duration_s=duration_s, reuse_world=reuse)
                rep["plan_sha256"] = plan.sha256()
                rep["batch"] = {"attempt": attempt, "world_reused": bool(rep["ego"].get("world_reused"))}
                path = write_report(rep, self.out_dir)
                rec.update(report=str(path), brief=_brief(rep))
                if not rep["errors"]:
                    rec["status"] = "ok"
                    return
                last = "; ".join(rep["errors"])
            except Exception as exc:
                last = repr(exc)
            self._say(f"{rec['key']}: 시도 {attempt} 실패: {last}")
            self._fresh_runner()
            reuse = False                              # 복구는 월드 재시작으로
        rec.update(status="failed", error=last)
