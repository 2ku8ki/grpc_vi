"""MORAI 액터 실제 상태(GT) 기록기 — 평가 전용, 읽기 전용.

rule_based 실행과 **별도 프로세스**로 같이 띄워 두면, 액터들의 실제 위치를 서버 시각과 함께 JSONL 로 남긴다.
나중에 `python -m evaluation.track_eval` 이 이 파일과 rule_based 출력(tracks.jsonl)을 비교해 채점한다.
spawn / start / destroy 같은 시뮬레이션을 바꾸는 호출은 하지 않는다 (GetAllActorsState, GetTimestamp 만).

    python -m evaluation.morai_gt_recorder --out outputs/eval/gt.jsonl          # Ctrl+C 로 종료
    python -m evaluation.morai_gt_recorder --out gt.jsonl --duration 60 --hz 20

한 줄 = 한 시점:
    {"t_s": 서버 시각(s), "actors": [{"id", "type": vehicle|pedestrian|obstacle, "center": [x, y, z],
      "extent": [ex, ey, ez], "yaw_deg", "velocity": [vx, vy, vz]}]}
center 는 bounding_box.location, extent 는 bounding_box.extent(반 길이) 를 그대로 옮긴 값이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TYPE_NAME = {"OBJECT_TYPE_VEHICLE": "vehicle", "OBJECT_TYPE_PEDESTRIAN": "pedestrian",
             "OBJECT_TYPE_OBSTACLE": "obstacle"}


def _vec(v) -> list[float]:
    return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]


def actor_type(s) -> str:
    enum = s.actor_info.DESCRIPTOR.fields_by_name["object_type"].enum_type
    v = s.actor_info.object_type
    name = enum.values_by_number[v].name if v in enum.values_by_number else str(v)
    return TYPE_NAME.get(name, name.lower())


def actor_to_dict(s) -> dict:
    """GetAllActorsState 의 ActorState 1개 → dict (값 변환 없이 옮김)."""
    bb = s.bounding_box
    vel = s.global_velocity if s.HasField("global_velocity") else s.velocity
    return {"id": s.actor_info.id.value, "type": actor_type(s),
            "center": _vec(bb.location), "extent": _vec(bb.extent),
            "yaw_deg": round(float(s.transform.rotation.z), 3), "velocity": _vec(vel)}


class GtRecorder:
    def __init__(self, grpc_src: str | Path, host: str = "127.0.0.1", port: int = 7789):
        src = str(grpc_src)
        for p in (src, os.path.join(src, "api"), os.path.join(src, "proto")):
            if p not in sys.path:
                sys.path.append(p)
        from proto.sim_adapter import SimAdapter                                   # MORAI SDK 원본
        from proto.morai.actor.actor_get_pb2 import GetAllActorsFilter
        self._Filter = GetAllActorsFilter
        self.adapter = SimAdapter()
        self.adapter.connect(host, int(port))
        if not self.adapter.is_connected():
            raise RuntimeError(f"MORAI gRPC {host}:{port} 에 연결하지 못했다")


    def sample(self) -> dict:
        r = self.adapter._actor_stub.GetAllActorsState(
            self._Filter(client_key="", vehicle=True, pedestrian=True, obstacle=True), timeout=2.0)
        t = self.adapter.get_timestamp().value / 1e6
        return {"t_s": round(t, 6), "actors": [actor_to_dict(s) for s in r.states]}


def main(argv=None) -> int:
    from rule_based.adapters.scenario_context import load_scenario_config, resolve
    from rule_based.pipeline import load_config
    from rule_based.sources.morai_grpc_snapshot_source import resolve_grpc_src
    ap = argparse.ArgumentParser(prog="evaluation.morai_gt_recorder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/eval/gt.jsonl")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--duration", type=float, help="초 (기본: Ctrl+C 까지)")
    ap.add_argument("--config", help="rule_based.yaml (morai_grpc 접속 정보)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    g = cfg.get("morai_grpc") or {}
    scfg = load_scenario_config((cfg.get("map") or {}).get("scenario_config"))
    rec = GtRecorder(resolve_grpc_src(g.get("grpc_src"), scfg), g.get("host", "127.0.0.1"), int(g.get("port", 7789)))
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    period = 1.0 / max(a.hz, 0.1)
    n, t_end = 0, None if a.duration is None else time.monotonic() + a.duration
    print(f"[gt] 기록 시작 → {out} ({a.hz:g} Hz, Ctrl+C 로 종료)", flush=True)
    try:
        with open(out, "w", encoding="utf-8") as f:
            while t_end is None or time.monotonic() < t_end:
                t0 = time.monotonic()
                try:
                    rec_line = rec.sample()
                except Exception as e:          # 서버 일시 오류는 건너뛴다
                    print(f"[gt] 조회 실패: {e}", flush=True)
                    time.sleep(0.5)
                    continue
                f.write(json.dumps(rec_line, ensure_ascii=False) + "\n")
                n += 1
                if n % int(max(a.hz * 5, 1)) == 0:
                    f.flush()
                    print(f"[gt] {n}개 기록, 액터 {len(rec_line['actors'])}개", flush=True)
                time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    print(f"[gt] 종료: {n}개 기록 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
