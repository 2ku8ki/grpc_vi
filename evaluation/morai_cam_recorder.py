"""MORAI 카메라 녹화기 — 채점(evaluation.rule_eval)용, 읽기 전용.

시나리오 실행과 **별도 프로세스**로 띄워 두면, 카메라 화면 + 프레임 시각 + 신호 상태를 저장한다.
나중에 rule_based 를 이 녹화로 다시 돌려(카메라마다) 정답(live_*.json)과 비교한다.
spawn / start / destroy 같은 시뮬레이션을 바꾸는 호출은 하지 않는다 (SaveSensorData, GetTimestamp, 신호 조회만).

    python -m evaluation.morai_cam_recorder --out outputs/eval/rec1 --duration 40
    python -m evaluation.morai_cam_recorder --out rec --stop-file rec.stop      # 그 파일이 생기면 종료

확인한 사실 (2026-12-14, 이 PC 의 MORAI 실측)
  * SaveSensorData 한 번에 Ego 에 붙은 카메라 *전부*(CAMERA_1..5)가 저장된다. 호출당 약 0.16 s → 약 6 fps.
    즉 카메라 한 대만 받아도 속도는 같다 — 그래서 여러 대를 한 번에 녹화한다.
  * PNG 640×480 이 장당 약 560 KB → 녹화 중에는 MORAI 가 쓴 PNG 를 그대로 두고, 끝난 뒤 JPEG(기본 품질 95)로 옮긴다.

출력 (--out)
  frames.jsonl   한 줄 = 한 번의 촬영: {"i", "t" (첫 프레임 기준 s), "t_wall" (PC 시각), "t_server", "files": {"2": "cam2/000000.jpg", ...}}
  signals.json   rule_based signal.provider=log 형식: {"entries": [{"t", "traffic_light_id", "color"}]} (t 는 frames 와 같은 시간축)
  meta.json      {"t0_wall_s": 첫 프레임 PC 시각, "cams", "fps", "n_frames", ...}
프레임 시각은 PC 시각(time.time())으로 잡는다 — 시나리오 실행기(live)의 t0_wall_s 와 같은 시계라 정답 이벤트와 맞출 수 있다.
한 번의 촬영 시각은 SaveSensorData 호출의 시작·끝 중간값.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sdk(grpc_src: str):
    for p in (grpc_src, os.path.join(grpc_src, "api"), os.path.join(grpc_src, "proto")):
        if p not in sys.path:
            sys.path.append(p)


def arm_signal_ids(rule_cfg_path: str | None = None) -> list[str]:
    """rule_based 가 접근로 신호로 쓰는 신호등 ID (지도 기하에서) — 녹화할 신호등 목록."""
    from rule_based.adapters.scenario_context import load_map_geometry
    from rule_based.pipeline import load_config
    cfg = load_config(rule_cfg_path)
    geom, _ = load_map_geometry(cfg.get("map") or {})
    if geom is None:
        return []
    return sorted({tl for a in geom.arms.values() for tl in a.signal_ids})


class SignalPoller(threading.Thread):
    """별도 연결로 신호 상태를 주기적으로 읽는다 (촬영 루프를 늦추지 않게)."""

    def __init__(self, host, port, ids, interval_s=0.2):
        super().__init__(daemon=True)
        from proto.sim_adapter import SimAdapter
        from proto.morai.infrastructure.infrastructure_enum_pb2 import GET_TL_INFO_BY_TL_ID
        from proto.morai.infrastructure.traffic_light_pb2 import GetTrafficLightInfoParam
        self._P, self._T = GetTrafficLightInfoParam, GET_TL_INFO_BY_TL_ID
        self.adapter = SimAdapter()
        self.adapter.connect(host, int(port))
        self.ids, self.interval_s = list(ids), float(interval_s)
        self.rows: list = []           # (t_wall, id, color)
        self.n_errors = 0
        self.stop_evt = threading.Event()

    def read(self, tl):
        r = self.adapter.get_traffic_light_info(self._P(type=self._T, value=tl))
        return None if r is None else int(r.color)

    def run(self):
        while not self.stop_evt.is_set():
            t_next = time.time() + self.interval_s
            for tl in self.ids:
                try:
                    c = self.read(tl)
                except Exception:
                    c = None
                if c is None:
                    self.n_errors += 1
                else:
                    self.rows.append((time.time(), tl, c))
            self.stop_evt.wait(max(0.0, t_next - time.time()))


def record(out: Path, cams: list[int], grpc_src: str, host="127.0.0.1", port=7789, duration_s=None, stop_file=None,
           tmp_dir="C:/Users/Public/morai_rec", fmt="jpg", jpeg_quality=95, signal_ids=None, say=print) -> dict:
    import cv2
    _sdk(grpc_src)
    from proto.sim_adapter import SimAdapter
    from proto.morai.sensor.sensor_data_save_config_pb2 import SensorDataSaveConfig
    if any(ord(ch) > 127 for ch in tmp_dir):
        raise ValueError(f"tmp_dir 에 한글 등 비 ASCII 문자가 있으면 MORAI 가 저장하지 못할 수 있다: {tmp_dir}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_tmp = Path(tmp_dir) / f"rec_{os.getpid()}_{int(time.time())}"
    adapter = SimAdapter()
    adapter.connect(host, int(port))
    if not adapter.is_connected():
        raise RuntimeError(f"MORAI gRPC {host}:{port} 에 연결하지 못했다")
    poller = None
    if signal_ids:
        poller = SignalPoller(host, port, signal_ids)
        poller.start()
    stop_file = Path(stop_file) if stop_file else None
    shots: list = []
    fails = 0
    say(f"[rec] ready cams={cams} tmp={run_tmp}", flush=True)
    t_start = time.time()
    try:
        while True:
            if duration_s is not None and time.time() - t_start >= duration_s:
                break
            if stop_file is not None and stop_file.exists():
                break
            name = f"f{len(shots):06d}"
            a = time.time()
            r = adapter.save_sensor_data(SensorDataSaveConfig(is_custom_file_name=True, custom_file_name=name,
                                                              file_dir=str(run_tmp)))
            b = time.time()
            if r is None or getattr(r, "description", "") not in ("Success", ""):
                fails += 1
                if fails >= 20 and not shots:
                    raise RuntimeError("SaveSensorData 연속 실패 — MORAI 실행/센서 확인")
                continue
            try:
                ts = adapter.get_timestamp().value / 1e6
            except Exception:
                ts = None
            shots.append({"name": name, "t_wall": (a + b) / 2, "t_server": ts})
    except KeyboardInterrupt:
        pass
    finally:
        if poller:
            poller.stop_evt.set()
            poller.join(timeout=2)
        try:
            adapter.disconnect()
        except Exception:
            pass
    rec_s = time.time() - t_start
    say(f"[rec] stop: {len(shots)} shots in {rec_s:.1f}s ({len(shots) / max(rec_s, 1e-6):.1f} fps) — 파일 변환 중", flush=True)
    time.sleep(0.5)                               # MORAI 가 마지막 파일을 다 쓰도록
    t0 = shots[0]["t_wall"] if shots else t_start
    missing = {k: 0 for k in cams}
    with open(out / "frames.jsonl", "w", encoding="utf-8") as fj:
        for i, s in enumerate(shots):
            files = {}
            for k in cams:
                src = run_tmp / f"CAMERA_{k}" / f"{s['name']}_Intensity.png"
                rel = f"cam{k}/{i:06d}.{fmt}"
                ok = False
                if src.exists():
                    if fmt == "png":
                        (out / f"cam{k}").mkdir(exist_ok=True)
                        shutil.move(str(src), str(out / rel))
                        ok = True
                    else:
                        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            (out / f"cam{k}").mkdir(exist_ok=True)
                            okk, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
                            if okk:
                                buf.tofile(str(out / rel))
                                ok = True
                files[str(k)] = rel if ok else None
                missing[k] += int(not ok)
            fj.write(json.dumps({"i": i, "t": round(s["t_wall"] - t0, 4), "t_wall": round(s["t_wall"], 4),
                                 "t_server": s["t_server"], "files": files}) + "\n")
    shutil.rmtree(run_tmp, ignore_errors=True)
    sig_rows = [{"t": round(tw - t0, 4), "traffic_light_id": tl, "color": c} for tw, tl, c in (poller.rows if poller else [])]
    (out / "signals.json").write_text(json.dumps({"source": "morai_cam_recorder", "time_base": "frames.jsonl t",
                                                  "entries": sig_rows}, indent=1), encoding="utf-8")
    dts = np.diff([s["t_wall"] for s in shots]) if len(shots) > 1 else np.array([0.0])
    meta = {"schema": "morai_cam_recording_v1", "t0_wall_s": t0, "cams": cams, "n_frames": len(shots),
            "fps": round(1.0 / float(np.median(dts)), 2) if len(shots) > 1 and np.median(dts) > 0 else None,
            "max_frame_gap_s": round(float(dts.max()), 3), "capture_failures": fails, "missing_files": missing,
            "signals": {"ids": list(signal_ids or []), "n": len(sig_rows), "n_errors": poller.n_errors if poller else None},
            "format": fmt, "recorded_s": round(rec_s, 2)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"[rec] wrote {out} fps={meta['fps']} missing={missing} signals={len(sig_rows)}", flush=True)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(prog="morai_cam_recorder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cams", default="2,3,4,5")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--stop-file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7789)
    ap.add_argument("--grpc-src", help="MORAI gRPC SDK src (기본: intersection_config live.grpc_src)")
    ap.add_argument("--rule-config", help="신호등 목록을 읽을 rule_based 설정 (기본 rule_based.yaml)")
    ap.add_argument("--no-signals", action="store_true")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg")
    ap.add_argument("--tmp-dir", default="C:/Users/Public/morai_rec")
    a = ap.parse_args(argv)
    if a.duration is None and not a.stop_file:
        print("[rec] --duration 도 --stop-file 도 없으면 Ctrl+C 로 끝낸다", flush=True)
    grpc_src = a.grpc_src
    if not grpc_src:
        from rule_based.adapters.scenario_context import load_scenario_config
        grpc_src = load_scenario_config(None)["live"]["grpc_src"]
    ids = [] if a.no_signals else arm_signal_ids(a.rule_config)
    record(Path(a.out), [int(x) for x in a.cams.split(",")], grpc_src, a.host, a.port, a.duration, a.stop_file,
           a.tmp_dir, a.format, signal_ids=ids)


if __name__ == "__main__":
    main()
