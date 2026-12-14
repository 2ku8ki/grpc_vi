"""통합 파이프라인: Frame → YOLO → ByteTrack → Homography → Rule Engine → Violation Events → JSON + 주석 영상.

`RuleBasedPipeline.process(frame)` 가 한 프레임을 처리한다 (영상 입출력과 분리 — 테스트/다른 FrameSource 에서 재사용).
`run(source, out_dir)` 는 FrameSource 를 끝까지 돌리고 결과 파일을 쓴다.

출력 (<output.dir>/<영상 이름>/)
  tracking.mp4    Tracking 결과 영상 (박스, ID, 궤적, 속도)
  violations.mp4  위반 탐지 결과 영상 (+ 정지선/횡단보도, 신호, 위반 표시)
  events.json     위반 이벤트
  tracks.jsonl    프레임별 검출 + 객체 추적 정보 (--detections 로 다시 재생 가능)
  summary.json    설정, 보정/지도/신호 상태, 규칙 진단, 트랙 요약, 경고
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .adapters.morai_signal_provider import (MoraiSignalProvider, NoSignalProvider, SignalLogProvider,
                                             SignalProvider)
from .adapters.scenario_context import load_map_geometry, load_scenario_config, resolve
from .calibration.homography import HomographyCalibration
from .calibration.map_geometry import MapGeometry
from .detection.yolo_detector import BaseDetector, Detection
from .rules.base_rule import RuleEnvironment
from .rules.rule_engine import RuleEngine
from .sources.frame_source import Frame, FrameSource
from .tracking.track_manager import TrackManager
from .tracking.tracker import ByteTracker

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "rule_based.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


@dataclass
class FrameResult:
    frame: Frame
    detections: list
    tracks: list
    removed: list
    new_events: list = field(default_factory=list)


def build_signal_provider(cfg: dict, map_geom: MapGeometry | None, source_is_live: bool,
                          scenario_cfg: dict | None = None) -> tuple[SignalProvider, list[str]]:
    sc = cfg.get("signal") or {}
    kind = sc.get("provider", "none")
    arm_signals = {a.name: list(a.signal_ids) for a in map_geom.arms.values()} if map_geom else {}
    bits = (scenario_cfg or {}).get("signal_colors")
    max_age = float(sc.get("max_age_s", 1.0))
    if kind == "none":
        return NoSignalProvider(arm_signals, bits, max_age), [
            "신호 provider 없음(signal.provider: none) — 신호위반·우회전 위반은 판단하지 않는다"]
    if not arm_signals:
        return NoSignalProvider({}, bits, max_age), ["지도 기하가 없어 접근로별 신호등을 알 수 없다 — 신호 규칙 비활성화"]
    if kind == "log":
        if not sc.get("log_path"):
            raise ValueError("signal.provider=log 인데 signal.log_path 가 없다")
        return SignalLogProvider(resolve(sc["log_path"]), arm_signals, bits, max_age), []
    if kind == "morai":
        mc = sc.get("morai") or {}
        if not source_is_live and not mc.get("allow_with_file_source", False):
            raise ValueError("signal.provider=morai 는 실시간 영상 소스에서만 쓸 수 있다 (파일 영상과 신호 시각이 맞지 않음). "
                             "녹화 영상이면 신호 로그(provider=log)를 쓸 것")
        p = MoraiSignalProvider.from_scenario_config(
            scenario_cfg, arm_signals, max_age_s=max_age, poll_interval_s=float(mc.get("poll_interval_s", 0.2)),
            record_path=resolve(mc.get("record_path")) if mc.get("record_path") else None)
        return p, []
    raise ValueError(f"알 수 없는 signal.provider: {kind}")


class RuleBasedPipeline:
    def __init__(self, cfg: dict, detector: BaseDetector | None, fps: float,
                 calibration: HomographyCalibration | None = None, map_geom: MapGeometry | None = None,
                 signals: SignalProvider | None = None, warnings: list | None = None):
        self.cfg = cfg
        self.detector = detector
        self.fps = float(fps)
        self.calibration = calibration
        self.map = map_geom
        self.signals = signals or NoSignalProvider({})
        self.tracker = ByteTracker.from_config(cfg.get("tracker") or {}, self.fps)
        self.track_manager = TrackManager(calibration, **(cfg.get("track_manager") or {}))
        env = RuleEnvironment(map_geom, self.signals, calibration is not None,
                              None if map_geom is None else map_geom.speed_limit_kph)
        self.engine = RuleEngine(cfg.get("rules") or {}, cfg.get("stop_line") or {}, env)
        self.warnings = list(warnings or []) + self.engine.warnings
        self.n_frames = 0
        self._last_frame: Frame | None = None

    @property
    def events(self) -> list[dict]:
        return self.engine.events.events

    def process(self, frame: Frame, detections: list[Detection] | None = None) -> FrameResult:
        dets = detections if detections is not None else self.detector.detect(frame.image, frame.index)
        stracks = self.tracker.update(dets)
        active, removed_ids = self.track_manager.update(stracks, frame.index, frame.timestamp,
                                                        self.tracker.removed_ids)
        removed = [self.track_manager.finished[i] for i in removed_ids]
        self.signals.poll(frame.timestamp)
        if self.engine.env.image_size is None and frame.image is not None:
            self.engine.env.image_size = (int(frame.image.shape[1]), int(frame.image.shape[0]))
        new = self.engine.update(frame.index, frame.timestamp, active, removed)
        self.n_frames += 1
        self._last_frame = frame
        return FrameResult(frame, dets, active, removed, new)

    def finish(self) -> list[dict]:
        """영상 끝: 남은 트랙을 종료 처리해 기동 미확정 통과 등을 마무리한다."""
        if self._last_frame is None:
            return []
        rest = list(self.track_manager.tracks.values())
        for tr in rest:
            tr.state = "removed"
            self.track_manager.finished[tr.track_id] = tr
        self.track_manager.tracks.clear()
        new = self.engine.update(self._last_frame.index, self._last_frame.timestamp, [], rest)
        self.engine.events.finalize()
        self.signals.close()
        return new

    # ------------------------------------------------------------------ summaries
    def track_summaries(self) -> list[dict]:
        out = []
        for tr in sorted(self.track_manager.all_tracks(), key=lambda t: t.track_id):
            sp = []
            if tr.samples:
                sp = [s.world for s in tr.samples if s.world is not None]
            out.append({"track_id": tr.track_id, "class_name": tr.class_name, "first_seen_s": round(tr.first_seen, 4),
                        "last_seen_s": round(tr.last_seen, 4), "n_samples_kept": len(tr.samples),
                        "distance_m": round(tr.distance_m, 3) if self.calibration else None,
                        "distance_px": round(tr.distance_px, 1),
                        "start_world": None if not sp else [round(float(v), 3) for v in sp[0]],
                        "end_world": None if not sp else [round(float(v), 3) for v in sp[-1]],
                        "violations": tr.violations})
        return out

    def summary(self) -> dict:
        ev = self.events
        counts: dict = {}
        for e in ev:
            counts[e["violation_type"]] = counts.get(e["violation_type"], 0) + 1
        return {
            "frames": self.n_frames, "fps": self.fps,
            "detector": self.detector.describe() if self.detector else None,
            "calibration": self.calibration.report() if self.calibration else None,
            "map": self.map.describe() if self.map else None,
            "signals": self.signals.describe(),
            "rules": self.engine.describe(),
            "violation_counts": counts,
            "n_tracks": {c: sum(1 for t in self.track_manager.all_tracks() if t.class_name == c)
                         for c in ("vehicle", "pedestrian")},
            "warnings": self.warnings + list(getattr(self.signals, "warnings", [])),
        }


def build_pipeline(cfg: dict, detector: BaseDetector, fps: float, source_is_live: bool = False) -> RuleBasedPipeline:
    warns: list[str] = []
    ccfg = dict(cfg.get("calibration") or {})
    if ccfg.get("points_file"):
        ccfg["points_file"] = str(resolve(ccfg["points_file"]))
    cal, w = HomographyCalibration.from_config(ccfg)
    warns += w
    limit_override = ((cfg.get("rules") or {}).get("speeding") or {}).get("limit_kph")
    map_geom, w = load_map_geometry(cfg.get("map") or {}, limit_override)
    warns += w
    scfg = load_scenario_config((cfg.get("map") or {}).get("scenario_config"))
    signals, w = build_signal_provider(cfg, map_geom, source_is_live, scfg)
    warns += w
    return RuleBasedPipeline(cfg, detector, fps, cal, map_geom, signals, warns)


def run(pipe: RuleBasedPipeline, source: FrameSource, out_dir: Path, run_meta: dict | None = None,
        progress_every: int = 100) -> dict:
    import cv2
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oc = pipe.cfg.get("output") or {}
    viz = None
    writers = {}
    want = {"tracking": oc.get("tracking_video", True), "violations": oc.get("violation_video", True),
            "raw": oc.get("raw_video", False)}
    show = bool(oc.get("show_window"))
    if any(want.values()) or show:
        from .visualization import Visualizer
        viz = Visualizer(pipe.calibration, pipe.map, oc.get("trajectory_draw_len", 60))
        fourcc = cv2.VideoWriter_fourcc(*oc.get("codec", "mp4v"))
        for k, on in want.items():
            if on:
                writers[k] = cv2.VideoWriter(str(out_dir / f"{k}.mp4"), fourcc, source.fps, source.size)
                if not writers[k].isOpened():
                    raise RuntimeError(f"영상 저장 실패 (codec={oc.get('codec')}): {out_dir / f'{k}.mp4'}")
    for w in pipe.warnings:
        print("[rule_based] WARN:", w, flush=True)
    short_warn = ["NO CALIBRATION: detection+tracking only"] if pipe.calibration is None else []
    traj_len = int(oc.get("trajectory_json_len", 0))
    t0 = time.monotonic()
    with open(out_dir / "tracks.jsonl", "w", encoding="utf-8") as fj:
        for frame in source:
            r = pipe.process(frame)
            fj.write(json.dumps({"frame_index": frame.index, "timestamp": round(frame.timestamp, 4),
                                 "detections": [d.to_dict() for d in r.detections],
                                 "tracks": [t.to_dict(traj_len) for t in r.tracks],
                                 "removed_track_ids": [t.track_id for t in r.removed]},
                                ensure_ascii=False, default=_json_default) + "\n")
            if oc.get("print_detections"):
                by = {}
                for d in r.detections:
                    by.setdefault(d.class_name, []).append(f"{d.source_class}:{d.score:.2f}")
                print(f"[det] frame {frame.index} t={frame.timestamp:.2f}s "
                      + (" | ".join(f"{k} {len(v)} ({', '.join(v)})" for k, v in sorted(by.items())) or "none")
                      + f" | tracks={[t.track_id for t in r.tracks]}", flush=True)
            for e in r.new_events:
                print(f"[rule_based] VIOLATION {e['violation_type']} track #{e['track_id']} "
                      f"t={e['timestamp_s']:.2f}s — {e['evidence'].get('reason', '')}", flush=True)
            if frame.image is not None:
                if "raw" in writers:
                    writers["raw"].write(frame.image)
                if "tracking" in writers:
                    writers["tracking"].write(viz.tracking_frame(frame.image, r.tracks, frame))
                if "violations" in writers:
                    writers["violations"].write(viz.violation_frame(frame.image, r.tracks, frame, pipe.signals,
                                                                    pipe.events, short_warn))
            if show and frame.image is not None:
                cv2.imshow("rule_based (YOLO)", viz.detection_frame(frame.image, r.detections, r.tracks, frame))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("[rule_based] 창에서 종료 요청 (q/ESC)", flush=True)
                    break
            if progress_every and frame.index and frame.index % progress_every == 0:
                print(f"[rule_based] frame {frame.index} ({frame.index / max(time.monotonic() - t0, 1e-6):.1f} fps)",
                      flush=True)
    pipe.finish()
    for w in writers.values():
        w.release()
    if show:
        cv2.destroyAllWindows()
    summary = pipe.summary()
    summary["run"] = {**(run_meta or {}), "source": source.describe(), "elapsed_s": round(time.monotonic() - t0, 2),
                      "outputs": sorted({p.name for p in out_dir.iterdir()} | {"events.json", "summary.json"})}
    summary["tracks"] = pipe.track_summaries()
    summary["config"] = copy.deepcopy(pipe.cfg)
    (out_dir / "events.json").write_text(json.dumps(
        {"schema": "rule_based_events_v1", "source": summary["run"]["source"], "events": pipe.events,
         "violation_counts": summary["violation_counts"], "rules": summary["rules"]["active"],
         "disabled_rules": summary["rules"]["disabled"]},
        ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
                                          encoding="utf-8")
    return summary

