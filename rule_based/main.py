"""CCTV 영상 기반 객체 검출·추적·교통위반 탐지 CLI.

  python -m rule_based.main --source input.mp4 --config rule_based/config/rule_based.yaml
  python -m rule_based.main --source input.mp4 --weights path/to/best.pt
  python -m rule_based.main --source input.mp4 --detections outputs/rule_based/input/tracks.jsonl   # 저장된 검출 재생
  python -m rule_based.main --source input.mp4 --signal-log signal_log.json                          # 신호 로그 사용
  python -m rule_based.main --source morai-grpc --weights yolo26s.pt --print-detections --no-video   # MORAI 카메라(gRPC) + 사전학습 YOLO
  python -m rule_based.main --source morai:9095 --save-raw                                             # MORAI 카메라 센서(UDP) 실시간 입력
  python -m rule_based.main --source morai:9095 --snapshot outputs/rule_based/calib_frame.png         # 보정용 화면 1장 저장
  python -m rule_based.main --source rec:outputs/eval/ep1/rec:4 --signal-log outputs/eval/ep1/rec/signals.json  # 녹화 재생
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters.scenario_context import load_scenario_config, resolve
from .pipeline import DEFAULT_CONFIG, build_pipeline, load_config, run


def build_parser():
    ap = argparse.ArgumentParser(prog="rule_based", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="동영상 파일 / 카메라 장치 번호 / 스트림 URL / morai[:UDP포트] (기본: source.path)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--weights", help="학습된 YOLO 가중치 (.pt) — detector.weights 덮어씀")
    ap.add_argument("--device", help="cuda:0 / cpu / auto — detector.device 덮어씀")
    ap.add_argument("--conf", type=float, help="detector.conf 덮어씀")
    ap.add_argument("--detections", help="YOLO 대신 검출 결과 JSON/JSONL 재생 (tracks.jsonl 그대로 사용 가능)")
    ap.add_argument("--signal-log", help="신호 관측 로그 → signal.provider=log")
    ap.add_argument("--out", help="출력 폴더 (기본: output.dir/<영상 이름>)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--no-video", action="store_true", help="결과 영상 저장 안 함 (JSON 만)")
    ap.add_argument("--save-raw", action="store_true", help="받은 원본 영상도 raw.mp4 로 저장")
    ap.add_argument("--print-detections", action="store_true", help="프레임마다 검출 결과를 콘솔에 출력")
    ap.add_argument("--show", action="store_true", help="YOLO 검출·추적 결과를 실시간 창으로 보기 (q/ESC 종료)")
    ap.add_argument("--snapshot", help="입력에서 프레임 1장을 PNG 로 저장하고 종료 (카메라 보정 점 찍기용)")
    ap.add_argument("--aimdrive-root", help="AIMDrive AIM2026 폴더 (MORAI 카메라 UDP 수신기) — morai_camera.aimdrive_root 덮어씀")
    return ap


def open_source(src, cfg: dict, a):
    """--source 문자열 → FrameSource. 'morai' / 'morai:<포트>' 는 MORAI 카메라 센서 UDP."""
    s = str(src)
    if s.startswith("rec:"):                       # rec:<녹화 폴더>:<카메라 번호> (evaluation.morai_cam_recorder 녹화)
        from .sources.recorded_source import RecordedFrameSource
        path, _, cam = s[4:].rpartition(":")
        return RecordedFrameSource(path, int(cam), max_frames=a.max_frames)
    if s == "morai-grpc":
        from .sources.morai_grpc_snapshot_source import MoraiSnapshotSource, resolve_grpc_src
        g = dict(cfg.get("morai_grpc") or {})
        scfg = load_scenario_config((cfg.get("map") or {}).get("scenario_config"))
        return MoraiSnapshotSource(resolve_grpc_src(g.get("grpc_src"), scfg), g.get("host", "127.0.0.1"),
                                   int(g.get("port", 7789)), g.get("save_dir", "C:/Users/Public/morai_rule_based"),
                                   g.get("camera_dir", "CAMERA_1"), max_frames=a.max_frames,
                                   keep_files=bool(g.get("keep_files", False)))
    if s == "morai" or s.startswith("morai:"):
        from .sources.morai_camera_source import MoraiCameraSource
        mc = dict(cfg.get("morai_camera") or {})
        port = int(s.split(":", 1)[1]) if ":" in s else mc.get("port")
        return MoraiCameraSource(
            port, bind=mc.get("bind", "127.0.0.1"), aimdrive_root=a.aimdrive_root or mc.get("aimdrive_root"),
            scenario_cfg=load_scenario_config((cfg.get("map") or {}).get("scenario_config")), fps=mc.get("fps"),
            first_frame_timeout_s=float(mc.get("first_frame_timeout_s", 5.0)),
            idle_timeout_s=float(mc.get("idle_timeout_s", 5.0)), max_frames=a.max_frames)
    from .sources.video_source import VideoSource
    sc = cfg.get("source") or {}
    return VideoSource(src, sc.get("fps_override"), float(sc.get("time_offset_s", 0.0)), a.max_frames)


def save_snapshot(source, path: Path) -> int:
    import cv2
    try:
        frame = next(iter(source), None)
    finally:
        source.close()
    if frame is None:
        print("저장할 프레임이 없다", file=sys.stderr)
        return 2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", frame.image)   # 한글 경로에서도 저장되도록 imwrite 대신 사용
    if not ok:
        print(f"이미지 인코딩 실패: {path}", file=sys.stderr)
        return 2
    path.write_bytes(buf.tobytes())
    h, w = frame.image.shape[:2]
    print(f"[rule_based] snapshot {w}x{h} t={frame.timestamp:.3f}s -> {path}")
    return 0


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)

    src = a.source or (cfg.get("source") or {}).get("path")
    if src is None:
        print("입력 영상이 없다: --source 를 지정할 것", file=sys.stderr)
        return 2
    det_cfg = cfg.setdefault("detector", {})
    if a.weights:
        det_cfg["weights"] = a.weights
    if a.device:
        det_cfg["device"] = a.device
    if a.conf is not None:
        det_cfg["conf"] = a.conf
    if a.signal_log:
        cfg.setdefault("signal", {}).update(provider="log", log_path=a.signal_log)
    if a.no_video:
        cfg.setdefault("output", {}).update(tracking_video=False, violation_video=False, raw_video=False)
    if a.save_raw:
        cfg.setdefault("output", {})["raw_video"] = True
    if a.show:
        cfg.setdefault("output", {})["show_window"] = True
    if a.print_detections:
        cfg.setdefault("output", {})["print_detections"] = True

    from .detection.yolo_detector import DetectorUnavailable, ReplayDetector, YoloDetector
    try:
        source = open_source(src, cfg, a)
    except (TimeoutError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"입력을 열 수 없다: {exc}", file=sys.stderr)
        return 2
    if a.snapshot:
        return save_snapshot(source, Path(a.snapshot))
    try:
        if a.detections:
            detector = ReplayDetector.from_file(a.detections)
        else:
            w = det_cfg.get("weights")
            if w and not Path(w).parent.parts and not resolve(w).is_file():
                w = f"models/{w}"                      # 공식 사전학습 이름만 준 경우 models/ 아래로 받는다
            detector = YoloDetector(resolve(w) if w else None, det_cfg.get("class_map") or {},
                                    det_cfg.get("conf", 0.1), det_cfg.get("iou", 0.7), det_cfg.get("imgsz", 640),
                                    det_cfg.get("device", "auto"), det_cfg.get("half", "auto"),
                                    det_cfg.get("max_det", 300))
    except DetectorUnavailable as exc:
        print(f"검출기를 만들 수 없다: {exc}", file=sys.stderr)
        source.close()
        return 2

    pipe = build_pipeline(cfg, detector, source.fps, source_is_live=source.is_live)
    stem = (Path(str(src)).stem if getattr(source, "is_file", False)
            else "live_" + "".join(ch if ch.isalnum() else "_" for ch in str(src)))
    out_dir = Path(a.out) if a.out else resolve((cfg.get("output") or {}).get("dir", "outputs/rule_based")) / stem
    print(f"[rule_based] source={src} fps={source.fps:.2f} size={source.size} detector={detector.describe()['type']} "
          f"calibrated={pipe.calibration is not None} map={pipe.map.source if pipe.map else None} "
          f"signal={type(pipe.signals).__name__} rules={[r.name for r in pipe.engine.rules]}", flush=True)
    try:
        summary = run(pipe, source, out_dir, {"config_path": str(a.config), "argv": list(argv or sys.argv[1:])})
    finally:
        source.close()
    print(f"[rule_based] frames={summary['frames']} tracks={summary['n_tracks']} "
          f"violations={summary['violation_counts'] or 'none'}")
    print(f"[rule_based] wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
