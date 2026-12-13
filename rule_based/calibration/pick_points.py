"""카메라 보정 점 찍기 도구.

화면(스냅샷 또는 MORAI 카메라 1장)에서 지면 위 점을 클릭하면 픽셀 좌표가 points 파일에 저장된다.
각 점의 지도 좌표(MGeo ENU x, y m)는 파일을 열어 world 에 실제 값을 넣는다 (이 도구는 지도 좌표를 만들지 않는다).
지도 좌표가 4개 이상 채워지면 다시 열었을 때 Homography 를 맞춰 점별 오차와 5 m 격자를 화면에 그려 검증한다.

    python -m rule_based.calibration.pick_points --source morai-grpc     # MORAI 카메라 1장 받아서 찍기
    python -m rule_based.calibration.pick_points --image snap.png        # 저장된 이미지에서 찍기
    python -m rule_based.calibration.pick_points --check                 # 창 없이 보정 결과만 출력

조작: 왼쪽 클릭 = 점 추가 / 오른쪽 클릭 = 가까운 점 삭제 / z = 마지막 점 취소 / g = 격자 켜기·끄기
      s = 저장 / q = 저장하고 종료 / ESC = 저장 안 하고 종료
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..adapters.scenario_context import resolve
from .homography import CalibrationError, HomographyCalibration
from .points_file import PointsFile

WIN = "pick_points (L:add R:del z:undo g:grid s:save q:save+quit ESC:quit)"


def read_image(path: Path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)   # 한글 경로 대응
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없다: {path}")
    return img


def write_image(path: Path, img) -> None:
    import cv2
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"이미지 인코딩 실패: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def grab_frame(src: str, cfg: dict):
    from ..main import open_source
    source = open_source(src, cfg, SimpleNamespace(max_frames=1, aimdrive_root=None))
    try:
        frame = next(iter(source), None)
    finally:
        source.close()
    if frame is None or frame.image is None:
        raise RuntimeError(f"입력에서 프레임을 받지 못했다: {src}")
    return frame.image


def try_fit(pts: PointsFile, ccfg: dict) -> tuple[HomographyCalibration | None, str]:
    ip, wp, _ = pts.pairs()
    if len(ip) < 4:
        return None, f"지도 좌표 있는 점 {len(ip)}/4 (권장 6+)"
    try:
        cal = HomographyCalibration.fit(ip, wp, float(ccfg.get("max_rmse_m", 0.5)),
                                        float(ccfg.get("max_point_error_m", 1.0)))
    except CalibrationError as e:
        return None, f"보정 실패: {e}"
    return cal, f"보정 OK  RMSE {cal.rmse_m:.3f} m  최대 {cal.errors_m.max():.3f} m  ({len(ip)}점)"


def report(pts: PointsFile, ccfg: dict) -> str:
    cal, msg = try_fit(pts, ccfg)
    lines = [f"점 {len(pts.points)}개 (지도 좌표 있음 {len(pts.pairs()[0])}개)"]
    errs = dict(zip(pts.pairs()[2], cal.errors_m)) if cal else {}
    for q in pts.points:
        w = "world=null" if q.world is None else f"world=({q.world[0]:.3f}, {q.world[1]:.3f})"
        e = f"  오차 {errs[q.name]:.3f} m" if q.name in errs else ""
        lines.append(f"  {q.name:>4}: image=({q.image[0]:.1f}, {q.image[1]:.1f})  {w}{e}  {q.note}")
    lines.append(msg)
    return "\n".join(lines)


def draw(img, pts: PointsFile, cal: HomographyCalibration | None, status: str, grid: bool, mouse=None):
    import cv2
    out = img.copy()
    if cal is not None and grid:
        _draw_grid(out, cal)
    names_done = pts.pairs()[2]
    errs = dict(zip(names_done, cal.errors_px)) if cal else {}
    for q in pts.points:
        u, v = int(round(q.image[0])), int(round(q.image[1]))
        color = (0, 220, 0) if q.world is not None else (0, 200, 255)   # 초록 = 지도 좌표 있음, 주황 = 아직 없음
        cv2.circle(out, (u, v), 4, color, -1, cv2.LINE_AA)
        cv2.circle(out, (u, v), 7, (0, 0, 0), 1, cv2.LINE_AA)
        label = q.name + (f" {errs[q.name]:.1f}px" if q.name in errs else "")
        cv2.putText(out, label, (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    if cal is not None:   # 지도 좌표 → 화면 재투영 (빨간 x). 클릭한 점과 겹칠수록 좋다
        for p in cal.world_to_image(cal.world_points):
            if np.isfinite(p).all():
                c = tuple(int(round(t)) for t in p)
                cv2.drawMarker(out, c, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA)
    bar = status + (f"   mouse ({mouse[0]}, {mouse[1]})" if mouse else "")
    cv2.rectangle(out, (0, out.shape[0] - 22), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    cv2.putText(out, bar, (6, out.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_grid(img, cal: HomographyCalibration, step_m: float = 5.0, pad_m: float = 20.0):
    """대응점 주변 지면에 step_m 간격 격자 (보정이 맞으면 차선·정지선과 평행하게 보인다)."""
    import cv2
    lo = np.floor((cal.world_points.min(axis=0) - pad_m) / step_m) * step_m
    hi = np.ceil((cal.world_points.max(axis=0) + pad_m) / step_m) * step_m
    for axis in (0, 1):
        for c in np.arange(lo[axis], hi[axis] + 1e-6, step_m):
            t = np.linspace(lo[1 - axis], hi[1 - axis], 60)
            w = np.c_[np.full_like(t, c), t] if axis == 0 else np.c_[t, np.full_like(t, c)]
            px = cal.world_to_image(w)
            ok = np.isfinite(px).all(axis=1) & (np.abs(px) < 1e5).all(axis=1)
            seg = px[ok]
            if len(seg) > 1:
                cv2.polylines(img, [np.round(seg).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)


def interactive(img, pts: PointsFile, out_path: Path, ccfg: dict) -> int:
    import cv2
    state = {"dirty": False, "mouse": None, "grid": True}

    def on_mouse(ev, x, y, flags, _):
        state["mouse"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            q = pts.add(x, y)
            state["dirty"] = True
            print(f"[pick] {q.name} = ({x}, {y})", flush=True)
        elif ev == cv2.EVENT_RBUTTONDOWN:
            i = pts.nearest(x, y)
            if i is not None:
                print(f"[pick] {pts.points.pop(i).name} 삭제", flush=True)
                state["dirty"] = True

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, img.shape[1], img.shape[0])
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        cal, msg = try_fit(pts, ccfg)
        status = f"{len(pts.points)} pts{' *' if state['dirty'] else ''} | " + _ascii(msg)
        cv2.imshow(WIN, draw(img, pts, cal, status, state["grid"], state["mouse"]))
        k = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            k = 27
        if k == ord("z") and pts.points:
            print(f"[pick] {pts.points.pop().name} 취소", flush=True)
            state["dirty"] = True
        elif k == ord("g"):
            state["grid"] = not state["grid"]
        elif k in (ord("s"), ord("q")):
            pts.save(out_path)
            state["dirty"] = False
            print(f"[pick] 저장: {out_path}", flush=True)
            if k == ord("q"):
                break
        elif k == 27:
            if state["dirty"]:
                print("[pick] 저장하지 않고 종료", flush=True)
            break
    cv2.destroyAllWindows()
    print(report(pts, ccfg))
    return 0


def _ascii(s: str) -> str:
    """OpenCV putText 는 한글을 못 그린다 — 상태 줄은 영문 요약으로."""
    if s.startswith("보정 OK"):
        return s.replace("보정 OK", "calib OK").replace("최대", "max").replace("점)", "pts)")
    if s.startswith("보정 실패"):
        return "calib FAILED (see console)"
    return s.replace("지도 좌표 있는 점", "points with world").replace("권장", "rec.")


def main(argv=None) -> int:
    from ..pipeline import load_config
    ap = argparse.ArgumentParser(prog="rule_based.calibration.pick_points", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="rule_based.yaml (기본: rule_based/config/rule_based.yaml)")
    ap.add_argument("--points", help="보정 점 파일 (기본: calibration.points_file)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--image", help="점을 찍을 이미지 (기본: 보정 점 파일 옆 .png 가 있으면 그것)")
    g.add_argument("--source", help="이 입력에서 1장 받아서 찍기 (morai-grpc / morai:<포트> / 동영상 / 카메라 번호)")
    ap.add_argument("--check", action="store_true", help="창 없이 보정 결과만 출력")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    ccfg = cfg.get("calibration") or {}
    out_path = resolve(a.points or ccfg.get("points_file") or "rule_based/config/calibration_points.yaml")
    pts = PointsFile.load(out_path)
    if a.check:
        print(report(pts, ccfg))
        return 0 if try_fit(pts, ccfg)[0] is not None else 1

    img_path = out_path.with_suffix(".png")
    if a.source:
        img = grab_frame(a.source, cfg)
        if img_path.exists() and pts.points:
            print(f"[pick] 기존 화면 {img_path} 을 새 화면으로 바꾼다 — 카메라가 움직였다면 점을 다시 찍을 것", flush=True)
        write_image(img_path, img)
    elif a.image:
        img = read_image(Path(a.image))
        write_image(img_path, img)
    elif img_path.exists():
        img = read_image(img_path)
    else:
        print("찍을 화면이 없다: --source morai-grpc 또는 --image <파일> 을 줄 것", file=sys.stderr)
        return 2
    h, w = img.shape[:2]
    if pts.image_size and list(pts.image_size) != [w, h]:
        print(f"[pick] 경고: 저장된 점은 {pts.image_size} 화면 기준인데 지금 화면은 {[w, h]}", flush=True)
    pts.image_size = [w, h]
    print(f"[pick] 화면 {w}x{h} (사본: {img_path}), 점 파일: {out_path}", flush=True)
    return interactive(img, pts, out_path, ccfg)


if __name__ == "__main__":
    sys.exit(main())
