"""결과 영상 그리기 (OpenCV).

tracking 영상 : 박스, Tracking ID, 클래스, 궤적, 속도
violation 영상: 위 + 정지선/횡단보도/교차로 영역(보정이 있을 때 지도→영상 투영), 접근로별 실제 신호 상태,
               위반 차량/보행자 강조, 최근 위반 이벤트 목록
"""
from __future__ import annotations

import numpy as np

CLASS_COLOR = {"vehicle": (255, 160, 40), "pedestrian": (60, 220, 60)}   # BGR
VIOLATION_COLOR = (0, 0, 255)
PHASE_COLOR = {"red": (0, 0, 255), "green": (0, 200, 0), "unknown": (160, 160, 160)}
VIOLATION_LABEL = {"red_light": "RED LIGHT", "speeding": "SPEEDING", "jaywalking": "JAYWALKING",
                   "right_turn_red_no_stop": "RIGHT TURN (NO STOP)"}


class Visualizer:
    def __init__(self, calibration=None, map_geom=None, trajectory_len: int = 60, event_hold_s: float = 5.0):
        import cv2
        self.cv2 = cv2
        self.cal = calibration
        self.map = map_geom
        self.trajectory_len = int(trajectory_len)
        self.event_hold_s = float(event_hold_s)
        self._overlay = None

    # ------------------------------------------------------------------ primitives
    def _text(self, img, text, org, color=(255, 255, 255), scale=0.5, bg=(0, 0, 0)):
        cv2 = self.cv2
        (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = int(org[0]), int(org[1])
        cv2.rectangle(img, (x, y - h - b), (x + w + 2, y + b), bg, -1)
        cv2.putText(img, text, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _poly(self, img, world_pts, color, closed=True, thickness=2):
        px = self.cal.world_to_image(np.asarray(world_pts, float)[:, :2])
        if not np.isfinite(px).all():
            return
        self.cv2.polylines(img, [np.round(px).astype(np.int32)], closed, color, thickness, self.cv2.LINE_AA)

    def _map_overlay(self, img):
        if self.cal is None or self.map is None:
            return
        if self.map.junction_polygon is not None:
            self._poly(img, self.map.junction_polygon, (200, 200, 0), True, 1)
        for polys in self.map.crosswalks.values():
            for q in polys:
                self._poly(img, q, (255, 255, 255), True, 1)
        for a in self.map.arms.values():
            self._poly(img, a.stop_line, (0, 255, 255), False, 3)
            px = self.cal.world_to_image(a.mid[None])[0]
            if np.isfinite(px).all():
                self._text(img, f"stop {a.name}", px + [4, -4], (0, 255, 255), 0.4)

    # ------------------------------------------------------------------ frames
    def draw_tracks(self, img, tracks, violated: set | None = None):
        cv2 = self.cv2
        violated = violated or set()
        for tr in tracks:
            s = tr.last
            bad = tr.track_id in violated
            color = VIOLATION_COLOR if bad else CLASS_COLOR.get(tr.class_name, (200, 200, 200))
            x1, y1, x2, y2 = np.round(s.bbox).astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if bad else 2)
            pts = np.array([q.ground_px for q in list(tr.samples)[-self.trajectory_len:]], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(s.ground_px).astype(int)), 3, color, -1)
            label = f"#{tr.track_id} {tr.class_name[:3]}"
            if tr.speed_kph is not None:
                label += f" {tr.speed_kph:.1f}km/h"
            elif tr.speed_px_s is not None:
                label += f" {tr.speed_px_s:.0f}px/s"
            self._text(img, label, (x1, y1 - 4), (255, 255, 255), 0.45, color)
            if bad:
                self._text(img, ",".join(VIOLATION_LABEL.get(v, v) for v in tr.violations), (x1, y2 + 16),
                           (255, 255, 255), 0.45, VIOLATION_COLOR)
        return img

    def tracking_frame(self, img, tracks, frame):
        out = img.copy()
        self.draw_tracks(out, tracks)
        self._text(out, f"frame {frame.index}  t={frame.timestamp:.2f}s  tracks={len(tracks)}", (8, 20))
        return out

    def detection_frame(self, img, detections, tracks, frame):
        """YOLO 원본 검출(얇은 박스 + 모델 클래스:점수) 위에 추적 결과(ID·궤적)를 겹쳐 그린다 (실시간 창용)."""
        cv2 = self.cv2
        out = img.copy()
        for d in detections:
            color = CLASS_COLOR.get(d.class_name, (200, 200, 200))
            x1, y1, x2, y2 = np.round(d.bbox).astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
            self._text(out, f"{d.source_class} {d.score:.2f}", (x1, y2 + 14), (0, 0, 0), 0.4, color)
        self.draw_tracks(out, tracks)
        self._text(out, f"frame {frame.index}  t={frame.timestamp:.2f}s  det={len(detections)}  "
                        f"tracks={len(tracks)}   [q/ESC: quit]", (8, 20))
        return out

    def violation_frame(self, img, tracks, frame, signals=None, events=(), warnings=()):
        out = img.copy()
        self._map_overlay(out)
        violated = {tr.track_id for tr in tracks if tr.violations}
        self.draw_tracks(out, tracks, violated)
        y = 20
        self._text(out, f"frame {frame.index}  t={frame.timestamp:.2f}s", (8, y))
        if self.map is not None:
            for a in self.map.arms.values():
                y += 20
                st = signals.state(a.name, frame.timestamp) if signals is not None else None
                if st is None:
                    self._text(out, f"signal {a.name}: unknown", (8, y), PHASE_COLOR["unknown"])
                else:
                    ph = st.phase("straight", signals.bits)
                    self._text(out, f"signal {a.name}: {ph} (S) / {st.phase('left', signals.bits)} (L) raw={st.raw_color}",
                               (8, y), PHASE_COLOR[ph])
        for w in warnings:
            y += 20
            self._text(out, w, (8, y), (0, 200, 255), 0.45)
        recent = [e for e in events if frame.timestamp - e["timestamp_s"] <= self.event_hold_s]
        h = out.shape[0]
        for i, e in enumerate(reversed(recent[-6:])):
            self._text(out, f"[{e['timestamp_s']:.2f}s] #{e['track_id']} {VIOLATION_LABEL.get(e['violation_type'], e['violation_type'])}",
                       (8, h - 12 - 22 * i), (255, 255, 255), 0.55, VIOLATION_COLOR)
        return out
