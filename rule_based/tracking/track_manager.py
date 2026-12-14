"""Track 이력 관리: 객체별 궤적(영상/지면 좌표), 이동 거리, 속도, 진행 방향, 생존 상태.

ByteTracker 가 프레임마다 ID 를 붙인 박스를 주면, 여기서 ID 별로
  - bbox, 중심점, 지면 기준점(bbox 하단 중앙)
  - Homography 가 있으면 지면 좌표(MGeo ENU) → 실제 이동 거리(m), 속도(km/h), 진행 방향(ENU deg)
  - 없으면 영상 좌표 이동(px, px/s, 영상 방향)만
을 쌓는다. 속도는 최근 speed_window_s 의 위치를 시간에 대해 최소제곱 직선으로 맞춘 기울기다
(프레임 간 차분보다 좌표 잡음에 강하다).

박스 불연속: 앞뒤 차량이 박스 하나로 합쳐지거나 갈라지면 bbox 크기가 한 프레임에 크게 바뀌고 지면 기준점이
몇 m 튄다. 그 점을 최소제곱에 넣으면 정지 차량도 수십 km/h 로 나온다 (jaywalking_seed56591 cam4: 정지 차량
박스 높이 21 -> 53 px, 기준점 7 m 이동 -> 43 km/h 과속 오검출). 박스 크기 비율이 size_jump_ratio 이상이거나
한 스텝 이동 속도가 max_step_speed_kph 를 넘으면 그 샘플부터 새 구간으로 보고, 속도/방향은 현재 구간 샘플로만 계산한다.

상태: active(이번 프레임 관측) / lost(추적기가 잠시 잃음) / removed(추적기가 제거, 또는 max_lost_s 초과).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..calibration.homography import HomographyCalibration, ground_point

MPS_TO_KPH = 3.6


@dataclass
class TrackSample:
    frame_index: int
    timestamp: float
    bbox: np.ndarray
    centroid: np.ndarray
    ground_px: np.ndarray
    world: np.ndarray | None          # (2,) ENU m, 보정 없거나 수평선 너머면 None
    score: float
    segment: int = 0                  # 박스 불연속마다 1씩 증가. 속도는 같은 구간 샘플로만 계산


@dataclass
class TrackHistory:
    track_id: int
    class_name: str
    max_len: int = 900
    samples: deque = field(default_factory=deque)
    state: str = "active"
    first_seen: float = 0.0
    last_seen: float = 0.0
    distance_m: float = 0.0
    distance_px: float = 0.0
    speed_kph: float | None = None
    speed_px_s: float | None = None
    heading: float | None = None           # ENU deg (0 = +X 동쪽, CCW)
    image_heading: float | None = None     # 영상 deg (0 = +u 오른쪽, 시계방향 = +v 아래)
    violations: list = field(default_factory=list)
    segment: int = 0
    n_jumps: int = 0

    def __post_init__(self):
        self.samples = deque(maxlen=self.max_len)

    @property
    def last(self) -> TrackSample:
        return self.samples[-1]

    @property
    def world_position(self) -> np.ndarray | None:
        return None if not self.samples or self.last.world is None else self.last.world

    def world_series(self, since: float | None = None):
        """(t (N,), xy (N,2)) — 지면 좌표가 있는 샘플만."""
        rows = [(s.timestamp, s.world) for s in self.samples
                if s.world is not None and (since is None or s.timestamp >= since)]
        if not rows:
            return np.zeros(0), np.zeros((0, 2))
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def to_dict(self, trajectory_len: int = 60) -> dict:
        s = self.last
        traj = list(self.samples)[-trajectory_len:] if trajectory_len else []
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "bbox": [round(float(v), 2) for v in s.bbox],
            "centroid": [round(float(v), 2) for v in s.centroid],
            "timestamp": round(s.timestamp, 4),
            "trajectory": [{"t": round(q.timestamp, 4), "image": [round(float(q.ground_px[0]), 1), round(float(q.ground_px[1]), 1)],
                            "world": None if q.world is None else [round(float(q.world[0]), 3), round(float(q.world[1]), 3)]}
                           for q in traj],
            "world_position": None if s.world is None else [round(float(s.world[0]), 3), round(float(s.world[1]), 3)],
            "speed_kph": None if self.speed_kph is None else round(self.speed_kph, 2),
            "heading": None if self.heading is None else round(self.heading, 1),
            "image_heading": None if self.image_heading is None else round(self.image_heading, 1),
            "speed_px_s": None if self.speed_px_s is None else round(self.speed_px_s, 2),
            "distance_m": round(self.distance_m, 3),
            "distance_px": round(self.distance_px, 1),
            "state": self.state,
            "score": round(s.score, 4),
            "age_s": round(self.last_seen - self.first_seen, 4),
        }


def _lsq_velocity(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    if den <= 1e-12:
        return np.zeros(p.shape[1])
    return (tc[:, None] * (p - p.mean(axis=0))).sum(axis=0) / den


class TrackManager:
    def __init__(self, calibration: HomographyCalibration | None = None, history_len: int = 900,
                 speed_window_s: float = 0.8, speed_min_samples: int = 5, speed_min_span_s: float = 0.4,
                 heading_min_speed_mps: float = 0.5, heading_min_speed_px_s: float = 5.0,
                 max_lost_s: float = 2.0, bbox_source: str = "detection", size_jump_ratio: float | None = 1.5,
                 max_step_speed_kph: float | None = 150.0, **_ignored):
        self.calibration = calibration
        self.history_len = int(history_len)
        self.speed_window_s = float(speed_window_s)
        self.speed_min_samples = int(speed_min_samples)
        self.speed_min_span_s = float(speed_min_span_s)
        self.heading_min_speed_mps = float(heading_min_speed_mps)
        self.heading_min_speed_px_s = float(heading_min_speed_px_s)
        self.max_lost_s = float(max_lost_s)
        self.bbox_source = bbox_source
        self.size_jump_ratio = None if size_jump_ratio is None else float(size_jump_ratio)
        self.max_step_speed_kph = None if max_step_speed_kph is None else float(max_step_speed_kph)
        self.tracks: dict[int, TrackHistory] = {}
        self.finished: dict[int, TrackHistory] = {}

    @property
    def calibrated(self) -> bool:
        return self.calibration is not None

    def update(self, stracks, frame_index: int, timestamp: float, removed_ids=()) -> tuple[list[TrackHistory], list[int]]:
        """반환: (이번 프레임 active 트랙, 이번 프레임에 제거된 트랙 ID)."""
        seen = set()
        for st in stracks:
            bbox = (st.last_detection.bbox if self.bbox_source == "detection" and st.last_detection is not None
                    else st.bbox)
            h = self.tracks.get(st.track_id)
            if h is None:
                h = TrackHistory(st.track_id, st.class_name, max_len=self.history_len,
                                 first_seen=timestamp, last_seen=timestamp)
                self.tracks[st.track_id] = h
            self._add(h, TrackSample(frame_index, timestamp, np.asarray(bbox, float),
                                     np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]),
                                     ground_point(bbox), None, float(st.score)))
            h.state = "active"
            seen.add(st.track_id)
        removed = []
        for tid, h in list(self.tracks.items()):
            if tid in seen:
                continue
            h.state = "lost"
            if tid in removed_ids or timestamp - h.last_seen > self.max_lost_s:
                h.state = "removed"
                self.finished[tid] = self.tracks.pop(tid)
                removed.append(tid)
        return [self.tracks[t] for t in sorted(seen)], removed

    def _add(self, h: TrackHistory, s: TrackSample):
        if self.calibration is not None:
            w = self.calibration.image_to_world(s.ground_px[None])[0]
            s.world = w if np.isfinite(w).all() else None
        prev = h.last if h.samples else None
        if prev is not None and self._is_jump(prev, s):
            h.segment += 1
            h.n_jumps += 1
        s.segment = h.segment
        h.samples.append(s)
        h.last_seen = s.timestamp
        if prev is not None and prev.segment == s.segment:      # 불연속 이동은 이동 거리에 넣지 않는다
            h.distance_px += float(np.linalg.norm(s.ground_px - prev.ground_px))
            if s.world is not None and prev.world is not None:
                h.distance_m += float(np.linalg.norm(s.world - prev.world))
        self._kinematics(h)

    def _is_jump(self, a: TrackSample, b: TrackSample) -> bool:
        if self.size_jump_ratio is not None:
            for i, j in ((2, 0), (3, 1)):                        # 너비, 높이
                sa, sb = a.bbox[i] - a.bbox[j], b.bbox[i] - b.bbox[j]
                if sa > 0 and sb > 0 and max(sa / sb, sb / sa) >= self.size_jump_ratio:
                    return True
        if self.max_step_speed_kph is not None and a.world is not None and b.world is not None:
            dt = b.timestamp - a.timestamp
            if dt > 0 and float(np.linalg.norm(b.world - a.world)) / dt * MPS_TO_KPH > self.max_step_speed_kph:
                return True
        return False

    def _kinematics(self, h: TrackHistory):
        t_now = h.last.timestamp
        win = [q for q in h.samples if q.timestamp >= t_now - self.speed_window_s and q.segment == h.segment]
        if len(win) >= self.speed_min_samples and win[-1].timestamp - win[0].timestamp >= self.speed_min_span_s:
            t = np.array([q.timestamp for q in win])
            v_px = _lsq_velocity(t, np.array([q.ground_px for q in win]))
            h.speed_px_s = float(np.linalg.norm(v_px))
            if h.speed_px_s >= self.heading_min_speed_px_s:
                h.image_heading = math.degrees(math.atan2(v_px[1], v_px[0]))
            ww = [q for q in win if q.world is not None]
            if len(ww) >= self.speed_min_samples and ww[-1].timestamp - ww[0].timestamp >= self.speed_min_span_s:
                v = _lsq_velocity(np.array([q.timestamp for q in ww]), np.array([q.world for q in ww]))
                sp = float(np.linalg.norm(v))
                h.speed_kph = sp * MPS_TO_KPH
                if sp >= self.heading_min_speed_mps:
                    h.heading = math.degrees(math.atan2(v[1], v[0]))   # 정지 중에는 마지막 방향 유지
            elif self.calibration is not None:
                h.speed_kph = None
        else:                                                    # 샘플 부족(새 구간 포함): 이전 값을 들고 가지 않는다
            h.speed_px_s = None
            if self.calibration is not None:
                h.speed_kph = None

    def all_tracks(self) -> list[TrackHistory]:
        return list(self.tracks.values()) + list(self.finished.values())
