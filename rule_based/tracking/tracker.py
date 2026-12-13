"""STEP 2. ByteTrack 다중 객체 추적 (Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every
Detection Box", ECCV 2022 — 공식 구현 yolox/tracker 의 알고리즘을 그대로 따른다).

핵심:
  1) 고신뢰 검출(score > track_high_thresh)을 Kalman 예측 위치의 기존 트랙(추적 중 + 잃어버린 트랙)과 IoU 로 연관
  2) 남은 *추적 중* 트랙을 저신뢰 검출(track_low_thresh < score ≤ high)과 다시 연관 → 가림·흐림 구간에서도 ID 유지
  3) 확인 전(1 프레임만 본) 트랙은 남은 고신뢰 검출과 연관, 실패하면 제거
  4) 남은 고신뢰 검출(score ≥ new_track_thresh)로 새 트랙 생성
  5) track_buffer 프레임 넘게 못 찾은 트랙은 제거

차량·보행자는 같은 추적기를 쓰고 `class_aware` 이면 다른 클래스끼리는 연관하지 않는다 (ID 공간은 공유).
의존성: numpy + scipy(linear_sum_assignment).
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment

from ..detection.yolo_detector import Detection


# --------------------------------------------------------------------------- Kalman filter (x, y, a, h)
class KalmanFilterXYAH:
    """상태 (cx, cy, aspect, h, vx, vy, va, vh), 등속 모델. ByteTrack kalman_filter.py 와 같은 잡음 설정."""
    _std_weight_position = 1.0 / 20
    _std_weight_velocity = 1.0 / 160

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)

    def initiate(self, measurement: np.ndarray):
        mean = np.r_[measurement, np.zeros(4)]
        h = measurement[3]
        std = [2 * self._std_weight_position * h, 2 * self._std_weight_position * h, 1e-2,
               2 * self._std_weight_position * h, 10 * self._std_weight_velocity * h,
               10 * self._std_weight_velocity * h, 1e-5, 10 * self._std_weight_velocity * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self._std_weight_position * h, self._std_weight_position * h, 1e-2, self._std_weight_position * h,
               self._std_weight_velocity * h, self._std_weight_velocity * h, 1e-5, self._std_weight_velocity * h]
        mean = self._motion_mat @ mean
        cov = self._motion_mat @ cov @ self._motion_mat.T + np.diag(np.square(std))
        return mean, cov

    def project(self, mean, cov):
        h = mean[3]
        std = [self._std_weight_position * h, self._std_weight_position * h, 1e-1, self._std_weight_position * h]
        return self._update_mat @ mean, self._update_mat @ cov @ self._update_mat.T + np.diag(np.square(std))

    def update(self, mean, cov, measurement):
        pm, pc = self.project(mean, cov)
        chol = cho_factor(pc, lower=True, check_finite=False)
        gain = cho_solve(chol, (cov @ self._update_mat.T).T, check_finite=False).T
        innovation = measurement - pm
        return mean + innovation @ gain.T, cov - gain @ pc @ gain.T


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], float)


def xyah_to_xyxy(m):
    w, h = m[2] * m[3], m[3]
    return np.array([m[0] - w / 2, m[1] - h / 2, m[0] + w / 2, m[1] + h / 2], float)


# --------------------------------------------------------------------------- track
class TrackState(IntEnum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class STrack:
    def __init__(self, det: Detection):
        self._det_bbox = det.bbox.copy()
        self.score = det.score
        self.class_name = det.class_name
        self.mean = self.cov = None
        self.track_id = 0
        self.state = TrackState.New
        self.is_activated = False
        self.frame_id = self.start_frame = 0
        self.tracklet_len = 0
        self.last_detection: Detection | None = det

    @property
    def bbox(self) -> np.ndarray:
        """현재 상태의 [x1,y1,x2,y2]. 이번 프레임에 검출과 연관됐으면 Kalman 보정값."""
        return self._det_bbox.copy() if self.mean is None else xyah_to_xyxy(self.mean[:4])

    def activate(self, kf: KalmanFilterXYAH, frame_id: int, track_id: int):
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(self._det_bbox))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = frame_id == 1           # 첫 프레임만 즉시 확정 (ByteTrack 과 동일)
        self.frame_id = self.start_frame = frame_id

    def re_activate(self, det: Detection, kf: KalmanFilterXYAH, frame_id: int):
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(det.bbox))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = det.score
        self.last_detection = det

    def update(self, det: Detection, kf: KalmanFilterXYAH, frame_id: int):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(det.bbox))
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = det.score
        self.last_detection = det

    def predict(self, kf: KalmanFilterXYAH):
        m = self.mean.copy()
        if self.state != TrackState.Tracked:
            m[7] = 0.0                               # 잃어버린 트랙은 높이 변화 속도를 멈춘다
        self.mean, self.cov = kf.predict(m, self.cov)

    @property
    def end_frame(self) -> int:
        return self.frame_id


# --------------------------------------------------------------------------- association helpers
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def linear_assignment(cost: np.ndarray, thresh: float):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    c = np.where(cost > thresh, thresh + 1e4, cost)
    rows, cols = linear_sum_assignment(c)
    matches = [(r, k) for r, k in zip(rows, cols) if cost[r, k] <= thresh]
    mr, mc = {r for r, _ in matches}, {k for _, k in matches}
    return (matches, [i for i in range(cost.shape[0]) if i not in mr],
            [j for j in range(cost.shape[1]) if j not in mc])


class ByteTracker:
    def __init__(self, track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.6, match_thresh=0.8,
                 second_match_thresh=0.5, unconfirmed_match_thresh=0.7, track_buffer=30, frame_rate=30.0,
                 fuse_score=True, class_aware=True, **_ignored):
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.unconfirmed_match_thresh = float(unconfirmed_match_thresh)
        self.fuse_score = bool(fuse_score)
        self.class_aware = bool(class_aware)
        # ByteTrack: max_time_lost = frame_rate / 30 * track_buffer
        self.max_time_lost = max(1, int(round(float(frame_rate) / 30.0 * float(track_buffer))))
        self.kf = KalmanFilterXYAH()
        self.frame_id = 0
        self._next_id = 0
        self.tracked: list[STrack] = []
        self.lost: list[STrack] = []
        self.removed_ids: list[int] = []            # 이번 update 에서 제거된 (확정됐던) 트랙 ID

    @classmethod
    def from_config(cls, cfg: dict, fps: float) -> "ByteTracker":
        c = dict(cfg)
        if c.get("track_buffer_s") is not None:
            # 초 단위 설정 → ByteTrack 의 30 fps 기준 프레임 수로 바꾼다 (max_time_lost = buffer_s × fps)
            c["track_buffer"] = float(c.pop("track_buffer_s")) * 30.0
        c["frame_rate"] = c.get("frame_rate") or fps
        return cls(**c)

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _cost(self, tracks: list[STrack], dets: list[Detection], fuse: bool) -> np.ndarray:
        iou = iou_matrix(np.array([t.bbox for t in tracks]).reshape(-1, 4),
                         np.array([d.bbox for d in dets]).reshape(-1, 4))
        sim = iou * np.array([d.score for d in dets])[None, :] if (fuse and iou.size) else iou
        cost = 1.0 - sim
        if self.class_aware and cost.size:
            same = np.array([[t.class_name == d.class_name for d in dets] for t in tracks])
            cost = np.where(same, cost, 1.0 + 1e3)
        return cost

    def update(self, detections: list[Detection]) -> list[STrack]:
        self.frame_id += 1
        fid = self.frame_id
        activated, refind, lost, removed = [], [], [], []

        high = [d for d in detections if d.score > self.track_high_thresh]
        low = [d for d in detections if self.track_low_thresh < d.score <= self.track_high_thresh]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        pool = _joint(confirmed, self.lost)
        for t in pool:
            t.predict(self.kf)

        # 1) 고신뢰 검출 ↔ (추적 중 + 잃어버린) 트랙
        matches, u_track, u_det = linear_assignment(self._cost(pool, high, self.fuse_score), self.match_thresh)
        for it, idet in matches:
            t, d = pool[it], high[idet]
            if t.state == TrackState.Tracked:
                t.update(d, self.kf, fid)
                activated.append(t)
            else:
                t.re_activate(d, self.kf, fid)
                refind.append(t)

        # 2) 남은 추적 중 트랙 ↔ 저신뢰 검출
        r_tracked = [pool[i] for i in u_track if pool[i].state == TrackState.Tracked]
        matches, u_track2, _ = linear_assignment(self._cost(r_tracked, low, False), self.second_match_thresh)
        for it, idet in matches:
            t, d = r_tracked[it], low[idet]
            if t.state == TrackState.Tracked:
                t.update(d, self.kf, fid)
                activated.append(t)
            else:
                t.re_activate(d, self.kf, fid)
                refind.append(t)
        for it in u_track2:
            t = r_tracked[it]
            if t.state != TrackState.Lost:
                t.state = TrackState.Lost
                lost.append(t)

        # 3) 확인 전 트랙 ↔ 남은 고신뢰 검출
        rest = [high[i] for i in u_det]
        for t in unconfirmed:
            t.predict(self.kf)
        matches, u_unconf, u_det = linear_assignment(self._cost(unconfirmed, rest, self.fuse_score),
                                                     self.unconfirmed_match_thresh)
        for it, idet in matches:
            unconfirmed[it].update(rest[idet], self.kf, fid)
            activated.append(unconfirmed[it])
        for it in u_unconf:
            unconfirmed[it].state = TrackState.Removed
            removed.append(unconfirmed[it])

        # 4) 새 트랙
        for idet in u_det:
            d = rest[idet]
            if d.score < self.new_track_thresh:
                continue
            t = STrack(d)
            t.activate(self.kf, fid, self._new_id())
            activated.append(t)

        # 5) 오래 잃어버린 트랙 제거
        for t in self.lost:
            if fid - t.end_frame > self.max_time_lost:
                t.state = TrackState.Removed
                removed.append(t)

        self.tracked = [t for t in self.tracked if t.state == TrackState.Tracked]
        self.tracked = _joint(self.tracked, activated)
        self.tracked = _joint(self.tracked, refind)
        self.lost = _sub(self.lost, self.tracked)
        self.lost.extend(lost)
        self.lost = _sub(self.lost, removed)
        self.tracked, self.lost = self._remove_duplicates(self.tracked, self.lost)
        self.removed_ids = sorted({t.track_id for t in removed if t.track_id and t.is_activated})
        return [t for t in self.tracked if t.is_activated]

    def _remove_duplicates(self, a: list[STrack], b: list[STrack]):
        """추적 중 트랙과 잃어버린 트랙이 거의 같은 위치(IoU > 0.85)면 더 오래된 쪽만 남긴다 (ByteTrack 과 동일)."""
        if not a or not b:
            return a, b
        dist = 1.0 - iou_matrix(np.array([t.bbox for t in a]), np.array([t.bbox for t in b]))
        dup_a, dup_b = set(), set()
        for p, q in zip(*np.where(dist < 0.15)):
            if self.class_aware and a[p].class_name != b[q].class_name:
                continue
            ta, tb = a[p].frame_id - a[p].start_frame, b[q].frame_id - b[q].start_frame
            (dup_b if ta > tb else dup_a).add(q if ta > tb else p)
        return ([t for i, t in enumerate(a) if i not in dup_a], [t for i, t in enumerate(b) if i not in dup_b])


def _joint(a: list[STrack], b: list[STrack]) -> list[STrack]:
    seen = {t.track_id for t in a}
    return a + [t for t in b if t.track_id not in seen]


def _sub(a: list[STrack], b: list[STrack]) -> list[STrack]:
    ids = {t.track_id for t in b}
    return [t for t in a if t.track_id not in ids]
