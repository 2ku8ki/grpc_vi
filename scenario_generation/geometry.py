"""작은 2D 기하 유틸 (numpy + matplotlib.path 만 사용)."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.path import Path


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def unit(yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    return np.array([math.cos(r), math.sin(r)])


def left_normal(yaw_deg: float) -> np.ndarray:
    u = unit(yaw_deg)
    return np.array([-u[1], u[0]])


def cumulative(points: np.ndarray) -> np.ndarray:
    d = np.hypot(*np.diff(points[:, :2], axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def box_corners(x, y, yaw_deg, length, width, center_fl=(0.0, 0.0)) -> np.ndarray:
    """origin(x,y) 기준 center_fl(앞,왼) 만큼 떨어진 중심의 OBB 4 꼭짓점 (CCW)."""
    f, l = unit(yaw_deg), left_normal(yaw_deg)
    c = np.array([x, y]) + f * center_fl[0] + l * center_fl[1]
    hl, hw = length / 2.0, width / 2.0
    return np.array([c + f * hl + l * hw, c - f * hl + l * hw,
                     c - f * hl - l * hw, c + f * hl - l * hw])


def box_samples(corners: np.ndarray) -> np.ndarray:
    """꼭짓점 + 변 중점 + 중심 (포함 검사용 9점)."""
    mids = (corners + np.roll(corners, -1, axis=0)) / 2.0
    return np.vstack([corners, mids, corners.mean(axis=0, keepdims=True)])


def inflate(corners: np.ndarray, margin: float) -> np.ndarray:
    c = corners.mean(axis=0)
    v = corners - c
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return corners + v / np.maximum(n, 1e-9) * margin


def obb_intersect(a: np.ndarray, b: np.ndarray) -> bool:
    """SAT: 두 볼록 사각형이 겹치면 True (접하면 겹침으로 본다)."""
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            ax = np.array([-e[1], e[0]])
            nrm = np.linalg.norm(ax)
            if nrm < 1e-12:
                continue
            ax /= nrm
            pa, pb = a @ ax, b @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def point_segment_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def point_polyline_dist(p, pts: np.ndarray) -> float:
    p = np.asarray(p, float)[:2]
    a, b = pts[:-1, :2], pts[1:, :2]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t[:, None] * ab), axis=1).min())


def point_polygon_dist(p, poly: np.ndarray) -> float:
    """폴리곤 안이면 0, 밖이면 경계까지 거리."""
    p = np.asarray(p, float)[:2]
    if Path(poly[:, :2]).contains_point(p):
        return 0.0
    ring = poly[:, :2]
    return min(point_segment_dist(p, ring[i], ring[(i + 1) % len(ring)])
               for i in range(len(ring)))


def _points_edges_min_dist(P: np.ndarray, ring: np.ndarray, closed: bool) -> float:
    """P(N,2) 의 모든 점과 ring 의 모든 변 사이 최소 거리 (벡터화)."""
    a = ring[:, :2]
    b = np.roll(a, -1, axis=0) if closed else a[1:]
    a = a if closed else a[:-1]
    ab = b - a
    denom = np.maximum((ab * ab).sum(1), 1e-12)
    ap = P[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / denom[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return float(np.linalg.norm(P[:, None, :] - proj, axis=2).min())


def _segment_samples(a, b, step):
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def segment_polygon_dist(a, b, poly: np.ndarray, step: float = 0.25) -> float:
    """선분(step 간격 샘플)과 폴리곤 사이 최소 거리. 샘플이 폴리곤 안이면 0."""
    P = _segment_samples(a, b, step)
    ring = np.asarray(poly, float)[:, :2]
    if Path(ring).contains_points(P).any():
        return 0.0
    return _points_edges_min_dist(P, ring, closed=True)


def segment_polyline_dist(a, b, pts: np.ndarray, step: float = 0.25) -> float:
    P = _segment_samples(a, b, step)
    return _points_edges_min_dist(P, np.asarray(pts, float)[:, :2], closed=False)


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew monotone chain (CCW)."""
    pts = sorted(map(tuple, np.asarray(points, float)[:, :2]))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def roi_contains(hull: np.ndarray, p, margin: float = 0.0) -> bool:
    """hull 안이거나 hull 경계에서 margin 이내."""
    return point_polygon_dist(p, hull) <= margin


class DrivableArea:
    """road_mesh_out_line.json: exterior 안쪽 AND 어떤 interior(구멍)에도 속하지 않는 영역.

    interior 이름: intersection / concrete_curb / circular_intersection (= 도로면이 아닌 섬·연석).
    """

    def __init__(self, record: dict):
        self.exterior = Path(np.asarray(record["points"], float)[:, :2])
        self.holes = [(h.get("name", ""), Path(np.asarray(h["points"], float)[:, :2]))
                      for h in record.get("interiors", [])]

    def contains(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
        ok = self.exterior.contains_points(pts)
        if ok.any():
            for _, h in self.holes:
                ok &= ~h.contains_points(pts)
        return ok

    def contains_all(self, pts) -> bool:
        return bool(self.contains(pts).all())
