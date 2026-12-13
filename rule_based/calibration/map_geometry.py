"""규칙 판단용 도로 기하 (모두 MORAI MGeo ENU 좌표, m).

`scenario_generation` 의 MGeo 분석 결과를 그대로 쓴다 — 새 좌표를 만들지 않는다.
  * `from_intersection_map(imap)`: AIMDrive + MGeo 가 있는 PC 에서 IntersectionMap 을 직접 읽는다
    (링크 중심선 전체, road_mesh 주행가능 폴리곤 포함 → 가장 정확).
  * `from_report(report)`: `python -m scenario_generation.main report` 가 MGeo 에서 뽑아 둔
    outputs/intersection_report.json 을 읽는다. 링크는 시작/끝점만 있으므로 직선 차로로 근사하고,
    주행가능 영역은 (진입·진출 차로 폴리곤 ∪ 교차로 볼록 껍질) 로 대신한다.

구성
  arms[name]  : 정지선 폴리라인, 진입 방향(진입 링크 끝 yaw), 진입/진출 차로 폴리곤, 차량 신호등 ID, 횡단보도 ID
  crosswalks  : 횡단보도 ID → 줄무늬 폴리곤 목록 (MGeo singlecrosswalk)
  lanes       : 차로 폴리곤 + 중심선 (도로 영역, 차로 방향, 제한속도 구역)
  junction    : 교차로 내부 링크 점들의 볼록 껍질
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path as MplPath

from scenario_generation import geometry as sg_geo


def circular_mean_deg(angles) -> float:
    a = np.radians(np.asarray(list(angles), float))
    return float(math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())))


def buffer_polyline(points: np.ndarray, width: float) -> np.ndarray:
    """중심선을 좌우 width/2 로 넓힌 폴리곤 (N*2, 2)."""
    p = np.asarray(points, float)[:, :2]
    if len(p) < 2:
        raise ValueError("중심선 점이 2개 미만")
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    h = width / 2.0
    return np.vstack([p + n * h, (p - n * h)[::-1]])


@dataclass
class LaneGeometry:
    link_id: str
    role: str                    # entry | exit | junction
    centerline: np.ndarray       # (N,2)
    width: float
    polygon: np.ndarray = None
    _path: MplPath = field(default=None, repr=False)

    def __post_init__(self):
        self.centerline = np.asarray(self.centerline, float)[:, :2]
        if self.polygon is None:
            self.polygon = buffer_polyline(self.centerline, self.width)
        self._path = MplPath(self.polygon)

    def contains(self, p, margin: float = 0.0) -> bool:
        return bool(self._path.contains_point(p, radius=0.0)) or (
            margin > 0 and sg_geo.point_polygon_dist(p, self.polygon) <= margin)


@dataclass
class ArmGeometry:
    name: str
    stop_line: np.ndarray            # (N,2)
    entry_heading_deg: float
    signal_ids: list
    crosswalk_id: str | None = None
    entry_link_ids: list = field(default_factory=list)
    exit_link_ids: list = field(default_factory=list)
    stop_line_id: str | None = None

    def __post_init__(self):
        self.stop_line = np.asarray(self.stop_line, float)[:, :2]
        r = math.radians(self.entry_heading_deg)
        self.entry_dir = np.array([math.cos(r), math.sin(r)])
        self.mid = self.stop_line.mean(axis=0)
        ends = self.stop_line[[0, -1]]
        self.half_len = float(np.linalg.norm(ends[1] - ends[0]) / 2.0)
        self.line_dir = (ends[1] - ends[0]) / max(2 * self.half_len, 1e-9)

    def signed_distance(self, p) -> float:
        """정지선까지 진입 방향 부호 거리 (정지선 앞 < 0 ≤ 넘음)."""
        return float(np.dot(np.asarray(p, float)[:2] - self.mid, self.entry_dir))

    def lateral_excess(self, p) -> float:
        """정지선 길이 방향으로 정지선 끝을 넘어간 거리 (안쪽이면 ≤ 0)."""
        d = np.asarray(p, float)[:2] - self.mid
        along = float(np.dot(d, self.line_dir)) if self.half_len > 0 else 0.0
        return abs(along) - self.half_len


class MapGeometry:
    def __init__(self, arms: dict, crosswalks: dict, lanes: list, junction_polygon, speed_limit_kph: float | None,
                 source: str, drivable=None, meta: dict | None = None):
        self.arms: dict[str, ArmGeometry] = arms
        self.crosswalks = {k: [np.asarray(q, float)[:, :2] for q in v] for k, v in crosswalks.items()}
        self._cw_paths = {k: [MplPath(q) for q in v] for k, v in self.crosswalks.items()}
        self.lanes: list[LaneGeometry] = lanes
        self.junction_polygon = None if junction_polygon is None else np.asarray(junction_polygon, float)[:, :2]
        self._junction_path = None if self.junction_polygon is None else MplPath(self.junction_polygon)
        self.speed_limit_kph = speed_limit_kph
        self.source = source
        self.drivable = drivable
        self.meta = meta or {}

    # ------------------------------------------------------------------ queries
    def in_junction(self, p) -> bool:
        return self._junction_path is not None and bool(self._junction_path.contains_point(np.asarray(p)[:2]))

    def road_contains(self, p) -> bool:
        p = np.asarray(p, float)[:2]
        if self.drivable is not None:
            return bool(self.drivable.contains(p[None])[0])
        return self.in_junction(p) or any(l.contains(p) for l in self.lanes)

    def crosswalk_at(self, p, margin: float = 0.0) -> str | None:
        p = np.asarray(p, float)[:2]
        for cid, paths in self._cw_paths.items():
            for path, poly in zip(paths, self.crosswalks[cid]):
                if path.contains_point(p) or (margin > 0 and sg_geo.point_polygon_dist(p, poly) <= margin):
                    return cid
        return None

    def speed_zone_contains(self, p) -> bool:
        """제한속도 적용 구역 = 진입·교차로·진출 (scenario_generation 의 구역 정의와 같은 범위)."""
        p = np.asarray(p, float)[:2]
        return self.in_junction(p) or any(l.contains(p) for l in self.lanes if l.role in ("entry", "exit", "junction"))

    def lane_direction(self, p) -> np.ndarray | None:
        """가장 가까운 차로 중심선 선분의 방향 단위벡터 (무단횡단의 '가로지름' 판단용)."""
        p = np.asarray(p, float)[:2]
        best, bd = None, np.inf
        for l in self.lanes:
            a, b = l.centerline[:-1], l.centerline[1:]
            ab = b - a
            t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
            i = int(np.argmin(d))
            if d[i] < bd:
                bd, best = d[i], ab[i] / max(np.linalg.norm(ab[i]), 1e-12)
        return best

    def describe(self) -> dict:
        return {"source": self.source, "speed_limit_kph": self.speed_limit_kph,
                "arms": {a.name: {"stop_line_id": a.stop_line_id, "entry_heading_deg": round(a.entry_heading_deg, 1),
                                  "signal_ids": a.signal_ids, "crosswalk_id": a.crosswalk_id,
                                  "entry_links": a.entry_link_ids, "exit_links": a.exit_link_ids}
                         for a in self.arms.values()},
                "crosswalks": sorted(self.crosswalks), "n_lanes": len(self.lanes),
                "road_area": "mgeo_road_mesh" if self.drivable is not None else "lane_polygons+junction_hull",
                **self.meta}

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_intersection_map(cls, imap, speed_limit_kph: float | None) -> "MapGeometry":
        L = imap.links
        arms, lanes = {}, []
        for a in imap.arms.values():
            if a.stop_line is None:
                continue
            arms[a.name] = ArmGeometry(
                a.name, a.stop_line["points"], circular_mean_deg(L[e].heading_end() for e in a.entry_links),
                [s["id"] for s in a.car_signals], a.crosswalk, list(a.entry_links), list(a.exit_links),
                a.stop_line["idx"])
            lanes += [LaneGeometry(e, "entry", L[e].points, L[e].width) for e in a.entry_links]
            lanes += [LaneGeometry(e, "exit", L[e].points, L[e].width) for e in a.exit_links]
        lanes += [LaneGeometry(j, "junction", L[j].points, L[j].width) for j in imap.junction_links]
        hull = sg_geo.convex_hull(np.vstack([L[j].points[:, :2] for j in imap.junction_links]))
        cws = {cid: list(cw.stripes.values()) for cid, cw in imap.crosswalks.items() if cw.arm}
        return cls(arms, cws, lanes, hull, speed_limit_kph, "mgeo", drivable=imap.drivable,
                   meta={"intersection": imap.name})

    @classmethod
    def from_report(cls, report: dict, speed_limit_kph: float | None, report_path: str | None = None) -> "MapGeometry":
        arms, lanes = {}, []

        def seg(l):
            return np.array([l["start_xyz"][:2], l["end_xyz"][:2]], float)

        for a in report["arms"]:
            if not a.get("stop_line"):
                continue
            arms[a["name"]] = ArmGeometry(
                a["name"], a["stop_line"]["points"], circular_mean_deg(l["yaw_end_deg"] for l in a["entry_links"]),
                [s["id"] for s in a["car_traffic_lights"]], a.get("crosswalk"),
                [l["link_id"] for l in a["entry_links"]], [l["link_id"] for l in a["exit_links"]],
                a["stop_line"]["idx"])
            lanes += [LaneGeometry(l["link_id"], "entry", seg(l), float(l["width_m"])) for l in a["entry_links"]]
            lanes += [LaneGeometry(l["link_id"], "exit", seg(l), float(l["width_m"])) for l in a["exit_links"]]
        jpts = np.array([p[:2] for j in report["junction_links"] for p in (j["start_xyz"], j["end_xyz"])], float)
        cws = {c["crosswalk_id"]: list(c["polygons"].values()) for c in report["crosswalks"]}
        return cls(arms, cws, lanes, sg_geo.convex_hull(jpts), speed_limit_kph, "intersection_report",
                   meta={"intersection": report.get("intersection"), "report_path": report_path,
                         "approximation": "링크 시작/끝점 직선 차로 + 교차로 볼록 껍질 (주행가능 폴리곤 없음)"})
