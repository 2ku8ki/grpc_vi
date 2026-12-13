"""MGeo 기반 대상 교차로 식별 및 Link/Node/신호/정지선/횡단보도 분석.

원칙
  * MGeo 파일에 있는 값만 쓴다. 없는 값(예: road_id)은 만들지 않고 비어 있다고 보고한다.
  * 링크/노드 연결은 MGeo 의 from_node_idx / to_node_idx 로만 판단한다.
  * 차로변경 링크(link_type=None, id 가 "A-B" 형태, lane_ch_link_path 보유)는 전부 제외한다.
  * AIMDrive 의 MGeoMapLoader / LinkGraph / transform_utils 를 재사용한다.

MGeo link_type (이 데이터에서 실측): '6' = 일반 도로 링크, '1' = 교차로 내부 링크(related_signal 보유),
None = 차로변경 링크.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as geo

JUNCTION_TYPE = "1"
NORMAL_TYPE = "6"


# --------------------------------------------------------------------------- data
@dataclass
class Link:
    idx: str
    from_node: str
    to_node: str
    points: np.ndarray            # (N,3) 중심선
    length: float
    link_type: str | None
    max_speed: float | None
    width: float
    related_signal: str | None
    road_id: str
    is_lane_change: bool
    _interp: object = field(default=None, repr=False)

    def at(self, s: float):
        """중심선 위 s[m] 지점의 (x, y, z, yaw_deg) — AIMDrive interpolate_on_polyline 재사용."""
        s = min(max(s, 0.0), self.length)
        return self._interp(self.points, s)

    def heading_start(self) -> float:
        d = self.points[min(2, len(self.points) - 1), :2] - self.points[0, :2]
        return math.degrees(math.atan2(d[1], d[0]))

    def heading_end(self) -> float:
        d = self.points[-1, :2] - self.points[max(len(self.points) - 3, 0), :2]
        return math.degrees(math.atan2(d[1], d[0]))


@dataclass
class CrosswalkInfo:
    idx: str
    stripes: dict                 # single_id -> (4,2) polygon (MGeo singlecrosswalk 의 닫힘점 제거)
    stripe_paths: dict            # single_id -> (sx, sy, ex, ey, z, dx, dy, dist)  [AIMDrive 계산식]
    ped_signal_ids: list
    ped_signal_verified: list     # 각 신호등이 횡단보도 양끝 6m 이내인지
    centroid: np.ndarray
    arm: str | None = None
    phase_arm: str | None = None  # 보행자 신호등이 MGeo 동기화 그룹으로 묶인 *차량 접근로* — 그 접근로가 녹색일 때 이 횡단보도는 보행 가능


@dataclass
class Arm:
    name: str
    bearing_deg: float            # 교차로 중심 → 진입 노드 방향 (ENU, 0=+X)
    entry_node: str
    exit_node: str | None
    entry_links: list
    exit_links: list
    stop_line: dict | None        # {idx, points}
    node_on_stop_line: bool
    car_signals: list             # [{id, point, heading, sub_type, link_ids}]
    crosswalk: str | None = None


@dataclass
class Movement:
    junction_link: str
    entry_link: str
    exit_link: str
    entry_arm: str
    exit_arm: str
    maneuver: str                 # MGeo related_signal 기반 (straight/left/right)
    maneuver_geometric: str       # 시작/끝 yaw 차이로 검증한 값
    yaw_delta_deg: float
    consistent: bool
    length: float


@dataclass
class RoutePlan:
    maneuver: str
    links: list
    entry_arm: str
    exit_arm: str
    junction_link: str
    entry_link: str
    exit_link: str
    length_m: float


def _is_lane_change(raw: dict) -> bool:
    return raw.get("link_type") is None or bool(raw.get("lane_ch_link_path"))


def _norm_maneuver(sig: str | None) -> str | None:
    if sig is None:
        return None
    return "left" if sig.startswith("left") else sig


# --------------------------------------------------------------------------- graph
def make_strict_graph_class(LinkGraph):
    class StrictLinkGraph(LinkGraph):
        """AIMDrive LinkGraph 를 상속. 차로변경 링크/lane_change_dst 연결을 넣지 않고
        오직 to_node == from_node 로만 연결한다 (원본은 lane_change_dst 도 인접에 추가한다)."""

        def _build_graph(self):
            out = defaultdict(list)
            for lid, l in self.links.items():
                if not _is_lane_change(l):
                    out[l["from_node_idx"]].append(lid)
            self.pred = defaultdict(list)
            for lid, l in self.links.items():
                if _is_lane_change(l):
                    self.adj[lid] = []
                    continue
                nxt = [n for n in out.get(l["to_node_idx"], []) if n != lid]
                self.adj[lid] = nxt
                for n in nxt:
                    self.pred[n].append(lid)

    return StrictLinkGraph


# --------------------------------------------------------------------------- loader
class MGeoData:
    """K-City MGeo 전체 로드 (AIMDrive MGeoMapLoader 재사용 + 추가 세트)."""

    EXTRA = ("traffic_light_set", "synced_traffic_light_set", "stoplane_marking_set",
             "surface_marking_set", "road_mesh_out_line")

    def __init__(self, mgeo_root: str | Path, aim):
        self.root = Path(mgeo_root)
        if not (self.root / "link_set.json").is_file():
            raise FileNotFoundError(f"link_set.json not found in {self.root}")
        self.aim = aim
        self.loader = aim.MGeoMapLoader(str(self.root))
        self.graph = make_strict_graph_class(aim.LinkGraph)(self.loader)
        self.nodes = self.loader.node_set
        self.links: dict[str, Link] = {}
        for idx, raw in self.loader.link_set.items():
            pts = np.asarray(raw["points"], float)
            self.links[idx] = Link(
                idx=idx, from_node=raw["from_node_idx"], to_node=raw["to_node_idx"],
                points=pts, length=float(aim.polyline_length(pts)),
                link_type=raw.get("link_type"), max_speed=raw.get("max_speed"),
                width=float(raw.get("width_start") or 3.5),
                related_signal=raw.get("related_signal"), road_id=raw.get("road_id") or "",
                is_lane_change=_is_lane_change(raw), _interp=aim.interpolate_on_polyline)
        self.extra = {}
        for name in self.EXTRA:
            p = self.root / f"{name}.json"
            self.extra[name] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
        mesh = self.extra["road_mesh_out_line"]
        self.drivable = geo.DrivableArea(mesh[0]) if mesh else None
        self._lane_boundary = None

    def lane_boundaries(self):
        """시각화 전용 (9MB) — 필요할 때만 읽는다."""
        if self._lane_boundary is None:
            p = self.root / "lane_boundary_set.json"
            self._lane_boundary = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
        return self._lane_boundary


# --------------------------------------------------------------------------- intersection
class IntersectionMap:
    def __init__(self, data: MGeoData, cfg: dict):
        self.data, self.cfg = data, cfg
        self.graph = data.graph
        self.links = data.links
        self.drivable = data.drivable
        icfg = cfg["intersection"]
        self.name = icfg["name"]
        self.ref_points = {k: np.asarray(v, float) for k, v in icfg["reference_points"].items()}
        self.hull = geo.convex_hull(np.vstack(list(self.ref_points.values())))
        self.roi_margin = float(icfg.get("roi_margin_m", 0.0))
        self.warnings: list[str] = []
        self._identify()
        self._classify_links()
        self._arms_signals_crosswalks()
        self._mesh_validation()

    # ---- 1. junction identification
    def _identify(self):
        data = self.data
        seeds = []
        for l in self.links.values():
            if l.link_type != JUNCTION_TYPE or l.is_lane_change:
                continue
            c = l.points[:, :2].mean(axis=0)
            if geo.roi_contains(self.hull, c, 0.0):
                seeds.append(l.idx)
        if not seeds:
            raise RuntimeError(
                "ROI 안에 교차로 내부 링크(link_type=1)가 없다. reference_points 와 mgeo_root 의 "
                "좌표계가 일치하는지 확인할 것 (AIMDrive 의 R_KR_PR_K-city_2025 는 이 좌표를 덮지 않는다).")
        # 노드를 공유하는 교차로 링크끼리 연결 요소
        parent = {s: s for s in seeds}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        by_node = defaultdict(list)
        for s in seeds:
            by_node[self.links[s].from_node].append(s)
            by_node[self.links[s].to_node].append(s)
        for group in by_node.values():
            for g in group[1:]:
                parent[find(g)] = find(group[0])
        comps = defaultdict(list)
        for s in seeds:
            comps[find(s)].append(s)
        main = max(comps.values(), key=len)
        if len(comps) > 1:
            self.warnings.append(
                f"ROI 안에 교차로 링크 묶음이 {len(comps)}개 — 가장 큰 묶음({len(main)}개)을 대상으로 사용")
        # 같은 교차로의 나머지 링크 (노드를 직접 공유하는 type-1 링크) 닫힘
        nodes = {self.links[s].from_node for s in main} | {self.links[s].to_node for s in main}
        grew = True
        while grew:
            grew = False
            for l in self.links.values():
                if (l.link_type == JUNCTION_TYPE and not l.is_lane_change and l.idx not in main
                        and (l.from_node in nodes or l.to_node in nodes)):
                    main.append(l.idx)
                    nodes |= {l.from_node, l.to_node}
                    grew = True
        self.junction_links = sorted(main)
        jf = {self.links[i].from_node for i in main}
        jt = {self.links[i].to_node for i in main}
        self.entry_nodes = sorted(jf - jt)
        self.exit_nodes = sorted(jt - jf)
        pts = np.vstack([self.links[i].points[:, :2] for i in main])
        self.center = pts.mean(axis=0)
        self.road_ids = sorted({self.links[i].road_id for i in main if self.links[i].road_id})

    # ---- 2. link role classification
    def _classify_links(self):
        g, L = self.graph, self.links
        self.entry_links = defaultdict(list)    # entry_node -> [link]
        self.exit_links = defaultdict(list)
        for l in L.values():
            if l.is_lane_change or l.link_type == JUNCTION_TYPE:
                continue
            if l.to_node in self.entry_nodes:
                self.entry_links[l.to_node].append(l.idx)
            if l.from_node in self.exit_nodes:
                self.exit_links[l.from_node].append(l.idx)

        scfg = self.cfg.get("spawn", {})
        hops = int(scfg.get("upstream_hops", 0))
        allow_j = bool(scfg.get("upstream_allow_junction_links", False))
        single = bool(scfg.get("upstream_single_straight", True))     # 상류가 여러 링크로 합류하면 합류 충돌이 생기므로 직진에 가장 가까운 하나만 쓴다
        # 진입 링크 + 상류 링크 → 진입 링크까지의 체인
        self.spawn_chain: dict[str, list] = {}
        frontier = []
        for n, lst in self.entry_links.items():
            for e in lst:
                self.spawn_chain[e] = [e]
                frontier.append(e)
        for _ in range(hops):
            nxt_frontier = []
            for cur in frontier:
                preds = list(g.pred.get(cur, []))
                if single and len(preds) > 1:
                    h = L[cur].heading_start()
                    preds = [min(preds, key=lambda q: (abs(geo.wrap_deg(h - L[q].heading_end())), q))]
                for p in preds:
                    pl = L[p]
                    if pl.is_lane_change or p in self.spawn_chain or p in self.junction_links:
                        continue
                    if pl.link_type == JUNCTION_TYPE and not allow_j:
                        continue
                    self.spawn_chain[p] = [p] + self.spawn_chain[cur]
                    nxt_frontier.append(p)
            frontier = nxt_frontier
        # 고정 Ego(= CCTV 카메라 위치) 근처를 지나는 상류 링크는 spawn 후보에서 뺀다: 그 링크에서 출발한 차량이 Ego 와 겹치거나 Ego 위로 지나간다.
        ec = (self.cfg.get("live") or {}).get("ego") or {}
        fp = ec.get("fixed_pose")
        if fp:
            clr = float(ec.get("clearance_from_npc_m", 25.0))
            e_xy = np.array([float(fp["x"]), float(fp["y"])])
            entry_set = {e for lst in self.entry_links.values() for e in lst}
            for lid in [k for k in self.spawn_chain if k not in entry_set]:
                if float(np.hypot(*(L[lid].points[:, :2] - e_xy).T).min()) < clr:
                    del self.spawn_chain[lid]
                    self.ego_excluded_upstream = getattr(self, "ego_excluded_upstream", []) + [lid]

        # 경로 전용 링크 (교차로 내부 / 진출 / 진출 이후 연장)
        self.route_ext = set()
        for lst in self.exit_links.values():
            for e in lst:
                self.route_ext.update(self.continuation(e, int(self.cfg.get("route", {}).get("post_exit_hops", 2))))
        self.link_role: dict[str, tuple[str, str]] = {}
        entry_all = {e for lst in self.entry_links.values() for e in lst}
        exit_all = {e for lst in self.exit_links.values() for e in lst}
        for l in L.values():
            i = l.idx
            if l.is_lane_change:
                self.link_role[i] = ("excluded", "lane_change_link")
            elif i in self.junction_links:
                self.link_role[i] = ("route", "target_junction_link")
            elif i in entry_all:
                self.link_role[i] = ("spawn", "entry_link")
            elif i in self.spawn_chain:
                self.link_role[i] = ("spawn", "upstream_link")
            elif i in exit_all:
                self.link_role[i] = ("route", "exit_link")
            elif i in self.route_ext:
                self.link_role[i] = ("route", "post_exit_continuation")
            else:
                self.link_role[i] = ("excluded", "not_connected_to_target_intersection")

    def continuation(self, link_id: str, hops: int) -> list:
        """link_id 이후 가장 직진에 가까운 링크를 hops 개 따라간다 (MGeo 연결만 사용)."""
        out, cur = [], link_id
        for _ in range(hops):
            cands = [n for n in self.graph.adj.get(cur, []) if not self.links[n].is_lane_change]
            if not cands:
                break
            h = self.links[cur].heading_end()
            cur = min(cands, key=lambda n: abs(geo.wrap_deg(self.links[n].heading_start() - h)))
            out.append(cur)
        return out

    # ---- 3. arms / stop lines / signals / crosswalks / movements
    def _arms_signals_crosswalks(self):
        icfg = self.cfg["intersection"]
        nodes = self.data.nodes
        ex = self.data.extra
        thr = float(icfg.get("maneuver_yaw_threshold_deg", 30.0))

        # arm = (entry_node, 가장 가까운 exit_node)
        free_exit = list(self.exit_nodes)
        pairing = {}
        for en in sorted(self.entry_nodes, key=lambda n: n):
            ep = np.asarray(nodes[en]["point"][:2], float)
            best = min(free_exit, key=lambda x: np.linalg.norm(np.asarray(nodes[x]["point"][:2]) - ep),
                       default=None)
            pairing[en] = best
            if best is not None:
                free_exit.remove(best)

        def compass(b):
            return ["E", "N", "W", "S"][int(((b + 45) % 360) // 90)]

        raw = []
        for en in self.entry_nodes:
            v = np.asarray(nodes[en]["point"][:2], float) - self.center
            b = math.degrees(math.atan2(v[1], v[0]))
            raw.append((en, b))
        names = [compass(b) for _, b in raw]
        if len(set(names)) != len(names):
            names = [f"arm{i}" for i in range(len(raw))]
            self.warnings.append("방위 이름이 겹쳐 arm0.. 이름 사용")

        # 정지선
        stop_match = float(icfg.get("stop_line_match_m", 3.0))
        tl_all = [t for t in ex["traffic_light_set"] if t.get("type") == "car"]
        synced = {sid: s for s in ex["synced_traffic_light_set"] for sid in s.get("signal_id_list", [])}
        jset = set(self.junction_links)

        self.arms: dict[str, Arm] = {}
        for (en, b), name in zip(raw, names):
            ep = np.asarray(nodes[en]["point"][:3], float)
            sl, sd = None, 1e9
            for s in ex["stoplane_marking_set"]:
                d = geo.point_polyline_dist(ep, np.asarray(s["points"], float))
                if d < sd:
                    sd, sl = d, s
            stop_line = ({"idx": sl["idx"], "points": np.asarray(sl["points"], float),
                          "dist_to_entry_node_m": round(sd, 2)} if sl and sd <= stop_match else None)
            if stop_line is None:
                self.warnings.append(f"arm {name}: entry node {en} 근처 {stop_match}m 안에 정지선 없음")
            jl = [i for i in jset if self.links[i].from_node == en]
            sigs = []
            for t in tl_all:
                inter = [i for i in t["link_id_list"] if i in jl]
                if inter:
                    sigs.append({"id": t["idx"], "point": t["point"], "heading": t.get("heading"),
                                 "sub_type": t.get("sub_type"), "link_ids": t["link_id_list"],
                                 "controller": synced.get(t["idx"], {}).get("intersection_controller_id"),
                                 "synced_group": synced.get(t["idx"], {}).get("idx")})
            self.arms[name] = Arm(
                name=name, bearing_deg=round(b, 1), entry_node=en, exit_node=pairing.get(en),
                entry_links=list(self.entry_links.get(en, [])),
                exit_links=list(self.exit_links.get(pairing.get(en), [])) if pairing.get(en) else [],
                stop_line=stop_line, node_on_stop_line=bool(nodes[en].get("on_stop_line")),
                car_signals=sigs)
        self.entry_to_arm = {a.entry_node: a.name for a in self.arms.values()}
        self.exit_to_arm = {a.exit_node: a.name for a in self.arms.values() if a.exit_node}

        # 이동(movement) = 교차로 내부 링크 1개
        self.movements: list[Movement] = []
        for i in self.junction_links:
            l = self.links[i]
            ent = [e for e in self.entry_links.get(l.from_node, [])]
            ext = [e for e in self.exit_links.get(l.to_node, [])]
            if not ent or not ext:
                self.warnings.append(f"교차로 링크 {i}: 진입 또는 진출 링크를 찾지 못함 (제외)")
                continue
            d = geo.wrap_deg(l.heading_end() - l.heading_start())
            geom = "straight" if abs(d) < thr else ("left" if d > 0 else "right")
            data_m = _norm_maneuver(l.related_signal)
            ok = (data_m == geom) if data_m else None
            if data_m and not ok:
                self.warnings.append(f"교차로 링크 {i}: MGeo related_signal={data_m} 이나 기하 판정={geom} (Δyaw={d:.0f}°)")
            self.movements.append(Movement(
                junction_link=i, entry_link=ent[0], exit_link=ext[0],
                entry_arm=self.entry_to_arm[l.from_node], exit_arm=self.exit_to_arm.get(l.to_node, "?"),
                maneuver=data_m or geom, maneuver_geometric=geom, yaw_delta_deg=round(d, 1),
                consistent=bool(ok) if ok is not None else True, length=l.length))
        self.movements.sort(key=lambda m: (m.entry_arm, m.maneuver))

        # 횡단보도 (AIMDrive MGeoMapLoader 의 변 중점 계산식 재사용)
        loader = self.data.loader
        self.crosswalks: dict[str, CrosswalkInfo] = {}
        tl_pt = {t["idx"]: np.asarray(t["point"][:2], float) for t in ex["traffic_light_set"]}
        for cid, cw in loader.crosswalk_set.items():
            polys, paths = {}, {}
            for sid in cw.get("single_crosswalk_list", []):
                sc = loader.singlecrosswalk_set.get(sid)
                if not sc:
                    continue
                pts = [list(p) for p in sc["points"]]
                if len(pts) >= 2 and pts[0][:2] == pts[-1][:2]:
                    pts = pts[:-1]
                polys[sid] = np.asarray(pts, float)[:, :2]
                paths[sid] = loader._crosswalk_spawn_info_from_points(sc["points"], sid)
            if not polys:
                continue
            cen = np.vstack(list(polys.values())).mean(axis=0)
            ends = np.vstack([[p[0], p[1]] for p in paths.values()] + [[p[2], p[3]] for p in paths.values()])
            ver = [bool(tid in tl_pt and np.min(np.linalg.norm(ends - tl_pt[tid], axis=1)) <= 6.0)
                   for tid in cw.get("ref_traffic_light_list", [])]
            self.crosswalks[cid] = CrosswalkInfo(cid, polys, paths, list(cw.get("ref_traffic_light_list", [])), ver, cen)
        # arm ↔ crosswalk (arm 앵커 = 진입노드·진출노드 중점, 가장 가까운 횡단보도, 1:1)
        cw_match = float(icfg.get("crosswalk_match_m", 12.0))
        cand = []
        for a in self.arms.values():
            pts = [nodes[a.entry_node]["point"][:2]] + ([nodes[a.exit_node]["point"][:2]] if a.exit_node else [])
            anchor = np.mean(np.asarray(pts, float), axis=0)
            for cid, cw in self.crosswalks.items():
                d = float(np.linalg.norm(cw.centroid - anchor))
                if d <= cw_match:
                    cand.append((d, a.name, cid))
        used_a, used_c = set(), set()
        for d, an, cid in sorted(cand):
            if an in used_a or cid in used_c:
                continue
            self.arms[an].crosswalk = cid
            self.crosswalks[cid].arm = an
            used_a.add(an); used_c.add(cid)
        for a in self.arms.values():
            if a.crosswalk is None:
                self.warnings.append(f"arm {a.name}: {cw_match}m 안에 매칭되는 횡단보도 없음")
        # 보행자 신호 위상: 횡단보도의 보행자 신호등 -> synced_traffic_light_set 그룹 -> 그 그룹의 교차로 링크 진입 접근로.
        # (K-City 실측: S 횡단보도는 W 그룹, E 횡단보도는 S 그룹 … = 횡단보도가 건너는 도로의 *직각* 접근로 그룹)
        synced = {sid: g for g in self.data.extra["synced_traffic_light_set"] for sid in g.get("signal_id_list", [])}
        jset = set(self.junction_links)
        for cw in self.crosswalks.values():
            arms = set()
            for sid in cw.ped_signal_ids:
                for lid in synced.get(sid, {}).get("link_id_list", []):
                    if lid in jset and self.links[lid].from_node in self.entry_to_arm:
                        arms.add(self.entry_to_arm[self.links[lid].from_node])
            if len(arms) == 1:
                cw.phase_arm = next(iter(arms))
            elif cw.arm:
                self.warnings.append(f"횡단보도 {cw.idx}: 보행자 신호등의 신호 그룹 접근로가 하나로 정해지지 않음 {sorted(arms)}")

    # ---- 4. drivable-area sanity
    def _mesh_validation(self):
        """도로 외곽 폴리곤이 ROI 에서 실제 주행면을 표현하는지: 대상 링크의 차선 가장자리 샘플 포함률."""
        self.mesh_coverage = None
        if self.drivable is None:
            self.warnings.append("road_mesh_out_line.json 없음 — 주행가능영역 검증 불가")
            return
        inside = tot = 0
        for lid, (role, _) in self.link_role.items():
            if role == "excluded":
                continue
            l = self.links[lid]
            p = l.points[:, :2]
            t = np.gradient(p, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            n = np.stack([-t[:, 1], t[:, 0]], 1)
            for s in (-1, 1):
                r = self.drivable.contains(p + s * (l.width / 2 - 0.1) * n)
                inside += int(r.sum()); tot += len(r)
        self.mesh_coverage = inside / max(tot, 1)
        if self.mesh_coverage < 0.97:
            self.warnings.append(f"주행가능 폴리곤이 대상 링크 차선 가장자리의 {self.mesh_coverage:.1%} 만 포함 (<97%)")

    # ---- API
    def routes_for(self, spawn_link: str) -> list[RoutePlan]:
        """spawn_link 에서 출발해 실제 MGeo 연결로 확인되는 직진/좌/우 경로 전부."""
        chain = self.spawn_chain.get(spawn_link)
        if chain is None:
            return []
        entry = chain[-1]
        ent_node = self.links[entry].to_node
        post = int(self.cfg.get("route", {}).get("post_exit_hops", 2))
        routes = []
        for m in self.movements:
            if m.entry_link != entry:
                continue
            links = list(chain) + [m.junction_link, m.exit_link] + self.continuation(m.exit_link, post)
            if not self.validate_route(links):
                continue
            routes.append(RoutePlan(m.maneuver, links, m.entry_arm, m.exit_arm, m.junction_link,
                                    entry, m.exit_link, sum(self.links[i].length for i in links)))
        return routes

    def validate_route(self, links: list) -> bool:
        if any(i not in self.links or self.links[i].is_lane_change for i in links):
            return False
        return all(b in self.graph.adj.get(a, []) for a, b in zip(links[:-1], links[1:]))

    def spawn_links(self) -> list[str]:
        return [i for i, (r, _) in self.link_role.items() if r == "spawn"]

    def in_roi_links(self, margin=None) -> list[str]:
        m = self.roi_margin if margin is None else margin
        return [i for i, l in self.links.items()
                if not l.is_lane_change and any(geo.roi_contains(self.hull, p, m) for p in l.points[:, :2])]

    # ---- report
    def describe(self) -> dict:
        L = self.links
        n = self.data.nodes

        def lk(i):
            l = L[i]
            return {"link_id": i, "from_node": l.from_node, "to_node": l.to_node,
                    "link_type": l.link_type, "length_m": round(l.length, 2),
                    "width_m": l.width, "max_speed": l.max_speed,
                    "yaw_start_deg": round(l.heading_start(), 1), "yaw_end_deg": round(l.heading_end(), 1),
                    "start_xyz": [round(float(v), 2) for v in l.points[0]],
                    "end_xyz": [round(float(v), 2) for v in l.points[-1]],
                    "n_centerline_points": len(l.points), "road_id": l.road_id}

        return {
            "intersection": self.name,
            "mgeo_root": str(self.data.root),
            "reference_points": {k: v.tolist() for k, v in self.ref_points.items()},
            "center_xy": [round(float(v), 2) for v in self.center],
            "road_id": {
                "values": self.road_ids,
                "note": ("MGeo 의 모든 link/surface_marking/traffic_light/traffic_sign 의 road_id 가 빈 문자열이고 "
                         "road_set.json 이 없어 Road ID 는 존재하지 않는다. 값을 만들어 내지 않았다. "
                         "대신 link_id 와 교차로 내부 링크 묶음(junction_links)으로 식별한다.")
                if not self.road_ids else "MGeo road_id"},
            "junction_links": [lk(i) for i in self.junction_links],
            "entry_nodes": self.entry_nodes, "exit_nodes": self.exit_nodes,
            "arms": [{
                "name": a.name, "bearing_deg": a.bearing_deg,
                "entry_node": a.entry_node, "exit_node": a.exit_node,
                "entry_node_xyz": [round(float(v), 2) for v in n[a.entry_node]["point"]],
                "entry_links": [lk(i) for i in a.entry_links],
                "exit_links": [lk(i) for i in a.exit_links],
                "stop_line": ({"idx": a.stop_line["idx"], "dist_to_entry_node_m": a.stop_line["dist_to_entry_node_m"],
                               "points": [[round(float(v), 2) for v in p] for p in a.stop_line["points"]]}
                              if a.stop_line else None),
                "node_on_stop_line": a.node_on_stop_line,
                "car_traffic_lights": a.car_signals,
                "crosswalk": a.crosswalk,
            } for a in self.arms.values()],
            "movements": [{
                "entry_arm": m.entry_arm, "entry_link": m.entry_link, "junction_link": m.junction_link,
                "exit_link": m.exit_link, "exit_arm": m.exit_arm, "maneuver": m.maneuver,
                "geometric_check": m.maneuver_geometric, "yaw_delta_deg": m.yaw_delta_deg,
                "consistent": m.consistent} for m in self.movements],
            "crosswalks": [{
                "crosswalk_id": c.idx, "arm": c.arm, "single_crosswalks": list(c.stripes),
                "pedestrian_signals": c.ped_signal_ids, "pedestrian_signal_near_crosswalk": c.ped_signal_verified,
                "stripe_paths": {sid: {"start_xy": [round(p[0], 2), round(p[1], 2)],
                                       "end_xy": [round(p[2], 2), round(p[3], 2)], "z": round(p[4], 2),
                                       "length_m": round(p[7], 2)} for sid, p in c.stripe_paths.items()},
                "polygons": {sid: np.round(poly, 2).tolist() for sid, poly in c.stripes.items()},
            } for c in self.crosswalks.values() if c.arm],
            "link_roles": {
                "spawn_eligible": sorted(i for i, (r, _) in self.link_role.items() if r == "spawn"),
                "route_only": sorted(i for i, (r, _) in self.link_role.items() if r == "route"),
                "excluded_in_roi": sorted(i for i in self.in_roi_links() if self.link_role[i][0] == "excluded"),
                "excluded_total": sum(1 for r, _ in self.link_role.values() if r == "excluded"),
            },
            "drivable_mesh_coverage": None if self.mesh_coverage is None else round(self.mesh_coverage, 4),
            "warnings": self.warnings,
        }
