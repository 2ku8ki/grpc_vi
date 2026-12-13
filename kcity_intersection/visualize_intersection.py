"""오프라인 검증 시각화 (MORAI 연결 불필요 = Dry-run).

색 규칙: 생성 가능 Link=초록, 제외 Link=회색, 차량 Spawn=파랑, 보행자 Spawn=주황.
경로 전용 링크(교차로 내부/진출/연장)는 spawn 대상이 아니므로 청록 점선으로 따로 표시한다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import geometry as geo

GREEN, GRAY, BLUE, ORANGE, TEAL, RED = "#2e9e44", "#a8a8a8", "#1f5fd6", "#ff8c00", "#00897b", "#d62728"


def _short(link_id: str) -> str:
    return link_id[-3:]


def _in_view(pts, lim, pad=0.0):
    x0, x1, y0, y1 = lim
    p = np.asarray(pts)[:, :2]
    return bool(((p[:, 0] >= x0 - pad) & (p[:, 0] <= x1 + pad) & (p[:, 1] >= y0 - pad) & (p[:, 1] <= y1 + pad)).any())


def _arrow(ax, pts, color, lw=1.2, zorder=5, frac=0.5, size=11):
    pts = np.asarray(pts)[:, :2]
    cum = geo.cumulative(pts)
    s = cum[-1] * frac
    i = max(1, int(np.searchsorted(cum, s)))
    a, b = pts[i - 1], pts[min(i, len(pts) - 1)]
    m = (a + b) / 2
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-9:
        return
    d = d / n
    ax.annotate("", xy=m + d * 0.6, xytext=m - d * 0.6,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=size), zorder=zorder)


def draw_detail(ax, sc, plan, candidates, lim, show_lanes=True):
    from matplotlib.patches import Polygon as MplPolygon
    imap, data = sc.imap, sc.data
    # 주행가능 영역: 구멍(연석/섬)을 연한 갈색으로, 외곽선을 얇게
    if imap.drivable is not None:
        ex = imap.drivable.exterior.vertices
        ax.plot(ex[:, 0], ex[:, 1], color="#6d6d6d", lw=0.8, zorder=1)
        for name, h in imap.drivable.holes:
            v = h.vertices
            if _in_view(v, lim):
                ax.add_patch(MplPolygon(v, closed=True, fc="#eadfc8", ec="#b59b6a", lw=0.6, zorder=1))
    if show_lanes:
        for b in data.lane_boundaries():
            pts = np.asarray(b["points"])
            if _in_view(pts, lim):
                ax.plot(pts[:, 0], pts[:, 1], color="#d9d9d9", lw=0.6, zorder=1)

    # 링크
    for lid, l in imap.links.items():
        role, why = imap.link_role[lid]
        if l.is_lane_change or not _in_view(l.points, lim):
            continue
        p = l.points
        if role == "spawn":
            ax.plot(p[:, 0], p[:, 1], color=GREEN, lw=4.0, solid_capstyle="round", zorder=3)
            _arrow(ax, p, "#145a24", lw=1.6, zorder=6)
        elif role == "route":
            ax.plot(p[:, 0], p[:, 1], color=TEAL, lw=2.0, ls="--", zorder=3)
            _arrow(ax, p, TEAL, zorder=6)
        else:
            ax.plot(p[:, 0], p[:, 1], color=GRAY, lw=1.4, zorder=2)
            _arrow(ax, p, GRAY, lw=0.8, zorder=2, size=8)
        mid = p[len(p) // 2]
        if lim[0] < mid[0] < lim[1] and lim[2] < mid[1] < lim[3]:
            ax.text(mid[0], mid[1], _short(lid), fontsize=6.5,
                    color={"spawn": "#0b3d17", "route": "#00574d"}.get(role, "#7a7a7a"),
                    ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

    # 횡단보도
    for cw in imap.crosswalks.values():
        if not cw.arm:
            continue
        for poly in cw.stripes.values():
            ax.add_patch(MplPolygon(poly, closed=True, fc="white", ec="black", lw=0.8, hatch="////", alpha=0.9, zorder=4))
        ax.text(cw.centroid[0], cw.centroid[1], cw.idx[-3:], fontsize=6.5, color="black", ha="center",
                va="center", zorder=9, bbox=dict(boxstyle="round,pad=0.1", fc="#ffffcc", ec="none", alpha=0.85))
    # 정지선
    for a in imap.arms.values():
        if a.stop_line:
            sp = a.stop_line["points"]
            ax.plot(sp[:, 0], sp[:, 1], color=RED, lw=3.2, zorder=7, solid_capstyle="butt")
            ax.text(sp[:, 0].mean(), sp[:, 1].mean(), f"{a.name}\nSL", fontsize=6.5, color=RED, ha="center",
                    va="center", zorder=9, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    # 신호등
    for a in imap.arms.values():
        for s in a.car_signals:
            ax.plot(*s["point"][:2], marker="s", color="black", ms=5, zorder=9)
            ax.text(s["point"][0], s["point"][1] + 1.0, s["id"][-3:], fontsize=6, ha="center", zorder=9)
    # 기준점 P1~P4 + ROI
    ring = np.vstack([imap.hull, imap.hull[:1]])
    ax.plot(ring[:, 0], ring[:, 1], color="black", lw=1.0, ls=":", zorder=10)
    for k, p in imap.ref_points.items():
        ax.plot(p[0], p[1], marker="+", color="black", ms=11, mew=2, zorder=11)
        ax.text(p[0] + 0.8, p[1] + 0.8, k, fontsize=9, fontweight="bold", zorder=11)

    # 차량 spawn 가능 위치 (격자 후보) — 파랑
    if candidates:
        c = np.array([[pose[0], pose[1]] for _, _, pose in candidates])
        ax.scatter(c[:, 0], c[:, 1], s=26, c=BLUE, alpha=0.85, edgecolors='white', linewidths=0.5, zorder=7)
    # 보행자 spawn 가능 위치 (횡단보도 시작/끝 후보) — 주황
    for cw in imap.crosswalks.values():
        if not cw.arm:
            continue
        for sx, sy, ex_, ey, *_ in cw.stripe_paths.values():
            ax.scatter([sx, ex_], [sy, ey], s=28, c=ORANGE, alpha=0.8, edgecolors='white', linewidths=0.5, zorder=7)

    # 계획
    if plan is not None:
        for v in plan.vehicles:
            route_pts = np.vstack([imap.links[i].points[:, :2] for i in v["route_links"]])
            ax.plot(route_pts[:, 0], route_pts[:, 1], color=BLUE, lw=1.3, ls=(0, (4, 2)), alpha=0.75, zorder=6)
            fp = np.asarray(v["footprint"])
            ax.add_patch(MplPolygon(fp, closed=True, fc=BLUE, ec="#0a2a73", lw=0.9, alpha=0.85, zorder=10))
            f = geo.unit(v["yaw_deg"])
            c0 = np.array([v["x"], v["y"]])
            ax.annotate("", xy=c0 + f * 3.2, xytext=c0, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2), zorder=12)
            tag = {"straight": "S", "left": "L", "right": "R"}[v["maneuver"]]
            b = v.get("behavior") and v["behavior"]["type"].replace("no_yield_to_waiting_pedestrian", "no_yield_wait").replace("no_yield_to_pedestrian", "no_yield").replace("run_red_light", "red_run")
            ax.text(fp[:, 0].mean(), fp[:, 1].mean() - 2.2, f"{v['vehicle_id'][-2:]}{tag}" + (f"\n{b}" if b else ""),
                    fontsize=6.5, color="#0a2a73", ha="center", va="top", zorder=13,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        for p in plan.pedestrians:
            a, b = np.array(p["start"][:2]), np.array(p["end"][:2])
            ax.annotate("", xy=b, xytext=a, zorder=12,
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.0,
                                        ls="-" if p["kind"] == "crosswalk" else (0, (3, 2))))
            ax.scatter([a[0]], [a[1]], s=55, c=ORANGE, edgecolors="black", linewidths=0.8, zorder=14)
            tag_p = {"crosswalk": "C", "waiting": f"W{p.get('wait_s', 0):.0f}s"}.get(p["kind"], "J")      # W<초> = 대기 시간
            ax.text(a[0], a[1] + 1.1, f"{p['ped_id'][-2:]}{tag_p}", fontsize=7,
                    color="#8a4b00", ha="center", zorder=14, fontweight="bold")
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.grid(alpha=0.2)
    ax.set_xlabel("X (m)  ENU"); ax.set_ylabel("Y (m)  ENU")


def draw_overview(ax, sc, lim):
    from matplotlib.collections import LineCollection
    imap = sc.imap
    segs = [l.points[:, :2] for l in imap.links.values() if not l.is_lane_change]
    ax.add_collection(LineCollection(segs, colors="#9a9a9a", linewidths=0.5))
    sp = [imap.links[i].points[:, :2] for i in imap.spawn_links()]
    ax.add_collection(LineCollection(sp, colors=GREEN, linewidths=2.0))
    x0, x1, y0, y1 = lim
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=RED, lw=1.5)
    ax.autoscale(); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
    ax.set_title("Full MGeo centerlines (R_KR_PG_KATRI)", fontsize=8)


def _info_text(sc, plan, issues):
    im = sc.imap
    L = ["Target intersection: %s" % im.name,
         "Road ID: (none — road_id is empty for all MGeo links)",
         "Junction links (%d): A219BS010###" % len(im.junction_links),
         "  " + ",".join(_short(i) for i in im.junction_links),
         ""]
    for a in im.arms.values():
        L.append(f"[{a.name}] entry {','.join(_short(i) for i in a.entry_links)} -> exit {','.join(_short(i) for i in a.exit_links)}"
                 f" | SL {a.stop_line['idx'][-3:] if a.stop_line else '-'} | TL {','.join(s['id'][-3:] for s in a.car_signals)}"
                 f" | CW {a.crosswalk[-3:] if a.crosswalk else '-'}")
    L += ["", "ID prefix: link=A219BS010###  stop line=B219BS010###", "TL=C119BS010###  CW=CW000###",
          f"drivable mesh coverage: {im.mesh_coverage:.1%}" if im.mesh_coverage is not None else ""]
    if plan is not None:
        L += ["", f"scenario={plan.scenario_type}  seed={plan.seed}", f"vehicles={len(plan.vehicles)}  peds={len(plan.pedestrians)}",
              f"plan sha256={plan.sha256()[:12]}", "validation: " + ("PASS" if not issues else f"FAIL ({len(issues)})")]
    return "\n".join(L)


def render(sc, plan=None, out_png=None, show=False, show_lanes=True, margin=14.0, cand_step=1.0):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams["axes.unicode_minus"] = False
    imap = sc.imap
    h = imap.hull
    lim = (h[:, 0].min() - margin, h[:, 0].max() + margin, h[:, 1].min() - margin, h[:, 1].max() + margin)
    issues = sc.validate(plan) if plan is not None else []
    cands = sc.vehicles.candidate_points(step=cand_step)

    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.6], height_ratios=[1, 1.15], wspace=0.08, hspace=0.12)
    ax_o = fig.add_subplot(gs[0, 0]); ax_t = fig.add_subplot(gs[1, 0]); ax_d = fig.add_subplot(gs[:, 1])
    draw_overview(ax_o, sc, lim)
    ax_t.axis("off")
    ax_t.text(0.0, 1.0, _info_text(sc, plan, issues), va="top", ha="left", family="monospace", fontsize=7.4,
              transform=ax_t.transAxes)
    draw_detail(ax_d, sc, plan, cands, lim, show_lanes=show_lanes)
    ax_d.set_title("K-City target intersection — spawn validation (dry-run)"
                   + (f" | {plan.scenario_type} seed={plan.seed}" if plan else ""), fontsize=11)
    handles = [
        Line2D([0], [0], color=GREEN, lw=4, label="Spawn-eligible link (entry)"),
        Line2D([0], [0], color=TEAL, lw=2, ls="--", label="Route-only link (junction / exit / continuation)"),
        Line2D([0], [0], color=GRAY, lw=1.4, label="Excluded link (not connected to target)"),
        Line2D([0], [0], marker="o", color="w", mfc=BLUE, alpha=0.5, ms=6, label="Vehicle spawn candidates (grid)"),
        Patch(fc=BLUE, ec="#0a2a73", label="Planned vehicle (OBB, white arrow = yaw)"),
        Line2D([0], [0], color=BLUE, lw=1.3, ls="--", label="Planned NPC route (S/L/R)"),
        Line2D([0], [0], marker="o", color="w", mfc=ORANGE, ms=6, alpha=0.5, label="Pedestrian spawn candidates (crosswalk ends)"),
        Line2D([0], [0], color=ORANGE, lw=2, label="Pedestrian crosswalk path (C)"),
        Line2D([0], [0], color=ORANGE, lw=2, ls=(0, (3, 2)), label="Pedestrian jaywalk path (J)"),
        Line2D([0], [0], color=RED, lw=3, label="Stop line"),
        Patch(fc="white", ec="black", hatch="////", label="Crosswalk"),
        Line2D([0], [0], marker="s", color="w", mfc="black", ms=6, label="Car traffic light"),
        Patch(fc="#eadfc8", ec="#b59b6a", label="Non-drivable (curb / island)"),
        Line2D([0], [0], marker="+", color="black", ls=":", ms=9, label="P1-P4 / ROI"),
    ]
    ax_d.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.92, ncol=1)
    out = None
    if out_png:
        out = Path(out_png)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out, issues


def main(argv=None):
    from .intersection_scenario import DEFAULT_CONFIG, IntersectionScenario, ScenarioType, _resolve
    ap = argparse.ArgumentParser(description="교차로/Spawn 오프라인 검증 시각화")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--scenario", default=None, choices=[t.value for t in ScenarioType],
                    help="지정하면 해당 시나리오 계획을 같이 그린다 (없으면 지도/spawn 가능 위치만)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-lanes", action="store_true")
    a = ap.parse_args(argv)
    sc = IntersectionScenario.from_config(a.config)
    plan = sc.generate(a.scenario, a.seed) if a.scenario else None
    out = a.out or (_resolve(sc.cfg["paths"]["output_dir"]) / (f"intersection_{a.scenario}_seed{plan.seed}.png" if plan else "intersection_map.png"))
    out, issues = render(sc, plan, out, show=a.show, show_lanes=not a.no_lanes)
    print(f"saved: {out}")
    if issues:
        print("VALIDATION ISSUES:", *issues, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
