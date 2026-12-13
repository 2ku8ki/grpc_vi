"""③ 무단횡단.

판정: 보행자 지면 좌표가 도로 영역 안이면서 횡단보도(줄무늬 + crosswalk_margin_m) 밖인 구간이 이어지는 동안,
  - 그 구간의 경과 시간 ≥ min_duration_s
  - 구간 시작점 대비, 가장 가까운 차로 방향에 *수직인* 이동 거리 ≥ min_cross_distance_m  (도로를 가로지름)
  - 구간 평균 이동 속도 ≥ min_speed_mps                                               (서 있는 사람 제외)
을 모두 만족하면 위반. 도로 밖으로 나가거나 횡단보도에 들어가면 구간을 다시 시작한다.
→ 도로 근처(또는 가장자리)에 서 있기만 하거나, 차로를 따라 걷기만 하는 보행자는 위반이 아니다.
"""
from __future__ import annotations

import numpy as np

from .base_rule import BaseRule, RuleContext, as_xy


class JaywalkingRule(BaseRule):
    name = "jaywalking"
    violation_type = "jaywalking"
    applies_to = ("pedestrian",)
    requires = ("calibration", "map")

    def __init__(self, params=None):
        super().__init__(params)
        self.runs: dict[int, dict | None] = {}
        self.done: set[int] = set()

    def update(self, ctx: RuleContext):
        out = []
        geom = ctx.env.map
        margin = float(self.p.get("crosswalk_margin_m", 0.5))
        min_dur = float(self.p.get("min_duration_s", 1.0))
        min_cross = float(self.p.get("min_cross_distance_m", 2.0))
        min_speed = float(self.p.get("min_speed_mps", 0.3))
        for tr in ctx.tracks:
            if tr.class_name != "pedestrian" or tr.world_position is None or tr.track_id in self.done:
                continue
            p, t = as_xy(tr.world_position), tr.last.timestamp
            on_road = geom.road_contains(p)
            cw = geom.crosswalk_at(p, margin)
            if not on_road or cw is not None:
                if self.runs.get(tr.track_id) is not None:
                    self.diag["runs_reset_" + ("crosswalk" if cw else "off_road")] += 1
                self.runs[tr.track_id] = None
                continue
            run = self.runs.get(tr.track_id)
            if run is None:
                d = geom.lane_direction(p)
                self.runs[tr.track_id] = {"t0": t, "p0": p, "last": p, "path": 0.0,
                                          "lane_dir": d if d is not None else np.array([1.0, 0.0])}
                continue
            run["path"] += float(np.linalg.norm(p - run["last"]))
            run["last"] = p
            dur = t - run["t0"]
            disp = p - run["p0"]
            ld = run["lane_dir"]
            perp = float(np.linalg.norm(disp - np.dot(disp, ld) * ld))
            speed = run["path"] / dur if dur > 0 else 0.0
            if dur >= min_dur and perp >= min_cross and speed >= min_speed:
                self.done.add(tr.track_id)
                out.append(self.candidate(
                    tr, ctx, speed_kph=speed * 3.6, entered_road_at=round(run["t0"], 4),
                    start_world=[round(float(v), 3) for v in run["p0"]], duration_s=round(dur, 3),
                    cross_distance_m=round(perp, 3), path_length_m=round(run["path"], 3),
                    avg_speed_mps=round(speed, 3), lane_direction=[round(float(v), 3) for v in ld],
                    nearest_crosswalk_margin_m=margin,
                    reason=f"횡단보도 밖 도로를 {perp:.1f} m 가로질러 이동 ({dur:.1f}s, {speed:.2f} m/s)"))
        for tr in ctx.removed:
            self.runs.pop(tr.track_id, None)
        return out
