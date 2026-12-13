"""② 속도위반.

판정: 차량 지면 좌표가 제한속도 구역(진입·교차로·진출 차로) 안이고, 추적 궤적으로 계산한 실제 속도가
limit_kph + tolerance_kph 를 min_duration_s 이상 *연속으로* 넘으면 위반 (좌표 잡음 순간값 오탐 방지).
제한속도: rules.speeding.limit_kph 가 있으면 그 값, 없으면 intersection_config.yaml speed_zone.limit_kph.
이벤트는 트랙당 한 번 기록하고, 이후 초과가 계속되면 최고 속도만 갱신한다.
"""
from __future__ import annotations

from .base_rule import BaseRule, RuleContext


class SpeedingRule(BaseRule):
    name = "speeding"
    violation_type = "speeding"
    requires = ("calibration", "map", "speed_limit")

    def __init__(self, params=None):
        super().__init__(params)
        self.state: dict[int, dict] = {}

    def update(self, ctx: RuleContext):
        out = []
        limit = float(ctx.env.speed_limit_kph)
        thr = limit + float(self.p.get("tolerance_kph", 0.0))
        min_dur = float(self.p.get("min_duration_s", 1.0))
        for tr in ctx.tracks:
            if tr.class_name != "vehicle":
                continue
            st = self.state.setdefault(tr.track_id, {"since": None, "peak": 0.0, "peak_t": None, "event": None})
            v, p = tr.speed_kph, tr.world_position
            over = v is not None and p is not None and v > thr and ctx.env.map.speed_zone_contains(p)
            if not over:
                st["since"] = None
                continue
            t = tr.last.timestamp
            if st["since"] is None:
                st["since"], st["peak"], st["peak_t"] = t, 0.0, None
            if v > st["peak"]:
                st["peak"], st["peak_t"] = v, t
                if st["event"] is not None:
                    st["event"].evidence.update(peak_speed_kph=round(v, 2), peak_t=round(t, 4))
            if st["event"] is None and t - st["since"] >= min_dur:
                st["event"] = self.candidate(
                    tr, ctx, speed_kph=v, limit_kph=limit, tolerance_kph=thr - limit,
                    over_since=round(st["since"], 4), sustained_s=round(t - st["since"], 3),
                    peak_speed_kph=round(st["peak"], 2), peak_t=round(st["peak_t"], 4),
                    zone="entry/junction/exit lanes",
                    reason=f"제한 {limit:g} km/h 구역에서 {t - st['since']:.2f}s 연속 초과 (현재 {v:.1f} km/h)")
                out.append(st["event"])
        for tr in ctx.removed:
            self.state.pop(tr.track_id, None)
        return out
