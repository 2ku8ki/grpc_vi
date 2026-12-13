"""④ 교차로 우회전 위반 — 적색 신호에서 정지선 앞 일시정지 없이 우회전.

판정: 정지선 통과 시각의 실제 신호가 적색(직진 기준)이고, 통과 후 궤적이 우회전이며,
통과 전 정지선 앞 stop_check_distance_m 이내에서 속도 ≤ stop_speed_kph 가 stop_min_duration_s 이상 이어진 적이 없으면 위반.
정지선 앞 접근을 min_approach_observed_s 이상 보지 못했으면(화면에 늦게 들어옴) 정지 여부를 알 수 없으므로 판단하지 않는다.
일반 신호위반(red_light)과 별도 이벤트다.
"""
from __future__ import annotations

from .base_rule import BaseRule, RuleContext
from .stop_line import signal_evidence


class RightTurnRule(BaseRule):
    name = "right_turn"
    violation_type = "right_turn_red_no_stop"
    requires = ("calibration", "map", "signal")
    uses_stop_line = True

    def update(self, ctx: RuleContext):
        out = []
        tracks = {t.track_id: t for t in ctx.tracks + ctx.removed}
        bits = ctx.env.signals.bits
        stop_kph = float(self.p.get("stop_speed_kph", 3.0))
        stop_s = float(self.p.get("stop_min_duration_s", 0.3))
        within = float(self.p.get("stop_check_distance_m", 10.0))
        min_obs = float(self.p.get("min_approach_observed_s", 0.5))
        mon = ctx.stop_line
        for cr in mon.newly_resolved:
            if cr.maneuver != "right":
                continue
            phase = "unknown" if cr.signal is None else cr.signal.phase("right", bits)
            self.diag[f"right_turns_{phase}"] += 1
            if phase != "red" or cr.track_id not in tracks:
                continue
            observed = mon.approach_observed_s(cr)
            if observed < min_obs:
                self.diag["skipped_insufficient_approach_observation"] += 1
                continue
            run = mon.stop_run_s(cr, stop_kph, within)
            if run >= stop_s:
                self.diag["stopped_before_turn"] += 1
                continue
            speeds = [v for _, sd, v in cr.approach if sd >= -within and v is not None]
            out.append(self.candidate(
                tracks[cr.track_id], ctx, timestamp=cr.t_cross, frame_index=cr.frame_index,
                position_world=cr.front_point, position_image=cr.image_point, speed_kph=cr.speed_kph, signal=signal_evidence(cr, "right", bits),
                arm=cr.arm, maneuver="right", heading_change_deg=cr.heading_change_deg,
                longest_stop_s=round(run, 3), min_approach_speed_kph=None if not speeds else round(min(speeds), 2),
                stop_rule={"stop_speed_kph": stop_kph, "stop_min_duration_s": stop_s, "within_m": within},
                approach_observed_s=round(observed, 3),
                reason=f"{cr.arm} 접근로 적색({cr.signal.raw_color})에서 정지선 앞 일시정지 없이 우회전 "
                       f"(최장 정지 {run:.2f}s < {stop_s}s)"))
        return out
