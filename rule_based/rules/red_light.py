"""① 신호위반 (직진·좌회전).

판정: 차량이 접근로에 배정되어 있고(진입 통로 + 진행 방향 일치), 앞부분이 정지선을 통과한 시각의
*실제* 신호(provider)가 그 기동(직진/좌회전) 기준 적색이면 위반. 우회전은 right_turn 규칙이 따로 판단한다.
신호를 모르면(unknown) 판단하지 않는다. 기동을 끝내 못 정한 통과(unresolved)는 기본적으로 보고하지 않는다
(우회전 차량을 신호위반으로 오판하지 않도록) — report_unresolved: true 면 maneuver=unresolved 로 보고.
"""
from __future__ import annotations

from .base_rule import BaseRule, RuleContext
from .stop_line import signal_evidence


class RedLightRule(BaseRule):
    name = "red_light"
    violation_type = "red_light"
    requires = ("calibration", "map", "signal")
    uses_stop_line = True

    def update(self, ctx: RuleContext):
        out = []
        tracks = {t.track_id: t for t in ctx.tracks + ctx.removed}
        bits = ctx.env.signals.bits
        for cr in ctx.stop_line.newly_resolved:
            m = cr.maneuver
            if m == "right":
                continue
            if m == "unresolved" and not self.p.get("report_unresolved", False):
                self.diag["skipped_unresolved_maneuver"] += 1
                continue
            phase = "unknown" if cr.signal is None else cr.signal.phase("straight" if m == "unresolved" else m, bits)
            self.diag[f"crossings_{phase}"] += 1
            if phase != "red" or cr.track_id not in tracks:
                continue
            out.append(self.candidate(
                tracks[cr.track_id], ctx, timestamp=cr.t_cross, frame_index=cr.frame_index,
                position_world=cr.front_point, position_image=cr.image_point, speed_kph=cr.speed_kph,
                signal=signal_evidence(cr, "straight" if m == "unresolved" else m, bits),
                arm=cr.arm, maneuver=m, crossing="front_point_crossed_stop_line",
                front_point=cr.front_point, ground_point=cr.ground_point,
                heading_change_deg=cr.heading_change_deg,
                reason=f"{cr.arm} 접근로 정지선을 실제 신호 적색({cr.signal.raw_color})에서 통과, 기동={m}"))
        return out
