"""정지선 통과 분석 — 신호위반·우회전 위반 규칙이 공유한다 (궤적은 한 번만 분석).

차량 트랙마다:
  1) 접근로 배정: 차량 앞부분이 어떤 접근로 정지선 앞 approach_length_m 이내, 정지선 길이 + lateral_margin_m 폭의
     통로 안에 있고, 진행 방향이 진입 방향과 heading_tolerance_deg 이내.
  2) 정지선 통과: 앞부분(지면 기준점 + 진입 방향 × front_offset_m)의 정지선 부호 거리가 음 → 0 이상으로 바뀌는 순간.
     두 프레임 사이를 선형 보간해 통과 시각을 구하고, 그 시각의 *실제* 신호 상태를 provider 에서 읽어 둔다.
  3) 통과 후 기동 판정: 진입 방향 대비 진행 방향 변화 ≥ turn_threshold_deg 면 좌/우회전(ENU 반시계 + = 좌),
     정지선에서 straight_decision_m 이상 진행하는 동안 변화 ≤ straight_tolerance_deg 면 직진.
     maneuver_timeout_s 안에 못 정하거나 트랙이 끝나면 'unresolved'.
통과 전 접근 구간의 (시각, 정지선 거리, 속도) 를 저장해 우회전 일시정지 여부 판단에 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base_rule import RuleContext, as_xy, wrap_deg


@dataclass
class Crossing:
    track_id: int
    arm: str
    t_cross: float
    frame_index: int
    front_point: list
    ground_point: list
    image_point: list                           # 통과 프레임의 영상 지면점 (px)
    speed_kph: float | None
    signal: object | None                       # SignalState | None (통과 시각의 실제 신호)
    approach: list = field(default_factory=list)    # [(t, signed_dist_m, speed_kph|None)]
    maneuver: str | None = None
    maneuver_t: float | None = None
    heading_change_deg: float | None = None


class StopLineMonitor:
    def __init__(self, front_offset_m=2.0, approach_length_m=30.0, lateral_margin_m=1.0,
                 heading_tolerance_deg=45.0, turn_threshold_deg=45.0, straight_decision_m=8.0,
                 straight_tolerance_deg=20.0, maneuver_timeout_s=10.0, **_ignored):
        self.front_offset_m = float(front_offset_m)
        self.approach_length_m = float(approach_length_m)
        self.lateral_margin_m = float(lateral_margin_m)
        self.heading_tol = float(heading_tolerance_deg)
        self.turn_threshold = float(turn_threshold_deg)
        self.straight_decision_m = float(straight_decision_m)
        self.straight_tol = float(straight_tolerance_deg)
        self.maneuver_timeout_s = float(maneuver_timeout_s)
        self.state: dict[int, dict] = {}
        self.crossings: list[Crossing] = []
        self.newly_resolved: list[Crossing] = []

    def _front(self, arm, p):
        return p + arm.entry_dir * self.front_offset_m

    def _heading_ok(self, arm, heading) -> bool:
        return heading is None or abs(wrap_deg(heading - arm.entry_heading_deg)) <= self.heading_tol

    def _in_corridor(self, arm, front) -> bool:
        sd = arm.signed_distance(front)
        return -self.approach_length_m <= sd < 0 and arm.lateral_excess(front) <= self.lateral_margin_m

    def update(self, ctx: RuleContext):
        self.newly_resolved = []
        geom = ctx.env.map
        for tr in ctx.tracks:
            if tr.class_name != "vehicle" or tr.world_position is None:
                continue
            p = as_xy(tr.world_position)
            st = self.state.setdefault(tr.track_id, {"arm": None, "prev": None, "approach": [], "crossing": None})
            t = tr.last.timestamp
            cr: Crossing | None = st["crossing"]
            if cr is not None:
                if cr.maneuver is None:
                    self._resolve(cr, geom.arms[cr.arm], tr, p, t)
                continue
            # 접근로 배정 / 유지
            if st["arm"] is None:
                cands = [(abs(a.signed_distance(self._front(a, p))), a) for a in geom.arms.values()
                         if self._in_corridor(a, self._front(a, p)) and self._heading_ok(a, tr.heading)]
                if cands:
                    st["arm"] = min(cands, key=lambda c: c[0])[1].name
                    st["prev"], st["approach"] = None, []
            if st["arm"] is None:
                continue
            arm = geom.arms[st["arm"]]
            front = self._front(arm, p)
            sd = arm.signed_distance(front)
            lat_ok = arm.lateral_excess(front) <= self.lateral_margin_m
            if (not lat_ok and sd < 0) or sd < -self.approach_length_m - 5.0 or not self._heading_ok(arm, tr.heading):
                st.update(arm=None, prev=None, approach=[])     # 접근로를 벗어남 → 다시 배정
                continue
            prev = st["prev"]
            if sd < 0:
                st["approach"].append((t, sd, tr.speed_kph))
            elif prev is not None and prev[1] < 0 and lat_ok:
                t0, sd0 = prev
                tc = t0 + (0.0 - sd0) / max(sd - sd0, 1e-9) * (t - t0)
                sig = ctx.env.signals.state(arm.name, tc) if ctx.env.signals is not None else None
                cr = Crossing(tr.track_id, arm.name, round(tc, 4), ctx.frame_index,
                              [round(float(v), 3) for v in front], [round(float(v), 3) for v in p],
                              [round(float(v), 1) for v in tr.last.ground_px],
                              None if tr.speed_kph is None else round(tr.speed_kph, 2), sig, list(st["approach"]))
                st["crossing"] = cr
                self.crossings.append(cr)
                self._resolve(cr, arm, tr, p, t)
            elif prev is None and sd >= 0:
                st.update(arm=None)                              # 처음 본 위치가 이미 정지선 너머 — 통과 시점 모름
                continue
            st["prev"] = (t, sd)
        for tr in ctx.removed:
            st = self.state.pop(tr.track_id, None)
            if st and st["crossing"] is not None and st["crossing"].maneuver is None:
                st["crossing"].maneuver = "unresolved"
                st["crossing"].maneuver_t = ctx.timestamp
                self.newly_resolved.append(st["crossing"])

    def _resolve(self, cr: Crossing, arm, tr, p, t):
        if tr.heading is not None:
            d = wrap_deg(tr.heading - arm.entry_heading_deg)
            cr.heading_change_deg = round(d, 1)
            if abs(d) >= self.turn_threshold:
                cr.maneuver = "left" if d > 0 else "right"
            elif arm.signed_distance(p) >= self.straight_decision_m and abs(d) <= self.straight_tol:
                cr.maneuver = "straight"
        if cr.maneuver is None and t - cr.t_cross > self.maneuver_timeout_s:
            cr.maneuver = "unresolved"
        if cr.maneuver is not None:
            cr.maneuver_t = round(t, 4)
            self.newly_resolved.append(cr)

    def approach_observed_s(self, cr: Crossing) -> float:
        return cr.t_cross - cr.approach[0][0] if cr.approach else 0.0

    def stop_run_s(self, cr: Crossing, stop_kph: float, within_m: float) -> float:
        """정지선 앞 within_m 이내에서 속도 ≤ stop_kph 가 이어진 가장 긴 시간(s)."""
        best, start, last_t = 0.0, None, None
        for t, sd, v in cr.approach:
            if sd >= -within_m and v is not None and v <= stop_kph:
                start = t if start is None else start
                last_t = t
                best = max(best, last_t - start)
            else:
                start = None
        return best

    def to_dicts(self) -> list:
        out = []
        for c in self.crossings:
            out.append({"track_id": c.track_id, "arm": c.arm, "t_cross": c.t_cross, "frame_index": c.frame_index,
                        "front_point": c.front_point, "speed_kph": c.speed_kph, "maneuver": c.maneuver,
                        "heading_change_deg": c.heading_change_deg,
                        "approach_observed_s": round(self.approach_observed_s(c), 3),
                        "signal": None if c.signal is None else c.signal.to_dict()})
        return out


def signal_evidence(cr: Crossing, maneuver: str, bits=None) -> dict | None:
    if cr.signal is None:
        return None
    d = cr.signal.to_dict(bits) if bits else cr.signal.to_dict()
    d["phase_for_maneuver"] = cr.signal.phase(maneuver, bits) if bits else cr.signal.phase(maneuver)
    d["checked_at"] = cr.t_cross
    return d


def front_world(cr: Crossing) -> np.ndarray:
    return np.asarray(cr.front_point, float)
