"""정지선 통과 분석 — 신호위반·우회전 위반 규칙이 공유한다 (궤적은 한 번만 분석).

차량 트랙마다:
  1) 접근로 배정: 차량 앞부분이 어떤 접근로 정지선 앞 approach_length_m 이내, 정지선 길이 + lateral_margin_m 폭의
     통로 안에 있고, 진행 방향이 진입 방향과 heading_tolerance_deg 이내.
  2) 정지선 통과: 앞부분(지면 기준점 + 진입 방향 × front_offset_m)의 정지선 부호 거리가 음 → 0 이상으로 바뀌는 순간.
     두 프레임 사이를 선형 보간해 통과 시각을 구하고, 그 시각의 *실제* 신호 상태를 provider 에서 읽어 둔다.
  3) 통과 후 기동 판정
     a) 진입 방향 대비 진행 방향(트랙 heading) 변화 ≥ turn_threshold_deg 면 좌/우회전 (ENU 반시계 + = 좌).
     b) 정지선에서 straight_decision_m 이상 나아가면 '변위 방향'으로 정한다: 통과 지점 → 현재 위치 벡터가
        진입 방향과 이루는 각(chord)이 ≤ -chord_turn_deg 면 우회전, ≥ +chord_turn_deg 면 좌회전, 그 사이면 직진.
     c) 그 전에 트랙이 끝나거나 maneuver_timeout_s 가 지나면, 정지선에서 chord_min_m 이상 나아간 경우에 한해
        마지막 위치의 chord 로 b) 와 같이 정하고, 아니면 'unresolved'.
     (K-City 교차로의 우회전은 정지선 뒤 ~10 m 까지 거의 직진하다 꺾고, 카메라 트랙은 보통 10~14 m 에서 끝난다.
      예전처럼 8 m 에서 heading 변화 ≤ 20° 를 직진으로 확정하면 우회전 차량을 직진 신호위반으로 잡았다.
      heading 은 지연·화면 가장자리 잡음이 커서, 작은 각도 판정에는 chord 를 쓴다.)
     d) 박스가 화면 가장자리(edge_margin_px 이내)에 닿은 프레임은 기동 판정에 쓰지 않는다. 화면 아래로 빠져나가는
        차량은 박스 하단이 잘려 지면 기준점이 멈추고 옆으로 미끄러져, 직진 차량이 우회전처럼 보였다
        (obs38 signal_violation_seed61218 cam4: 하단 480 px 에 닿은 뒤 heading −30°, chord −2.4°).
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
    chord_deg: float | None = None              # 통과 지점 → 판정 위치 변위 방향 - 진입 방향 (deg, + = 좌)


class StopLineMonitor:
    def __init__(self, front_offset_m=2.0, approach_length_m=30.0, lateral_margin_m=1.0,
                 heading_tolerance_deg=45.0, turn_threshold_deg=45.0, straight_decision_m=8.0,
                 straight_tolerance_deg=None, maneuver_timeout_s=10.0, chord_turn_deg=1.5, chord_min_m=8.0,
                 edge_margin_px=2.0, **_ignored):
        self.front_offset_m = float(front_offset_m)
        self.approach_length_m = float(approach_length_m)
        self.lateral_margin_m = float(lateral_margin_m)
        self.heading_tol = float(heading_tolerance_deg)
        self.turn_threshold = float(turn_threshold_deg)
        self.straight_decision_m = float(straight_decision_m)
        self.chord_turn_deg = float(chord_turn_deg)
        self.chord_min_m = float(chord_min_m)
        self.edge_margin_px = float(edge_margin_px)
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
                if self._clipped(tr, ctx.env.image_size):
                    continue                                  # 잘린 박스의 지면점은 믿을 수 없다
                st["last_p"] = p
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
                st["last_p"] = p
                self.crossings.append(cr)
                self._resolve(cr, arm, tr, p, t)
            elif prev is None and sd >= 0:
                st.update(arm=None)                              # 처음 본 위치가 이미 정지선 너머 — 통과 시점 모름
                continue
            st["prev"] = (t, sd)
        for tr in ctx.removed:
            st = self.state.pop(tr.track_id, None)
            if st and st["crossing"] is not None and st["crossing"].maneuver is None:
                cr = st["crossing"]
                cr.maneuver = self._by_chord(cr, geom.arms[cr.arm], st.get("last_p"), final=True)
                cr.maneuver_t = ctx.timestamp
                self.newly_resolved.append(cr)

    def _clipped(self, tr, size) -> bool:
        if size is None or tr.last is None or getattr(tr.last, "bbox", None) is None:
            return False
        x0, y0, x1, y1 = (float(v) for v in tr.last.bbox[:4])
        m, (w, h) = self.edge_margin_px, size
        return x0 <= m or y0 <= m or x1 >= w - 1 - m or y1 >= h - 1 - m

    def _by_chord(self, cr: Crossing, arm, p, final: bool) -> str | None:
        """통과 지점 → p 변위 방향으로 기동을 정한다. final 이 아니면 straight_decision_m, final 이면 chord_min_m 이상 나아가야 한다."""
        if p is None:
            return "unresolved" if final else None
        if arm.signed_distance(p) < (self.chord_min_m if final else self.straight_decision_m):
            return "unresolved" if final else None
        v = np.asarray(p, float)[:2] - np.asarray(cr.ground_point, float)[:2]
        c = wrap_deg(np.degrees(np.arctan2(v[1], v[0])) - arm.entry_heading_deg)
        cr.chord_deg = round(float(c), 2)
        if c <= -self.chord_turn_deg:
            return "right"
        if c >= self.chord_turn_deg:
            return "left"
        return "straight"

    def _resolve(self, cr: Crossing, arm, tr, p, t):
        if tr.heading is not None:
            d = wrap_deg(tr.heading - arm.entry_heading_deg)
            cr.heading_change_deg = round(d, 1)
            if abs(d) >= self.turn_threshold:
                cr.maneuver = "left" if d > 0 else "right"
        if cr.maneuver is None:
            cr.maneuver = self._by_chord(cr, arm, p, final=False)
        if cr.maneuver is None and t - cr.t_cross > self.maneuver_timeout_s:
            cr.maneuver = self._by_chord(cr, arm, p, final=True)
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
                        "heading_change_deg": c.heading_change_deg, "chord_deg": c.chord_deg,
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
