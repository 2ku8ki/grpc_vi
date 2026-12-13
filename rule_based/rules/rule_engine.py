"""Rule Engine + Event Manager.

RuleEngine: 설정에서 켜진 규칙을 만들고, 필요한 입력(보정/지도/신호/제한속도)이 없는 규칙은 이유와 함께 비활성화한다.
            프레임마다 정지선 분석(공유) → 각 규칙 → EventManager 순서로 실행한다.
EventManager: (track_id, 위반 유형) 당 한 번만 기록한다. 같은 차량에서 같은 위반이 반복 검출돼도 중복 이벤트가 생기지 않는다.
"""
from __future__ import annotations

from collections import Counter

from .base_rule import BaseRule, RuleContext, RuleEnvironment, ViolationCandidate
from .jaywalking import JaywalkingRule
from .red_light import RedLightRule
from .right_turn import RightTurnRule
from .speeding import SpeedingRule
from .stop_line import StopLineMonitor

RULE_REGISTRY: dict[str, type[BaseRule]] = {
    "red_light": RedLightRule,
    "speeding": SpeedingRule,
    "jaywalking": JaywalkingRule,
    "right_turn": RightTurnRule,
}


class EventManager:
    def __init__(self):
        self.events: list[dict] = []
        self._by_key: dict[tuple, dict] = {}
        self._cands: dict[tuple, ViolationCandidate] = {}
        self.duplicates = Counter()

    def add(self, c: ViolationCandidate) -> dict | None:
        key = (c.track_id, c.violation_type)
        if key in self._by_key:
            self.duplicates[c.violation_type] += 1
            return None
        ev = {"event_id": len(self.events) + 1, "track_id": c.track_id, "class_name": c.class_name,
              "violation_type": c.violation_type, "timestamp_s": c.timestamp, "frame_index": c.frame_index,
              "position_world": c.position_world, "position_image": c.position_image, "speed_kph": c.speed_kph,
              "signal": c.signal, "evidence": c.evidence, "rule": c.rule}
        self._by_key[key] = ev
        self._cands[key] = c
        self.events.append(ev)
        return ev

    def has(self, track_id: int, violation_type: str) -> bool:
        return (track_id, violation_type) in self._by_key

    def finalize(self) -> list[dict]:
        """규칙이 기록 후 갱신한 근거(예: 최고 속도)를 반영한다."""
        for key, ev in self._by_key.items():
            ev["evidence"] = self._cands[key].evidence
        return self.events


class RuleEngine:
    def __init__(self, rules_cfg: dict, stop_line_cfg: dict, env: RuleEnvironment):
        self.env = env
        self.rules: list[BaseRule] = []
        self.disabled: dict[str, list[str]] = {}
        self.warnings: list[str] = []
        for name, params in (rules_cfg or {}).items():
            params = dict(params or {})
            if not params.pop("enabled", True):
                self.disabled[name] = ["설정에서 비활성화"]
                continue
            cls = RULE_REGISTRY.get(name)
            if cls is None:
                raise ValueError(f"알 수 없는 규칙: {name} (등록: {sorted(RULE_REGISTRY)})")
            rule = cls(params)
            miss = rule.missing_requirements(env)
            if miss:
                self.disabled[name] = miss
                self.warnings.append(f"규칙 '{name}' 비활성화: {', '.join(miss)}")
            else:
                self.rules.append(rule)
        self.stop_line = (StopLineMonitor(**(stop_line_cfg or {}))
                          if any(r.uses_stop_line for r in self.rules) else None)
        self.events = EventManager()

    def update(self, frame_index: int, timestamp: float, tracks: list, removed: list) -> list[dict]:
        ctx = RuleContext(frame_index, timestamp, tracks, removed, self.env, self.stop_line)
        if self.stop_line is not None:
            self.stop_line.update(ctx)
        new = []
        for rule in self.rules:
            for c in rule.update(ctx):
                ev = self.events.add(c)
                if ev is not None:
                    new.append(ev)
                    for tr in tracks + removed:
                        if tr.track_id == c.track_id:
                            tr.violations.append(c.violation_type)
        return new

    def describe(self) -> dict:
        return {"active": [r.name for r in self.rules], "disabled": self.disabled,
                "diagnostics": {r.name: r.diagnostics() for r in self.rules},
                "duplicates_suppressed": dict(self.events.duplicates),
                "stop_line_crossings": self.stop_line.to_dicts() if self.stop_line else []}
