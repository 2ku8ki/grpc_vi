"""Rule 인터페이스.

새 위반 유형 추가: BaseRule 을 상속해 `name`, `violation_type`, `applies_to`, `requires` 를 정하고
`update(ctx)` 에서 ViolationCandidate 목록을 돌려준 뒤 rule_engine.RULE_REGISTRY 에 등록하고
rule_based.yaml rules.<name> 에 설정을 둔다. (예: 보행자 양보 위반, 불법주정차)

requires 항목
  calibration : Homography (실제 거리·속도·지면 좌표)
  map         : MGeo 지도 기하 (정지선/횡단보도/도로 영역)
  signal      : 실제 신호 상태 provider
  speed_limit : 제한속도
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RuleEnvironment:
    map: object | None                 # MapGeometry
    signals: object                    # SignalProvider
    calibrated: bool
    speed_limit_kph: float | None
    image_size: tuple | None = None    # (W, H) px — 첫 프레임에서 채운다. 화면 가장자리에 잘린 박스 판별용


@dataclass
class RuleContext:
    frame_index: int
    timestamp: float
    tracks: list                       # 이번 프레임에 관측된 TrackHistory
    removed: list                      # 이번 프레임에 제거된 TrackHistory (마무리 판정용)
    env: RuleEnvironment
    stop_line: object | None = None    # StopLineMonitor (정지선 통과 분석 결과 공유)


@dataclass
class ViolationCandidate:
    track_id: int
    class_name: str
    violation_type: str
    timestamp: float
    frame_index: int
    position_world: list | None
    position_image: list | None
    speed_kph: float | None
    signal: dict | None
    evidence: dict = field(default_factory=dict)
    rule: str = ""


def _round_xy(p):
    return None if p is None else [round(float(p[0]), 3), round(float(p[1]), 3)]


class BaseRule(ABC):
    name = "base"
    violation_type = "base"
    applies_to: tuple = ("vehicle",)
    requires: tuple = ("calibration", "map")
    uses_stop_line = False

    def __init__(self, params: dict | None = None):
        self.p = dict(params or {})
        self.diag: Counter = Counter()

    def missing_requirements(self, env: RuleEnvironment) -> list[str]:
        miss = []
        if "calibration" in self.requires and not env.calibrated:
            miss.append("카메라 보정(Homography) 없음")
        if "map" in self.requires and env.map is None:
            miss.append("지도 기하 없음")
        if "signal" in self.requires and not getattr(env.signals, "available", False):
            miss.append("실제 신호 상태 provider 없음 (signal.provider)")
        if "speed_limit" in self.requires and env.speed_limit_kph is None:
            miss.append("제한속도 없음")
        return miss

    @abstractmethod
    def update(self, ctx: RuleContext) -> list[ViolationCandidate]:
        ...

    def candidate(self, track, ctx: RuleContext, *, timestamp=None, frame_index=None, position_world=None,
                  position_image=None, speed_kph=None, signal=None, **evidence) -> ViolationCandidate:
        s = track.last
        return ViolationCandidate(
            track_id=track.track_id, class_name=track.class_name, violation_type=self.violation_type,
            timestamp=round(float(ctx.timestamp if timestamp is None else timestamp), 4),
            frame_index=int(ctx.frame_index if frame_index is None else frame_index),
            position_world=_round_xy(track.world_position if position_world is None else position_world),
            position_image=_round_xy(s.ground_px if position_image is None else position_image),
            speed_kph=None if speed_kph is None and track.speed_kph is None
            else round(float(track.speed_kph if speed_kph is None else speed_kph), 2),
            signal=signal, evidence=evidence, rule=self.name)

    def diagnostics(self) -> dict:
        return dict(self.diag)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def as_xy(p) -> np.ndarray:
    return np.asarray(p, float)[:2]
