"""교통 신호 상태 제공자 — *실제로 읽은* 신호만 쓴다.

* 시나리오 계획의 신호(plan.signals)는 쓰지 않는다. 계획대로 켜졌는지 모르기 때문이다.
* 상태를 모르면 None/"unknown" 을 돌려주고, 규칙은 판단하지 않는다 (적색/녹색으로 추정하지 않는다).

색 값: MORAI 신호 color 는 비트 조합. 확인된 상수는 scenario_generation 설정의 signal_colors
(AIMDrive traffic_light_override.py: red=1, straight_green=16, left_green=32) 뿐이다. 다른 비트(예: 황색)는 값이
확인되지 않았으므로 그런 비트가 섞여 있으면 해당 방향은 "unknown" 으로 둔다.

Provider
  NoSignalProvider     : 항상 unknown (신호 관련 규칙 비활성화)
  SignalLogProvider    : 시각이 찍힌 관측 로그(JSON) 재생. MoraiSignalProvider 가 실행 중에 같은 형식으로 기록한다.
  MoraiSignalProvider  : AIMDrive MoraiGrpcClient.get_traffic_light_state_by_id 로 실시간 조회
                         (scenario_generation.morai_runner 가 실서버에서 쓰는 호출). 실시간 영상 소스에서만 의미가 있다.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_BITS = {"red": 1, "straight_green": 16, "left_green": 32}


@dataclass
class SignalState:
    arm: str
    traffic_light_id: str
    raw_color: int
    observed_at: float          # 이 값을 읽은 시각 (프레임 시간축)
    source: str                 # morai_grpc | signal_log

    def phase(self, maneuver: str, bits: dict = DEFAULT_BITS) -> str:
        """maneuver(straight/left/right) 기준 'red' | 'green' | 'unknown'.
        우회전은 별도 우회전 신호가 확인되지 않았으므로 직진 신호를 따른다 (적색 = 직진 적색)."""
        known = bits["red"] | bits["straight_green"] | bits["left_green"]
        c = int(self.raw_color)
        green_bit = bits["left_green"] if maneuver == "left" else bits["straight_green"]
        if c & green_bit:
            return "green"
        if c & ~known:
            return "unknown"           # 확인되지 않은 비트(황색 등) — 추정하지 않는다
        if c & bits["red"]:
            return "red"
        return "unknown"

    def to_dict(self, bits: dict = DEFAULT_BITS) -> dict:
        d = asdict(self)
        d["phase"] = {m: self.phase(m, bits) for m in ("straight", "left", "right")}
        return d


class SignalProvider(ABC):
    source = "none"

    def __init__(self, arm_signals: dict[str, list[str]], bits: dict | None = None, max_age_s: float = 1.0):
        self.arm_signals = arm_signals           # arm → [traffic_light_id]
        self.bits = dict(bits or DEFAULT_BITS)
        self.max_age_s = float(max_age_s)
        self.warnings: list[str] = []

    @property
    def available(self) -> bool:
        return True

    def poll(self, t: float):
        """프레임마다 호출 (실시간 조회 provider 만 사용)."""

    @abstractmethod
    def state(self, arm: str, t: float) -> SignalState | None:
        ...

    def close(self):
        pass

    def describe(self) -> dict:
        return {"type": type(self).__name__, "available": self.available, "max_age_s": self.max_age_s,
                "bits": self.bits, "warnings": self.warnings}


class NoSignalProvider(SignalProvider):
    @property
    def available(self) -> bool:
        return False

    def state(self, arm, t):
        return None


class _HistoryProvider(SignalProvider):
    """(t, tl_id, color) 관측 이력 → 시각 t 에서 max_age_s 이내 가장 최근 관측."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.history: dict[str, list[tuple[float, int]]] = {}

    def add(self, tl_id: str, t: float, color: int):
        self.history.setdefault(tl_id, []).append((float(t), int(color)))

    def state(self, arm: str, t: float) -> SignalState | None:
        best = None
        for tl in self.arm_signals.get(arm, []):
            for tt, c in self.history.get(tl, []):
                if tt <= t + 1e-9 and t - tt <= self.max_age_s and (best is None or tt > best[0]):
                    best = (tt, c, tl)
        if best is None:
            return None
        return SignalState(arm, best[2], best[1], best[0], self.source)


class SignalLogProvider(_HistoryProvider):
    """로그 형식: {"entries": [{"t": 1.20, "traffic_light_id": "C119BS010012", "color": 1}, ...]}
    `t` 는 영상과 같은 시간축(초)이어야 한다 (영상 시각 = 프레임/FPS + source.time_offset_s)."""
    source = "signal_log"

    def __init__(self, path: str | Path, arm_signals, bits=None, max_age_s: float = 1.0):
        super().__init__(arm_signals, bits, max_age_s)
        self.path = str(path)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = data["entries"] if isinstance(data, dict) else data
        known = {tl for v in arm_signals.values() for tl in v}
        for r in rows:
            self.add(str(r["traffic_light_id"]), float(r["t"]), int(r["color"]))
        unknown = sorted(set(self.history) - known)
        if unknown:
            self.warnings.append(f"지도 접근로에 없는 신호등 ID 무시: {unknown}")
        for v in self.history.values():
            v.sort()

    def describe(self) -> dict:
        d = super().describe()
        d.update({"path": self.path, "n_entries": sum(len(v) for v in self.history.values())})
        return d


class MoraiSignalProvider(_HistoryProvider):
    source = "morai_grpc"

    def __init__(self, client, arm_signals, bits=None, max_age_s: float = 1.0, poll_interval_s: float = 0.2,
                 record_path: str | Path | None = None):
        super().__init__(arm_signals, bits, max_age_s)
        self.client = client
        self.poll_interval_s = float(poll_interval_s)
        self.record_path = Path(record_path) if record_path else None
        self._last_poll = None
        self.n_errors = 0

    @classmethod
    def from_scenario_config(cls, scenario_cfg: dict, arm_signals, **kw) -> "MoraiSignalProvider":
        """scenario_generation 과 같은 방식으로 AIMDrive MoraiGrpcClient 를 만든다 (원본 수정 없이 import)."""
        from scenario_generation import aimdrive_bridge
        aimdrive_bridge.activate(scenario_cfg["paths"]["aimdrive_root"])
        from utils.scenario_runner.adapters.morai_grpc import MoraiGrpcClient
        lc = scenario_cfg["live"]
        client = MoraiGrpcClient({"grpc": dict(lc["grpc"]), "paths": {"grpc_src": lc["grpc_src"]},
                                  "morai": {"map_name": lc["map_name"], "ego_vehicle_model": lc["ego_vehicle_model"]}})
        client.connect()
        if client.world is None:
            # connect() 만으로는 world 가 없어 get_traffic_light_state_by_id 가 매번 'NoneType' 오류를 출력하고 None 을
            # 돌려준다(예외가 아니라 n_errors 에도 안 잡힘). start_world 는 시뮬레이션을 다시 시작하므로 쓰지 않고,
            # 조회만 하는 world 를 직접 만든다 (map_name=None → MGeo 를 서버에서 받지 않음).
            from simulation_world import SimulationWorld
            client.world = SimulationWorld(client.client._sim_adapter, client.client._client_key)
        return cls(client, arm_signals, bits=scenario_cfg.get("signal_colors"), **kw)

    def poll(self, t: float):
        if self._last_poll is not None and t - self._last_poll < self.poll_interval_s:
            return
        self._last_poll = t
        for tls in self.arm_signals.values():
            for tl in tls:
                try:
                    st = self.client.get_traffic_light_state_by_id(tl)
                except Exception as exc:     # 연결 끊김 등 — 그 시각의 상태는 모르는 것으로 둔다
                    self.n_errors += 1
                    if self.n_errors <= 3:
                        self.warnings.append(f"신호 조회 실패 {tl}: {exc!r}")
                    continue
                if st is not None and st.get("color") is not None:
                    self.add(tl, t, int(st["color"]))
                else:                        # AIMDrive 클라이언트는 실패를 예외 대신 None 으로 돌려준다
                    self.n_errors += 1

    def close(self):
        if self.record_path:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            rows = sorted(({"t": round(t, 4), "traffic_light_id": tl, "color": c}
                           for tl, v in self.history.items() for t, c in v), key=lambda r: r["t"])
            self.record_path.write_text(json.dumps({"source": "morai_grpc", "recorded_at": time.time(),
                                                    "entries": rows}, indent=1), encoding="utf-8")

    def describe(self) -> dict:
        d = super().describe()
        d.update({"poll_interval_s": self.poll_interval_s, "n_errors": self.n_errors,
                  "record_path": str(self.record_path) if self.record_path else None})
        return d
