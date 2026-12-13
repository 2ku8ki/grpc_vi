"""scenario_generation → rule_based 연결: *지도 기하와 설정값만* 가져온다.

가져오는 것: 교차로 진입/진출 링크, 진입 방향, 정지선, 횡단보도 폴리곤, 주행가능 영역, 교차로 영역,
            차량 신호등 ID(접근로별), 제한속도(speed_zone.limit_kph), 신호 색 비트 상수(signal_colors).
가져오지 않는 것: 시나리오 계획(차량 위반 행동, 계획 신호), MORAI NPC 실제 상태 — 탐지 입력으로 쓰면 안 된다.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..calibration.map_geometry import MapGeometry

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_scenario_config(path: str | Path | None) -> dict:
    p = resolve(path) if path else PROJECT_ROOT / "scenario_generation" / "config" / "intersection_config.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def speed_limit_from(scenario_cfg: dict, override: float | None) -> tuple[float | None, str]:
    if override is not None:
        return float(override), "rule_based.yaml rules.speeding.limit_kph"
    v = (scenario_cfg.get("speed_zone") or {}).get("limit_kph")
    return (float(v), "intersection_config.yaml speed_zone.limit_kph") if v is not None else (None, "없음")


def load_map_geometry(map_cfg: dict, speed_limit_override: float | None = None) -> tuple[MapGeometry | None, list[str]]:
    """map.source: mgeo | report | auto(mgeo 를 먼저 시도하고 안 되면 report). 실패하면 (None, 경고)."""
    warns: list[str] = []
    scfg = load_scenario_config(map_cfg.get("scenario_config"))
    limit, limit_src = speed_limit_from(scfg, speed_limit_override)
    source = map_cfg.get("source", "auto")
    geom = None
    if source in ("mgeo", "auto"):
        try:
            from scenario_generation.intersection_scenario import IntersectionScenario
            sc = IntersectionScenario(scfg)
            geom = MapGeometry.from_intersection_map(sc.imap, limit)
        except Exception as exc:
            msg = f"MGeo 직접 로드 실패 ({type(exc).__name__}: {exc})"
            if source == "mgeo":
                return None, [msg]
            warns.append(msg + " → intersection_report.json 사용")
    if geom is None:
        rp = resolve(map_cfg.get("report_path", "outputs/intersection_report.json"))
        if not rp.is_file():
            return None, warns + [f"지도 기하 없음: {rp} 가 없다 (python -m scenario_generation.main report 로 생성)"]
        geom = MapGeometry.from_report(json.loads(rp.read_text(encoding="utf-8")), limit, str(rp))
    geom.meta["speed_limit_source"] = limit_src
    if limit is None:
        warns.append("제한속도 설정이 없다 — 속도위반 규칙 비활성화")
    return geom, warns
