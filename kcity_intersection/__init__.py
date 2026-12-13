"""호환용 별칭 패키지 — 실제 코드는 `scenario_generation/` 으로 옮겨졌다.

기존 경로(`from kcity_intersection.intersection_scenario import ...`, `python -m kcity_intersection.main ...`)가
계속 동작하도록 각 하위 모듈을 `scenario_generation` 의 같은 모듈 객체로 연결한다 (복사본이 아니라 동일 객체).
새 코드는 `scenario_generation` 을 직접 import 한다.
"""
import importlib
import sys

from scenario_generation import __version__  # noqa: F401

_MODULES = ("aimdrive_bridge", "batch", "camera_rig", "geometry", "intersection_map", "intersection_scenario", "morai_runner",
            "parking_spawner", "pedestrian_spawner", "vehicle_spawner", "violation_labels",
            "visualize_intersection")

for _name in _MODULES:
    _mod = importlib.import_module(f"scenario_generation.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _mod
    globals()[_name] = _mod
