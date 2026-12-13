"""AIMDrive 저장소 코드를 *수정 없이* import 하기 위한 브릿지.

재사용 대상 (모두 AIMDrive 원본):
  - utils.scenario_runner.utils.map_loader.MGeoMapLoader
  - utils.scenario_runner.utils.link_graph.LinkGraph
  - utils.scenario_runner.utils.transform_utils (interpolate_on_polyline 등)
  - data/geometry/.../profiles.json (차량·보행자 크기)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace


def activate(aimdrive_root: str | Path) -> SimpleNamespace:
    root = Path(aimdrive_root)
    pkg = root / "utils" / "scenario_runner"
    if not (pkg / "utils" / "map_loader.py").is_file():
        raise FileNotFoundError(
            f"AIMDrive scenario_runner not found under {root} "
            "(expected utils/scenario_runner/utils/map_loader.py). "
            "Fix paths.aimdrive_root in intersection_config.yaml"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from utils.scenario_runner.utils import transform_utils as tu
    from utils.scenario_runner.utils.link_graph import LinkGraph
    from utils.scenario_runner.utils.map_loader import MGeoMapLoader

    return SimpleNamespace(
        root=root,
        scenario_runner_dir=pkg,
        MGeoMapLoader=MGeoMapLoader,
        LinkGraph=LinkGraph,
        interpolate_on_polyline=tu.interpolate_on_polyline,
        polyline_length=tu.polyline_length,
        project_distance_on_polyline=tu.project_distance_on_polyline,
        profiles_path=pkg / "data" / "geometry"
        / "object_geometry_registry_default3d_v2" / "profiles.json",
    )


def load_model_profiles(profiles_path: str | Path) -> dict:
    """AIMDrive 가 실측한 모델별 size_lwh_m / center_offset_flu_m."""
    with open(profiles_path, encoding="utf-8") as f:
        return json.load(f)["models"]
