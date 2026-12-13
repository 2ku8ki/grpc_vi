"""패키지 이동(kcity_intersection → scenario_generation) 호환성 테스트 — AIMDrive/MGeo 없이 실행된다."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_old_import_path_aliases_new_modules():
    import kcity_intersection.intersection_scenario as old
    import kcity_intersection.violation_labels as old_vl
    import scenario_generation.intersection_scenario as new
    import scenario_generation.violation_labels as new_vl
    assert old is new and old_vl is new_vl
    assert new.PROJECT_ROOT == ROOT                       # outputs/ 등 상대 경로 기준이 바뀌지 않았다
    assert new.DEFAULT_CONFIG == ROOT / "scenario_generation" / "config" / "intersection_config.yaml"
    assert new.DEFAULT_CONFIG.is_file()


def test_plan_schema_and_client_key_unchanged():
    """plan sha256 과 MORAI 액터 정리 범위가 바뀌지 않도록 기존 식별자를 유지한다."""
    import yaml
    from scenario_generation.intersection_scenario import DEFAULT_CONFIG
    src = (ROOT / "scenario_generation" / "intersection_scenario.py").read_text(encoding="utf-8")
    assert 'schema="kcity_intersection_plan_v1"' in src
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["live"]["grpc"]["client_key"] == "kcity_intersection"


def test_both_cli_entry_points_parse():
    for mod in ("scenario_generation.main", "kcity_intersection.main"):
        r = subprocess.run([sys.executable, "-m", mod, "--help"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8")
        assert r.returncode == 0, r.stderr
        assert "live" in r.stdout and "plan" in r.stdout


def test_rule_based_does_not_import_ground_truth_labeler():
    """CCTV 탐지 코드는 시뮬레이터 정답 판정기(violation_labels)를 쓰지 않는다."""
    import ast
    for p in (ROOT / "rule_based").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            assert not any("violation_labels" in n or n == "label_run" for n in names), (p, names)
            assert not (isinstance(node, ast.Name) and node.id == "label_run"), p


def test_rule_based_does_not_use_gt_evaluation_or_actor_states():
    """GT(액터 실제 위치) 는 evaluation 패키지에서 채점에만 쓴다 — rule_based 는 import 도, 액터 상태 조회도 안 한다."""
    import ast
    for p in (ROOT / "rule_based").rglob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert "GetAllActorsState" not in src and "get_all_actors_state" not in src, p
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("evaluation"), p
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("evaluation") for a in node.names), p
