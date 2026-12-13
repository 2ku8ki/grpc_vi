"""보정 점 파일 / pick_points 도구 (창 없이 검증 가능한 부분)."""
import numpy as np
import pytest

from rule_based.calibration.homography import HomographyCalibration
from rule_based.calibration.pick_points import draw, main as pick_main, report, try_fit
from rule_based.calibration.points_file import PointsFile
from tests._synthetic_scene import CAL_WORLD, IMAGE_SIZE, calibration_points


def _write(tmp_path, n_world=None):
    ip, wp = calibration_points()
    pf = PointsFile(image_size=list(IMAGE_SIZE))
    for i, (u, v) in enumerate(ip):
        q = pf.add(u, v)
        if n_world is None or i < n_world:
            q.world = list(map(float, wp[i]))
    path = tmp_path / "pts.yaml"
    pf.save(path)
    return path


def test_points_file_roundtrip(tmp_path):
    path = _write(tmp_path, n_world=5)
    pf = PointsFile.load(path)
    assert [q.name for q in pf.points] == [f"P{i}" for i in range(1, len(CAL_WORLD) + 1)]
    ip, wp, names = pf.pairs()
    assert len(ip) == 5 and names == ["P1", "P2", "P3", "P4", "P5"]
    assert pf.missing_world() == ["P6", "P7"]
    assert pf.image_size == list(IMAGE_SIZE)


def test_points_file_edit():
    pf = PointsFile()
    pf.add(10, 10), pf.add(100, 100)
    assert pf.nearest(12, 9) == 0 and pf.nearest(500, 500) is None
    pf.points.pop(0)
    assert pf.add(1, 1).name == "P1"     # 빈 이름 재사용


def test_from_config_uses_points_file(tmp_path):
    path = _write(tmp_path)
    cal, warns = HomographyCalibration.from_config({"points_file": str(path)})
    assert cal is not None and cal.rmse_m < 0.05 and not warns   # 픽셀은 0.1 px 로 반올림 저장


def test_from_config_skips_points_without_world(tmp_path):
    path = _write(tmp_path, n_world=5)
    cal, warns = HomographyCalibration.from_config({"points_file": str(path)})
    assert cal is not None and len(cal.image_points) == 5
    assert any("P6" in w for w in warns)


def test_from_config_too_few_world_points(tmp_path):
    path = _write(tmp_path, n_world=3)
    cal, warns = HomographyCalibration.from_config({"points_file": str(path)})
    assert cal is None and any("3개" in w for w in warns)


def test_from_config_missing_file_is_uncalibrated(tmp_path):
    cal, warns = HomographyCalibration.from_config({"points_file": str(tmp_path / "none.yaml")})
    assert cal is None and len(warns) == 1


def test_inline_points_win_over_file(tmp_path):
    ip, wp = calibration_points()
    cal, warns = HomographyCalibration.from_config(
        {"image_points": ip, "world_points": wp, "points_file": str(_write(tmp_path, n_world=0))})
    assert cal is not None and any("무시" in w for w in warns)


def test_report_and_draw(tmp_path):
    pf = PointsFile.load(_write(tmp_path, n_world=6))
    cal, msg = try_fit(pf, {})
    assert cal is not None and msg.startswith("보정 OK")
    text = report(pf, {})
    assert "P7" in text and "world=null" in text
    img = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), np.uint8)
    out = draw(img, pf, cal, "status", grid=True, mouse=(5, 5))
    assert out.shape == img.shape and out.any()


def test_bad_world_point_reported(tmp_path):
    pf = PointsFile.load(_write(tmp_path))
    pf.points[2].world[0] += 5.0           # 입력 실수
    cal, msg = try_fit(pf, {"max_rmse_m": 0.5, "max_point_error_m": 1.0})
    assert cal is None and msg.startswith("보정 실패")


def test_cli_check(tmp_path, capsys):
    path = _write(tmp_path)
    assert pick_main(["--points", str(path), "--check"]) == 0
    assert "보정 OK" in capsys.readouterr().out
    assert pick_main(["--points", str(tmp_path / "empty.yaml"), "--check"]) == 1
