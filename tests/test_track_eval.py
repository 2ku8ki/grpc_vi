"""evaluation.track_eval — 합성 GT/추적 결과로 지표 계산 확인 (MORAI 불필요)."""
import json

import pytest

from evaluation.track_eval import GtTimeline, evaluate, main as eval_main
from tests._synthetic_scene import IMAGE_SIZE, calibration

ORIGIN = 1000.0


def _gt(n=20, dt=0.1):
    """차 A: x 0→ 초속 10 m (36 km/h), 사람 P: 정지, 장애물 O, Ego."""
    recs = []
    for i in range(n):
        t = ORIGIN + i * dt
        recs.append({"t_s": t, "actors": [
            {"id": "A", "type": "vehicle", "center": [-10 + 10 * i * dt, 0.0, 0], "extent": [1.0, 2.3, 0.8],
             "yaw_deg": 0, "velocity": [0, 0, 0]},
            {"id": "P", "type": "pedestrian", "center": [5.0, 20.0, 0], "extent": [0.4, 0.4, 0.9],
             "yaw_deg": 0, "velocity": [0, 0, 0]},
            {"id": "O", "type": "obstacle", "center": [-5.0, 25.0, 0], "extent": [1.0, 2.4, 0.8],
             "yaw_deg": 0, "velocity": [0, 0, 0]},
            {"id": "Ego", "type": "vehicle", "center": [0.0, -24.0, 0], "extent": [1.0, 2.3, 0.8],
             "yaw_deg": 0, "velocity": [0, 0, 0]}]})
    return recs


def _frames(n=20, dt=0.1, switch_at=None, drop_ped=(), extra_fp_at=None):
    out = []
    for i in range(n):
        t = i * dt
        tid = 1 if switch_at is None or i < switch_at else 7
        tracks = [{"track_id": tid, "class_name": "vehicle", "world_position": [-10 + 10 * t + 0.3, 1.5],
                   "speed_kph": 35.0}]
        if i not in drop_ped:
            tracks.append({"track_id": 2, "class_name": "pedestrian", "world_position": [5.2, 20.1], "speed_kph": 0.0})
        if extra_fp_at == i:
            tracks.append({"track_id": 9, "class_name": "vehicle", "world_position": [15.0, 30.0], "speed_kph": None})
        tracks.append({"track_id": 3, "class_name": "vehicle", "world_position": [-5.0, 23.0], "speed_kph": 0.0})
        out.append({"frame_index": i, "timestamp": t, "tracks": tracks})
    return out


def test_perfect_tracking():
    r = evaluate(_frames(), GtTimeline(_gt()), ORIGIN, calibration(), IMAGE_SIZE)
    v, p = r["classes"]["vehicle"], r["classes"]["pedestrian"]
    assert v["gt"] == 20 and v["tp"] == 20 and v["fp"] == 0 and v["fn"] == 0 and v["idsw"] == 0 and v["mota"] == 1.0
    assert p["tp"] == 20 and p["mota"] == 1.0
    assert v["mean_abs_speed_err_kph"] == pytest.approx(1.0, abs=0.2)
    assert "Ego" not in r["per_gt"] and "O" not in r["per_gt"]      # Ego 제외, 장애물은 무시 영역
    assert r["per_gt"]["A"]["track_ids"] == [1]


def test_id_switch_fp_fn():
    r = evaluate(_frames(switch_at=10, drop_ped=(3, 4), extra_fp_at=5), GtTimeline(_gt()), ORIGIN,
                 calibration(), IMAGE_SIZE)
    v, p = r["classes"]["vehicle"], r["classes"]["pedestrian"]
    assert v["idsw"] == 1 and v["fp"] == 1 and v["tp"] == 20
    assert p["fn"] == 2 and p["tp"] == 18
    assert r["per_gt"]["A"]["track_ids"] == [1, 7]


def test_obstacle_as_vehicle():
    r = evaluate(_frames(), GtTimeline(_gt()), ORIGIN, calibration(), IMAGE_SIZE, obstacle_as="vehicle")
    assert r["classes"]["vehicle"]["gt"] == 40 and r["classes"]["vehicle"]["tp"] == 40


def test_time_alignment_outside_gt_skipped():
    r = evaluate(_frames(), GtTimeline(_gt()), ORIGIN + 100, calibration(), IMAGE_SIZE)
    assert r["frames_evaluated"] == 0


def test_requires_world_positions():
    fr = [{"frame_index": 0, "timestamp": 0.0, "tracks": [{"track_id": 1, "class_name": "vehicle",
                                                           "world_position": None}]}]
    with pytest.raises(ValueError):
        evaluate(fr, GtTimeline(_gt()), ORIGIN)


def test_cli(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "tracks.jsonl").write_text("\n".join(json.dumps(f) for f in _frames()), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"run": {"source": {"time_origin_s": ORIGIN, "size": list(IMAGE_SIZE)}},
                                                  "calibration": None}), encoding="utf-8")
    gt = tmp_path / "gt.jsonl"
    gt.write_text("\n".join(json.dumps(r) for r in _gt()), encoding="utf-8")
    assert eval_main(["--run", str(run), "--gt", str(gt)]) == 0
    res = json.loads((run / "eval.json").read_text(encoding="utf-8"))
    assert res["classes"]["vehicle"]["mota"] == 1.0 and res["visibility"] == "all_gt"
