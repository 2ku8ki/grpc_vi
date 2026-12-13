"""추적이 어려운 상황 — MORAI 스냅샷 입력과 같은 16 fps, track_buffer_s 1.0 기준 (MORAI·YOLO 불필요).

검출은 박스를 직접 만들어 넣는다(완벽 검출 + 잡음/누락). 확인하는 것: 같은 물체는 끝까지 같은 ID, 다른 물체는 다른 ID.
"""
import numpy as np

from rule_based.detection.yolo_detector import Detection
from rule_based.tracking.tracker import ByteTracker

FPS = 16


def _tracker():
    return ByteTracker(frame_rate=FPS, track_buffer=FPS)      # track_buffer_s 1.0 @ 16 fps


def _box(cx, cy, w=60, h=40):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _run(frames):
    """frames: [[(name, bbox, score), ...], ...] → {name: [track_id per frame where present]}."""
    trk = _tracker()
    seen: dict[str, list] = {}
    present: dict[str, int] = {}
    for dets in frames:
        for name, _, s in dets:
            if s >= 0.5:                                # 저신뢰 검출만 있는 프레임은 놓쳐도 된다
                present[name] = present.get(name, 0) + 1
        out = trk.update([Detection(b, s, "vehicle", name) for name, b, s in dets])
        for t in out:
            if t.last_detection is not None and t.frame_id == trk.frame_id:
                seen.setdefault(t.last_detection.source_class, []).append(t.track_id)
    seen["_present"] = present
    return seen


def _assert_unique_ids(seen, names, min_coverage=0.9):
    """ID 가 하나뿐이고, 검출된 프레임의 min_coverage 이상에서 실제로 추적됐는지."""
    for n in names:
        assert len(set(seen[n])) == 1, (n, seen[n])
        assert len(seen[n]) >= min_coverage * seen["_present"][n], (n, len(seen[n]), seen["_present"][n])
    assert len({seen[n][0] for n in names}) == len(names), seen


def test_two_cars_crossing_paths():
    """교차로에서 두 차가 X 자로 엇갈림 — 몇 프레임 동안 박스가 크게 겹친다."""
    frames = []
    for f in range(48):
        frames.append([("a", _box(100 + 12 * f, 150 + 6 * f), 0.9),
                       ("b", _box(676 - 12 * f, 150 + 6 * f), 0.9)])
    _assert_unique_ids(_run(frames), ["a", "b"])


def test_two_cars_side_by_side_adjacent_lanes():
    """나란히 같은 방향 — 옆 차로라 박스가 30% 정도 겹친 채로 계속 간다."""
    frames = [[("a", _box(100 + 10 * f, 300), 0.9), ("b", _box(100 + 10 * f + 6, 328), 0.88)] for f in range(64)]
    _assert_unique_ids(_run(frames), ["a", "b"])


def test_car_hidden_behind_passing_car():
    """멈춘 차 a 앞을 차 b 가 지나가며 0.6 초 가림 (a 검출 없음, 그 자리에 b 박스)."""
    frames = []
    for f in range(64):
        dets = [("b", _box(-100 + 15 * f, 330, 80, 50), 0.9)]
        bx = -100 + 15 * f
        if not abs(bx - 400) < 70:                     # b 가 a 위치를 지나는 동안 a 는 안 보임
            dets.append(("a", _box(400, 320), 0.85))
        frames.append(dets)
    seen = _run(frames)
    _assert_unique_ids(seen, ["a", "b"])


def test_fast_car_at_16fps():
    """16 fps 에서 빠른 차 — 프레임마다 박스 폭의 60% 만큼 이동 (IoU 가 낮다)."""
    frames = [[("a", _box(50 + 36 * f, 240), 0.9)] for f in range(18)]
    _assert_unique_ids(_run(frames), ["a"])


def test_approaching_car_grows():
    """멀리서 다가오는 차 — 박스가 20 px 에서 160 px 로 커진다."""
    frames = []
    for f in range(40):
        w = 20 + 3.5 * f
        frames.append([("a", _box(320, 200 + 6 * f, w, w * 0.7), 0.5 + 0.4 * f / 40)])   # 멀 때는 점수도 낮다
    seen = _run(frames)
    # 새 트랙은 점수 > new_track_thresh(0.6) 부터 시작한다 (f=11). 그 뒤로는 커져도 끝까지 같은 ID.
    assert len(set(seen["a"])) == 1 and len(seen["a"]) == 40 - 11


def test_jitter_and_random_dropouts():
    """박스 ±3 px 흔들림 + 15% 프레임 누락 + 가끔 저신뢰 점수."""
    rng = np.random.default_rng(0)
    frames = []
    for f in range(80):
        dets = []
        for name, y in (("a", 150), ("b", 350)):
            if rng.random() < 0.15:
                continue
            j = rng.normal(0, 3, 4)
            s = 0.35 if rng.random() < 0.1 else 0.85
            b = np.asarray(_box(80 + 7 * f, y)) + j
            dets.append((name, b.tolist(), s))
        frames.append(dets)
    _assert_unique_ids(_run(frames), ["a", "b"])


def test_known_limit_very_fast_motion():
    """알려진 한계: 프레임 사이 이동이 박스 폭의 약 0.8 배 이상이면 두 프레임 박스가 안 겹쳐 추적이 끊긴다.

    16 fps 에서 폭 60 px 차가 초당 약 770 px 이상 가로로 움직이는 경우 (카메라 바로 앞을 가로지르는 차).
    CCTV 처럼 높고 먼 시점이면 보통 이보다 훨씬 느리다. 이 한계가 바뀌면(개선되면) 이 테스트를 고칠 것.
    """
    ok = _run([[("a", _box(50 + 36 * f, 240), 0.9)] for f in range(14)])
    broken = _run([[("a", _box(50 + 48 * f, 240), 0.9)] for f in range(14)])
    assert len(ok["a"]) == 14
    assert len(broken["a"]) < 14


def test_lost_longer_than_buffer_gets_new_id():
    """1 초(16 프레임)보다 오래 안 보이면 새 ID — 설정 그대로 동작하는지 (이건 '실패'가 아니라 의도된 동작)."""
    frames = [[("a", _box(300, 300), 0.9)] if (f < 10 or f >= 30) else [] for f in range(40)]
    seen = _run(frames)
    assert len(set(seen["a"])) == 2
