"""MORAI 카메라 센서 UDP 입력 테스트 (MORAI 실행 없이).

1) 가짜 수신기로 MoraiCameraSource 의 순서·누락·리셋 처리 확인 (AIMDrive 불필요)
2) MORAI 패킷 형식("MOR"+sec,nsec,index,size + JPEG 조각 + "EI")을 로컬 UDP 로 보내 AIMDrive 원본 CameraReceiver 로
   받는 통합 확인 (AIMDrive 가 없으면 skip — 환경변수 AIMDRIVE_ROOT 로 지정 가능)
"""
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")
from rule_based.sources.morai_camera_source import MoraiCameraSource, resolve_aimdrive_root  # noqa: E402


def _jpeg(value: int, size=(64, 48)) -> bytes:
    img = np.full((size[1], size[0], 3), value, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeReceiver:
    """AIMDrive _Receiver 의 recent()/close() 인터페이스만 흉내 (ReceivedSample 필드 동일)."""
    def __init__(self, port, bind=None, name=None, history_size=64):
        self.history = []
        self.seq = 0
        self.closed = False

    def push(self, jpeg, t, epoch=0):
        self.seq += 1
        self.history.append(SimpleNamespace(value=jpeg, sequence=self.seq, source_time=t, received_at=time.monotonic(),
                                            clock_epoch=epoch))
        self.history = self.history[-64:]

    def recent(self):
        return tuple(self.history)

    def close(self):
        self.closed = True


def test_frames_use_sim_time_and_end_on_simulator_reset():
    rx = FakeReceiver(0)
    for k in range(8):
        rx.push(_jpeg(10 * k), 100.0 + 0.05 * k)
    rx.push(_jpeg(200), 1.0, epoch=1)                       # 시뮬레이터 재시작 → 시각 되돌아감
    src = MoraiCameraSource(9999, receiver_cls=lambda *a, **k: rx, idle_timeout_s=0.2)
    assert src.size == (64, 48) and src.fps == pytest.approx(20.0, rel=0.01)
    frames = list(src)
    assert [f.index for f in frames] == list(range(8))
    assert frames[3].timestamp == pytest.approx(100.15)
    assert "재시작" in src.end_reason
    src.close()
    assert rx.closed


def test_dropped_frames_are_counted_and_idle_ends_stream():
    rx = FakeReceiver(0)
    rx.push(_jpeg(1), 5.0)
    src = MoraiCameraSource(9999, receiver_cls=lambda *a, **k: rx, fps=20, idle_timeout_s=0.3)
    it = iter(src)
    assert next(it).timestamp == 5.0
    for k in range(70):                                      # 이력(64)보다 많이 쌓임 → 앞쪽 6개는 놓침
        rx.push(_jpeg(2), 5.05 + 0.05 * k)
    rest = list(it)
    assert len(rest) == 64 and src.dropped_frames == 6
    assert "새 영상 없음" in src.end_reason


def test_no_stream_reports_how_to_configure_morai():
    rx = FakeReceiver(0)
    with pytest.raises(TimeoutError, match="UDP"):
        MoraiCameraSource(9999, receiver_cls=lambda *a, **k: rx, first_frame_timeout_s=0.2)
    with pytest.raises(ValueError, match="포트"):
        MoraiCameraSource(None, receiver_cls=lambda *a, **k: rx)


# --------------------------------------------------------------------------- real AIMDrive receiver
def _aimdrive_root():
    try:
        from rule_based.adapters.scenario_context import load_scenario_config
        return resolve_aimdrive_root(None, load_scenario_config(None))
    except FileNotFoundError:
        return None


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def send_morai_frame(sock, port, jpeg: bytes, sec: int, nsec: int, chunk=60000):
    """MORAI 카메라 UDP 형식으로 한 프레임 전송: <3s4i>(b'MOR', sec, nsec, index, size) + 조각 + 꼬리('EI' = 마지막)."""
    parts = [jpeg[i:i + chunk] for i in range(0, len(jpeg), chunk)]
    for idx, part in enumerate(parts):
        tail = b"EI" if idx == len(parts) - 1 else b"\x00\x00"
        sock.sendto(struct.pack("<3s4i", b"MOR", sec, nsec, idx, len(part)) + part + tail, ("127.0.0.1", port))
        time.sleep(0.001)


@pytest.mark.skipif(_aimdrive_root() is None, reason="AIMDrive AIM2026(UDP/Camera.py) 없음 — AIMDRIVE_ROOT 로 지정")
def test_real_aimdrive_receiver_reassembles_fragmented_jpeg():
    port = _free_port()
    rng = np.random.default_rng(0)
    big = rng.integers(0, 255, (720, 1280, 3), np.uint8)    # 잡음 영상 → JPEG 가 여러 조각(>65 KB)이 된다
    jpegs = [cv2.imencode(".jpg", np.roll(big, 7 * k, axis=1))[1].tobytes() for k in range(15)]
    assert len(jpegs[0]) > 65000

    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    stop = threading.Event()

    def sender():
        time.sleep(0.3)                                       # 수신 소켓이 열린 뒤 보낸다
        k = 0
        while not stop.is_set() and k < len(jpegs):
            send_morai_frame(tx, port, jpegs[k], 50, k * 50_000_000)     # sim time 50.00, 50.05, ...
            k += 1
            time.sleep(0.05)

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    src = MoraiCameraSource(port, first_frame_timeout_s=3.0, idle_timeout_s=0.5, max_frames=10)
    try:
        frames = list(src)
    finally:
        stop.set()
        src.close()
        tx.close()
    assert src.size == (1280, 720)
    assert len(frames) == 10
    t = [f.timestamp for f in frames]
    assert t[0] == pytest.approx(50.0) and np.allclose(np.diff(t), 0.05)
    assert src.fps == pytest.approx(20.0, rel=0.05)
    diag = src.describe()["receiver"]["counters"]
    assert diag.get("discarded_torn_images", 0) == 0
