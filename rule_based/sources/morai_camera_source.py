"""MORAI 카메라 센서(CCTV Camera_1) 영상을 UDP 로 직접 받는 FrameSource.

확인한 사실 (2026-12-13, 이 PC 의 SDK·AIMDrive 원본에서):
  * MORAI gRPC `GetSensorData` 는 카메라 영상을 주지 않는다 — sensor_data.proto: SensorData 의 값은
    "일단은 ground truth 만 존재함" (GroundTruth = NPC 실제 상태라 탐지 입력으로 쓰면 안 되기도 하다).
  * 카메라 영상은 MORAI 센서 설정의 Network 를 UDP(commType 1)로 두면 destinationIP:destinationPort 로 온다.
    패킷 형식: "MOR" + <sec, nsec, index, size>(int32) + JPEG 조각 + 2바이트 꼬리, 마지막 조각 꼬리 "EI".
  * 이 형식은 AIMDrive 대회 코드 `AIM2026/UDP/Camera.py` 의 `CameraReceiver` 가 실제 MORAI 와 쓰는 수신기다
    (조각 순서·크기·JPEG 표식 검증, 찢어진 영상 폐기, 시뮬레이터 리셋 감지). 여기서는 *수정 없이 import* 해서 쓴다.

프레임 시각 = MORAI 시뮬레이션 시각(sec + nsec). 시뮬레이터가 실시간보다 느려도 속도 계산이 맞고,
MoraiSignalProvider 가 같은 시간축으로 신호를 기록한다. 시뮬레이터가 재시작되어 시각이 되돌아가면 스트림을 끝낸다.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .frame_source import Frame, FrameSource


def resolve_aimdrive_root(configured: str | None, scenario_cfg: dict | None = None) -> Path:
    """우선순위: 환경변수 AIMDRIVE_ROOT → rule_based.yaml morai_camera.aimdrive_root → intersection_config paths.aimdrive_root."""
    cands = [os.environ.get("AIMDRIVE_ROOT"), configured, ((scenario_cfg or {}).get("paths") or {}).get("aimdrive_root")]
    tried = []
    for c in cands:
        if not c:
            continue
        p = Path(c)
        tried.append(str(p))
        if (p / "UDP" / "Camera.py").is_file():
            return p
    raise FileNotFoundError(
        "AIMDrive AIM2026 폴더(UDP/Camera.py 포함)를 찾지 못했다. 환경변수 AIMDRIVE_ROOT 또는 "
        f"rule_based.yaml morai_camera.aimdrive_root 를 지정할 것. 확인한 경로: {tried or '없음'}")


def import_camera_receiver(aimdrive_root: Path):
    root = str(aimdrive_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from UDP.Camera import CameraReceiver   # AIMDrive 원본 (수정하지 않음)
    return CameraReceiver


class MoraiCameraSource(FrameSource):
    is_live = True

    def __init__(self, port: int, bind: str = "127.0.0.1", aimdrive_root: str | Path | None = None,
                 scenario_cfg: dict | None = None, fps: float | None = None, first_frame_timeout_s: float = 5.0,
                 idle_timeout_s: float = 5.0, max_frames: int | None = None, history_size: int = 64,
                 receiver_cls=None):
        import cv2
        self._cv2 = cv2
        if port is None:
            raise ValueError("MORAI 카메라 UDP 포트가 없다: MORAI 센서 설정의 destinationPort 를 "
                             "rule_based.yaml morai_camera.port 또는 --source morai:<port> 로 지정할 것")
        if receiver_cls is None:
            self.aimdrive_root = resolve_aimdrive_root(str(aimdrive_root) if aimdrive_root else None, scenario_cfg)
            receiver_cls = import_camera_receiver(self.aimdrive_root)
        else:
            self.aimdrive_root = None
        self.port, self.bind = int(port), bind
        self.idle_timeout_s = float(idle_timeout_s)
        self.max_frames = max_frames
        self.rx = receiver_cls(self.port, bind=bind, name="cctv_camera", history_size=int(history_size))
        self._last_seq = 0
        self._epoch = None
        self.dropped_frames = 0          # 파이프라인이 느려 수신 이력에서 밀려난 프레임
        self.decode_failures = 0
        self.end_reason = None
        self._pending: list = []
        # 첫 프레임으로 영상 크기를 정하고, 처음 몇 프레임의 시뮬레이션 시각 간격으로 FPS 를 추정한다.
        first = self._wait_samples(1, first_frame_timeout_s)
        if not first:
            self.rx.close()
            raise TimeoutError(
                f"{first_frame_timeout_s:.0f}s 동안 UDP {bind}:{port} 로 카메라 영상이 오지 않았다. MORAI 에서 카메라 센서의 "
                "Network 를 UDP 로, destination IP/Port 를 이 값으로 설정했는지, 시뮬레이션이 실행 중인지 확인할 것")
        img = self._decode(first[0].value)
        if img is None:
            self.rx.close()
            raise RuntimeError("첫 카메라 영상을 JPEG 로 디코딩하지 못했다")
        self._size = (int(img.shape[1]), int(img.shape[0]))
        self._fps = float(fps) if fps else self._estimate_fps(first_frame_timeout_s)
        self.fps_estimated = not fps

    # ------------------------------------------------------------------ receive
    def _new_samples(self):
        recs = [r for r in self.rx.recent() if r.sequence > self._last_seq]
        if recs and self._last_seq and recs[0].sequence > self._last_seq + 1:
            self.dropped_frames += recs[0].sequence - self._last_seq - 1
        return recs

    def _wait_samples(self, n: int, timeout_s: float):
        end = time.monotonic() + timeout_s
        got = []
        while time.monotonic() < end:
            got = [r for r in self.rx.recent() if r.sequence > self._last_seq]
            if len(got) >= n:
                break
            time.sleep(0.01)
        return got

    def _estimate_fps(self, timeout_s: float) -> float:
        recs = self._wait_samples(6, min(timeout_s, 2.0))
        t = [r.source_time for r in recs if r.source_time]
        if len(t) >= 2 and t[-1] > t[0]:
            return float((len(t) - 1) / (t[-1] - t[0]))
        return 20.0                      # 추정 불가: MORAI 센서 기본 주기 0.05 s 와 같은 값

    def _decode(self, jpeg: bytes):
        img = self._cv2.imdecode(np.frombuffer(jpeg, np.uint8), self._cv2.IMREAD_COLOR)   # BGR
        if img is None:
            self.decode_failures += 1
        return img

    # ------------------------------------------------------------------ FrameSource
    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        last_new = time.monotonic()
        try:
            while self.max_frames is None or i < self.max_frames:
                recs = self._new_samples()
                if not recs:
                    if time.monotonic() - last_new > self.idle_timeout_s:
                        self.end_reason = f"{self.idle_timeout_s:.0f}s 동안 새 영상 없음 (시뮬레이션 정지/종료)"
                        return
                    time.sleep(0.005)
                    continue
                last_new = time.monotonic()
                for r in recs:
                    self._last_seq = r.sequence
                    if self._epoch is None:
                        self._epoch = r.clock_epoch
                    elif r.clock_epoch != self._epoch:
                        self.end_reason = "시뮬레이션 시각이 되돌아감 (재시작) — 추적을 이어 붙이지 않도록 종료"
                        return
                    img = self._decode(r.value)
                    if img is None:
                        continue
                    if (img.shape[1], img.shape[0]) != self._size:
                        img = self._cv2.resize(img, self._size)
                    t = float(r.source_time) if r.source_time else float(r.received_at)
                    yield Frame(i, t, img)
                    i += 1
                    if self.max_frames is not None and i >= self.max_frames:
                        self.end_reason = "max_frames"
                        return
        except KeyboardInterrupt:
            self.end_reason = "사용자 중단 (Ctrl+C)"

    def close(self):
        self.rx.close()

    def describe(self) -> dict:
        d = super().describe()
        d.update({"source": f"morai_udp://{self.bind}:{self.port}", "time_base": "morai_sim_time",
                  "fps_estimated": self.fps_estimated, "dropped_frames": self.dropped_frames,
                  "decode_failures": self.decode_failures, "end_reason": self.end_reason,
                  "aimdrive_root": str(self.aimdrive_root) if self.aimdrive_root else None,
                  "receiver": self.rx.diagnostics() if hasattr(self.rx, "diagnostics") else None})
        return d
