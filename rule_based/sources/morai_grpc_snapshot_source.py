"""MORAI 카메라 화면을 gRPC `SaveSensorData` 로 한 장씩 받는 FrameSource (UDP 설정 없이 바로 쓰는 경로).

확인한 사실 (2026-12-13, 이 PC 의 MORAI SIM R1.260701.H3 실측):
  * SDK proto 주석은 "Save all sensor settings to a file" 이지만, 실제로는 호출 시점의 카메라 영상을
    `<file_dir>/CAMERA_<n>/<custom_file_name>_Intensity.png` 로 저장한다 (640×480 PNG 확인).
  * 호출당 약 0.05~0.08 s → 약 16 fps.
  * 시뮬레이션 상태는 바꾸지 않는다 (spawn/start/destroy 호출 없음, 읽기 전용).

프레임 시각 = 서버 `GetTimestamp` (µs) / 1e6. 받은 PNG 는 읽은 뒤 지운다(keep_files=True 면 남김).
MORAI 가 파일을 쓰는 경로이므로 save_dir 은 한글 없는 경로를 쓴다.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .frame_source import Frame, FrameSource


def resolve_grpc_src(configured: str | None, scenario_cfg: dict | None = None) -> Path:
    """우선순위: 환경변수 MORAI_GRPC_SRC → rule_based.yaml morai_grpc.grpc_src → intersection_config live.grpc_src."""
    cands = [os.environ.get("MORAI_GRPC_SRC"), configured, ((scenario_cfg or {}).get("live") or {}).get("grpc_src")]
    tried = []
    for c in cands:
        if not c:
            continue
        p = Path(c)
        tried.append(str(p))
        if (p / "proto" / "sim_adapter.py").is_file():
            return p
    raise FileNotFoundError("MORAI gRPC SDK src 폴더(proto/sim_adapter.py 포함)를 찾지 못했다. 환경변수 MORAI_GRPC_SRC 또는 "
                            f"rule_based.yaml morai_grpc.grpc_src 를 지정할 것. 확인한 경로: {tried or '없음'}")


class MoraiSnapshotSource(FrameSource):
    is_live = True

    def __init__(self, grpc_src: str | Path, host: str = "127.0.0.1", port: int = 7789,
                 save_dir: str = "C:/Users/Public/morai_rule_based", camera_dir: str = "CAMERA_1",
                 interval_s: float = 0.0, max_frames: int | None = None, keep_files: bool = False,
                 file_timeout_s: float = 2.0):
        import cv2
        self._cv2 = cv2
        src = str(grpc_src)
        for p in (src, os.path.join(src, "api"), os.path.join(src, "proto")):
            if p not in sys.path:
                sys.path.append(p)
        from proto.sim_adapter import SimAdapter                                   # MORAI SDK 원본
        from proto.morai.sensor.sensor_data_save_config_pb2 import SensorDataSaveConfig
        self._Cfg = SensorDataSaveConfig
        self.adapter = SimAdapter()
        self.adapter.connect(host, int(port))
        if not self.adapter.is_connected():
            raise RuntimeError(f"MORAI gRPC {host}:{port} 에 연결하지 못했다 (MORAI SIM 실행 중인지 확인)")
        if any(ord(ch) > 127 for ch in save_dir):
            raise ValueError(f"save_dir 에 한글 등 비 ASCII 문자가 있으면 MORAI 가 저장하지 못할 수 있다: {save_dir}")
        self.host, self.port = host, int(port)
        self.save_dir, self.camera_dir = save_dir, camera_dir
        self.interval_s, self.max_frames = float(interval_s), max_frames
        self.keep_files, self.file_timeout_s = keep_files, float(file_timeout_s)
        self.failures = 0
        self.end_reason = None
        self._n = 0
        first = self._capture()
        if first is None:
            raise RuntimeError(f"SaveSensorData 로 카메라 영상을 받지 못했다 ({self._path('probe')}) — Ego 에 카메라 센서가 "
                               f"붙어 있는지, 센서 폴더 이름이 {camera_dir} 인지 확인할 것")
        img, t = first
        self._first = (img, t)
        self._size = (int(img.shape[1]), int(img.shape[0]))
        self._fps = 16.0

    def _path(self, name: str) -> Path:
        return Path(self.save_dir) / self.camera_dir / f"{name}_Intensity.png"

    def _capture(self):
        name = f"rb_{os.getpid()}_{self._n:07d}"
        self._n += 1
        r = self.adapter.save_sensor_data(self._Cfg(is_custom_file_name=True, custom_file_name=name,
                                                    file_dir=self.save_dir))
        if r is None or getattr(r, "description", "") not in ("Success", ""):
            self.failures += 1
            return None
        p = self._path(name)
        end = time.monotonic() + self.file_timeout_s
        img = None
        while time.monotonic() < end:
            if p.exists():
                img = self._cv2.imdecode(np.fromfile(str(p), np.uint8), self._cv2.IMREAD_COLOR)
                if img is not None:          # 쓰는 중이면 디코딩 실패 → 잠시 후 다시
                    break
            time.sleep(0.003)
        try:
            t = self.adapter.get_timestamp().value / 1e6
        except Exception:
            t = time.time()
        if img is None:
            self.failures += 1
            return None
        if not self.keep_files:
            try:
                p.unlink()
            except OSError:
                pass
        return img, t

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        t0 = None                # 연결 확인용 첫 장은 버리고(모델 로딩 전 화면) 지금부터 받은 화면으로 시작한다
        pending = None
        consecutive_fail = 0
        try:
            while self.max_frames is None or i < self.max_frames:
                got = pending if pending is not None else self._capture()
                pending = None
                if got is None:
                    consecutive_fail += 1
                    if consecutive_fail >= 20:
                        self.end_reason = "연속 20회 영상 수신 실패 (MORAI 종료/센서 제거?)"
                        return
                    continue
                consecutive_fail = 0
                img, t = got
                if t0 is None:
                    t0 = self.time_origin_s = t
                if (img.shape[1], img.shape[0]) != self._size:
                    img = self._cv2.resize(img, self._size)
                yield Frame(i, t - t0, img)
                i += 1
                if self.interval_s > 0:
                    time.sleep(self.interval_s)
            self.end_reason = "max_frames"
        except KeyboardInterrupt:
            self.end_reason = "사용자 중단 (Ctrl+C)"

    def close(self):
        try:
            self.adapter.disconnect()
        except Exception:
            pass

    def describe(self) -> dict:
        d = super().describe()
        d.update({"source": f"morai_grpc_snapshot://{self.host}:{self.port}", "save_dir": self.save_dir,
                  "camera_dir": self.camera_dir, "capture_failures": self.failures, "end_reason": self.end_reason,
                  "time_base": "morai_server_timestamp (relative to first frame)",
                  "time_origin_s": getattr(self, "time_origin_s", None)})   # GT 평가 때 시간 맞추기용
        return d
