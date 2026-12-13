"""동영상 파일 / 카메라 장치 번호 / 스트림 URL 입력 (OpenCV VideoCapture)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

from .frame_source import Frame, FrameSource


class VideoSource(FrameSource):
    def __init__(self, source: str | int, fps_override: float | None = None, time_offset_s: float = 0.0,
                 max_frames: int | None = None):
        import cv2
        self._cv2 = cv2
        src = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_file = isinstance(src, str) and "://" not in src
        if self.is_file and not Path(src).is_file():
            raise FileNotFoundError(f"영상 파일이 없다: {src}")
        self.source = src
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"영상을 열 수 없다: {src}")
        meta_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = float(fps_override) if fps_override else (meta_fps if meta_fps > 1e-3 else 30.0)
        self.fps_from_metadata = not fps_override and meta_fps > 1e-3
        self._size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.is_file else None
        self.time_offset_s = float(time_offset_s)
        self.max_frames = max_frames
        self.is_live = not self.is_file

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        t0 = time.monotonic()
        while self.max_frames is None or i < self.max_frames:
            ok, img = self.cap.read()
            if not ok:
                break
            # 파일: 프레임 번호/FPS 가 영상 시간이다 (CAP_PROP_POS_MSEC 는 코덱에 따라 부정확).
            t = i / self._fps if self.is_file else time.monotonic() - t0
            yield Frame(i, t + self.time_offset_s, img)
            i += 1

    def close(self):
        self.cap.release()

    def describe(self) -> dict:
        d = super().describe()
        d.update({"source": str(self.source), "frame_count": self.frame_count,
                  "fps_from_metadata": self.fps_from_metadata, "time_offset_s": self.time_offset_s})
        return d
